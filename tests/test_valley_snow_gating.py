"""Tests for 2-point live vertical snow profile (ENG 1036m + TIT2 2149m) and valley-exit gating."""

from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from freeride_brief.analytics import compute_sector_exposure
from freeride_brief.discord_notifier import build_discord_payload
from freeride_brief.fetchers.meteoswiss_ogd import parse_valley_snow_csv
from freeride_brief.fetchers.slf_imis import _get_field, _sanitize_snow_depth
from freeride_brief.models import (
    AnalyticsSummary,
    FreerideSnapshot,
    IMISStationReading,
    SectorExposureSummary,
    SnowfallRollup,
    SurfacePhysicsSummary,
    ValleySnowTelemetry,
)

ZURICH_TZ = ZoneInfo("Europe/Zurich")


def test_parse_eng_valley_snow_csv():
    csv_text = (
        "station_abbr;reference_timestamp;tre200s0;htoauts0\n"
        "ENG;16.12.2026 12:00;-2.5;12\n"
        "ENG;17.12.2026 11:50;-1.2;18\n"
        "ENG;17.12.2026 12:00;-1.2;18\n"
    )
    now = datetime(2026, 12, 17, 12, 30, tzinfo=timezone.utc)
    obs, warnings = parse_valley_snow_csv(csv_text, now_utc=now)
    assert obs is not None
    assert not warnings
    assert obs.station_id == "ENG"
    assert obs.elevation_m == 1036
    assert obs.snow_depth_cm == 18.0
    assert obs.snow_depth_change_24h_cm == 6.0
    assert obs.temp_c == -1.2
    assert obs.is_stale is False


def test_parse_eng_valley_snow_csv_null_sensor_fallback():
    csv_text = (
        "station_abbr;reference_timestamp;tre200s0;htoauts0\n"
        "ENG;17.12.2026 12:00;1.5;\n"
    )
    obs, warnings = parse_valley_snow_csv(csv_text)
    assert obs is None
    assert any("WARN:" in w for w in warnings)


def test_extract_imis_tit2_snow_depth_and_24h_delta():
    # Simulates already-fetched 48-entry 30-min IMIS TIT2 payload
    m_data = [{"HS": 75.0}] + [{"HS": 76.0} for _ in range(46)] + [{"HS": 83.2}]
    hs_now = _sanitize_snow_depth(_get_field(m_data[-1], "HS", "HS_30MIN_MEAN"))
    hs_prev = _sanitize_snow_depth(_get_field(m_data[-48], "HS", "HS_30MIN_MEAN"))
    delta = round(hs_now - hs_prev, 1) if (hs_now is not None and hs_prev is not None) else None
    assert hs_now == 83.2
    assert delta == 8.2


def _run_sector_exposure(valley_snow):
    return compute_sector_exposure(
        slf_bulletin=None,
        titlis_live=None,
        brunni_live=None,
        wind_hold_risk="Low",
        foehn_status=None,
        stand_snow=SnowfallRollup(),
        fz_range=(1200.0, 1400.0),
        snow_quality_flag="Dry / Cold Powder",
        valley_snow=valley_snow,
    )


def test_brunni_valley_exit_gating_regimes():
    # < 15 cm -> omitted from sheltered_fallback_line, reported in valley_exit_note
    se_low = _run_sector_exposure(ValleySnowTelemetry(snow_depth_cm=6.0, temp_c=-1.0))
    assert "Ristis → Valley Station" not in se_low.sheltered_fallback_line
    assert se_low.valley_exit_note is not None
    assert "6 cm at ENG 1036m" in se_low.valley_exit_note

    # 15-29 cm -> thin valley base caveat
    se_mid = _run_sector_exposure(ValleySnowTelemetry(snow_depth_cm=22.0, temp_c=0.5))
    assert "(thin valley base: 22 cm at ENG 1036m)" in se_mid.sheltered_fallback_line

    # >= 30 cm & <= +1.5°C -> clean viable
    se_good = _run_sector_exposure(ValleySnowTelemetry(snow_depth_cm=35.0, temp_c=0.5))
    assert "Brunni: Ristis → Valley Station (1000–1600m)" in se_good.sheltered_fallback_line
    assert "thin valley base" not in se_good.sheltered_fallback_line
    assert "unlikely" not in se_good.sheltered_fallback_line

    # > +2.0°C with Rain Crust Risk -> omitted from sheltered_fallback_line, reported in valley_exit_note
    se_warm = compute_sector_exposure(
        slf_bulletin=None,
        titlis_live=None,
        brunni_live=None,
        wind_hold_risk="Low",
        foehn_status=None,
        stand_snow=SnowfallRollup(),
        fz_range=(1800.0, 2000.0),
        snow_quality_flag="Rain Crust Risk",
        valley_snow=ValleySnowTelemetry(snow_depth_cm=25.0, temp_c=3.2),
    )
    assert "Ristis → Valley Station" not in se_warm.sheltered_fallback_line
    assert se_warm.valley_exit_note is not None
    assert "Warm/wet valley exits" in se_warm.valley_exit_note


def test_galtiberg_valley_exit_note_guardrail():
    se_thin = _run_sector_exposure(ValleySnowTelemetry(snow_depth_cm=12.0, temp_c=-1.0))
    assert se_thin.valley_exit_note is not None
    assert "12 cm at ENG 1036m" in se_thin.valley_exit_note
    assert "Galtiberg" in se_thin.valley_exit_note

    se_deep = _run_sector_exposure(ValleySnowTelemetry(snow_depth_cm=45.0, temp_c=-2.0))
    assert se_deep.valley_exit_note is None
    combined = f"{se_deep.snow_preservation_line} {se_deep.sheltered_fallback_line}".lower()
    assert "galtiberg doable" not in combined
    assert "galtiberg go" not in combined


def test_discord_tactical_includes_snow_base_and_respects_budget():
    now = datetime(2026, 12, 17, 7, 0, tzinfo=ZURICH_TZ)
    snapshot = FreerideSnapshot(
        mode="tactical",
        generated_at=now,
        valley_snow=ValleySnowTelemetry(
            snow_depth_cm=6.0,
            snow_depth_change_24h_cm=-0.2,
            temp_c=-0.02,
        ),
        imis_stations=[
            IMISStationReading(
                station_code="TIT2",
                station_name="Titlisboden",
                elevation_m=2149,
                snow_depth_cm=83.0,
                snow_depth_24h_delta_cm=0.1,
            )
        ],
        analytics=AnalyticsSummary(
            surface_physics=SurfacePhysicsSummary(
                overnight_refreeze_flag="Good",
                surface_hoar_risk="Low",
            ),
            sector_exposure=SectorExposureSummary(
                snow_preservation_line="N/NE high-alpine.",
                sheltered_fallback_line="Trübsee trees.",
                valley_exit_note="Thin valley exits (6 cm at ENG 1036m).",
            ),
        ),
    )
    verdict = SimpleNamespace(
        verdict="NO-GO",
        headline="Low valley base",
        executive_summary=["Bullet 1"],
        terrain_and_touring_notes="Stay high.",
        alpspass_recommendation="Engelberg",
    )
    payload = build_discord_payload(
        snapshot, verdict, usage=SimpleNamespace(model="test", total_tokens=0)
    )
    embed = payload["embeds"][0]
    fields_by_name = {f["name"]: f["value"] for f in embed["fields"]}
    sp_val = fields_by_name["Surface Physics & Telemetry"]
    assert "Snow Base (Live):" in sp_val
    assert "Valley ENG 1036m: 6 cm (+0 cm 24h, +0.0°C, exits bare/unskiable)" in sp_val
    assert "Mid TIT2 2149m: 83 cm (+0 cm 24h)" in sp_val
    assert "-0 cm" not in sp_val
    assert "-0.0°C" not in sp_val
    assert not any(k.startswith("Sector Exposure") for k in fields_by_name)
    total_chars = len(embed.get("title", "")) + len(embed.get("description", "")) + sum(
        len(f["name"]) + len(f["value"]) for f in embed["fields"]
    )
    assert total_chars <= 5800
