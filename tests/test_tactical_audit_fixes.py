from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from freeride_brief.analytics import (
    _compute_surface_physics,
    compute_analytics,
    compute_sector_exposure,
)
from freeride_brief.config import Settings
from freeride_brief.discord_notifier import _format_slf_danger
from freeride_brief.models import (
    AnalyticsSummary,
    ElevationBandSummary,
    FoehnStatus,
    FreerideSnapshot,
    HourlyForecast,
    IMISStationReading,
    MeteoSwissObservation,
    OpenMeteoPointForecast,
    SLFAvalancheBulletin,
    SnowfallRollup,
    ValleySnowTelemetry,
)
from freeride_brief.synthesizer import synthesize_brief

ZURICH = ZoneInfo("Europe/Zurich")


def _make_imis_tit2(
    *,
    air_temp_c: float = 2.8,
    wind_gust_kmh: float = 42.0,
    overnight_tss_min_c: float = -3.0,
    overnight_hoar_hours: float = 4.0,
    daytime_ta_max_c: float = 3.0,
) -> IMISStationReading:
    return IMISStationReading(
        station_code="TIT2",
        station_name="Titlis",
        elevation_m=2149,
        air_temp_c=air_temp_c,
        wind_gust_kmh=wind_gust_kmh,
        overnight_tss_min_c=overnight_tss_min_c,
        overnight_hoar_hours=overnight_hoar_hours,
        overnight_max_ta_tss_grad_c=5.0,
        daytime_ta_max_c=daytime_ta_max_c,
        is_stale=False,
        age_hours=0.2,
    )


def test_surface_hoar_suppressed_under_foehn_gusts_temp_or_whiteout():
    tit2_cold = _make_imis_tit2(air_temp_c=-2.0, wind_gust_kmh=10.0)
    # 1. Strong/Moderate Föhn suppresses hoar
    res_foehn = _compute_surface_physics(
        None,
        [tit2_cold],
        (None, None),
        foehn_status=FoehnStatus(live_delta_hpa=4.5, regime="Moderate South Föhn"),
    )
    assert res_foehn.surface_hoar_risk == "Low"

    # 2. Live TIT2 gusts >= 20 km/h suppresses hoar
    tit2_gusty = _make_imis_tit2(air_temp_c=-2.0, wind_gust_kmh=24.0)
    res_gust = _compute_surface_physics(None, [tit2_gusty], (None, None))
    assert res_gust.surface_hoar_risk == "Low"

    # 3. Live TIT2 temp > 0.0°C suppresses hoar
    tit2_warm = _make_imis_tit2(air_temp_c=0.5, wind_gust_kmh=8.0)
    res_warm = _compute_surface_physics(None, [tit2_warm], (None, None))
    assert res_warm.surface_hoar_risk == "Low"

    # 4. Overcast/Whiteout across mid-alpine bands suppresses hoar
    whiteout_bands = [
        ElevationBandSummary(
            band_key="truebsee",
            name="Trübsee",
            elevation_m=1800,
            visibility_class="Whiteout / In Cloud",
        )
    ]
    res_cloud = _compute_surface_physics(
        None, [tit2_cold], (None, None), elev_matrix=whiteout_bands
    )
    assert res_cloud.surface_hoar_risk == "Low"


def test_refreeze_not_firm_when_tit2_warm_and_overcast_foehn():
    tit2_warm = _make_imis_tit2(air_temp_c=2.8, wind_gust_kmh=42.0, overnight_tss_min_c=-3.0)
    whiteout_bands = [
        ElevationBandSummary(
            band_key="truebsee",
            name="Trübsee",
            elevation_m=1800,
            visibility_class="Whiteout / In Cloud",
        )
    ]
    res = _compute_surface_physics(
        None,
        [tit2_warm],
        (1500.0, 2300.0),
        foehn_status=FoehnStatus(live_delta_hpa=6.5, regime="Strong South Föhn"),
        elev_matrix=whiteout_bands,
    )
    assert "Firm Refreeze" not in res.overnight_refreeze_flag
    assert "Poor / Weak Refreeze" in res.overnight_refreeze_flag


def test_foehn_summit_wind_hold_override_elevates_low_wind_risk():
    now = datetime(2026, 3, 20, 7, 0, tzinfo=ZURICH)
    times = [f"2026-03-20T{h:02d}:00" for h in range(24)]
    low_wind_fc = OpenMeteoPointForecast(
        point_key="titlis",
        name="Titlis",
        model="icon_ch1",
        elevation_m=3020,
        hourly=HourlyForecast(
            time=times,
            snowfall=[0.0] * 24,
            temperature_2m=[-4.0] * 24,
            wind_gusts_10m=[25.0] * 24,
            wind_direction_10m=[180.0] * 24,
            freezing_level_height=[2100.0] * 24,
        ),
    )
    stale_tit = MeteoSwissObservation(
        station_id="TIT",
        station_name="Titlis",
        elevation_m=3045,
        timestamp="2026-03-20T02:00:00Z",
        is_stale=True,
        age_hours=5.0,
    )
    lug = MeteoSwissObservation(station_id="LUG", station_name="Lugano", elevation_m=273, timestamp="2026-03-20T06:50:00Z", pressure_qff_hpa=1018.0, is_stale=False)
    alt = MeteoSwissObservation(station_id="ALT", station_name="Altdorf", elevation_m=438, timestamp="2026-03-20T06:50:00Z", pressure_qff_hpa=1011.0, is_stale=False)

    summary = compute_analytics(
        forecasts={"titlis": low_wind_fc, "stand": low_wind_fc, "truebsee": low_wind_fc},
        now=now,
        mode="tactical",
        meteoswiss_titlis=stale_tit,
        meteoswiss_lugano=lug,
        meteoswiss_north_foehn=alt,
    )
    assert summary.wind_hold_risk in ("Moderate", "High")
    assert summary.wind_hold_risk != "Low"


def test_sector_exposure_omits_ristis_valley_when_eng_zero():
    sec = compute_sector_exposure(
        slf_bulletin=SLFAvalancheBulletin(danger_rating=2),
        titlis_live=None,
        brunni_live=None,
        wind_hold_risk="Moderate",
        foehn_status=FoehnStatus(live_delta_hpa=6.5, regime="Strong South Föhn"),
        stand_snow=SnowfallRollup(),
        fz_range=(1500.0, 2200.0),
        snow_quality_flag="Mixed",
        valley_snow=ValleySnowTelemetry(snow_depth_cm=0.0, temp_c=5.0),
    )
    assert "Ristis → Valley Station" not in sec.sheltered_fallback_line
    assert "unlikely" not in sec.sheltered_fallback_line
    assert sec.valley_exit_note is not None
    assert "0 cm at ENG 1036m" in sec.valley_exit_note


def test_slf_problem_slugs_formatted_title_case():
    snap = FreerideSnapshot(
        mode="tactical",
        generated_at="2026-03-20T07:00:00+01:00",
        slf_bulletin=SLFAvalancheBulletin(
            danger_rating=2,
            problems=["wind_slab", "gliding_snow", "persistent_weak_layers"],
        ),
        analytics=AnalyticsSummary(),
    )
    formatted = _format_slf_danger(snap)
    assert "Wind Slab, Gliding Snow, Persistent Weak Layers" in formatted


def test_synthesizer_prompt_enforces_slf_and_entity_fidelity():
    snap = FreerideSnapshot(
        mode="tactical",
        generated_at="2026-03-20T07:00:00+01:00",
        slf_bulletin=SLFAvalancheBulletin(danger_rating=2, problems=["wind_slab", "gliding_snow"]),
        analytics=AnalyticsSummary(),
    )
    captured_prompts: list[str] = []

    class FakeResp:
        text = '{"verdict":"HOLD","confidence":"MEDIUM","headline":"Test","summary_bullets":["a"],"terrain_aspect_notes":"b"}'

    def fake_generate_content(model, contents, config):
        captured_prompts.append(contents[0])
        return FakeResp()

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = fake_generate_content

    with patch("freeride_brief.synthesizer.genai.Client", return_value=fake_client):
        synthesize_brief(snap, Settings(gemini_api_key="test-key", gemini_model_cascade="gemini-2.5-flash"))

    assert captured_prompts
    prompt = captured_prompts[0]
    assert "SLF PROBLEM FIDELITY" in prompt
    assert "slf_bulletin.snowpack_stability" in prompt
    assert "ENTITY FIDELITY" in prompt
    assert "Galtiberg" in prompt and "Steinberg" in prompt
