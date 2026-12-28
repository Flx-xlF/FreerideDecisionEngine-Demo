"""Tests for Tactical Brief tightening, logic fixes, ENG freshness, and Discord scannability."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import httpx
import respx

from freeride_brief.analytics import (
    _assess_snow_quality,
    _compute_elevation_matrix,
    _compute_snow_rollup,
    compute_aspect_matrix,
)
from freeride_brief.discord_notifier import (
    _format_aspect_matrix,
    _format_aspects_compact,
    build_discord_payload,
)
from freeride_brief.fetchers.meteoswiss_ogd import fetch_meteoswiss_valley_snow
from freeride_brief.models import (
    AnalyticsSummary,
    ElevationBandSummary,
    FreerideSnapshot,
    HourlyForecast,
    OpenMeteoPointForecast,
    SevenDayMemory,
    SLFAvalancheBulletin,
    SLFProblemDetail,
    SnowfallRollup,
    SurfacePhysicsSummary,
    TacticalVerdict,
    TitlisLiveStatus,
    TokenUsage,
    ValleySnowTelemetry,
)
from freeride_brief.synthesizer import _apply_tactical_slf_preview_guard

ZURICH = ZoneInfo("Europe/Zurich")


def test_compute_snow_rollup_ski_day_non_overlapping():
    now = datetime(2026, 12, 20, 11, 0, tzinfo=ZURICH)
    target = date(2026, 12, 21)
    # Build 48h from 2026-12-20T00:00 to 2026-12-21T23:00
    times = [
        (datetime(2026, 12, 20, 0, 0) + timedelta(hours=i)).strftime("%Y-%m-%dT%H:00")
        for i in range(48)
    ]
    snow = [0.0] * 48
    # 2026-12-20 18:00..23:00 (indices 18..23) -> 6 * 1.0 = 6.0 cm
    for i in range(18, 24):
        snow[i] = 1.0
    # 2026-12-21 00:00..07:00 (indices 24..31) -> 8 * 1.0 = 8.0 cm (overnight total = 14.0 cm)
    for i in range(24, 32):
        snow[i] = 1.0
    # 2026-12-21 08:00..16:00 (indices 32..40) -> 9 * 0.5 = 4.5 cm (ski_day_cm = 4.5 cm)
    for i in range(32, 41):
        snow[i] = 0.5
    # 2026-12-21 17:00..23:00 (indices 41..47) -> 7 * 1.0 = 7.0 cm (evening after ski day)
    for i in range(41, 48):
        snow[i] = 1.0

    hourly = HourlyForecast(time=times, snowfall=snow)
    rollup = _compute_snow_rollup(hourly, now, target_date=target)
    assert rollup.overnight_cm == 14.0
    assert rollup.ski_day_cm == 4.5
    assert rollup.h24_cm == 19.5  # 8.0 + 4.5 + 7.0


def test_ski_hour_fzlvl_and_honest_snow_quality():
    target = date(2026, 12, 21)
    times = [f"2026-12-21T{h:02d}:00" for h in range(24)]
    # Nighttime warm FzLvl spike (2600m at 02:00), ski hours 08..17 are 1400..1600m
    fzlvl = [2600.0 if h < 8 or h > 17 else 1500.0 for h in range(24)]
    temps = [-5.0] * 24
    gusts = [20.0] * 24

    stand_cold_dry = HourlyForecast(
        time=times,
        snowfall=[0.0] * 24,
        rain=[0.0] * 24,
        temperature_2m=temps,
        freezing_level_height=fzlvl,
        wind_gusts_10m=gusts,
        sunshine_duration=[3600.0 if 9 <= h <= 14 else 0.0 for h in range(24)],
    )
    q_dry, fz_range = _assess_snow_quality(None, stand_cold_dry, target_date=target)
    assert fz_range == (1500, 1500)
    assert q_dry == "Cold / Dry (Chalk / Packed)"

    stand_pow = HourlyForecast(
        time=times,
        snowfall=[1.0 if 8 <= h <= 17 else 0.0 for h in range(24)],  # 10.0 cm
        rain=[0.0] * 24,
        temperature_2m=temps,
        freezing_level_height=fzlvl,
        wind_gusts_10m=gusts,
    )
    q_pow, _ = _assess_snow_quality(None, stand_pow, target_date=target)
    assert q_pow == "Dry / Cold Powder"

    # Elevation matrix sunshine_hours
    matrix, _ = _compute_elevation_matrix(
        None,
        OpenMeteoPointForecast(point_key="stand", name="Stand", elevation_m=2428, model="icon", hourly=stand_cold_dry),
        None,
        now=datetime(2026, 12, 21, 8, 0),
    )
    assert len(matrix) == 1
    assert matrix[0].sunshine_hours == 6.0


def test_slf_aware_aspect_matrix_and_compact_arcs():
    assert _format_aspects_compact(["N", "NE", "E", "SE", "W", "NW"]) == "W–N–SE"
    assert _format_aspects_compact(["N", "NE", "E"]) == "N–E"
    assert _format_aspects_compact(["N", "S"]) == "N/S"

    times = [f"2026-12-21T{h:02d}:00" for h in range(24)]
    aspect_gti = {
        "time": times,
        "N": [50.0] * 24,
        "E": [100.0] * 24,
        "S": [600.0] * 24,
        "W": [100.0] * 24,
    }
    stand_fc = OpenMeteoPointForecast(
        point_key="stand",
        name="Stand",
        elevation_m=2428,
        model="icon",
        hourly=HourlyForecast(
            time=times,
            temperature_2m=[-6.0] * 24,
            wind_speed_10m=[15.0] * 24,
        ),
    )
    slf = SLFAvalancheBulletin(
        danger_rating=2,
        problems=["wind_slab"],
        problem_details=[SLFProblemDetail(problem_type="wind_slab", aspects=["N", "NE", "E", "W", "NW"])],
    )
    conds, _ = compute_aspect_matrix(
        aspect_gti_hourly=aspect_gti,
        stand_fc=stand_fc,
        titlis_fc=None,
        dom_dir=None,
        max_gust=20.0,
        stand_snow_72h=0.0,
        seven_day_memory=None,
        fz_range=(1500, 1600),
        target_date=date(2026, 12, 21),
        slf_bulletin=slf,
    )
    by_asp = {c.aspect: c for c in conds}
    assert by_asp["N"].surface_outlook == "Cold · SLF Wind Slab"
    assert by_asp["E"].surface_outlook == "Cold · SLF Wind Slab"
    assert by_asp["W"].surface_outlook == "Cold · SLF Wind Slab"
    assert by_asp["S"].surface_outlook == "Cold / Preserved"

    # Identical N/E/W rows should group into one line
    fake_analytics = AnalyticsSummary(aspect_conditions=conds)
    formatted = _format_aspect_matrix(fake_analytics)
    assert formatted is not None
    assert "**N/E/W**" in formatted
    assert len(formatted.splitlines()) == 2


@respx.mock
def test_meteoswiss_eng_merges_now_and_recent():
    now_utc = datetime.now(timezone.utc)
    ts_now = now_utc.strftime("%d.%m.%Y %H:%M")
    ts_24h = (now_utc - timedelta(hours=24)).strftime("%d.%m.%Y %H:%M")

    stac_url = "https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn/items/eng"
    recent_url = "https://data.geo.admin.ch/eng_t_recent.csv"
    now_url = "https://data.geo.admin.ch/eng_t_now.csv"

    respx.get(stac_url).mock(
        return_value=httpx.Response(
            200,
            json={
                "assets": {
                    "eng_t_recent.csv": {"href": recent_url},
                    "eng_t_now.csv": {"href": now_url},
                }
            },
        )
    )
    respx.get(recent_url).mock(
        return_value=httpx.Response(
            200,
            text=f"reference_timestamp;htoautd0;tre200s0\n{ts_24h};10.0;-2.0\n",
        )
    )
    respx.get(now_url).mock(
        return_value=httpx.Response(
            200,
            text=f"reference_timestamp;htoautd0;tre200s0\n{ts_now};14.0;-1.0\n",
        )
    )

    telemetry, warnings = fetch_meteoswiss_valley_snow("eng", 1036)
    assert telemetry is not None
    assert telemetry.is_stale is False
    assert telemetry.snow_depth_cm == 14.0
    assert telemetry.snow_depth_change_24h_cm == 4.0


def test_tactical_discord_cleanup_and_new_metrics():
    now_pre = datetime(2026, 12, 20, 11, 0, tzinfo=ZURICH)
    snap = FreerideSnapshot(
        mode="tactical",
        generated_at=now_pre,
        target_date=date(2026, 12, 21),
        is_evening_preview=True,
        valley_snow=ValleySnowTelemetry(station_id="ENG", elevation_m=1036, snow_depth_cm=0.0, temp_c=1.0, is_stale=False),
        titlis_live=TitlisLiveStatus(live_ticker="Normal operations"),
        analytics=AnalyticsSummary(
            truebsee_snow=SnowfallRollup(overnight_cm=2.0, ski_day_cm=1.0, h24_cm=3.0),
            stand_snow=SnowfallRollup(overnight_cm=4.0, ski_day_cm=2.0, h24_cm=6.0),
            wind_hold_risk="Low",
            max_gust_kmh=32.0,
            dominant_wind_dir_deg=315.0,
            seven_day_memory=SevenDayMemory(snowfall_7d_cm=18.0, storm_days_count=2),
            surface_physics=SurfacePhysicsSummary(),
            elevation_matrix=[
                ElevationBandSummary(
                    band_key="stand",
                    name="Stand",
                    elevation_m=2428,
                    snow_24h_cm=2.0,
                    temp_min_c=-9.0,
                    temp_max_c=-6.0,
                    surface_label="Cold / Dry (Chalk / Packed)",
                    visibility_class="Whiteout / In Cloud",
                    cloud_cover_pct=95.0,
                    sunshine_hours=0.0,
                )
            ],
            slf_covers_target_date=False,
        ),
    )
    verdict = TacticalVerdict(
        verdict="MARGINAL",
        headline="Chalky turns on Stand",
        executive_summary=["Good chalky snow on sheltered aspects."],
        webcam_assessment="Next-day preview — check live webcams on ski morning.",
        terrain_and_touring_notes="Should be omitted from Discord.",
        alpspass_recommendation="Should be replaced by Stay local.",
    )
    guarded = _apply_tactical_slf_preview_guard(snap, verdict)
    assert "17:00 CET" in guarded.executive_summary[0]

    payload = build_discord_payload(snap, guarded, TokenUsage())
    embed = payload["embeds"][0]
    field_names = [f["name"] for f in embed["fields"]]
    fields_by_name = {f["name"]: f["value"] for f in embed["fields"]}

    assert "Terrain & Aspect Notes" not in field_names
    assert "Ops Baseline (Today — Verify AM)" not in field_names
    assert "Ski Day 1/2 cm" in fields_by_name["Forecast Conditions"]
    assert "· NW)" in fields_by_name["Forecast Conditions"]
    assert "95% cld, 0h sun" in fields_by_name["Altitude Matrix (1800 / 2428 / 3020 m)"]
    assert "Recent 7d (Stand): 18 cm" in fields_by_name["Surface Physics & Telemetry"]
    assert "AlpsPass" not in field_names


def test_parse_valley_snow_csv_trailing_null_scan():
    from freeride_brief.fetchers.meteoswiss_ogd import parse_valley_snow_csv

    csv_text = (
        "reference_timestamp;htoauts0;tre200s0\n"
        "20.12.2026 09:50;22.0;-1.5\n"
        "20.12.2026 10:00;24.5;-1.2\n"
        "20.12.2026 10:10;;-1.0\n"
    )
    now_utc = datetime(2026, 12, 20, 10, 20, tzinfo=timezone.utc)
    tel, warnings = parse_valley_snow_csv(csv_text, station_id="ENG", elevation_m=1036, now_utc=now_utc)
    assert tel is not None
    assert tel.snow_depth_cm == 24.5
    assert tel.temp_c == -1.2
    assert not warnings
