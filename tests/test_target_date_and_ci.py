"""Tests for smart Tactical target-date resolution, slicing, Discord title, and CI workflows."""

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from freeride_brief.analytics import compute_analytics
from freeride_brief.discord_notifier import build_discord_payload
from freeride_brief.main import resolve_tactical_target_date
from freeride_brief.models import (
    FreerideSnapshot,
    HourlyForecast,
    OpenMeteoPointForecast,
    TacticalVerdict,
    TokenUsage,
)

ZURICH = ZoneInfo("Europe/Zurich")


def test_resolve_tactical_target_date():
    dt_0959 = datetime(2026, 12, 18, 9, 59, tzinfo=ZURICH)
    dt_1000 = datetime(2026, 12, 18, 10, 0, tzinfo=ZURICH)
    dt_1100 = datetime(2026, 12, 18, 11, 0, tzinfo=ZURICH)
    dt_1430 = datetime(2026, 12, 18, 14, 30, tzinfo=ZURICH)
    dt_1912 = datetime(2026, 12, 18, 19, 12, tzinfo=ZURICH)
    dt_0700 = datetime(2026, 12, 18, 7, 0, tzinfo=ZURICH)

    assert resolve_tactical_target_date("auto", dt_0959) == (date(2026, 12, 18), False)
    assert resolve_tactical_target_date("auto", dt_1000) == (date(2026, 12, 19), True)
    assert resolve_tactical_target_date("auto", dt_1430) == (date(2026, 12, 19), True)
    assert resolve_tactical_target_date("auto", dt_1912) == (date(2026, 12, 19), True)
    assert resolve_tactical_target_date("today", dt_1100) == (date(2026, 12, 18), False)
    assert resolve_tactical_target_date("tomorrow", dt_0700) == (date(2026, 12, 19), True)


def test_tactical_analytics_slicing_uses_tomorrow_when_target_date_tomorrow():
    now = datetime(2026, 12, 18, 19, 12, tzinfo=ZURICH)
    times = [f"2026-12-18T{h:02d}:00" for h in range(24)] + [
        f"2026-12-19T{h:02d}:00" for h in range(24)
    ]
    # Today (Dec 18): 0 cm snow, -1 C, 10 km/h gusts
    # Tomorrow (Dec 19): 1 cm/hr snow (24 cm), -8 C, 45 km/h gusts
    snow = [0.0] * 24 + [1.0] * 24
    temp = [-1.0] * 24 + [-8.0] * 24
    gusts = [10.0] * 24 + [45.0] * 24
    wdir = [270.0] * 48
    wspeed = [5.0] * 24 + [25.0] * 24

    hourly = HourlyForecast(
        time=times,
        snowfall=snow,
        temperature_2m=temp,
        wind_gusts_10m=gusts,
        wind_speed_10m=wspeed,
        wind_direction_10m=wdir,
        rain=[0.0] * 48,
        visibility=[10000.0] * 48,
        cloud_cover_low=[10.0] * 48,
        cloud_cover_mid=[10.0] * 48,
    )
    forecasts = {
        "truebsee_icon_ch1": OpenMeteoPointForecast(
            point_key="truebsee",
            name="Trübsee",
            elevation_m=1800,
            model="meteoswiss_icon_seamless",
            hourly=hourly,
        ),
        "stand_icon_ch1": OpenMeteoPointForecast(
            point_key="stand",
            name="Stand",
            elevation_m=2428,
            model="meteoswiss_icon_seamless",
            hourly=hourly,
        ),
        "titlis_icon_ch1": OpenMeteoPointForecast(
            point_key="titlis",
            name="Titlis",
            elevation_m=3020,
            model="meteoswiss_icon_seamless",
            hourly=hourly,
        ),
    }

    summary = compute_analytics(
        mode="tactical",
        forecasts=forecasts,
        now=now,
        target_date=date(2026, 12, 19),
    )

    assert summary.stand_snow.h24_cm == 24.0
    assert summary.stand_snow.overnight_cm == 8.0  # Dec 19 00:00..07:00 = 8h * 1.0
    assert summary.max_gust_kmh == 45.0
    assert len(summary.elevation_matrix) == 3
    assert summary.elevation_matrix[0].snow_24h_cm == 24.0
    assert summary.elevation_matrix[0].temp_min_c == -8.0
    assert any(w.snow_cm == 4.0 and w.max_gust_kmh == 45.0 for w in summary.intraday_windows)


def test_tactical_discord_title_and_budget():
    verdict = TacticalVerdict(
        verdict="GO",
        headline="Fresh powder on N/NE aspects",
        executive_summary=["24 cm overnight", "Light winds"],
        snow_and_wind_analysis="Cold powder.",
        avalanche_and_safety="SLF 2.",
        terrain_and_touring_notes="Laub & Steinberg.",
        intraday_plan="Early lap.",
        webcam_assessment="Clear.",
        alpspass_recommendation="Stay in Engelberg.",
    )
    usage = TokenUsage(model="gemini-2.5-flash", total_tokens=100)

    snap_tomorrow = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 18, 19, 12, tzinfo=ZURICH),
        target_date=date(2026, 12, 19),
        is_evening_preview=True,
    )
    payload_tomorrow = build_discord_payload(snap_tomorrow, verdict, usage)
    embed_tomorrow = payload_tomorrow["embeds"][0]
    assert embed_tomorrow["title"].startswith("[TACTICAL · Eve Preview · Sat Dec 19] GO — ")
    eve_names = [f["name"] for f in embed_tomorrow["fields"]]
    assert "Forecast Conditions" in eve_names
    assert "Webcam Read" not in eve_names
    assert len(str(embed_tomorrow)) <= 5800

    snap_today = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 19, 7, 0, tzinfo=ZURICH),
        target_date=date(2026, 12, 19),
        is_evening_preview=False,
    )
    payload_today = build_discord_payload(snap_today, verdict, usage)
    embed_today = payload_today["embeds"][0]
    assert embed_today["title"].startswith("[TACTICAL · AM Confirm · Sat Dec 19] GO — ")
    am_names = [f["name"] for f in embed_today["fields"]]
    assert "Conditions" in am_names
    assert "Webcam Read" in am_names
    assert len(str(embed_today)) <= 5800


def test_github_actions_workflows_manual_dispatch_only():
    tactical_path = Path(".github/workflows/tactical_morning.yml")
    strategic_path = Path(".github/workflows/strategic_evening.yml")
    if not tactical_path.exists() or not strategic_path.exists():
        import pytest

        pytest.skip("Private operational workflows omitted from public demo repo")
    tactical_text = tactical_path.read_text(encoding="utf-8")
    strategic_text = strategic_path.read_text(encoding="utf-8")

    assert not Path(".github/workflows/manual_dispatch.yml").exists()

    for text in (tactical_text, strategic_text):
        assert "workflow_dispatch:" in text
        assert "schedule:" not in text
        assert "cron:" not in text
        assert "HEALTHCHECK_" not in text
        assert "if: failure()" in text
        assert "DISCORD_WEBHOOK_URL" in text
        assert "Freeride Brief Failed" in text

    assert "DISCORD_WEBHOOK_TACTICAL_URL" in tactical_text
    assert "DISCORD_WEBHOOK_STRATEGIC_URL" in strategic_text

    assert "target_date:" in tactical_text
    assert "10:00 CET" in tactical_text
    assert "type: choice" in tactical_text
    assert "default: auto" in tactical_text
    for opt in ("- auto", "- today", "- tomorrow"):
        assert opt in tactical_text
    assert '--target-date "${{ inputs.target_date || \'auto\' }}"' in tactical_text
