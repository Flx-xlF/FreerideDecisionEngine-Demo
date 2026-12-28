"""Phase-aware fixed Day-D tactical anchoring parity & telemetry isolation tests."""

from datetime import date, datetime
from zoneinfo import ZoneInfo

from freeride_brief.analytics import (
    _assess_wind,
    compute_analytics,
    compute_sector_exposure,
)
from freeride_brief.discord_notifier import build_discord_payload
from freeride_brief.models import (
    BrunniLiveStatus,
    FreerideSnapshot,
    HourlyForecast,
    IMISStationReading,
    MeteoSwissObservation,
    OpenMeteoPointForecast,
    SLFAvalancheBulletin,
    SnowfallRollup,
    TacticalVerdict,
    TitlisLiveStatus,
    TokenUsage,
    ValleySnowTelemetry,
)
from freeride_brief.synthesizer import _apply_tactical_slf_preview_guard

ZURICH = ZoneInfo("Europe/Zurich")


def _make_three_day_hourly() -> HourlyForecast:
    # D-1 (Dec 18), D (Dec 19), D+1 (Dec 20)
    times = (
        [f"2026-12-18T{h:02d}:00" for h in range(24)]
        + [f"2026-12-19T{h:02d}:00" for h in range(24)]
        + [f"2026-12-20T{h:02d}:00" for h in range(24)]
    )
    # D-1: dry, mild. D: cold powder day (0.5 cm/hr, -5 C, 30 km/h gusts). D+1: warm rain trap!
    snow = [0.0] * 24 + [0.5] * 24 + [2.0] * 24
    temp = [1.0] * 24 + [-5.0] * 24 + [4.0] * 24
    fz = [2200.0] * 24 + [1400.0] * 24 + [2600.0] * 24
    rain = [0.0] * 24 + [0.0] * 24 + [3.0] * 24
    gusts = [20.0] * 24 + [30.0] * 24 + [90.0] * 24
    return HourlyForecast(
        time=times,
        snowfall=snow,
        temperature_2m=temp,
        freezing_level_height=fz,
        rain=rain,
        wind_gusts_10m=gusts,
        wind_speed_10m=[15.0] * 72,
        wind_direction_10m=[270.0] * 72,
        visibility=[10000.0] * 72,
        cloud_cover=[20.0] * 72,
        cloud_cover_low=[10.0] * 72,
        cloud_cover_mid=[10.0] * 72,
    )


def test_evening_vs_morning_fixed_day_d_parity():
    hourly = _make_three_day_hourly()
    forecasts = {
        "truebsee_icon_ch1": OpenMeteoPointForecast(
            point_key="truebsee", name="Trübsee", elevation_m=1800, model="icon", hourly=hourly
        ),
        "stand_icon_ch1": OpenMeteoPointForecast(
            point_key="stand", name="Stand", elevation_m=2428, model="icon", hourly=hourly
        ),
        "titlis_icon_ch1": OpenMeteoPointForecast(
            point_key="titlis", name="Titlis", elevation_m=3020, model="icon", hourly=hourly
        ),
    }
    target = date(2026, 12, 19)
    eve_now = datetime(2026, 12, 18, 19, 0, tzinfo=ZURICH)
    am_now = datetime(2026, 12, 19, 6, 0, tzinfo=ZURICH)

    eve = compute_analytics(
        mode="tactical", forecasts=forecasts, now=eve_now, target_date=target, is_evening_preview=True
    )
    am = compute_analytics(
        mode="tactical", forecasts=forecasts, now=am_now, target_date=target, is_evening_preview=False
    )

    assert eve.stand_snow.overnight_cm == am.stand_snow.overnight_cm == 4.0
    assert eve.stand_snow.h24_cm == am.stand_snow.h24_cm == 12.0
    assert eve.snow_quality_flag == am.snow_quality_flag == "Dry / Cold Powder"
    assert eve.freezing_level_range_m == am.freezing_level_range_m == (1400, 1400)
    assert eve.elevation_matrix == am.elevation_matrix
    assert eve.intraday_windows == am.intraday_windows
    assert eve.max_gust_kmh == am.max_gust_kmh == 30.0


def test_assess_wind_respects_explicit_today_after_1700():
    hourly = _make_three_day_hourly()
    now_1730 = datetime(2026, 12, 18, 17, 30, tzinfo=ZURICH)
    # Dec 18 gusts are 20 km/h; Dec 19 gusts are 30 km/h.
    _, max_gust, _, _ = _assess_wind(
        hourly,
        None,
        now=now_1730,
        ski_hours_only=True,
        target_date=date(2026, 12, 18),
        is_evening_preview=False,
    )
    assert max_gust == 20.0


def test_evening_preview_isolates_live_foehn_imis_and_ops():
    hourly = _make_three_day_hourly()
    forecasts = {
        "truebsee_icon_ch1": OpenMeteoPointForecast(
            point_key="truebsee", name="Trübsee", elevation_m=1800, model="icon", hourly=hourly
        ),
        "stand_icon_ch1": OpenMeteoPointForecast(
            point_key="stand", name="Stand", elevation_m=2428, model="icon", hourly=hourly
        ),
        "titlis_icon_ch1": OpenMeteoPointForecast(
            point_key="titlis", name="Titlis", elevation_m=3020, model="icon", hourly=hourly
        ),
    }
    foehn_fc = {
        "time": [f"2026-12-19T{h:02d}:00" for h in range(24)],
        "lugano": [1015.0] * 24,
        "altdorf": [1014.0] * 24,  # Calm +1.0 hPa
    }
    lug_live = MeteoSwissObservation(
        station_id="LUG", station_name="Lugano", timestamp="2026-12-18T18:50:00Z",
        pressure_qff_hpa=1024.5, is_stale=False,
    )
    alt_live = MeteoSwissObservation(
        station_id="ALT", station_name="Altdorf", timestamp="2026-12-18T18:50:00Z",
        pressure_qff_hpa=1015.0, is_stale=False,  # +9.5 hPa live D-1 Föhn!
    )
    tit_live = MeteoSwissObservation(
        station_id="TIT", station_name="Titlis", timestamp="2026-12-18T18:50:00Z",
        temperature_c=-2.0, wind_gust_kmh=95.0, is_stale=False, age_hours=0.2,
    )
    warm_imis = [
        IMISStationReading(
            station_code="TIT2", station_name="Titlis 2", elevation_m=2149,
            air_temp_c=3.5, overnight_tss_min_c=0.5, overnight_hoar_hours=5.0,
            is_stale=False, age_hours=0.2,
        )
    ]

    summary = compute_analytics(
        mode="tactical",
        forecasts=forecasts,
        now=datetime(2026, 12, 18, 19, 0, tzinfo=ZURICH),
        target_date=date(2026, 12, 19),
        is_evening_preview=True,
        foehn_forecast_hourly=foehn_fc,
        meteoswiss_lugano=lug_live,
        meteoswiss_north_foehn=alt_live,
        meteoswiss_titlis=tit_live,
        imis_stations=warm_imis,
    )

    assert summary.foehn_status is not None
    assert summary.foehn_status.regime == "Neutral"
    assert summary.wind_hold_risk == "Low"
    assert summary.surface_physics is not None
    assert summary.surface_physics.surface_hoar_risk == "Pending (AM IMIS)"
    assert "Forecast" in summary.surface_physics.overnight_refreeze_flag
    assert summary.surface_physics.live_station_label.startswith("Current Baseline (")

    se = compute_sector_exposure(
        slf_bulletin=SLFAvalancheBulletin(danger_rating=2),
        titlis_live=TitlisLiveStatus(live_ticker="Wegen Wind verspätete Öffnung."),
        brunni_live=BrunniLiveStatus(valley_run_open=False),
        wind_hold_risk="Low",
        foehn_status=summary.foehn_status,
        stand_snow=SnowfallRollup(),
        fz_range=(1200.0, 1400.0),
        snow_quality_flag="Dry / Cold Powder",
        is_evening_preview=True,
    )
    assert se.ops_caution_line is None
    assert "(closed per Brunni live)" not in se.sheltered_fallback_line


def test_slf_target_date_coverage_guard():
    now_pre = datetime(2026, 12, 18, 11, 0, tzinfo=ZURICH)
    now_eve = datetime(2026, 12, 18, 19, 12, tzinfo=ZURICH)
    expiring = SLFAvalancheBulletin(
        danger_rating=2,
        valid_until="2026-12-18T16:00:00Z",  # 17:00 CET on D-1
    )
    covering = SLFAvalancheBulletin(
        danger_rating=2,
        valid_until="2026-12-19T16:00:00Z",  # 17:00 CET on D
    )
    tit_live = MeteoSwissObservation(
        station_id="TIT",
        station_name="Titlis",
        timestamp="2026-12-18T10:50:00Z",
        temperature_c=-3.0,
        wind_gust_kmh=25.0,
        is_stale=False,
        age_hours=0.2,
    )
    valley_snow = ValleySnowTelemetry(snow_depth_cm=25.0, temp_c=-1.0, is_stale=False)

    # 1. Pre-17:00 Preview (11:00 AM run targeting tomorrow with expiring SLF bulletin)
    res_exp = compute_analytics(
        mode="tactical",
        forecasts={},
        now=now_pre,
        target_date=date(2026, 12, 19),
        is_evening_preview=True,
        slf_bulletin=expiring,
        meteoswiss_titlis=tit_live,
        valley_snow=valley_snow,
    )
    assert res_exp.slf_covers_target_date is False
    assert res_exp.slf_validity_note is not None
    assert "Today's SLF bulletin expires" in res_exp.slf_validity_note

    snap_pre = FreerideSnapshot(
        mode="tactical",
        generated_at=now_pre,
        target_date=date(2026, 12, 19),
        is_evening_preview=True,
        slf_bulletin=expiring,
        meteoswiss_titlis=tit_live,
        valley_snow=valley_snow,
        analytics=res_exp,
    )
    verdict_go = TacticalVerdict(
        verdict="GO",
        headline="Powder window tomorrow",
        executive_summary=["Cold snow forecast tomorrow."],
        webcam_assessment="Next-day preview — check live webcams on ski morning.",
        terrain_and_touring_notes="Notes",
        alpspass_recommendation="Stay",
    )
    # Guard prepends 17:00 warning at index 0 when omitted and does not duplicate when present
    guarded = _apply_tactical_slf_preview_guard(snap_pre, verdict_go)
    assert len(guarded.executive_summary) == 2
    assert "17:00 CET" in guarded.executive_summary[0]
    guarded_again = _apply_tactical_slf_preview_guard(snap_pre, guarded)
    assert len(guarded_again.executive_summary) == 2

    payload_pre = build_discord_payload(snap_pre, guarded, TokenUsage())
    assert "content" not in payload_pre  # Suppress @here on pre-17:00 SLF preview even for GO
    embed_pre = payload_pre["embeds"][0]
    assert embed_pre["title"].startswith("[TACTICAL · Preview · Pre-17:00 SLF · Sat Dec 19] GO — ")
    fields_pre = {f["name"]: f["value"] for f in embed_pre["fields"]}
    assert "SLF Danger (Today's · Updates 17:00)" in fields_pre
    assert fields_pre["SLF Danger (Today's · Updates 17:00)"].startswith(
        "⏳ **Pre-17:00 (Today's Bulletin):** "
    )
    assert "⚠️ Today's SLF bulletin expires" in fields_pre["SLF Danger (Today's · Updates 17:00)"]
    assert not any(k.startswith("Sector Exposure") for k in fields_pre)
    assert "Current Baseline" in fields_pre["Surface Physics & Telemetry"]
    assert "Evening Baseline" not in fields_pre["Surface Physics & Telemetry"]

    # 2. Post-17:00 Preview (19:12 CET run targeting tomorrow with fresh SLF bulletin)
    res_cov = compute_analytics(
        mode="tactical",
        forecasts={},
        now=now_eve,
        target_date=date(2026, 12, 19),
        is_evening_preview=True,
        slf_bulletin=covering,
        meteoswiss_titlis=tit_live,
    )
    assert res_cov.slf_covers_target_date is True
    snap_eve = FreerideSnapshot(
        mode="tactical",
        generated_at=now_eve,
        target_date=date(2026, 12, 19),
        is_evening_preview=True,
        slf_bulletin=covering,
        meteoswiss_titlis=tit_live,
        analytics=res_cov,
    )
    verdict_eve = TacticalVerdict(
        verdict="GO",
        headline="Powder window tomorrow",
        executive_summary=["Fresh SLF bulletin is out."],
        webcam_assessment="Next-day preview — check live webcams on ski morning.",
        terrain_and_touring_notes="Notes",
        alpspass_recommendation="Stay",
    )
    payload_eve = build_discord_payload(snap_eve, verdict_eve, TokenUsage())
    assert payload_eve.get("content") == "@here"
    embed_eve = payload_eve["embeds"][0]
    assert embed_eve["title"].startswith("[TACTICAL · Eve Preview · Sat Dec 19] GO — ")
    fields_eve = {f["name"]: f["value"] for f in embed_eve["fields"]}
    assert "SLF Danger" in fields_eve
    assert not any(k.startswith("Sector Exposure") for k in fields_eve)


def test_tactical_icon_ch2_72h_backfill_with_past_days():
    # ICON-CH1 has past_days=1 + forecast_days=2 => 72 total hours, but only 48h remaining from target_date
    times_ch1 = (
        [f"2026-12-18T{h:02d}:00" for h in range(24)]
        + [f"2026-12-19T{h:02d}:00" for h in range(24)]
        + [f"2026-12-20T{h:02d}:00" for h in range(24)]
    )
    times_ch2 = (
        [f"2026-12-19T{h:02d}:00" for h in range(24)]
        + [f"2026-12-20T{h:02d}:00" for h in range(24)]
        + [f"2026-12-21T{h:02d}:00" for h in range(24)]
        + [f"2026-12-22T{h:02d}:00" for h in range(24)]
    )
    forecasts = {
        "stand_icon_ch1": OpenMeteoPointForecast(
            point_key="stand",
            name="Stand",
            elevation_m=2428,
            model="meteoswiss_icon_seamless",
            hourly=HourlyForecast(time=times_ch1, snowfall=[0.0] * 24 + [0.5] * 48),
        ),
        "stand_icon_ch2": OpenMeteoPointForecast(
            point_key="stand",
            name="Stand",
            elevation_m=2428,
            model="meteoswiss_icon_ch2",
            hourly=HourlyForecast(time=times_ch2, snowfall=[1.0] * 96),
        ),
    }
    res = compute_analytics(
        mode="tactical",
        forecasts=forecasts,
        now=datetime(2026, 12, 19, 6, 0, tzinfo=ZURICH),
        target_date=date(2026, 12, 19),
    )
    assert res.stand_snow.h24_cm == 12.0
    assert res.stand_snow.h72_cm == 72.0


def test_render_tactical_pre1700_html_and_subject():
    from freeride_brief.emailer import build_subject, render_email_html
    from freeride_brief.models import AnalyticsSummary

    now = datetime(2026, 12, 18, 16, 0, tzinfo=ZURICH)
    snap = FreerideSnapshot(
        mode="tactical",
        generated_at=now,
        target_date=date(2026, 12, 19),
        is_evening_preview=True,
        slf_bulletin=SLFAvalancheBulletin(danger_rating=2),
        analytics=AnalyticsSummary(
            slf_covers_target_date=False,
            slf_validity_note="⚠️ Bulletin expires Fri Dec 18 17:00 — tomorrow's SLF publishes at 17:00 CET",
        ),
    )
    verdict = TacticalVerdict(
        verdict="MARGINAL",
        headline="Check 17:00 SLF",
        executive_summary=["Summary"],
        webcam_assessment="Evening preview — check live webcams at first light.",
        terrain_and_touring_notes="Notes",
        alpspass_recommendation="Stay",
    )
    usage = TokenUsage(model="gemini-3.5-flash", total_tokens=100)
    subj = build_subject(snap, verdict)
    assert "06:15" not in subj
    assert "Preview · Pre-17:00 SLF" in subj
    assert "Sat Dec 19" in subj

    html = render_email_html(snap, verdict, usage)
    assert "Preview · Pre-17:00 SLF" in html
    assert "⏳ Pre-17:00 (Today&#39;s Bulletin)" in html or "⏳ Pre-17:00 (Today's Bulletin)" in html
    assert "tomorrow&#39;s SLF publishes at 17:00 CET" in html or "tomorrow's SLF publishes at 17:00 CET" in html
    assert "Webcam Read:" not in html


def test_tactical_icon_ch2_backfill_prevents_72h_truncation_and_false_alpspass_pivot():
    """72h icon_ch1 (past_days=1, forecast_days=2) must backfill h48/h72 from icon_ch2."""
    from datetime import timedelta

    def _make_series(start_day: date, num_days: int, snow_per_hr: float) -> HourlyForecast:
        hours = num_days * 24
        times = [
            f"{(start_day + timedelta(days=h // 24)).isoformat()}T{h % 24:02d}:00"
            for h in range(hours)
        ]
        return HourlyForecast(
            time=times,
            snowfall=[snow_per_hr] * hours,
            temperature_2m=[-4.0] * hours,
            freezing_level_height=[1500.0] * hours,
            rain=[0.0] * hours,
            wind_gusts_10m=[25.0] * hours,
            wind_speed_10m=[12.0] * hours,
            wind_direction_10m=[270.0] * hours,
        )

    d_minus_2 = date(2026, 12, 17)
    d_minus_1 = date(2026, 12, 18)
    d_target = date(2026, 12, 19)
    eve_now = datetime(2026, 12, 18, 19, 0, tzinfo=ZURICH)

    # Case 1: 72h stand_icon_ch1 (D-1..D+1, rem=48h), 120h stand_icon_ch2 (D-1..D+3), 96h alpspass_jungfrau (D..D+3)
    forecasts = {
        "stand_icon_ch1": OpenMeteoPointForecast(
            point_key="stand",
            name="Stand",
            elevation_m=2428,
            model="meteoswiss_icon_seamless",
            hourly=_make_series(d_minus_1, 3, 0.5),
        ),
        "stand_icon_ch2": OpenMeteoPointForecast(
            point_key="stand",
            name="Stand",
            elevation_m=2428,
            model="meteoswiss_icon_ch2",
            hourly=_make_series(d_minus_1, 5, 0.5),
        ),
        "alpspass_jungfrau": OpenMeteoPointForecast(
            point_key="jungfrau",
            name="Jungfrau Ski Region",
            elevation_m=2300,
            model="meteoswiss_icon_ch2",
            hourly=_make_series(d_target, 4, 0.5),
        ),
    }

    res = compute_analytics(
        mode="tactical",
        forecasts=forecasts,
        now=eve_now,
        target_date=d_target,
        is_evening_preview=True,
    )
    assert res.stand_snow.h24_cm == 12.0
    assert res.stand_snow.h48_cm == 24.0
    assert res.stand_snow.h72_cm == 36.0
    assert len(res.alpspass) == 1
    assert res.alpspass[0].snow_delta_vs_engelberg_72h_cm == 0.0
    assert res.alpspass[0].is_notably_better is False

    # Case 2: Live evening Open-Meteo shape (D-2..D = 72h, rem=24h < 48h):
    # keeps h24 from high-res icon_ch1 (1.0 cm/hr -> 24.0 cm) while backfilling h48 & h72 from icon_ch2 (0.5 cm/hr).
    forecasts_live_eve = {
        "stand_icon_ch1": OpenMeteoPointForecast(
            point_key="stand",
            name="Stand",
            elevation_m=2428,
            model="meteoswiss_icon_seamless",
            hourly=_make_series(d_minus_2, 3, 1.0),
        ),
        "stand_icon_ch2": OpenMeteoPointForecast(
            point_key="stand",
            name="Stand",
            elevation_m=2428,
            model="meteoswiss_icon_ch2",
            hourly=_make_series(d_minus_1, 5, 0.5),
        ),
    }
    res_eve = compute_analytics(
        mode="tactical",
        forecasts=forecasts_live_eve,
        now=eve_now,
        target_date=d_target,
        is_evening_preview=True,
    )
    assert res_eve.stand_snow.h24_cm == 24.0
    assert res_eve.stand_snow.h48_cm == 24.0
    assert res_eve.stand_snow.h72_cm == 36.0
