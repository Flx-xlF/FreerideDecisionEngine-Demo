"""Tests for history persistence, outcome merging, backtest scoring, and Open-Meteo replay."""

from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest

from freeride_brief.backtest import (
    _brier_score,
    _merge_outcome,
    _summarize_point_day,
    collect_outcome,
    render_score_markdown,
    score_history,
)
from freeride_brief.history import (
    DailyOutcomeRecord,
    GuideOutcomeRecord,
    ManualOutcomeRecord,
    build_saved_analysis_record,
    guide_outcome_relative_path,
    load_analyses,
    load_guide_outcomes,
    load_manual_outcomes,
    load_outcomes,
    manual_outcome_relative_path,
    outcome_relative_path,
    save_analysis_record,
    save_guide_outcome_record,
    save_outcome_record,
    summarize_model_daily_totals,
    write_json_atomic,
)
from freeride_brief.models import (
    AnalyticsSummary,
    ElevationBandSummary,
    FreerideSnapshot,
    HourlyForecast,
    LiftStatus,
    MeteoSwissObservation,
    OpenMeteoPointForecast,
    SnowfallRollup,
    StormConfidence,
    StrategicVerdict,
    TacticalVerdict,
    TitlisLiveStatus,
    TokenUsage,
    WebcamSnapshot,
)
from freeride_brief.replay import (
    aggregate_daily_by_lead,
    render_replay_markdown,
    score_replay_series,
)

ZURICH = ZoneInfo("Europe/Zurich")


def test_saved_analysis_strips_webcam_bytes_and_roundtrips(tmp_path: Path):
    times = [f"2026-12-21T{h:02d}:00" for h in range(24)]
    snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 21, 7, 15, tzinfo=ZURICH),
        target_date=date(2026, 12, 21),
        forecasts={
            "stand_icon_ch1": OpenMeteoPointForecast(
                point_key="stand",
                name="Stand",
                elevation_m=2428,
                model="meteoswiss_icon_seamless",
                hourly=HourlyForecast(
                    time=times,
                    snowfall=[0.5] * 24,
                    rain=[0.0] * 24,
                    temperature_2m=[-6.0] * 24,
                    wind_gusts_10m=[35.0] * 24,
                    cloud_cover=[40.0] * 24,
                    sunshine_duration=[600.0] * 24,
                ),
            )
        },
        titlis_live=TitlisLiveStatus(
            live_ticker="Good conditions",
            lifts=[
                LiftStatus(name="Rotair", status="Open", is_critical=True),
                LiftStatus(name="Ice Flyer", status="Closed", is_critical=True),
            ],
            webcams=[
                WebcamSnapshot(
                    name="Titlis 3020m",
                    elevation_m=3020,
                    url="https://example.com/cam.jpg",
                    image_bytes=b"\xff\xd8\xff\xe0RAW_JPEG",
                )
            ],
        ),
        analytics=AnalyticsSummary(
            stand_snow=SnowfallRollup(h24_cm=12.0),
            truebsee_snow=SnowfallRollup(h24_cm=8.0),
            wind_hold_risk="Low",
        ),
    )
    verdict = TacticalVerdict(
        verdict="GO",
        headline="Cold fresh 12 cm",
        executive_summary=["12 cm at Stand"],
        webcam_assessment="Clear",
        terrain_and_touring_notes="Steinberg",
        alpspass_recommendation="Stay",
    )
    usage = TokenUsage(model="gemini-3.5-flash", total_tokens=200)

    rec = build_saved_analysis_record(snap, verdict, usage)
    assert rec.titlis_live_summary is not None
    assert rec.titlis_live_summary["critical_lifts_closed"] == ["Ice Flyer"]
    assert rec.titlis_live_summary["webcam_count"] == 1
    assert "image_bytes" not in rec.model_dump_json()
    assert rec.model_daily_totals["stand_icon_ch1"][0].snow_cm == 12.0
    assert rec.model_daily_totals["stand_icon_ch1"][0].sunshine_hours == 4.0

    saved_path = save_analysis_record(rec, tmp_path)
    assert saved_path.exists()
    loaded = load_analyses(tmp_path)
    assert len(loaded) == 1
    assert loaded[0].verdict["verdict"] == "GO"


def test_merge_outcome_preserves_midday_lift_closures_and_max_gust():
    existing = DailyOutcomeRecord(
        outcome_date=date(2026, 12, 21),
        collected_at=datetime(2026, 12, 21, 14, 30, tzinfo=ZURICH),
        sources=["open_meteo_past_days", "titlis_live"],
        stand_snow_cm=10.0,
        max_gust_kmh=55.0,
        ski_hours_max_gust_kmh=55.0,
        titlis_critical_lifts_closed=["Ice Flyer"],
        titlis_lifts_summary={"Ice Flyer": "Closed", "Rotair": "Open"},
        slf_danger_rating=3,
    )
    incoming = DailyOutcomeRecord(
        outcome_date=date(2026, 12, 21),
        collected_at=datetime(2026, 12, 22, 7, 30, tzinfo=ZURICH),
        sources=["open_meteo_past_days", "slf_imis"],
        stand_snow_cm=14.0,
        max_gust_kmh=40.0,
        ski_hours_max_gust_kmh=30.0,
        imis_snow_depth_24h_delta_cm=12.5,
    )
    merged = _merge_outcome(existing, incoming)
    assert merged.stand_snow_cm == 14.0
    assert merged.max_gust_kmh == 55.0
    assert merged.ski_hours_max_gust_kmh == 55.0
    assert merged.imis_snow_depth_24h_delta_cm == 12.5
    assert merged.titlis_critical_lifts_closed == ["Ice Flyer"]
    assert merged.titlis_lifts_summary["Rotair"] == "Open"
    assert merged.slf_danger_rating == 3
    assert set(merged.sources) == {"open_meteo_past_days", "titlis_live", "slf_imis"}


def test_collect_outcome_yesterday_skips_live_meteoswiss_and_splits_ski_gusts(tmp_path: Path):
    target = date(2026, 12, 20)
    now = datetime(2026, 12, 21, 7, 35, tzinfo=ZURICH)
    times = [f"2026-12-20T{h:02d}:00" for h in range(24)]
    # Overnight 80 km/h gale (00-07, 18-23); calm 25 km/h during ski hours (08-17)
    gusts = [80.0 if (h < 8 or h > 17) else 25.0 for h in range(24)]
    fake_hourly = {
        "time": times,
        "snowfall": [0.5] * 24,
        "rain": [0.0] * 24,
        "temperature_2m": [-5.0] * 24,
        "wind_gusts_10m": gusts,
        "cloud_cover": [30.0] * 24,
        "sunshine_duration": [300.0] * 24,
    }

    summary = _summarize_point_day(fake_hourly, target)
    assert summary["max_gust_kmh"] == 80.0
    assert summary["ski_hours_max_gust_kmh"] == 25.0

    with (
        patch("freeride_brief.backtest._fetch_point_day_hourly", return_value=(fake_hourly, "open_meteo_past_days")),
        patch("freeride_brief.backtest.fetch_imis_stations", return_value=([], [])),
        patch("freeride_brief.backtest.fetch_meteoswiss_station") as mock_tit,
        patch("freeride_brief.backtest.fetch_meteoswiss_valley_snow") as mock_eng,
    ):
        out_path = collect_outcome(target, tmp_path, now_zurich=now)
        mock_tit.assert_not_called()
        mock_eng.assert_not_called()

    rec = DailyOutcomeRecord.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert rec.max_gust_kmh == 80.0
    assert rec.ski_hours_max_gust_kmh == 25.0
    assert rec.meteoswiss_titlis is None

    # Same-day (age_days == 0) DOES fetch live MeteoSwiss & updates ski_hours_max_gust_kmh during 08-17
    today = date(2026, 12, 21)
    now_midday = datetime(2026, 12, 21, 14, 35, tzinfo=ZURICH)
    today_hourly = {**fake_hourly, "time": [f"2026-12-21T{h:02d}:00" for h in range(24)]}
    live_tit = MeteoSwissObservation(
        station_id="TIT",
        station_name="Titlis",
        timestamp="21.12.2026 13:30",
        wind_gust_kmh=68.0,
        is_stale=False,
    )
    with (
        patch("freeride_brief.backtest._fetch_point_day_hourly", return_value=(today_hourly, "open_meteo_past_days")),
        patch("freeride_brief.backtest.fetch_imis_stations", return_value=([], [])),
        patch("freeride_brief.backtest.fetch_meteoswiss_station", return_value=(live_tit, [])) as mock_tit_0,
        patch("freeride_brief.backtest.fetch_meteoswiss_valley_snow", return_value=(None, [])),
        patch("freeride_brief.backtest.fetch_titlis_live", return_value=(None, [])),
        patch("freeride_brief.backtest.fetch_slf_bulletin", return_value=(None, [])),
    ):
        out_today = collect_outcome(today, tmp_path, now_zurich=now_midday)
        mock_tit_0.assert_called_once()

    rec_today = DailyOutcomeRecord.model_validate_json(out_today.read_text(encoding="utf-8"))
    assert rec_today.meteoswiss_titlis is not None
    assert rec_today.ski_hours_max_gust_kmh == 68.0


def test_brier_score_uses_0_to_100_percentage_scale():
    assert _brier_score([(1.0, False)]) == pytest.approx(0.0001)
    assert _brier_score([(1.0, True)]) == pytest.approx(0.9801)
    assert _brier_score([(80.0, True)]) == pytest.approx(0.04)
    assert _brier_score([(50.0, True)]) == pytest.approx(0.25)


def test_score_history_tactical_and_strategic_metrics(tmp_path: Path):
    # Tactical analysis for 2026-12-21:
    # Add an earlier morning run (should be deduplicated out) and a later morning run.
    tac_old_snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 21, 6, 0, tzinfo=ZURICH),
        target_date=date(2026, 12, 21),
        is_evening_preview=False,
        analytics=AnalyticsSummary(stand_snow=SnowfallRollup(h24_cm=99.0), wind_hold_risk="Low"),
    )
    tac_verdict = TacticalVerdict(
        verdict="GO",
        headline="Test",
        executive_summary=["Test"],
        webcam_assessment="Clear",
        terrain_and_touring_notes="Note",
        alpspass_recommendation="Stay",
    )
    save_analysis_record(
        build_saved_analysis_record(tac_old_snap, tac_verdict, TokenUsage(model="test")), tmp_path
    )

    tac_snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 21, 7, 0, tzinfo=ZURICH),
        target_date=date(2026, 12, 21),
        is_evening_preview=False,
        analytics=AnalyticsSummary(
            stand_snow=SnowfallRollup(h24_cm=12.0),
            truebsee_snow=SnowfallRollup(h24_cm=8.0),
            wind_hold_risk="Low",
            elevation_matrix=[
                ElevationBandSummary(
                    band_key="truebsee",
                    name="Trübsee",
                    elevation_m=1800,
                    rain_24h_mm=0.0,
                )
            ],
        ),
    )
    save_analysis_record(
        build_saved_analysis_record(tac_snap, tac_verdict, TokenUsage(model="test")), tmp_path
    )

    # Also add an evening_preview tactical run for the same target_date.
    tac_eve_snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 20, 19, 15, tzinfo=ZURICH),
        target_date=date(2026, 12, 21),
        is_evening_preview=True,
        analytics=AnalyticsSummary(
            stand_snow=SnowfallRollup(h24_cm=14.0),
            truebsee_snow=SnowfallRollup(h24_cm=9.0),
            wind_hold_risk="Low",
        ),
    )
    save_analysis_record(
        build_saved_analysis_record(tac_eve_snap, tac_verdict, TokenUsage(model="test")), tmp_path
    )

    # Evening Strategic run at 19:00 CET on 2026-12-20 -> anchors 72h on D+1..D+3 (Dec 21..23)
    str_snap = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 20, 19, 0, tzinfo=ZURICH),
        analytics=AnalyticsSummary(
            stand_snow=SnowfallRollup(h72_cm=30.0, h144_cm=45.0),
            storm_confidence=StormConfidence(
                h72_p25_cm=20.0,
                h72_p50_cm=30.0,
                h72_p75_cm=40.0,
                h144_p25_cm=30.0,
                h144_p50_cm=45.0,
                h144_p75_cm=60.0,
                prob_72h_ge_15cm=80.0,
                prob_72h_ge_30cm=50.0,
                prob_144h_ge_30cm=70.0,
            ),
        ),
    )
    str_verdict = StrategicVerdict(
        verdict="BOOK PTO",
        headline="Storm inbound",
        executive_summary=["30 cm in 72h"],
        alpspass_recommendation="Stay",
    )
    save_analysis_record(
        build_saved_analysis_record(str_snap, str_verdict, TokenUsage(model="test")), tmp_path
    )

    # Dec 20 has 100 cm so test proves evening Strategic run uses Dec 21..23 (10+15+10=35), NOT Dec 20..22.
    save_outcome_record(
        DailyOutcomeRecord(
            outcome_date=date(2026, 12, 20),
            collected_at=datetime(2026, 12, 20, 18, 0, tzinfo=ZURICH),
            stand_snow_cm=100.0,
            truebsee_snow_cm=80.0,
        ),
        tmp_path,
    )
    # Dec 21 has overnight 80 km/h gale + calm 25 km/h ski day, and negative IMIS settlement (-8 cm -> clamped to 0).
    for d, snow, gust, ski_gust, rain, imis_delta, closed in (
        (date(2026, 12, 21), 10.0, 80.0, 25.0, 0.0, -8.0, []),
        (date(2026, 12, 22), 15.0, 30.0, 25.0, 0.0, 14.0, []),
        (date(2026, 12, 23), 10.0, 25.0, 20.0, 0.0, 9.0, []),
    ):
        save_outcome_record(
            DailyOutcomeRecord(
                outcome_date=d,
                collected_at=datetime(d.year, d.month, d.day, 18, 0, tzinfo=ZURICH),
                stand_snow_cm=snow,
                truebsee_snow_cm=snow - 2.0,
                truebsee_rain_mm=rain,
                max_gust_kmh=gust,
                ski_hours_max_gust_kmh=ski_gust,
                imis_snow_depth_24h_delta_cm=imis_delta,
                titlis_lifts_summary={"Ice Flyer": "Closed" if closed else "Open"},
                titlis_critical_lifts_closed=closed,
            ),
            tmp_path,
        )

    manual = ManualOutcomeRecord(
        outcome_date=date(2026, 12, 21),
        logged_at="2026-12-21T16:30:00Z",
        user_id="123",
        rating="good",
        wind_hold=False,
        visibility="variable",
        snow_quality="powder",
    )
    write_json_atomic(
        tmp_path / manual_outcome_relative_path(manual.outcome_date),
        manual.model_dump(mode="json"),
    )

    report = score_history(
        load_analyses(tmp_path),
        load_outcomes(tmp_path),
        load_manual_outcomes(tmp_path),
    )

    assert report["counts"]["raw_analyses_count"] == 4
    assert report["counts"]["deduplicated_analyses_count"] == 3
    assert report["counts"]["analyses_tactical_days"] == 1
    assert report["counts"]["tactical_paired"] == 1
    assert report["counts"]["analyses_tactical_morning"] == 1
    assert report["counts"]["analyses_tactical_evening_preview"] == 1

    # Same-day double-counting fixed: overall tactical uses canonical (Morning Confirm 12.0 cm, NOT averaged to 3.0)
    assert report["tactical"]["stand_snow_24h"]["mae"] == 2.0
    assert report["tactical"]["stand_snow_24h"]["rmse"] == 2.0
    assert report["tactical"]["verdict_vs_manual_rating"] == {"GO": {"good": 1}}

    # Morning tactical wind_hold_risk=Low matches calm 25 km/h ski hours despite 80 km/h overnight gale!
    assert report["tactical"]["morning"]["wind_hold_risk_accuracy"] == 1.0
    assert report["tactical"]["morning"]["stand_snow_24h"]["mae"] == 2.0
    # Negative IMIS delta (-8 cm) clamped to 0.0 -> bias is 12.0 - 0.0 = +12.0, NOT +20.0
    assert report["tactical"]["morning"]["stand_vs_imis_24h"]["bias"] == 12.0
    assert report["tactical"]["evening_preview"]["stand_snow_24h"]["mae"] == 4.0

    # Evening Strategic anchored on Dec 21..23 (35 cm), not Dec 20..22
    assert report["strategic"]["stand_snow_72h"]["mae"] == 5.0
    assert report["strategic"]["stand_snow_72h"]["bias"] == -5.0
    assert report["strategic"]["ensemble_72h_iqr_coverage"] == 1.0
    assert report["strategic"]["brier_72h_ge_15cm"] == 0.04
    assert report["strategic"]["brier_72h_ge_30cm"] == 0.25

    md = render_score_markdown(report)
    assert "# Freeride Brief Backtest Report" in md
    assert "**3** dedup (4 raw)" in md
    assert "Morning" in md and "Evening Preview" in md
    assert "Stand 72h:" in md
    assert "Stand 144h:" not in md
    assert "RMSE" not in md


def test_score_history_empty_renders_gracefully():
    report = score_history([], {}, {})
    md = render_score_markdown(report)
    assert "# Freeride Brief Backtest Report" in md
    assert "Generated: `" in md
    assert "Wind-hold: exact N/A | vs field N/A" in md
    assert "Pending — 0 paired 72h windows yet." in md
    assert "Ens 72h IQR" not in md
    assert "Brier 72h" not in md


def test_replay_aggregation_and_missing_rain_excluded():
    times = [f"2026-01-15T{h:02d}:00" for h in range(24)]
    hourly_stand = {
        "time": times,
        "snowfall": [0.5] * 24,  # 12 cm
        "snowfall_previous_day1": [0.6] * 24,  # 14.4 cm
        "precipitation": [1.0] * 24,
        "precipitation_previous_day1": [1.0] * 24,
        "temperature_2m": [-5.0] * 24,
        "temperature_2m_previous_day1": [-5.0] * 24,
        "wind_gusts_10m": [30.0] * 24,
        "wind_gusts_10m_previous_day1": [40.0] * 24,
    }
    hourly_truebsee_missing = {
        "time": times,
        "snowfall": [0.2] * 24,
        "snowfall_previous_day1": [0.2] * 24,
        "precipitation": [0.5] * 24,
        "precipitation_previous_day1": [None] * 24,
        "temperature_2m": [1.5] * 24,
        "temperature_2m_previous_day1": [None] * 24,
        "wind_gusts_10m": [20.0] * 24,
        "wind_gusts_10m_previous_day1": [20.0] * 24,
    }
    stand_days = aggregate_daily_by_lead(hourly_stand, [1])
    tb_days = aggregate_daily_by_lead(hourly_truebsee_missing, [1])
    assert stand_days["2026-01-15"][0]["snow_cm"] == 12.0
    assert stand_days["2026-01-15"][1]["snow_cm"] == 14.4
    assert tb_days["2026-01-15"][0]["rain_risk"] == 1.0
    assert tb_days["2026-01-15"][1]["rain_risk"] is None

    scores = score_replay_series(
        {"icon_seamless": {"stand": stand_days, "truebsee": tb_days}},
        leads=[1],
    )
    m = scores["icon_seamless"]["lead_1d"]
    assert m["stand_snow"]["mae"] == 2.4
    assert m["stand_snow"]["bias"] == 2.4
    assert m["wind_hold_match_rate"] == 1.0
    # Missing lagged rain_risk excluded from confusion matrix (not counted as FN/TN)
    assert m["rain_truebsee_confusion"] == {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    assert m["deterministic_verdict_stability"] is None

    md = render_replay_markdown(date(2026, 1, 15), date(2026, 1, 15), scores, [])
    assert "`icon_seamless`" in md
    assert "lead_1d" in md


def test_history_loaders_skip_corrupt_files_with_stderr_warning(tmp_path: Path, capsys):
    # Valid + corrupt analysis
    snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 21, 7, 0, tzinfo=ZURICH),
        target_date=date(2026, 12, 21),
    )
    verdict = TacticalVerdict(
        verdict="GO",
        headline="OK",
        executive_summary=["OK"],
        webcam_assessment="OK",
        terrain_and_touring_notes="OK",
        alpspass_recommendation="OK",
    )
    save_analysis_record(build_saved_analysis_record(snap, verdict, TokenUsage()), tmp_path)
    bad_a = tmp_path / "analyses" / "2026" / "12" / "corrupt.json"
    bad_a.parent.mkdir(parents=True, exist_ok=True)
    bad_a.write_text("{not valid json", encoding="utf-8")

    # Valid + corrupt outcome
    save_outcome_record(
        DailyOutcomeRecord(
            outcome_date=date(2026, 12, 21),
            collected_at=datetime(2026, 12, 21, 18, 0, tzinfo=ZURICH),
        ),
        tmp_path,
    )
    bad_o = tmp_path / "outcomes" / "2026" / "12" / "bad.json"
    bad_o.parent.mkdir(parents=True, exist_ok=True)
    bad_o.write_text("{}", encoding="utf-8")

    # Valid + corrupt manual outcome
    write_json_atomic(
        tmp_path / manual_outcome_relative_path(date(2026, 12, 21)),
        ManualOutcomeRecord(
            outcome_date=date(2026, 12, 21),
            logged_at="2026-12-21T16:00:00Z",
            user_id="1",
            rating="good",
        ).model_dump(mode="json"),
    )
    bad_m = tmp_path / "manual_outcomes" / "2026" / "12" / "bad_manual.json"
    bad_m.parent.mkdir(parents=True, exist_ok=True)
    bad_m.write_text("[]", encoding="utf-8")

    analyses = load_analyses(tmp_path)
    outcomes = load_outcomes(tmp_path)
    manuals = load_manual_outcomes(tmp_path)

    assert len(analyses) == 1
    assert len(outcomes) == 1
    assert len(manuals) == 1

    err = capsys.readouterr().err
    assert "corrupt.json" in err
    assert "bad.json" in err
    assert "bad_manual.json" in err


def test_summarize_model_daily_totals_ski_hours_gusts():
    times_day1 = [f"2026-12-21T{h:02d}:00" for h in range(24)]
    gusts_day1 = [20.0] * 24
    gusts_day1[3] = 82.4   # overnight spike
    gusts_day1[8] = 28.5   # ski start
    gusts_day1[13] = 41.2  # ski peak
    gusts_day1[17] = 35.0  # ski end
    gusts_day1[18] = 68.0  # out of window
    gusts_day1[22] = 75.0  # overnight spike

    times_day2 = [f"2026-12-22T{h:02d}:00" for h in range(8)]
    gusts_day2 = [50.0, 55.0, 61.3, 48.0, 44.0, 40.0, 38.0, 35.0]

    snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 21, 7, 0, tzinfo=ZURICH),
        target_date=date(2026, 12, 21),
        forecasts={
            "stand_icon_ch1": OpenMeteoPointForecast(
                point_key="stand",
                name="Stand",
                elevation_m=2428,
                model="meteoswiss_icon_seamless",
                hourly=HourlyForecast(
                    time=times_day1 + times_day2,
                    wind_gusts_10m=gusts_day1 + gusts_day2,
                ),
            )
        },
    )

    totals = summarize_model_daily_totals(snap)["stand_icon_ch1"]
    assert len(totals) == 2

    day1, day2 = totals
    assert day1.date == "2026-12-21"
    assert day1.max_gust_kmh == 82.4
    assert day1.ski_hours_max_gust_kmh == 41.2

    assert day2.date == "2026-12-22"
    assert day2.max_gust_kmh == 61.3
    assert day2.ski_hours_max_gust_kmh is None


def test_guide_outcomes_roundtrip_and_separate_scoring(tmp_path: Path, capsys):
    from types import SimpleNamespace
    from freeride_brief.guide_outcome import GUIDE_EXTRACTOR_MODELS, extract_guide_outcome
    from freeride_brief.models import GuideFieldReport

    # Save & load guide outcome record + corrupt file handling
    rec = GuideOutcomeRecord(
        outcome_date=date(2026, 12, 21),
        collected_at="2026-12-22T07:35:00+01:00",
        article_title="Deep Powder Day",
        article_url="https://engelberg.guide/en/current-conditions/deep-powder-day/",
        rating="epic",
        wind_hold=False,
        visibility="bluebird",
        snow_quality="powder",
        observed_new_snow_cm=35.0,
        note="35 cm cold powder above 1800m",
        extractor_model="gemini-3.5-flash-lite",
    )
    saved = save_guide_outcome_record(rec, tmp_path)
    assert saved == tmp_path / guide_outcome_relative_path(date(2026, 12, 21))

    bad_g = tmp_path / "guide_outcomes" / "2026" / "12" / "bad_guide.json"
    bad_g.parent.mkdir(parents=True, exist_ok=True)
    bad_g.write_text("{corrupt", encoding="utf-8")

    guides = load_guide_outcomes(tmp_path)
    assert len(guides) == 1
    assert guides[date(2026, 12, 21)].rating == "epic"
    assert "bad_guide.json" in capsys.readouterr().err

    # Backtest scores guide outcomes SEPARATELY from manual_outcomes
    tac_snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 21, 7, 0, tzinfo=ZURICH),
        target_date=date(2026, 12, 21),
        is_evening_preview=False,
        analytics=AnalyticsSummary(
            snow_quality_flag="Dry / Cold Powder",
            elevation_matrix=[
                ElevationBandSummary(
                    band_key="stand",
                    name="Stand",
                    elevation_m=2428,
                    visibility_class="Good Contrast",
                )
            ],
        ),
    )
    tac_verdict = TacticalVerdict(
        verdict="GO",
        headline="Send it",
        executive_summary=["Fresh snow"],
        webcam_assessment="Clear",
        terrain_and_touring_notes="Steinberg",
        alpspass_recommendation="Stay",
    )
    analyses = [build_saved_analysis_record(tac_snap, tac_verdict, TokenUsage(model="test"))]
    manuals = {
        date(2026, 12, 21): ManualOutcomeRecord(
            outcome_date=date(2026, 12, 21),
            logged_at="2026-12-21T16:00:00Z",
            user_id="1",
            rating="good",
        )
    }

    report = score_history(analyses, {}, manuals, guides)
    assert report["counts"]["outcomes_manual"] == 1
    assert report["counts"]["outcomes_guide"] == 1
    assert report["tactical"]["verdict_vs_manual_rating"] == {"GO": {"good": 1}}
    assert report["tactical"]["verdict_vs_guide_rating"] == {"GO": {"epic": 1}}
    assert report["tactical"]["visibility_vs_guide"] == {"Good Contrast": {"bluebird": 1}}
    assert report["tactical"]["snow_quality_vs_guide"] == {"Dry / Cold Powder": {"powder": 1}}
    assert report["tactical"]["wind_hold_vs_lifts_accuracy"] == 1.0
    assert report["tactical"]["wind_hold_vs_lifts_n"] == 1

    md = render_score_markdown(report)
    assert "**1** `engelberg.guide`" in md
    assert "Paired: **0d** tac, **0** strat 72h" in md
    assert "### vs. Manual `/outcome`" in md
    assert "### vs. `engelberg.guide`" in md
    assert "*(Local guide bar vs. Basel commuter bar)*" in md
    assert "vs field **100.0%** (n=1)" in md

    # Anti-leakage guard: skip guide pairing if analysis already ingested the same article URL
    leaked_snap = tac_snap.model_copy(
        update={
            "guide_report": GuideFieldReport(
                title="Deep Powder Day",
                url="https://engelberg.guide/en/current-conditions/deep-powder-day/",
                report_date=date(2026, 12, 21),
                age_days=0,
                excerpt="Same report.",
            )
        }
    )
    leaked_report = score_history(
        [build_saved_analysis_record(leaked_snap, tac_verdict, TokenUsage(model="test"))],
        {},
        manuals,
        guides,
    )
    assert leaked_report["tactical"]["verdict_vs_manual_rating"] == {"GO": {"good": 1}}
    assert leaked_report["tactical"]["verdict_vs_guide_rating"] == {}
    assert leaked_report["tactical"]["visibility_vs_guide"] == {}
    assert leaked_report["tactical"]["snow_quality_vs_guide"] == {}

    # Extractor skips without API key
    field_report = GuideFieldReport(
        title="Deep Powder Day",
        url="https://engelberg.guide/en/current-conditions/deep-powder-day/",
        report_date=date(2026, 12, 21),
        age_days=0,
        excerpt="35 cm of fresh cold powder above 1800 m.",
    )
    none_rec, skip_warns = extract_guide_outcome(field_report, api_key="")
    assert none_rec is None
    assert "GEMINI_API_KEY not set" in skip_warns[0]

    # Extractor refuses flagship/full-flash/non-text models, allows future flash-lite IDs,
    # omits deprecated temperature, falls back within lite cascade, and truncates note to 200 chars
    assert GUIDE_EXTRACTOR_MODELS == (
        "gemini-3.5-flash-lite",
        "gemini-flash-lite-latest",
        "gemini-3.1-flash-lite",
    )
    assert "gemini-helium" not in GUIDE_EXTRACTOR_MODELS
    assert "gemini-4-hydrogen" not in GUIDE_EXTRACTOR_MODELS
    calls: list[str] = []
    configs: list = []
    long_note = "x" * 250

    class _FakeModels:
        def generate_content(self, model, contents, config):
            calls.append(model)
            configs.append(config)
            if model == "gemini-4-flash-lite":
                raise RuntimeError("429 quota")
            return SimpleNamespace(
                model_version="gemini-flash-lite-latest",
                text=(
                    '{"is_titlis_ski_report":true,"rating":"epic","wind_hold":false,'
                    '"visibility":"bluebird","snow_quality":"powder",'
                    f'"observed_new_snow_cm":35.0,"note":"{long_note}"}}'
                ),
            )

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            self.models = _FakeModels()

    with patch("freeride_brief.guide_outcome.genai.Client", _FakeClient):
        extracted, ext_warns = extract_guide_outcome(
            field_report,
            api_key="test-key",
            now_zurich=datetime(2026, 12, 22, 7, 35, tzinfo=ZURICH),
            models=(
                "gemini-helium",
                "gemini-4-hydrogen",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite-tts",
                "gemini-4-flash-lite",
                "gemini-flash-lite-latest",
            ),
        )

    assert calls == ["gemini-4-flash-lite", "gemini-flash-lite-latest"]
    assert all(cfg.temperature is None for cfg in configs)
    assert extracted is not None
    assert extracted.extractor_model == "gemini-flash-lite-latest"
    assert extracted.rating == "epic"
    assert extracted.observed_new_snow_cm == 35.0
    assert extracted.note is not None and len(extracted.note) == 200
    assert len(ext_warns) == 1

    # collect_guide_outcome forwards settings.get_guide_extractor_models()
    from freeride_brief.backtest import collect_guide_outcome
    from freeride_brief.config import Settings

    fake_settings = Settings(
        gemini_api_key="test-key",
        guide_extractor_models="gemini-4-flash-lite,gemini-flash-lite-latest",
    )
    with (
        patch("freeride_brief.backtest.get_settings", return_value=fake_settings),
        patch("freeride_brief.backtest.fetch_guide_report_for_date", return_value=(field_report, [])),
        patch("freeride_brief.backtest.extract_guide_outcome", return_value=(None, [])) as mock_ext,
    ):
        collect_guide_outcome(date(2026, 12, 22), tmp_path, api_key="override-key")
    assert mock_ext.call_args.kwargs["models"] == (
        "gemini-4-flash-lite",
        "gemini-flash-lite-latest",
    )

    # Non-Titlis / outlook post returns (None, []) immediately without cascading to 3.1-flash-lite
    skip_calls: list[str] = []

    class _SkipModels:
        def generate_content(self, model, contents, config):
            skip_calls.append(model)
            return SimpleNamespace(
                model_version=model,
                text='{"is_titlis_ski_report":false,"skip_reason":"Pre-storm outlook","rating":null}',
            )

    class _SkipClient:
        def __init__(self, *args, **kwargs):
            self.models = _SkipModels()

    with patch("freeride_brief.guide_outcome.genai.Client", _SkipClient):
        skipped_rec, skipped_warns = extract_guide_outcome(field_report, api_key="test-key")

    assert skip_calls == ["gemini-3.5-flash-lite"]
    assert skipped_rec is None
    assert skipped_warns == []


def test_monthly_backtest_digest_workflow_contract():
    wf_path = Path(".github/workflows/monthly_backtest_digest.yml")
    if not wf_path.exists():
        pytest.skip("Private scheduled workflow omitted from public demo repo")
    content = wf_path.read_text(encoding="utf-8")
    assert "workflow_dispatch:" in content
    assert "cron: '15 8 1 1-4,12 *'" in content
    assert "freeride_brief.backtest digest" in content


def test_canonical_tactical_fallback_and_manual_vis_snow_scoring():
    def _make_tac(
        t_date: date,
        gen_dt: datetime,
        is_preview: bool,
        verdict_str: str,
        vis_class: str,
        snow_flag: str,
        h24_cm: float,
    ):
        snap = FreerideSnapshot(
            mode="tactical",
            generated_at=gen_dt,
            target_date=t_date,
            is_evening_preview=is_preview,
            analytics=AnalyticsSummary(
                stand_snow={"h24_cm": h24_cm},
                snow_quality_flag=snow_flag,
                elevation_matrix=[
                    ElevationBandSummary(
                        band_key="stand",
                        name="Stand",
                        elevation_m=2428,
                        visibility_class=vis_class,
                    )
                ],
            ),
        )
        verdict = TacticalVerdict(
            verdict=verdict_str,
            headline="Test",
            executive_summary=["Test"],
            webcam_assessment="Test",
            terrain_and_touring_notes="Test",
            alpspass_recommendation="Stay",
        )
        return build_saved_analysis_record(snap, verdict, TokenUsage(model="test"))

    d1 = date(2026, 12, 24)
    d2 = date(2026, 12, 25)
    analyses = [
        _make_tac(
            d1,
            datetime(2026, 12, 24, 6, 30, tzinfo=ZURICH),
            False,
            "MARGINAL",
            "Good Contrast",
            "Dry / Cold Powder",
            10.0,
        ),
        _make_tac(
            d1,
            datetime(2026, 12, 23, 18, 0, tzinfo=ZURICH),
            True,
            "GO",
            "Whiteout / In Cloud",
            "Melt-Freeze / Crust",
            20.0,
        ),
        _make_tac(
            d2,
            datetime(2026, 12, 24, 18, 0, tzinfo=ZURICH),
            True,
            "NO-GO",
            "Whiteout / In Cloud",
            "Rain Crust Risk",
            5.0,
        ),
    ]
    outcomes = {
        d1: DailyOutcomeRecord(
            outcome_date=d1,
            collected_at=datetime(2026, 12, 24, 18, 0, tzinfo=ZURICH),
            stand_snow_cm=10.0,
        ),
        d2: DailyOutcomeRecord(
            outcome_date=d2,
            collected_at=datetime(2026, 12, 25, 18, 0, tzinfo=ZURICH),
            stand_snow_cm=5.0,
        ),
    }
    manuals = {
        d1: ManualOutcomeRecord(
            outcome_date=d1,
            logged_at="2026-12-24T16:00:00Z",
            user_id="1",
            rating="good",
            visibility="bluebird",
            snow_quality="powder",
            wind_hold=False,
        ),
        d2: ManualOutcomeRecord(
            outcome_date=d2,
            logged_at="2026-12-25T16:00:00Z",
            user_id="1",
            rating="poor",
            visibility="whiteout",
            snow_quality="crust",
            wind_hold=True,
        ),
    }

    report = score_history(analyses, outcomes, manuals)
    assert report["counts"]["analyses_tactical"] == 3
    assert report["counts"]["analyses_tactical_days"] == 2
    assert report["counts"]["tactical_paired"] == 2
    assert report["tactical"]["verdict_vs_manual_rating"] == {
        "MARGINAL": {"good": 1},
        "NO-GO": {"poor": 1},
    }
    assert report["tactical"]["visibility_vs_manual"] == {
        "Good Contrast": {"bluebird": 1},
        "Whiteout / In Cloud": {"whiteout": 1},
    }
    assert report["tactical"]["snow_quality_vs_manual"] == {
        "Dry / Cold Powder": {"powder": 1},
        "Rain Crust Risk": {"crust": 1},
    }

    md = render_score_markdown(report)
    assert "### vs. Manual `/outcome`" in md
    assert "- **Verdict:**" in md
    assert "- **Stand Vis:**" in md
    assert "- **Snow Quality:**" in md
    assert "### vs. `engelberg.guide`" not in md
