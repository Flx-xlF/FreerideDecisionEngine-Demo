"""Unit tests for the Strategic brief upgrade."""

from datetime import datetime, timedelta
import json
from zoneinfo import ZoneInfo

from freeride_brief.analytics import (
    _compute_daily_outlook,
    _detect_bluebird_days,
    compute_analytics,
    compute_foehn_status,
    compute_storm_confidence,
)
from freeride_brief.charts import render_strategic_chart
from freeride_brief.discord_notifier import (
    _enforce_embed_budget,
    _format_daily_table,
    build_discord_payload,
)
from freeride_brief.models import (
    AlpsPassComparison,
    AnalyticsSummary,
    BluebirdCandidate,
    DailyOutlookRow,
    EnsembleDay,
    FreerideSnapshot,
    HourlyForecast,
    MeteoSwissObservation,
    OpenMeteoPointForecast,
    PTODay,
    SLFAvalancheBulletin,
    SLFProblemDetail,
    SnowfallRollup,
    StormConfidence,
    StrategicVerdict,
    TokenUsage,
)
from freeride_brief.synthesizer import _apply_strategic_pto_gate, synthesize_brief
from freeride_brief.config import Settings

ZURICH = ZoneInfo("Europe/Zurich")


def _times(start: datetime, hours: int) -> list[str]:
    return [(start + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(hours)]


def test_strategic_single_model_ecmwf_parity_and_alpspass_ski_hours():
    now = datetime(2026, 12, 20, 8, 0, tzinfo=ZURICH)
    t144 = _times(now, 144)

    # ICON has huge snow (5 cm/hr) for 72h, ECMWF has modest snow (0.2 cm/hr) for 144h
    icon_fc = OpenMeteoPointForecast(
        point_key="stand",
        name="Stand",
        elevation_m=2428,
        model="meteoswiss_icon_ch2",
        hourly=HourlyForecast(time=t144[:72], snowfall=[5.0] * 72, wind_gusts_10m=[20.0] * 72),
    )
    # ECMWF Engelberg: 0.2 cm/hr -> 72h=14.4, 144h=28.8; gusts 80 km/h during ski hours
    ecmwf_gusts = [80.0 if (i % 24) in range(8, 18) else 20.0 for i in range(144)]
    ecmwf_fc = OpenMeteoPointForecast(
        point_key="stand",
        name="Stand",
        elevation_m=2428,
        model="ecmwf_ifs",
        hourly=HourlyForecast(time=t144, snowfall=[0.2] * 144, wind_gusts_10m=ecmwf_gusts),
    )
    # AlpsPass Jungfrau: 0.2 cm/hr -> 72h=14.4, 144h=28.8; calm 30 km/h during ski hours
    ap_fc = OpenMeteoPointForecast(
        point_key="jungfrau",
        name="Jungfrau Ski Region",
        elevation_m=2300,
        model="ecmwf_ifs",
        hourly=HourlyForecast(time=t144, snowfall=[0.2] * 144, wind_gusts_10m=[30.0] * 144),
    )
    # AlpsPass Adelboden: Day 4-6 dump (+25 cm over Engelberg in 144h)
    ad_snow = [0.2] * 72 + [0.6] * 72
    ad_fc = OpenMeteoPointForecast(
        point_key="adelboden",
        name="Adelboden-Lenk",
        elevation_m=1950,
        model="ecmwf_ifs",
        hourly=HourlyForecast(time=t144, snowfall=ad_snow, wind_gusts_10m=[35.0] * 144),
    )

    summary = compute_analytics(
        mode="strategic",
        forecasts={
            "stand_meteoswiss_icon_ch2": icon_fc,
            "stand_ecmwf_ifs": ecmwf_fc,
            "alpspass_jungfrau": ap_fc,
            "alpspass_adelboden": ad_fc,
        },
        now=now,
    )
    assert summary.stand_snow.h72_cm == 14.4
    assert summary.stand_snow.h144_cm == 28.8
    assert summary.stand_snow.h144_cm >= summary.stand_snow.h72_cm

    by_key = {ap.resort_key: ap for ap in summary.alpspass}
    assert by_key["jungfrau"].snow_delta_vs_engelberg_72h_cm == 0.0
    assert by_key["jungfrau"].is_notably_better is True
    assert "Calmer winds" in (by_key["jungfrau"].reason or "")
    assert "Engelberg 80" in (by_key["jungfrau"].reason or "")
    assert by_key["adelboden"].snow_delta_vs_engelberg_144h_cm == 28.8
    assert by_key["adelboden"].is_notably_better is True
    assert "144h snow" in (by_key["adelboden"].reason or "")


def test_storm_confidence_dry_ridge_and_d4_6_high():
    now = datetime(2026, 12, 20, 8, 0, tzinfo=ZURICH)
    t240 = _times(now, 240)

    # 1. Dry ridge: 0–2 cm across all members -> NONE / LOW
    dry_ens = {"time": t240}
    for m in range(1, 21):
        dry_ens[f"snowfall_member{m:02d}"] = [0.0] * 240
    sc_dry = compute_storm_confidence(dry_ens, now=now)
    assert sc_dry is not None
    assert sc_dry.storm_signal == "NONE"
    assert sc_dry.confidence_tier == "LOW"
    assert sc_dry.peak_window is None

    # 2. Dry Days 1–3, locked-in Day 4–6 dump (21.6 cm per member) -> HIGH
    d4_6_ens = {"time": t240}
    for m in range(1, 21):
        d4_6_ens[f"snowfall_member{m:02d}"] = [0.0] * 72 + [0.3] * 72 + [0.0] * 96
    sc_d46 = compute_storm_confidence(d4_6_ens, now=now)
    assert sc_d46 is not None
    assert sc_d46.d4_6_p25_cm >= 15.0
    assert sc_d46.confidence_tier == "HIGH"
    assert sc_d46.storm_signal in ("SIGNIFICANT", "MAJOR")
    assert sc_d46.peak_window == "Days 4–6 (Dec 23–25)"


def test_hardened_strategic_pto_gate():
    now = datetime(2026, 12, 20, 8, 0, tzinfo=ZURICH)

    # 1. Downgrade on NONE / MODEST signal even if confidence_tier were MEDIUM
    snap_modest = FreerideSnapshot(
        mode="strategic",
        generated_at=now,
        analytics=AnalyticsSummary(
            storm_confidence=StormConfidence(confidence_tier="MEDIUM", storm_signal="MODEST")
        ),
    )
    v_modest = StrategicVerdict(
        verdict="BOOK PTO",
        headline="Small bump",
        executive_summary=["Modest snow"],
        alpspass_recommendation="Stay",
    )
    gated_m = _apply_strategic_pto_gate(snap_modest, v_modest)
    assert gated_m.verdict == "WATCH"
    assert any("MODEST" in s for s in gated_m.executive_summary)

    # 2. Downgrade when all recommended PTO days hit Trübsee rain risk or high wind-hold (also matches regex date)
    snap_bad_days = FreerideSnapshot(
        mode="strategic",
        generated_at=now,
        analytics=AnalyticsSummary(
            storm_confidence=StormConfidence(confidence_tier="HIGH", storm_signal="MAJOR"),
            daily_outlook=[
                DailyOutlookRow(date="2026-12-23", truebsee_rain_risk=True, max_gust_kmh=30.0),
                DailyOutlookRow(date="2026-12-24", truebsee_rain_risk=False, max_gust_kmh=70.0),
            ],
        ),
    )
    v_bad = StrategicVerdict(
        verdict="BOOK PTO",
        headline="Major storm",
        executive_summary=["Big dump"],
        alpspass_recommendation="Stay",
        best_pto_days=[
            PTODay(date="Wed 2026-12-23", confidence="High", rationale="Rain line"),
            PTODay(date="Thu 2026-12-24", confidence="High", rationale="Wind hold"),
        ],
    )
    gated_b = _apply_strategic_pto_gate(snap_bad_days, v_bad)
    assert gated_b.verdict == "WATCH"
    assert any("rain risk" in s for s in gated_b.executive_summary)

    # 3. Downgrade BOOK PTO when best_pto_days is empty
    v_empty = StrategicVerdict(
        verdict="BOOK PTO",
        headline="Major storm",
        executive_summary=["Big dump"],
        alpspass_recommendation="Stay",
        best_pto_days=[],
    )
    gated_e = _apply_strategic_pto_gate(snap_bad_days, v_empty)
    assert gated_e.verdict == "WATCH"
    assert any("no specific PTO days" in s for s in gated_e.executive_summary)


def test_daily_outlook_precip_weighted_fz_rain_marker_and_ski_hour_gusts():
    times = [f"2026-12-21T{h:02d}:00" for h in range(24)]
    # Warm 2400m spike during heavy 10mm precip at 14:00; cold 1000m during dry hours
    precip = [10.0 if h == 14 else 0.0 for h in range(24)]
    fz = [2400.0 if h == 14 else 1000.0 for h in range(24)]
    # Overnight 03:00 gust spike (95 km/h); calm 28 km/h during ski hours
    gusts = [95.0 if h == 3 else 28.0 for h in range(24)]
    ecmwf = HourlyForecast(
        time=times,
        snowfall=[0.5 if h == 14 else 0.0 for h in range(24)],
        precipitation=precip,
        freezing_level_height=fz,
        wind_gusts_10m=gusts,
        sunshine_duration=[3600.0 if h == 10 else 0.0 for h in range(24)],
    )
    tb_ecmwf = HourlyForecast(
        time=times,
        rain=[3.0 if h == 14 else 0.0 for h in range(24)],
    )
    rows = _compute_daily_outlook(None, ecmwf, None, truebsee_ecmwf=tb_ecmwf)
    assert len(rows) == 1
    r = rows[0]
    assert r.weekday == "Mo"
    assert r.is_weekend is False
    assert r.freezing_level_m == 2400
    assert r.truebsee_rain_mm == 3.0
    assert r.truebsee_rain_risk is True
    assert r.max_gust_kmh == 28.0

    snap = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 20, 8, 0, tzinfo=ZURICH),
        analytics=AnalyticsSummary(daily_outlook=rows),
    )
    table = _format_daily_table(snap)
    assert "2400r" in table
    assert "*r = rain risk at Trübsee 1800m*" in table
    code_lines = table.splitlines()[1 : table.splitlines().index("```", 1)]
    for line in code_lines:
        assert len(line) <= 29, f"Line too long ({len(line)}): {line!r}"


def test_bluebird_ignores_day11_14_and_disqualifies_rain_ruined():
    now = datetime(2026, 12, 20, 8, 0, tzinfo=ZURICH)
    t14d = _times(now, 14 * 24)
    ecmwf = HourlyForecast(
        time=t14d,
        cloud_cover=[10.0] * len(t14d),
        wind_gusts_10m=[20.0] * len(t14d),
    )
    rows = [
        DailyOutlookRow(date=(now + timedelta(days=i)).strftime("%Y-%m-%d"), snow_ecmwf_cm=0.0, freezing_level_m=1400.0, sunshine_hours=5.0, max_gust_kmh=20.0)
        for i in range(14)
    ]
    # Storm on Day 1 (idx 0) with severe warm rain risk -> Day 2 (idx 1) disqualified
    rows[0].snow_ecmwf_cm = 30.0
    rows[0].truebsee_rain_risk = True
    rows[0].truebsee_rain_mm = 6.0
    # Big dump on Day 10 (idx 9) -> Day 12 (idx 11) must be ignored
    rows[9].snow_ecmwf_cm = 40.0

    candidates = _detect_bluebird_days(ecmwf, rows)
    assert all(c.date != rows[1].date for c in candidates)
    assert all(c.date != rows[11].date for c in candidates)


def test_foehn_strategic_6d_isolation_and_peak_stau_days():
    now = datetime(2026, 12, 20, 8, 0, tzinfo=ZURICH)
    t7d = _times(now, 168)
    lug = [1015.0] * 168
    alt = [1015.0] * 168
    # Day 3 (Dec 22): Peak +9.8 hPa South Föhn; Day 5 (Dec 24): North Stau -5.2 hPa
    lug[48] = 1024.8
    alt[48] = 1015.0
    lug[96] = 1009.8
    alt[96] = 1015.0

    # Live observation is Neutral (should NOT override 6d forecast regime)
    live_lug = MeteoSwissObservation(station_id="LUG", station_name="Lugano", timestamp="now", pressure_qff_hpa=1015.0)
    live_alt = MeteoSwissObservation(station_id="ALT", station_name="Altdorf", timestamp="now", pressure_qff_hpa=1015.0)

    fs = compute_foehn_status(
        meteoswiss_lugano=live_lug,
        meteoswiss_north_foehn=live_alt,
        foehn_forecast_hourly={"time": t7d, "lugano": lug, "altdorf": alt},
        target_date=None,
        now=now,
    )
    assert fs is not None
    assert fs.regime == "Strong South Föhn → North Stau"
    assert fs.peak_day == "Tue Dec 22"
    assert fs.stau_day == "Thu Dec 24"
    assert "Tue Dec 22" in fs.summary
    assert "Thu Dec 24" in fs.summary

    # Reverse order: Stau on Day 2, moderate Föhn on Day 5
    lug_rev = [1015.0] * 168
    alt_rev = [1015.0] * 168
    lug_rev[24] = 1009.5
    lug_rev[96] = 1020.5
    fs_rev = compute_foehn_status(
        meteoswiss_lugano=live_lug,
        meteoswiss_north_foehn=live_alt,
        foehn_forecast_hourly={"time": t7d, "lugano": lug_rev, "altdorf": alt_rev},
        target_date=None,
        now=now,
    )
    assert fs_rev is not None
    assert fs_rev.regime == "North Stau → South Föhn"


def test_strategic_embed_budget_and_chart_p75_scaling():
    embed = {
        "title": "Strategic Test",
        "description": "D" * 1500,
        "fields": [
            {"name": "Stand Snow & Storm Confidence", "value": "S" * 1000, "inline": False},
            {"name": "Base, SLF & Regime", "value": "B" * 1000, "inline": False},
            {"name": "Top PTO Windows", "value": "P" * 1000, "inline": False},
            {"name": "AlpsPass 72h / 144h", "value": "A" * 1000, "inline": False},
            {"name": "Local Field Report", "value": "L" * 1000, "inline": False},
            {"name": "14-Day Outlook (Stand 2428m)", "value": "```\nDay   I/ E/ G FzLvl Gst Sn\n```", "inline": False},
        ],
        "footer": {"text": "Footer"},
    }
    _enforce_embed_budget(embed, max_chars=5800)
    assert len(json.dumps(embed, ensure_ascii=False)) <= 5800

    snap = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 20, 8, 0, tzinfo=ZURICH),
        analytics=AnalyticsSummary(
            daily_outlook=[
                DailyOutlookRow(date=f"2026-12-{20 + i:02d}", snow_icon_cm=2.0, snow_ecmwf_cm=3.0, snow_gfs_cm=4.0, freezing_level_m=1500.0)
                for i in range(5)
            ],
            storm_confidence=StormConfidence(
                days=[
                    EnsembleDay(date=f"2026-12-{20 + i:02d}", p25_cm=5.0, p50_cm=15.0, p75_cm=35.0, member_count=50)
                    for i in range(5)
                ]
            ),
        ),
    )
    png = render_strategic_chart(snap)
    assert png is not None and png.startswith(b"\x89PNG")


def test_discord_strategic_weekdays_hazard_tags_and_alpspass_baseline():
    now = datetime(2026, 12, 20, 8, 0, tzinfo=ZURICH)
    snap = FreerideSnapshot(
        mode="strategic",
        generated_at=now,
        analytics=AnalyticsSummary(
            stand_snow=SnowfallRollup(h72_cm=12.0, h144_cm=48.0),
            daily_outlook=[
                DailyOutlookRow(
                    date="2026-12-24",
                    weekday="Th",
                    snow_ecmwf_cm=28.0,
                    freezing_level_m=1605.0,
                    max_gust_kmh=68.0,
                    truebsee_rain_mm=2.5,
                    truebsee_rain_risk=True,
                ),
                DailyOutlookRow(
                    date="2026-12-26",
                    weekday="Sa",
                    is_weekend=True,
                    snow_ecmwf_cm=0.0,
                    freezing_level_m=1500.0,
                    sunshine_hours=7.0,
                    max_gust_kmh=25.0,
                ),
            ],
            bluebird_candidates=[
                BluebirdCandidate(
                    date="2026-12-26",
                    prior_72h_snow_cm=40.0,
                    cloud_cover_pct=15.0,
                    sunshine_hours=7.0,
                    max_gust_kmh=25.0,
                    score=65.0,
                )
            ],
            alpspass=[
                AlpsPassComparison(
                    resort_key="jungfrau",
                    resort_name="Jungfrau Ski Region",
                    elevation_m=2300,
                    snow_72h_cm=8.0,
                    snow_144h_cm=32.0,
                    max_gust_72h_kmh=35.0,
                )
            ],
        ),
    )
    verdict = StrategicVerdict(
        verdict="WATCH",
        headline="Mid-week storm",
        executive_summary=["Snow builds mid-week."],
        alpspass_recommendation="Engelberg leads over 6 days.",
        best_pto_days=[
            PTODay(date="2026-12-24", confidence="Medium", rationale="Peak storm accumulation."),
        ],
    )
    payload = build_discord_payload(snap, verdict, TokenUsage(model="gemini-3.5-flash-lite", total_tokens=500))
    embed = payload["embeds"][0]
    assert len(json.dumps(embed, ensure_ascii=False)) <= 5800
    fields = {f["name"]: f["value"] for f in embed["fields"]}

    pto_val = fields["Top PTO Windows"]
    assert "**Thu Dec 24 · PTO**" in pto_val
    assert "⚠️ Trübsee rain" in pto_val
    assert "⚠️ 68 km/h gusts" in pto_val
    assert "Sat Dec 26 · Wknd" in pto_val

    assert "AlpsPass 72h / 144h" not in fields


def test_strategic_synthesizer_deduplicates_slf_and_bans_raw_json_keys(monkeypatch):
    captured = {}

    class _FakeUsage:
        prompt_token_count = 100
        candidates_token_count = 50
        total_token_count = 150

    class _FakeResp:
        text = StrategicVerdict(
            verdict="WATCH",
            headline="Mid-week storm watch",
            executive_summary=["Snow builds mid-week."],
            alpspass_recommendation="Stay Engelberg.",
            best_pto_days=[],
        ).model_dump_json()
        usage_metadata = _FakeUsage()

    class _FakeModels:
        def generate_content(self, **kwargs):
            captured["prompt"] = kwargs["contents"][0]
            return _FakeResp()

    class _FakeClient:
        def __init__(self, **kwargs):
            self.models = _FakeModels()

    monkeypatch.setattr("freeride_brief.synthesizer.genai.Client", _FakeClient)
    snap = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 20, 8, 0, tzinfo=ZURICH),
        slf_bulletin=SLFAvalancheBulletin(
            danger_rating=2,
            problems=["wind_slab"],
            problem_details=[
                SLFProblemDetail(
                    problem_type="wind_slab",
                    elevation_bound=">2000m",
                    aspects=["N", "NE"],
                )
            ],
            snowpack_stability="Weakly bonded snow on steep north slopes.",
        ),
    )
    synthesize_brief(snap, Settings(gemini_api_key="test-key"))
    prompt = captured["prompt"]
    assert '"slf_bulletin":' not in prompt
    assert '"slf_snowpack":' in prompt
    assert '"problem_details":[{"problem":"Wind Slab","elevation_bound":">2000m","aspects":["N","NE"]}]' in prompt
    assert '"wind_slab"' not in prompt
    assert "NEVER output raw JSON field names" in prompt
    assert "3 concise bullets max" in prompt
    assert "Do NOT prefix rationales with 'Weekday (PTO)'" in prompt
    assert "DE-DUPLICATE VALLEY SNOW" not in prompt
    assert "PHYSICS CONSISTENCY" not in prompt


def test_strategic_prompt_nuances_day4_6_truebsee_rain_risk(monkeypatch):
    captured = {}

    class _FakeUsage:
        prompt_token_count = 100
        candidates_token_count = 50
        total_token_count = 150

    class _FakeResp:
        text = StrategicVerdict(
            verdict="WATCH",
            headline="Day 5 watch",
            executive_summary=["Borderline freezing level around Day 5."],
            alpspass_recommendation="Stay Engelberg.",
            best_pto_days=[],
        ).model_dump_json()
        usage_metadata = _FakeUsage()

    class _FakeModels:
        def generate_content(self, **kwargs):
            captured["prompt"] = kwargs["contents"][0]
            return _FakeResp()

    class _FakeClient:
        def __init__(self, **kwargs):
            self.models = _FakeModels()

    monkeypatch.setattr("freeride_brief.synthesizer.genai.Client", _FakeClient)
    snap = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 20, 8, 0, tzinfo=ZURICH),
    )
    synthesize_brief(snap, Settings(gemini_api_key="test-key"))
    prompt = captured["prompt"]
    assert "Days 1–3 (0–72h)" in prompt
    assert "active wet-snow/rain-line threat" in prompt
    assert "Days 4–6 (beyond 72h)" in prompt
    assert "borderline freezing-level risk to monitor" in prompt
    assert "below ~2000 m" in prompt
    assert "NEVER output raw JSON field names" in prompt


def test_render_strategic_email_html_weekdays_badges_and_signal():
    from freeride_brief.emailer import build_subject, render_email_html

    now = datetime(2026, 12, 20, 8, 0, tzinfo=ZURICH)
    snap = FreerideSnapshot(
        mode="strategic",
        generated_at=now,
        analytics=AnalyticsSummary(
            stand_snow=SnowfallRollup(h72_cm=12.0, h144_cm=48.0),
            storm_confidence=StormConfidence(
                storm_signal="SIGNIFICANT",
                confidence_tier="MEDIUM",
                peak_window="Days 4–6 (Dec 23–25)",
                h72_p25_cm=5.0,
                h72_p50_cm=8.0,
                h72_p75_cm=12.0,
                d4_6_p25_cm=12.0,
                d4_6_p50_cm=25.0,
                d4_6_p75_cm=38.0,
                h144_p25_cm=18.0,
                h144_p50_cm=33.0,
                h144_p75_cm=48.0,
            ),
            daily_outlook=[
                DailyOutlookRow(
                    date="2026-12-24",
                    weekday="Th",
                    snow_ecmwf_cm=28.0,
                    freezing_level_m=1605.0,
                    max_gust_kmh=68.0,
                    truebsee_rain_mm=2.5,
                    truebsee_rain_risk=True,
                ),
                DailyOutlookRow(
                    date="2026-12-26",
                    weekday="Sa",
                    is_weekend=True,
                    snow_ecmwf_cm=0.0,
                    freezing_level_m=1500.0,
                    sunshine_hours=7.0,
                    max_gust_kmh=25.0,
                ),
            ],
            bluebird_candidates=[
                BluebirdCandidate(
                    date="2026-12-26",
                    prior_72h_snow_cm=40.0,
                    cloud_cover_pct=15.0,
                    sunshine_hours=7.0,
                    max_gust_kmh=25.0,
                    score=65.0,
                )
            ],
        ),
    )
    verdict = StrategicVerdict(
        verdict="BOOK PTO",
        headline="Mid-week storm",
        executive_summary=["Snow builds mid-week."],
        alpspass_recommendation="Engelberg leads over 6 days.",
        best_pto_days=[
            PTODay(date="2026-12-24", confidence="Medium", rationale="Peak storm accumulation."),
        ],
    )
    usage = TokenUsage(model="gemini-3.5-flash", total_tokens=500)
    subj = build_subject(snap, verdict)
    assert "Top PTO: Thu Dec 24" in subj

    html = render_email_html(snap, verdict, usage)
    assert "Thu Dec 24" in html
    assert "Sat Dec 26 · Wknd" in html
    assert "⚠️ Trübsee rain" in html
    assert "⚠️ 68 km/h gusts" in html
    assert "SIGNIFICANT" in html
    assert "Engelberg leads over 6 days." in html


def test_model_spread_144h_agreement_and_named_attribution():
    now = datetime(2026, 12, 20, 8, 0, tzinfo=ZURICH)
    times = [(now + timedelta(hours=h)).isoformat() for h in range(144)]

    # Quiet 72h (3–10 cm), diverging 144h (ECMWF 42 cm, GFS 16 cm)
    icon_snow = [3.0 / 72] * 72 + [0.0] * 72
    ecmwf_snow = [8.0 / 72] * 72 + [34.0 / 72] * 72  # 8 cm 72h, 42 cm 144h
    gfs_snow = [10.0 / 72] * 72 + [6.0 / 72] * 72     # 10 cm 72h, 16 cm 144h

    def _mk_fc(key, model, sf):
        return OpenMeteoPointForecast(
            point_key=key,
            name="Stand",
            elevation_m=2428,
            model=model,
            hourly=HourlyForecast(time=times, snowfall=sf),
        )

    summary = compute_analytics(
        "strategic",
        {
            "stand_meteoswiss_icon_ch2": _mk_fc("stand", "icon", icon_snow),
            "stand_ecmwf_ifs": _mk_fc("stand", "ecmwf", ecmwf_snow),
            "stand_gfs_seamless": _mk_fc("stand", "gfs", gfs_snow),
        },
        now=now,
    )
    ms = summary.model_spread
    assert ms is not None
    assert ms.confidence == "Low"
    assert round(ms.ecmwf_144h_cm) == 42
    assert round(ms.gfs_144h_cm) == 16

    sc = StormConfidence(
        storm_signal="SIGNIFICANT",
        confidence_tier="MEDIUM",
        peak_window="Days 4–6 (Dec 23–25)",
        h72_p25_cm=2.0,
        h72_p50_cm=5.0,
        h72_p75_cm=8.0,
        d4_6_p25_cm=15.0,
        d4_6_p50_cm=25.0,
        d4_6_p75_cm=35.0,
        h144_p25_cm=18.0,
        h144_p50_cm=30.0,
        h144_p75_cm=42.0,
        prob_72h_ge_15cm=5.0,
        prob_d4_6_ge_20cm=62.5,
        prob_144h_ge_30cm=50.0,
    )
    snap = FreerideSnapshot(
        mode="strategic",
        generated_at=now,
        analytics=AnalyticsSummary(
            stand_snow=SnowfallRollup(h72_cm=8.0, h144_cm=42.0),
            model_spread=ms,
            storm_confidence=sc,
        ),
    )
    verdict = StrategicVerdict(
        verdict="WATCH",
        headline="Model split D4–6",
        executive_summary=["ECMWF 42 cm vs GFS 16 cm."],
        alpspass_recommendation="Stay local.",
    )
    payload = build_discord_payload(snap, verdict, TokenUsage(model="test", total_tokens=10))
    fields = {f["name"]: f["value"] for f in payload["embeds"][0]["fields"]}
    sc_val = fields["Stand Snow & Storm Confidence"]
    assert "ECMWF 42 · GFS 16 cm" in sc_val
    assert "ECMWF Ensemble · **SIGNIFICANT** · **MEDIUM** · Days 4–6 (Dec 23–25)" in sc_val
    assert "`62% >= 20 cm`" in sc_val or "`63% >= 20 cm`" in sc_val


def test_alpine_aware_bluebird_and_pto_gate():
    from freeride_brief.analytics import _detect_bluebird_days

    times = []
    cc = []
    gust = []
    for d in range(23, 27):
        for h in range(24):
            times.append(f"2026-12-{d:02d}T{h:02d}:00")
            cc.append(10.0 if d == 26 else 90.0)
            gust.append(33.0 if d == 26 else 55.0)
    ecmwf = HourlyForecast(time=times, cloud_cover=cc, wind_gusts_10m=gust)

    mild_rain_rows = [
        DailyOutlookRow(date="2026-12-23", weekday="We", snow_ecmwf_cm=5.0, freezing_level_m=1500.0, max_gust_kmh=40.0),
        DailyOutlookRow(
            date="2026-12-24",
            weekday="Th",
            snow_ecmwf_cm=32.0,
            snow_gfs_cm=1.0,
            freezing_level_m=1642.0,
            max_gust_kmh=55.0,
            truebsee_rain_mm=2.5,
            truebsee_rain_risk=True,
        ),
        DailyOutlookRow(date="2026-12-25", weekday="Fr", snow_ecmwf_cm=5.0, freezing_level_m=1400.0, max_gust_kmh=35.0),
        DailyOutlookRow(date="2026-12-26", weekday="Sa", is_weekend=True, snow_ecmwf_cm=0.0, freezing_level_m=1300.0, sunshine_hours=8.0, max_gust_kmh=33.0),
    ]
    cands = _detect_bluebird_days(ecmwf, mild_rain_rows)
    assert any(c.date == "2026-12-26" for c in cands)

    severe_rain_rows = [
        r.model_copy(update={"truebsee_rain_mm": 8.0, "freezing_level_m": 2100.0}) if r.date == "2026-12-24" else r
        for r in mild_rain_rows
    ]
    cands_severe = _detect_bluebird_days(ecmwf, severe_rain_rows)
    assert not any(c.date == "2026-12-26" for c in cands_severe)

    # PTO gate allows mild <5mm lower-mountain rain with cold FzLvl
    snap_mild = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 20, 8, 0, tzinfo=ZURICH),
        analytics=AnalyticsSummary(
            storm_confidence=StormConfidence(storm_signal="SIGNIFICANT", confidence_tier="MEDIUM"),
            daily_outlook=mild_rain_rows,
        ),
    )
    v_mild = StrategicVerdict(
        verdict="BOOK PTO",
        headline="Storm",
        executive_summary=["32 cm ECMWF."],
        alpspass_recommendation="Stay local.",
        best_pto_days=[PTODay(date="2026-12-24", confidence="Medium", rationale="Peak storm")],
    )
    assert _apply_strategic_pto_gate(snap_mild, v_mild).verdict == "BOOK PTO"

    # PTO gate downgrades on severe warm rain
    snap_severe = snap_mild.model_copy(
        update={
            "analytics": snap_mild.analytics.model_copy(update={"daily_outlook": severe_rain_rows})
        }
    )
    v_severe = v_mild.model_copy(deep=True)
    assert _apply_strategic_pto_gate(snap_severe, v_severe).verdict == "WATCH"


def test_daily_outlook_remaining_hours_parity():
    from freeride_brief.analytics import _compute_daily_outlook

    now = datetime(2026, 12, 20, 12, 0, tzinfo=ZURICH)
    times = [f"2026-12-20T{h:02d}:00" for h in range(24)]
    snow = [1.0 if h < 12 else 0.5 for h in range(24)]  # 12 cm morning, 6 cm afternoon
    ecmwf = HourlyForecast(time=times, snowfall=snow)
    rows = _compute_daily_outlook(None, ecmwf, None, now=now)
    assert len(rows) == 1
    assert rows[0].date == "2026-12-20"
    assert rows[0].snow_ecmwf_cm == 6.0


def test_swiss_holiday_helper_and_formatting():
    from datetime import date
    from freeride_brief.analytics import is_swiss_holiday
    from freeride_brief.discord_notifier import _format_human_date

    assert is_swiss_holiday(date(2026, 12, 25)) is True
    assert is_swiss_holiday(date(2026, 4, 3)) is True  # Good Friday 2026
    assert is_swiss_holiday(date(2026, 12, 22)) is False
    assert _format_human_date("2026-12-25")[0] == "Fri Dec 25 · Holiday"


def test_deterministic_alpspass_takeaway_when_engelberg_leads():
    now = datetime(2026, 12, 20, 8, 0, tzinfo=ZURICH)
    snap = FreerideSnapshot(
        mode="strategic",
        generated_at=now,
        analytics=AnalyticsSummary(
            stand_snow=SnowfallRollup(h72_cm=10.0, h144_cm=42.0),
            alpspass=[
                AlpsPassComparison(
                    resort_key="a", resort_name="Resort A", elevation_m=2200,
                    snow_72h_cm=5.0, snow_144h_cm=32.0, max_gust_72h_kmh=40.0,
                ),
                AlpsPassComparison(
                    resort_key="b", resort_name="Resort B", elevation_m=2300,
                    snow_72h_cm=4.0, snow_144h_cm=16.0, max_gust_72h_kmh=45.0,
                ),
            ],
        ),
    )
    verdict = StrategicVerdict(
        verdict="WATCH",
        headline="Storm",
        executive_summary=["42 cm over 144h."],
        alpspass_recommendation="Gemini text should be overridden.",
    )
    payload = build_discord_payload(snap, verdict, TokenUsage(model="test", total_tokens=10))
    fields = {f["name"]: f["value"] for f in payload["embeds"][0]["fields"]}
    assert "AlpsPass 72h / 144h" not in fields


def test_daily_outlook_guards_impossible_truebsee_rain_on_cold_days():
    times = [f"2026-12-21T{h:02d}:00" for h in range(24)]
    tb_ecmwf = HourlyForecast(time=times, rain=[3.0 if h == 14 else 0.0 for h in range(24)])

    cold_ecmwf = HourlyForecast(
        time=times,
        snowfall=[0.5 if h == 14 else 0.0 for h in range(24)],
        precipitation=[3.0 if h == 14 else 0.0 for h in range(24)],
        freezing_level_height=[1210.0] * 24,
    )
    cold_rows = _compute_daily_outlook(None, cold_ecmwf, None, truebsee_ecmwf=tb_ecmwf)
    assert len(cold_rows) == 1
    assert cold_rows[0].truebsee_rain_risk is False

    borderline_ecmwf = HourlyForecast(
        time=times,
        snowfall=[0.5 if h == 14 else 0.0 for h in range(24)],
        precipitation=[3.0 if h == 14 else 0.0 for h in range(24)],
        freezing_level_height=[1750.0] * 24,
    )
    borderline_rows = _compute_daily_outlook(None, borderline_ecmwf, None, truebsee_ecmwf=tb_ecmwf)
    assert len(borderline_rows) == 1
    assert borderline_rows[0].truebsee_rain_risk is True
