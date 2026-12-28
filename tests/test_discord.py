"""Unit tests for Discord webhook notifier."""

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest
import respx

from freeride_brief.config import Settings
from freeride_brief.discord_notifier import (
    VERDICT_COLORS,
    build_discord_payload,
    send_discord_brief,
)
from freeride_brief.models import (
    AlpsPassComparison,
    AnalyticsSummary,
    DailyOutlookRow,
    FreerideSnapshot,
    LiftStatus,
    PTODay,
    SLFAvalancheBulletin,
    SnowfallRollup,
    StrategicVerdict,
    TacticalVerdict,
    TitlisLiveStatus,
    TokenUsage,
    WebcamSnapshot,
)

WEBHOOK_URL = "https://discord.com/api/webhooks/123456/abcdef"


def _make_settings() -> Settings:
    return Settings(discord_webhook_url=WEBHOOK_URL, http_timeout_s=5.0)


@respx.mock
def test_tactical_embed_with_webcam_attachment():
    route = respx.post(WEBHOOK_URL).mock(return_value=httpx.Response(204))

    snapshot = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 2, 15, 6, 15, tzinfo=ZoneInfo("Europe/Zurich")),
        slf_bulletin=SLFAvalancheBulletin(
            danger_rating=3,
            subdivision="plus",
            elevation_bound="2000m",
            problems=["wind slab"],
        ),
        titlis_live=TitlisLiveStatus(
            lifts=[
                LiftStatus(name="Titlis Xpress", status="Open", is_critical=True),
                LiftStatus(name="Rotair", status="Closed", is_critical=True),
            ],
            webcams=[
                WebcamSnapshot(
                    name="Titlis 3020m",
                    elevation_m=3020,
                    url="https://example.com/cam.jpg",
                    image_bytes=b"\xff\xd8\xff\xe0fake-jpeg-bytes",
                )
            ],
        ),
        analytics=AnalyticsSummary(
            truebsee_snow=SnowfallRollup(overnight_cm=22.0, h24_cm=28.0),
            snow_quality_flag="Dry / Cold Powder",
            wind_hold_risk="Low",
            max_gust_kmh=32.0,
        ),
    )
    verdict = TacticalVerdict(
        verdict="GO",
        headline="22 cm cold powder, light winds",
        executive_summary=["22 cm overnight at Trübsee", "Light winds on Titlis"],
        webcam_assessment="Clear visibility at 3020m.",
        terrain_and_touring_notes="Favor N/NE aspects below 2600m.",
        alpspass_recommendation="Stay in Engelberg.",
    )
    usage = TokenUsage(model="gemini-4-hydrogen", total_tokens=1234)

    send_discord_brief(snapshot, verdict, usage, _make_settings())

    assert route.called
    request = route.calls[0].request
    content_type = request.headers.get("content-type", "")
    assert "multipart/form-data" in content_type
    body_bytes = request.content
    assert b"payload_json" in body_bytes
    assert b"files[0]" in body_bytes
    assert b"fake-jpeg-bytes" in body_bytes

    payload = build_discord_payload(snapshot, verdict, usage)
    embed = payload["embeds"][0]
    assert embed["color"] == VERDICT_COLORS["GO"]
    assert "[TACTICAL] GO" in embed["title"]
    assert "SLF (www.slf.ch, CC BY 4.0)" in embed["footer"]["text"]
    assert "gemini-4-hydrogen" in embed["footer"]["text"]


def test_strategic_daily_table_renders_freezing_level():
    from freeride_brief.models import StrategicVerdict

    snapshot = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 16, 6, 15),
        analytics=AnalyticsSummary(
            daily_outlook=[
                DailyOutlookRow(
                    date="2026-12-17",
                    snow_icon_cm=2.0,
                    snow_ecmwf_cm=3.0,
                    snow_gfs_cm=1.5,
                    freezing_level_m=2450.0,
                    sunshine_hours=6.5,
                    max_gust_kmh=28.0,
                )
            ]
        ),
    )
    verdict = StrategicVerdict(
        verdict="WATCH",
        headline="Dry week ahead",
        executive_summary=["High pressure"],
        storm_and_model_outlook="Dry",
        terrain_and_touring_notes="Firm snowpack",
        alpspass_recommendation="Similar",
    )
    payload = build_discord_payload(snapshot, verdict, TokenUsage(model="gemini-4-hydrogen", total_tokens=100))
    table_field = next(f for f in payload["embeds"][0]["fields"] if "FzLvl" in f["value"])
    assert "2450m" in table_field["value"]
    assert "—" not in table_field["value"]


@respx.mock
def test_strategic_embed_and_daily_table():
    route = respx.post(WEBHOOK_URL).mock(return_value=httpx.Response(204))

    daily_rows = [
        DailyOutlookRow(
            date=f"2026-02-{16 + i:02d}",
            snow_icon_cm=15.0,
            snow_ecmwf_cm=18.0,
            snow_gfs_cm=12.0,
            freezing_level_m=1400.0,
            max_gust_kmh=35.0,
        )
        for i in range(10)
    ]
    snapshot = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 2, 15, 17, 0, tzinfo=ZoneInfo("Europe/Zurich")),
        analytics=AnalyticsSummary(
            stand_snow=SnowfallRollup(h72_cm=45.0, h144_cm=70.0),
            alpspass=[
                AlpsPassComparison(
                    resort_key="jungfrau",
                    resort_name="Jungfrau Ski Region",
                    elevation_m=2300,
                    snow_72h_cm=30.0,
                    snow_144h_cm=50.0,
                )
            ],
            daily_outlook=daily_rows,
        ),
    )
    verdict = StrategicVerdict(
        verdict="BOOK PTO",
        headline="Major storm cycle arriving mid-week",
        executive_summary=["45 cm at Stand in 72h", "Bluebird window Thursday"],
        terrain_and_touring_notes="Watch wind slabs on E/SE.",
        alpspass_recommendation="Engelberg leads on 72h totals.",
        best_pto_days=[
            PTODay(date="2026-02-19", confidence="High", rationale="Post-storm bluebird")
        ],
    )
    usage = TokenUsage(model="gemini-flash-latest", total_tokens=900)

    send_discord_brief(snapshot, verdict, usage, _make_settings())

    assert route.called
    request = route.calls[0].request
    assert b"multipart/form-data" in request.headers["content-type"].encode()
    assert b"strategic_outlook.png" in request.content
    sent = build_discord_payload(snapshot, verdict, usage, has_strategic_chart=True)
    embed = sent["embeds"][0]
    assert embed["image"]["url"] == "attachment://strategic_outlook.png"
    assert embed["color"] == VERDICT_COLORS["BOOK PTO"]
    assert "[STRATEGIC] BOOK PTO" in embed["title"]
    field_names = [f["name"] for f in embed["fields"]]
    assert "Stand 72h / 144h Snow" in field_names
    assert "Top PTO Windows" in field_names
    assert "AlpsPass 72h / 144h" not in field_names
    assert "14-Day Outlook (Stand 2428m)" in field_names


def test_field_length_truncation_safety():
    snapshot = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 2, 15, 6, 15, tzinfo=ZoneInfo("Europe/Zurich")),
    )
    verdict = TacticalVerdict(
        verdict="MARGINAL",
        headline="H" * 400,
        executive_summary=["B" * 5000],
        webcam_assessment="OK",
        terrain_and_touring_notes="T" * 2000,
        alpspass_recommendation="A" * 2000,
    )
    usage = TokenUsage(model="gemini-4-hydrogen", total_tokens=100)

    payload = build_discord_payload(snapshot, verdict, usage)
    embed = payload["embeds"][0]
    assert len(embed["title"]) <= 256
    assert len(embed["description"]) <= 4000
    for f in embed["fields"]:
        assert len(f["value"]) <= 1024


@respx.mock
def test_non_2xx_raises_runtime_error():
    respx.post(WEBHOOK_URL).mock(return_value=httpx.Response(400, text="Invalid Webhook"))
    snapshot = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 2, 15, 6, 15, tzinfo=ZoneInfo("Europe/Zurich")),
    )
    verdict = TacticalVerdict(
        verdict="NO-GO",
        headline="Storm hold",
        executive_summary=["High winds"],
        webcam_assessment="Whiteout",
        terrain_and_touring_notes="Stay home",
        alpspass_recommendation="None",
    )
    usage = TokenUsage(model="gemini-4-hydrogen", total_tokens=50)

    with pytest.raises(RuntimeError, match="400"):
        send_discord_brief(snapshot, verdict, usage, _make_settings())


def test_tactical_embed_includes_wave1_fields_and_respects_limits():
    from datetime import datetime
    from freeride_brief.discord_notifier import build_discord_payload
    from freeride_brief.models import (
        AnalyticsSummary,
        ElevationBandSummary,
        FreerideSnapshot,
        IntraDayWindow,
        SurfacePhysicsSummary,
        TacticalVerdict,
        TokenUsage,
    )

    snapshot = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 16, 7, 0),
        analytics=AnalyticsSummary(
            elevation_matrix=[
                ElevationBandSummary(
                    band_key="truebsee", name="Trübsee", elevation_m=1800,
                    snow_24h_cm=5.0, temp_min_c=-2.0, temp_max_c=1.0,
                    surface_label="Dense / Heavy Powder", visibility_class="Good Contrast",
                ),
                ElevationBandSummary(
                    band_key="stand", name="Stand", elevation_m=2428,
                    snow_24h_cm=12.0, temp_min_c=-6.0, temp_max_c=-3.0,
                    surface_label="Dry / Cold Powder", visibility_class="Whiteout / In Cloud",
                ),
            ],
            visibility_recommendation="Prefer treeline (Trübsee/Jochpass) for contrast",
            intraday_windows=[
                IntraDayWindow(
                    window_label="AM (08:00–12:00)", elevation_m=2428, station_name="Stand",
                    snow_cm=4.0, max_gust_kmh=25.0, visibility_class="Flat Light / Variable",
                ),
                IntraDayWindow(
                    window_label="PM (12:00–16:00)", elevation_m=2428, station_name="Stand",
                    snow_cm=8.0, max_gust_kmh=55.0, visibility_class="Whiteout / In Cloud",
                ),
            ],
            surface_physics=SurfacePhysicsSummary(
                overnight_refreeze_flag="Firm Refreeze (Supportable Crust / Hardpack)",
                surface_hoar_risk="Low",
                live_station_label="Live (IMIS TIT2, 24m ago)",
                live_temp_c=-3.2,
                live_wind_kmh=18.0,
                meteoswiss_is_stale=True,
                telemetry_note="MeteoSwiss Titlis stale (>2h); substituted IMIS TIT2.",
            ),
        ),
    )
    verdict = TacticalVerdict(
        verdict="MARGINAL",
        headline="Ski treeline before PM gusts.",
        executive_summary=["Good contrast below 1800m."],
        webcam_assessment="Fog at Stand.",
        intraday_plan="Ski AM before PM wind ramps.",
        terrain_and_touring_notes="Stick to treed runs.",
        alpspass_recommendation="Stay in Engelberg.",
    )
    payload = build_discord_payload(snapshot, verdict, TokenUsage(model="gemini-4-hydrogen"))
    embed = payload["embeds"][0]
    names = [f["name"] for f in embed["fields"]]
    assert "Altitude Matrix (1800 / 2428 / 3020 m)" in names
    assert "AM vs. PM Window" in names
    assert "Surface Physics & Telemetry" in names
    for f in embed["fields"]:
        assert len(f["value"]) <= 1024


def test_stale_titlis_never_printed_as_live():
    from freeride_brief.discord_notifier import build_discord_payload
    from freeride_brief.models import (
        AnalyticsSummary,
        FreerideSnapshot,
        MeteoSwissObservation,
        SurfacePhysicsSummary,
        TacticalVerdict,
        TokenUsage,
    )

    snap = FreerideSnapshot(
        mode="tactical",
        generated_at="2026-12-16T08:00:00+01:00",
        meteoswiss_titlis=MeteoSwissObservation(
            station_id="TIT", station_name="Titlis", timestamp="2026-12-16T03:00:00Z",
            wind_gust_kmh=88.0, is_stale=True, age_hours=5.0
        ),
        analytics=AnalyticsSummary(
            wind_hold_risk="Low",
            max_gust_kmh=25.0,
            surface_physics=SurfacePhysicsSummary(
                live_station_label="Stale (IMIS TIT2, 240m ago)",
                live_gust_kmh=88.0,
                live_is_fresh=False,
                meteoswiss_is_stale=True,
            ),
        ),
    )
    verdict = TacticalVerdict(
        verdict="GO",
        headline="Clean conditions",
        executive_summary=["Good snow"],
        webcam_assessment="Clear",
        terrain_and_touring_notes="All aspects",
        intraday_plan="Ski early",
        alpspass_recommendation="Stay",
        risk_flags=[],
    )
    payload = build_discord_payload(snap, verdict, TokenUsage())
    fields = {f["name"]: f["value"] for f in payload["embeds"][0]["fields"]}
    assert "Live" not in fields["Conditions"]
    assert "⚠️" not in fields["Conditions"]


def test_discord_embed_budget_guard_trims_to_5800():
    import json
    from freeride_brief.discord_notifier import _enforce_embed_budget

    embed = {
        "title": "Test Title",
        "description": "D" * 2000,
        "fields": [
            {"name": "Terrain & Aspect Notes", "value": "T" * 2500, "inline": False},
            {"name": "AlpsPass Recommendation", "value": "A" * 2500, "inline": False},
        ],
        "footer": {"text": "Footer"},
    }
    _enforce_embed_budget(embed, max_chars=5800)
    assert len(json.dumps(embed, ensure_ascii=False)) <= 5800


def test_elevation_matrix_compact_light_labels():
    from types import SimpleNamespace
    from freeride_brief.discord_notifier import _format_elevation_matrix
    from freeride_brief.models import ElevationBandSummary

    a = SimpleNamespace(
        elevation_matrix=[
            ElevationBandSummary(
                band_key="low", name="1800m", elevation_m=1800,
                temp_min_c=-1.0, temp_max_c=2.0, snow_24h_cm=0.0, rain_24h_mm=0.0,
                surface_label="Hardpack / Crust", visibility_class="Good Contrast",
            ),
            ElevationBandSummary(
                band_key="mid", name="2428m", elevation_m=2428,
                temp_min_c=-4.0, temp_max_c=-1.0, snow_24h_cm=0.0, rain_24h_mm=0.0,
                surface_label="Hardpack / Crust", visibility_class="Flat Light / Variable",
            ),
            ElevationBandSummary(
                band_key="high", name="3020m", elevation_m=3020,
                temp_min_c=-8.0, temp_max_c=-5.0, snow_24h_cm=0.0, rain_24h_mm=0.0,
                surface_label="Hardpack / Crust", visibility_class="Whiteout / In Cloud",
            ),
        ],
        visibility_recommendation="",
    )
    out = _format_elevation_matrix(a)
    assert "```" not in out
    assert "• **1800m**" in out
    assert "· Good" in out
    assert "· Flat" in out
    assert "· Whiteout" in out
    assert "Good Cont" not in out


def test_aspect_matrix_uses_bullets_without_code_block():
    from freeride_brief.discord_notifier import _format_aspect_matrix
    from freeride_brief.models import AspectCondition

    a = AnalyticsSummary(
        aspect_conditions=[
            AspectCondition(
                aspect="N",
                solar_load="Low",
                wind_effect="Lee-Loaded",
                surface_outlook="Cold / Slab Risk",
            ),
            AspectCondition(
                aspect="S",
                solar_load="High",
                wind_effect="Scoured",
                surface_outlook="Melt-Freeze",
            ),
            AspectCondition(
                aspect="E",
                solar_load="Mod AM",
                wind_effect="Cross-Loaded",
                surface_outlook="Wind-Affected",
            ),
        ]
    )
    out = _format_aspect_matrix(a)
    assert out is not None
    assert "```" not in out
    assert "• **N** · Low sun · Lee-Loaded → *Cold / Slab Risk*" in out
    assert "• **S** · High sun · Scoured → *Melt-Freeze*" in out
    assert "• **E** · Mod AM · Cross-Loaded → *Wind-Affected*" in out


def test_strategic_daily_table_lines_under_29_chars():
    from freeride_brief.discord_notifier import _format_daily_table
    from freeride_brief.models import DailyOutlookRow

    snapshot = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 16, 7, 0),
        analytics=AnalyticsSummary(
            daily_outlook=[
                DailyOutlookRow(
                    date="2026-12-16",
                    snow_icon_cm=0,
                    snow_ecmwf_cm=0,
                    snow_gfs_cm=0,
                    freezing_level_m=1569,
                    max_gust_kmh=26,
                ),
                DailyOutlookRow(
                    date="2026-12-20",
                    snow_icon_cm=0,
                    snow_ecmwf_cm=4,
                    snow_gfs_cm=28,
                    freezing_level_m=None,
                    max_gust_kmh=74,
                ),
            ]
        ),
    )
    out = _format_daily_table(snapshot)
    assert out.startswith("```\n") and out.endswith("\n```")
    for line in out.splitlines():
        if line == "```":
            continue
        assert len(line) <= 29, f"Line too long ({len(line)}): {line!r}"


def test_strategic_embed_with_chart_attachment():
    snapshot = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 16, 7, 0),
    )
    verdict = StrategicVerdict(
        verdict="BOOK PTO",
        headline="Storm cycle incoming.",
        executive_summary=["Solid base."],
        terrain_and_touring_notes="Watch wind slabs.",
        alpspass_recommendation="Engelberg leads.",
    )
    payload = build_discord_payload(
        snapshot, verdict, TokenUsage(model="gemini-4-hydrogen"), has_strategic_chart=True
    )
    assert payload["embeds"][0]["image"]["url"] == "attachment://strategic_outlook.png"


def test_settings_get_discord_webhook_url_resolution():
    from freeride_brief.config import Settings

    s_only_default = Settings(discord_webhook_url="https://discord.com/api/webhooks/default")
    assert s_only_default.get_discord_webhook_url("tactical") == "https://discord.com/api/webhooks/default"
    assert s_only_default.get_discord_webhook_url("strategic") == "https://discord.com/api/webhooks/default"

    s_overrides = Settings(
        discord_webhook_url="https://discord.com/api/webhooks/default",
        discord_webhook_tactical_url="https://discord.com/api/webhooks/tactical",
        discord_webhook_strategic_url="https://discord.com/api/webhooks/strategic",
    )
    assert s_overrides.get_discord_webhook_url("tactical") == "https://discord.com/api/webhooks/tactical"
    assert s_overrides.get_discord_webhook_url("strategic") == "https://discord.com/api/webhooks/strategic"
    assert s_overrides.get_discord_webhook_url("other") == "https://discord.com/api/webhooks/default"


def test_discord_payload_here_ping_only_on_go_and_book_pto():
    tactical_snap = FreerideSnapshot(mode="tactical", generated_at=datetime(2026, 12, 16, 6, 0))
    strategic_snap = FreerideSnapshot(mode="strategic", generated_at=datetime(2026, 12, 16, 17, 0))

    for v in ("GO",):
        verdict = TacticalVerdict(
            verdict=v,
            headline="Send it",
            executive_summary=["Deep powder."],
            am_vs_pm_plan="AM",
            webcam_assessment="Clear",
            terrain_and_touring_notes="North aspects.",
            alpspass_recommendation="Stay Engelberg.",
        )
        payload = build_discord_payload(tactical_snap, verdict, TokenUsage())
        assert payload["content"] == "@here"
        assert payload["allowed_mentions"] == {"parse": ["everyone"]}

    for v in ("MARGINAL", "NO-GO"):
        verdict = TacticalVerdict(
            verdict=v,
            headline="Quiet",
            executive_summary=["Routine."],
            am_vs_pm_plan="AM",
            webcam_assessment="Flat",
            terrain_and_touring_notes="Low angle.",
            alpspass_recommendation="Stay Engelberg.",
        )
        payload = build_discord_payload(tactical_snap, verdict, TokenUsage())
        assert "content" not in payload

    book_pto = StrategicVerdict(
        verdict="BOOK PTO",
        headline="Storm",
        executive_summary=["Big dump."],
        terrain_and_touring_notes="Watch wind.",
        alpspass_recommendation="Engelberg.",
    )
    pto_payload = build_discord_payload(strategic_snap, book_pto, TokenUsage())
    assert pto_payload["content"] == "@here"
    assert pto_payload["allowed_mentions"] == {"parse": ["everyone"]}

    for v in ("WATCH", "HOLD"):
        verdict = StrategicVerdict(
            verdict=v,
            headline="Wait",
            executive_summary=["No storm."],
            terrain_and_touring_notes="Low angle.",
            alpspass_recommendation="Engelberg.",
        )
        payload = build_discord_payload(strategic_snap, verdict, TokenUsage())
        assert "content" not in payload


def test_quick_links_field_in_tactical_and_strategic_embeds():
    import json

    tactical_snap = FreerideSnapshot(mode="tactical", generated_at=datetime(2026, 12, 16, 6, 0))
    tactical_verdict = TacticalVerdict(
        verdict="MARGINAL",
        headline="Test",
        executive_summary=["Summary."],
        am_vs_pm_plan="AM",
        webcam_assessment="Clear",
        terrain_and_touring_notes="Notes.",
        alpspass_recommendation="Engelberg.",
    )
    t_payload = build_discord_payload(tactical_snap, tactical_verdict, TokenUsage())
    t_embed = t_payload["embeds"][0]
    assert len(json.dumps(t_embed, ensure_ascii=False)) <= 5800
    t_quick_links = [f for f in t_embed["fields"] if f["name"] == "Quick Links"]
    assert len(t_quick_links) == 1
    assert t_quick_links[0]["inline"] is False
    t_val = t_quick_links[0]["value"]
    assert "[SLF" in t_val
    assert "[Titlis" in t_val
    assert "[Webcams" in t_val
    assert "[Brunni Live" in t_val
    assert "[MeteoSwiss" in t_val
    assert "[SLF IMIS" in t_val
    assert "[Guide Report" in t_val
    assert "Scorecard" not in t_val

    strategic_snap = FreerideSnapshot(mode="strategic", generated_at=datetime(2026, 12, 16, 6, 0))
    strategic_verdict = StrategicVerdict(
        verdict="WATCH",
        headline="Test",
        executive_summary=["Summary."],
        terrain_and_touring_notes="Notes.",
        alpspass_recommendation="Engelberg.",
    )
    s_payload = build_discord_payload(strategic_snap, strategic_verdict, TokenUsage())
    s_embed = s_payload["embeds"][0]
    assert len(json.dumps(s_embed, ensure_ascii=False)) <= 5800
    s_quick_links = [f for f in s_embed["fields"] if f["name"] == "Quick Links"]
    assert len(s_quick_links) == 1
    assert s_quick_links[0]["inline"] is False
    s_val = s_quick_links[0]["value"]
    assert "[SLF" in s_val
    assert "[MeteoSwiss" in s_val
    assert "[SLF IMIS" in s_val
    assert "[Guide Report" in s_val
    assert "Titlis Live" not in s_val
    assert "Webcams" not in s_val
    assert "Brunni Live" not in s_val
    assert "Scorecard" not in s_val


def test_strategic_table_out_of_horizon_dashes_and_no_negative_zero_or_ascii_arrow():
    from types import SimpleNamespace
    from freeride_brief.discord_notifier import (
        _format_daily_table,
        _format_elevation_matrix,
        _format_aspect_matrix,
    )
    from freeride_brief.models import (
        DailyOutlookRow,
        ElevationBandSummary,
        AspectCondition,
        FreerideSnapshot,
        AnalyticsSummary,
    )

    snap = FreerideSnapshot(
        mode="strategic",
        generated_at="2026-02-17T06:00:00Z",
        analytics=AnalyticsSummary(
            daily_outlook=[
                DailyOutlookRow(
                    date="2026-02-25",
                    snow_icon_cm=None,
                    snow_ecmwf_cm=0.0,
                    snow_gfs_cm=12.0,
                    freezing_level_m=1800.0,
                    max_gust_kmh=30.0,
                )
            ]
        ),
    )
    table = _format_daily_table(snap)
    assert " —/ 0/12" in table

    elev = _format_elevation_matrix(
        SimpleNamespace(
            elevation_matrix=[
                ElevationBandSummary(
                    band_key="low",
                    name="1800m",
                    elevation_m=1800,
                    temp_min_c=-0.4,
                    temp_max_c=-0.1,
                    snow_24h_cm=0.0,
                    rain_24h_mm=0.0,
                    surface_label="Crust",
                    visibility_class="Good Contrast",
                )
            ],
            visibility_recommendation="",
        )
    )
    assert "-0°" not in elev
    assert "0..0°" in elev

    aspect = _format_aspect_matrix(
        SimpleNamespace(
            aspect_conditions=[
                AspectCondition(
                    aspect="N",
                    solar_load="Low",
                    wind_effect="Cross-loaded",
                    surface_outlook="Cold -> Wind-pressed",
                )
            ]
        )
    )
    assert "->" not in aspect
    assert "→" in aspect


def test_strategic_discord_payload_title_appears_once():
    import json
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from freeride_brief.discord_notifier import build_discord_payload
    from types import SimpleNamespace
    from freeride_brief.models import (
        AnalyticsSummary,
        FreerideSnapshot,
        SnowfallRollup,
        StrategicVerdict,
    )

    snapshot = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 17, 7, 30, tzinfo=ZoneInfo("Europe/Zurich")),
        analytics=AnalyticsSummary(
            truebsee_snow=SnowfallRollup(),
            stand_snow=SnowfallRollup(),
            snow_quality_flag="Dry / Cold Powder",
            freezing_level_range_m=(1200, 1600),
            wind_hold_risk="Low",
            max_gust_kmh=25.0,
        ),
    )
    verdict = StrategicVerdict(
        verdict="WATCH",
        confidence="MEDIUM",
        headline="Storm window building",
        executive_summary=["Day 3-5 storm signal."],
        terrain_and_touring_notes="Watch days 4-6.",
        alpspass_recommendation="Stay Engelberg.",
    )
    payload = build_discord_payload(
        snapshot,
        verdict,
        SimpleNamespace(model="gemini-2.5-flash", total_tokens=100),
        has_strategic_chart=True,
    )
    title = payload["embeds"][0]["title"]
    serialized = json.dumps(payload, ensure_ascii=False)
    assert serialized.count(title) == 1
    assert serialized.count("[STRATEGIC]") == 1


def test_discord_titlis_ops_clean_link_only():
    from freeride_brief.discord_notifier import _format_titlis_and_brunni_ops
    from freeride_brief.models import BrunniLiveStatus

    snap_plain = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 17, 6, 30),
        titlis_live=None,
        brunni_live=None,
        warnings=[],
    )
    assert _format_titlis_and_brunni_ops(snap_plain) is None

    snap_brunni = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 17, 6, 30),
        brunni_live=BrunniLiveStatus(
            status_note="Cable car operates every 20 min.",
            updated_at_text="07:00",
            is_stale=False,
        ),
    )
    ops_brunni = _format_titlis_and_brunni_ops(snap_brunni)
    assert ops_brunni == "• **Brunni:** Cable car operates every 20 min. *(upd 07:00)*"
    assert "Titlis" not in ops_brunni


def test_build_backtest_digest_payload_full_and_empty():
    from freeride_brief.config import BACKTEST_SCORECARD_URL
    from freeride_brief.discord_notifier import build_backtest_digest_payload

    full_report = {
        "generated_at": "2027-01-01T08:15:00+01:00",
        "counts": {
            "deduplicated_analyses_count": 20,
            "analyses_tactical": 14,
            "analyses_strategic": 6,
            "outcomes_daily": 18,
            "outcomes_manual": 3,
            "outcomes_guide": 5,
            "tactical_paired": 12,
            "strategic_paired_72h": 4,
        },
        "tactical": {
            "stand_snow_24h": {"n": 12, "mae": 2.5, "bias": 0.5, "rmse": 3.1},
            "stand_vs_imis_24h": {"n": 10, "mae": 3.2, "bias": -1.0, "rmse": 4.0},
            "model_stand_24h": {
                "stand_icon_ch1": {"n": 12, "mae": 2.1, "bias": 0.2, "rmse": 2.8},
            },
            "wind_hold_risk_accuracy": 0.75,
            "wind_hold_risk_n": 12,
            "rain_truebsee_confusion": {"tp": 1, "fp": 0, "fn": 1, "tn": 10},
            "verdict_vs_manual_rating": {"GO": {"good": 2}, "MARGINAL": {"ok": 1}},
            "verdict_vs_guide_rating": {"GO": {"epic": 1, "good": 2}},
            "visibility_vs_guide": {"Good Contrast": {"bluebird": 2}},
            "snow_quality_vs_guide": {"Dry / Cold Powder": {"powder": 2}},
        },
        "strategic": {
            "stand_snow_72h": {"n": 4, "mae": 6.0, "bias": -2.0, "rmse": 7.5},
            "stand_snow_144h": {"n": 2, "mae": 10.0, "bias": 1.0, "rmse": 12.0},
            "ensemble_72h_iqr_coverage": 0.5,
            "ensemble_72h_n": 4,
            "brier_72h_ge_15cm": 0.12,
            "brier_72h_ge_30cm": 0.21,
        },
    }

    payload = build_backtest_digest_payload(full_report)
    assert "content" not in payload
    embed = payload["embeds"][0]
    assert embed["url"] == BACKTEST_SCORECARD_URL
    assert embed["color"] == 0x1D4ED8
    assert "January 2027" in embed["title"]
    assert "20** dedup" not in embed["description"]
    assert "20 dedup (14 tactical / 6 strategic)" in embed["description"]
    assert "3 Discord `/outcome`" in embed["description"]
    assert "5 `engelberg.guide`" in embed["description"]
    assert len(json.dumps(embed, ensure_ascii=False)) <= 5800

    fields = {f["name"]: f["value"] for f in embed["fields"]}
    assert "Tactical Snow & Gates" in fields
    assert "TP=1 FP=0 FN=1 TN=10" in fields["Tactical Snow & Gates"]
    assert "icon_ch1" in fields["Tactical Snow & Gates"]
    assert "Manual `/outcome`:" in fields["Verdict vs Field Outcomes"]
    assert "`engelberg.guide`:" in fields["Verdict vs Field Outcomes"]
    assert "Visibility & Snow Quality vs `engelberg.guide`" in fields
    assert "Strategic 72h / 144h" in fields
    assert BACKTEST_SCORECARD_URL in fields["Scorecard & Logging"]

    empty_payload = build_backtest_digest_payload({"generated_at": "invalid", "counts": {}, "tactical": {}, "strategic": {}})
    assert "content" not in empty_payload
    empty_embed = empty_payload["embeds"][0]
    empty_names = [f["name"] for f in empty_embed["fields"]]
    assert "Verdict vs Field Outcomes" not in empty_names
    assert "Visibility & Snow Quality vs `engelberg.guide`" not in empty_names
    assert len(json.dumps(empty_embed, ensure_ascii=False)) <= 5800


@respx.mock
def test_send_backtest_digest_webhook_fallback():
    from freeride_brief.discord_notifier import send_backtest_digest

    default_url = "https://discord.com/api/webhooks/default"
    strategic_url = "https://discord.com/api/webhooks/strategic"
    tactical_url = "https://discord.com/api/webhooks/tactical"

    # Resolution order: discord_webhook_url -> discord_webhook_strategic_url -> discord_webhook_tactical_url
    assert Settings(
        discord_webhook_url=default_url,
        discord_webhook_strategic_url=strategic_url,
        discord_webhook_tactical_url=tactical_url,
    ).get_discord_webhook_url("digest") == default_url
    assert Settings(
        discord_webhook_url="",
        discord_webhook_strategic_url=strategic_url,
        discord_webhook_tactical_url=tactical_url,
    ).get_discord_webhook_url("digest") == strategic_url
    assert Settings(
        discord_webhook_url="",
        discord_webhook_strategic_url="",
        discord_webhook_tactical_url=tactical_url,
    ).get_discord_webhook_url("digest") == tactical_url

    route = respx.post(strategic_url).mock(return_value=httpx.Response(204))
    send_backtest_digest(
        {"generated_at": "2027-01-01T08:15:00+01:00", "counts": {}, "tactical": {}, "strategic": {}},
        Settings(discord_webhook_url="", discord_webhook_strategic_url=strategic_url, http_timeout_s=5.0),
    )
    assert route.called
    body = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert "content" not in body
    assert body["embeds"][0]["color"] == 0x1D4ED8


def test_strategic_storm_confidence_d4_6_conditional():
    from freeride_brief.models import StormConfidence

    verdict = StrategicVerdict(
        verdict="WATCH",
        headline="Ensemble test",
        executive_summary=["Testing D4–6 gate."],
        terrain_and_touring_notes="Notes.",
        alpspass_recommendation="Stay local.",
    )
    quiet_snap = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 20, 8, 0, tzinfo=ZoneInfo("Europe/Zurich")),
        analytics=AnalyticsSummary(
            storm_confidence=StormConfidence(
                h72_p25_cm=0.0,
                h72_p50_cm=2.0,
                h72_p75_cm=5.0,
                d4_6_p25_cm=1.0,
                d4_6_p50_cm=4.0,
                d4_6_p75_cm=8.0,
                prob_d4_6_ge_20cm=2.0,
                h144_p25_cm=2.0,
                h144_p50_cm=6.0,
                h144_p75_cm=12.0,
                confidence_tier="MEDIUM",
            )
        ),
    )
    quiet_fields = {
        f["name"]: f["value"]
        for f in build_discord_payload(quiet_snap, verdict, TokenUsage())["embeds"][0]["fields"]
    }
    quiet_sc = quiet_fields["Stand Snow & Storm Confidence"]
    assert "• 72h:" in quiet_sc
    assert "• 144h:" in quiet_sc
    assert "D4–6 (72–144h)" not in quiet_sc

    for kwargs in (
        {"d4_6_p50_cm": 15.0, "d4_6_p75_cm": 18.0, "prob_d4_6_ge_20cm": 5.0},
        {"d4_6_p50_cm": 5.0, "d4_6_p75_cm": 22.0, "prob_d4_6_ge_20cm": 5.0},
        {"d4_6_p50_cm": 5.0, "d4_6_p75_cm": 12.0, "prob_d4_6_ge_20cm": 25.0},
    ):
        active_snap = FreerideSnapshot(
            mode="strategic",
            generated_at=datetime(2026, 12, 20, 8, 0, tzinfo=ZoneInfo("Europe/Zurich")),
            analytics=AnalyticsSummary(
                storm_confidence=StormConfidence(
                    h72_p25_cm=0.0,
                    h72_p50_cm=2.0,
                    h72_p75_cm=5.0,
                    d4_6_p25_cm=2.0,
                    h144_p25_cm=5.0,
                    h144_p50_cm=18.0,
                    h144_p75_cm=28.0,
                    confidence_tier="MEDIUM",
                    **kwargs,
                )
            ),
        )
        active_fields = {
            f["name"]: f["value"]
            for f in build_discord_payload(active_snap, verdict, TokenUsage())["embeds"][0]["fields"]
        }
        active_sc = active_fields["Stand Snow & Storm Confidence"]
        assert "D4–6 (72–144h)" in active_sc


def test_strategic_merges_base_slf_and_regime():
    from freeride_brief.models import FoehnStatus, SevenDayMemory, ValleySnowTelemetry

    snap = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 20, 8, 0, tzinfo=ZoneInfo("Europe/Zurich")),
        slf_bulletin=SLFAvalancheBulletin(
            danger_rating=2,
            problems=["wind_slab"],
        ),
        valley_snow=ValleySnowTelemetry(
            station_id="ENG",
            elevation_m=1036,
            snow_depth_cm=25.0,
        ),
        analytics=AnalyticsSummary(
            seven_day_memory=SevenDayMemory(
                snowfall_7d_cm=12.0,
                temp_mean_c=-4.0,
                max_gust_kmh=30.0,
                summary_label="Cold dry spell",
            ),
            foehn_status=FoehnStatus(
                regime="North Stau",
                forecast_min_delta_hpa=-5.0,
                forecast_peak_delta_hpa=1.0,
            ),
        ),
    )
    verdict = StrategicVerdict(
        verdict="WATCH",
        headline="Merged field test",
        executive_summary=["Summary."],
        terrain_and_touring_notes="Notes.",
        alpspass_recommendation="Stay local.",
    )
    fields = {
        f["name"]: f["value"]
        for f in build_discord_payload(snap, verdict, TokenUsage())["embeds"][0]["fields"]
    }
    assert "Base, SLF & Regime" in fields
    assert "7d Pre-Storm Base" not in fields
    assert "Föhn / Stau (6d)" not in fields
    merged = fields["Base, SLF & Regime"]
    assert "Cold dry spell" in merged
    assert "Valley ENG 1036m: 25 cm" in merged
    assert "**SLF Snowpack:** Level 2" in merged
    assert "**Föhn / Stau (6d):** **North Stau**" in merged


def test_strategic_omits_empty_top_pto_windows():
    from freeride_brief.models import BluebirdCandidate

    base_snap = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 20, 8, 0, tzinfo=ZoneInfo("Europe/Zurich")),
    )
    empty_verdict = StrategicVerdict(
        verdict="HOLD",
        headline="Quiet",
        executive_summary=["No windows."],
        terrain_and_touring_notes="Notes.",
        alpspass_recommendation="Stay local.",
        best_pto_days=[],
    )
    empty_names = [
        f["name"]
        for f in build_discord_payload(base_snap, empty_verdict, TokenUsage())["embeds"][0]["fields"]
    ]
    assert "Top PTO Windows" not in empty_names

    pto_verdict = empty_verdict.model_copy(
        update={
            "best_pto_days": [
                PTODay(date="2026-12-23", confidence="Medium", rationale="Fresh reset.")
            ]
        }
    )
    pto_names = [
        f["name"]
        for f in build_discord_payload(base_snap, pto_verdict, TokenUsage())["embeds"][0]["fields"]
    ]
    assert "Top PTO Windows" in pto_names

    bb_snap = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 20, 8, 0, tzinfo=ZoneInfo("Europe/Zurich")),
        analytics=AnalyticsSummary(
            bluebird_candidates=[
                BluebirdCandidate(
                    date="2026-12-24",
                    prior_72h_snow_cm=25.0,
                    cloud_cover_pct=10.0,
                    sunshine_hours=6.0,
                    max_gust_kmh=20.0,
                    score=70.0,
                )
            ]
        ),
    )
    bb_names = [
        f["name"]
        for f in build_discord_payload(bb_snap, empty_verdict, TokenUsage())["embeds"][0]["fields"]
    ]
    assert "Top PTO Windows" in bb_names


def test_strategic_alpspass_collapses_when_engelberg_leads():
    verdict = StrategicVerdict(
        verdict="WATCH",
        headline="AlpsPass test",
        executive_summary=["Summary."],
        terrain_and_touring_notes="Notes.",
        alpspass_recommendation="Andermatt has 20 cm more.",
    )
    lead_snap = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 20, 8, 0, tzinfo=ZoneInfo("Europe/Zurich")),
        analytics=AnalyticsSummary(
            stand_snow=SnowfallRollup(h72_cm=25.0, h144_cm=50.0),
            alpspass=[
                AlpsPassComparison(
                    resort_key="jungfrau",
                    resort_name="Jungfrau Ski Region",
                    elevation_m=2300,
                    snow_72h_cm=15.0,
                    snow_144h_cm=30.0,
                    is_notably_better=False,
                ),
                AlpsPassComparison(
                    resort_key="andermatt",
                    resort_name="Andermatt-Sedrun",
                    elevation_m=2200,
                    snow_72h_cm=20.0,
                    snow_144h_cm=40.0,
                    is_notably_better=False,
                ),
            ],
        ),
    )
    lead_fields = {
        f["name"]: f["value"]
        for f in build_discord_payload(lead_snap, verdict, TokenUsage())["embeds"][0]["fields"]
    }
    assert "AlpsPass 72h / 144h" not in lead_fields

    tied_snap = lead_snap.model_copy(
        update={
            "analytics": lead_snap.analytics.model_copy(
                update={
                    "alpspass": [
                        AlpsPassComparison(
                            resort_key="andermatt",
                            resort_name="Andermatt-Sedrun",
                            elevation_m=2200,
                            snow_72h_cm=26.0,
                            snow_144h_cm=54.0,
                            is_notably_better=False,
                        )
                    ]
                }
            )
        }
    )
    tied_fields = {
        f["name"]: f["value"]
        for f in build_discord_payload(tied_snap, verdict, TokenUsage())["embeds"][0]["fields"]
    }
    assert "AlpsPass 72h / 144h" not in tied_fields

    better_snap = lead_snap.model_copy(
        update={
            "analytics": lead_snap.analytics.model_copy(
                update={
                    "alpspass": [
                        AlpsPassComparison(
                            resort_key="andermatt",
                            resort_name="Andermatt-Sedrun",
                            elevation_m=2200,
                            snow_72h_cm=45.0,
                            snow_144h_cm=70.0,
                            max_gust_72h_kmh=30.0,
                            is_notably_better=True,
                            reason="+20 cm over 72h",
                        )
                    ]
                }
            )
        }
    )
    better_ap = {
        f["name"]: f["value"]
        for f in build_discord_payload(better_snap, verdict, TokenUsage())["embeds"][0]["fields"]
    }["AlpsPass 72h / 144h"]
    assert "• **Engelberg (Stand):** 25cm (72h) / 50cm (144h) *(Baseline)*" in better_ap
    assert "• **Andermatt-Sedrun**: 45cm (72h) / 70cm (144h)" in better_ap
    assert "• **Takeaway:** Andermatt has 20 cm more." in better_ap


def test_local_field_report_tactical_only():
    from datetime import date
    from freeride_brief.models import GuideFieldReport

    report = GuideFieldReport(
        url="https://engelberg.guide/en/conditions/test",
        source_name="engelberg.guide",
        title="Engelberg Conditions Report",
        report_date=date(2026, 12, 18),
        age_days=2,
        excerpt="Good upper cover.",
    )
    tactical_snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 20, 6, 30, tzinfo=ZoneInfo("Europe/Zurich")),
        guide_report=report,
    )
    tactical_verdict = TacticalVerdict(
        verdict="GO",
        headline="Fresh powder",
        executive_summary=["Summary."],
        webcam_assessment="Clear.",
        terrain_and_touring_notes="Notes.",
        alpspass_recommendation="Stay local.",
        field_report_summary="Steinberg riding well.",
    )
    t_fields = {
        f["name"]: f["value"]
        for f in build_discord_payload(tactical_snap, tactical_verdict, TokenUsage())["embeds"][0]["fields"]
    }
    assert "Local Field Report" in t_fields

    strategic_snap = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 20, 6, 30, tzinfo=ZoneInfo("Europe/Zurich")),
        guide_report=report,
    )
    strategic_verdict = StrategicVerdict(
        verdict="WATCH",
        headline="Mid-week storm",
        executive_summary=["Summary."],
        terrain_and_touring_notes="Notes.",
        alpspass_recommendation="Stay local.",
        field_report_summary="Steinberg riding well.",
    )
    s_fields = {
        f["name"]: f["value"]
        for f in build_discord_payload(strategic_snap, strategic_verdict, TokenUsage())["embeds"][0]["fields"]
    }
    assert "Local Field Report" not in s_fields
    assert f"[Guide Report]({report.url})" in s_fields["Quick Links"]


def test_tactical_merged_snow_and_wind_fields_with_live_gust_warning():
    from freeride_brief.models import FoehnStatus

    warning = "Live Titlis gust 65 km/h (Moderate tier) exceeds forecast Low (43 km/h) — verify Titlis Live for upper-lift holds."
    verdict = TacticalVerdict(
        verdict="MARGINAL",
        headline="Live gust divergence",
        executive_summary=["Summary."],
        webcam_assessment="Clear at Titlis 3020m.",
        terrain_and_touring_notes="Notes.",
        alpspass_recommendation="Stay local.",
    )
    am_snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 23, 7, 30, tzinfo=ZoneInfo("Europe/Zurich")),
        is_evening_preview=False,
        analytics=AnalyticsSummary(
            truebsee_snow=SnowfallRollup(overnight_cm=2.0, ski_day_cm=1.0),
            stand_snow=SnowfallRollup(overnight_cm=4.0, ski_day_cm=3.0),
            snow_quality_flag="Cold / Dry (Chalk / Packed)",
            freezing_level_range_m=(1200.0, 1500.0),
            wind_hold_risk="Low",
            max_gust_kmh=43.0,
            dominant_wind_dir_deg=315.0,
            live_wind_warning=warning,
            foehn_status=FoehnStatus(regime="Neutral", live_delta_hpa=1.0, live_stations="LUG-ALT"),
        ),
    )
    am_fields = {
        f["name"]: f["value"]
        for f in build_discord_payload(am_snap, verdict, TokenUsage())["embeds"][0]["fields"]
    }
    assert "Conditions" in am_fields
    assert "**Snow (1800/2428m):** Overnight 2/4 cm · Ski Day 1/3 cm" in am_fields["Conditions"]
    assert "**Surface:** Cold / Dry (Chalk / Packed) · FzLvl 1200–1500m" in am_fields["Conditions"]
    assert "**Alpine Gusts:** Low risk (max 43 km/h · NW) · Neutral" in am_fields["Conditions"]
    assert "hPa" not in am_fields["Conditions"]
    assert f"⚠️ {warning}" in am_fields["Conditions"]

    eve_snap = am_snap.model_copy(update={"is_evening_preview": True})
    eve_fields = {
        f["name"]: f["value"]
        for f in build_discord_payload(eve_snap, verdict, TokenUsage())["embeds"][0]["fields"]
    }
    assert "Forecast Conditions" in eve_fields
    assert f"⚠️ {warning}" not in eve_fields["Forecast Conditions"]


def test_tactical_compact_aspect_matrix_low_sun_vs_full_bullets():
    from freeride_brief.discord_notifier import _format_aspect_matrix
    from freeride_brief.models import AspectCondition

    low_sun = AnalyticsSummary(
        aspect_conditions=[
            AspectCondition(aspect="N", solar_load="Low", wind_effect="Cross-Load", surface_outlook="Cold / Slab Risk"),
            AspectCondition(aspect="E", solar_load="Low", wind_effect="Lee-Loaded", surface_outlook="Cold / Preserved"),
            AspectCondition(aspect="S", solar_load="Low", wind_effect="Cross-Load", surface_outlook="Cold / Preserved"),
            AspectCondition(aspect="W", solar_load="Low", wind_effect="Scoured", surface_outlook="Wind-Pressed"),
        ]
    )
    assert (
        _format_aspect_matrix(low_sun)
        == "Low sun → N/S cross-load · E lee-loaded · W scoured *(heavy slab risk)*"
    )

    sheltered = AnalyticsSummary(
        aspect_conditions=[
            AspectCondition(aspect=asp, solar_load="Low", wind_effect="Sheltered", surface_outlook="Cold / Preserved")
            for asp in ("N", "E", "S", "W")
        ]
    )
    assert _format_aspect_matrix(sheltered) == "Low sun → All aspects sheltered"


def test_tactical_elevation_matrix_vis_rec_and_surface_hoar_disclosure():
    from freeride_brief.discord_notifier import _format_surface_physics
    from freeride_brief.models import ElevationBandSummary, SurfacePhysicsSummary

    elev = [
        ElevationBandSummary(
            band_key="truebsee",
            name="Trübsee",
            elevation_m=1800,
            temp_min_c=-4.0,
            temp_max_c=-2.0,
            snow_24h_cm=2.0,
            surface_label="Cold / Dry (Chalk / Packed)",
            visibility_class="Good Contrast",
        )
    ]
    verdict = TacticalVerdict(
        verdict="GO",
        headline="Clear",
        executive_summary=["Summary."],
        webcam_assessment="Clear at Titlis 3020m.",
        terrain_and_touring_notes="Notes.",
        alpspass_recommendation="Stay local.",
    )
    am_snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 23, 7, 30, tzinfo=ZoneInfo("Europe/Zurich")),
        is_evening_preview=False,
        analytics=AnalyticsSummary(
            elevation_matrix=elev,
            visibility_recommendation="Good alpine visibility across all bands",
            surface_physics=SurfacePhysicsSummary(
                overnight_refreeze_flag="Firm Refreeze",
                surface_hoar_risk="Low",
            ),
        ),
    )
    am_fields = {
        f["name"]: f["value"]
        for f in build_discord_payload(am_snap, verdict, TokenUsage())["embeds"][0]["fields"]
    }
    assert "Good alpine visibility across all bands" not in am_fields["Altitude Matrix (1800 / 2428 / 3020 m)"]
    assert "Surface Hoar" not in am_fields["Surface Physics & Telemetry"]

    eve_snap = am_snap.model_copy(update={"is_evening_preview": True})
    eve_fields = {
        f["name"]: f["value"]
        for f in build_discord_payload(eve_snap, verdict, TokenUsage())["embeds"][0]["fields"]
    }
    assert "Good alpine visibility across all bands" in eve_fields["Altitude Matrix (1800 / 2428 / 3020 m)"]

    for risk in ("Elevated Surface Hoar Risk", "Pending (AM IMIS)"):
        out = _format_surface_physics(
            AnalyticsSummary(
                surface_physics=SurfacePhysicsSummary(
                    overnight_refreeze_flag="Firm Refreeze",
                    surface_hoar_risk=risk,
                    hoar_detail="AM IMIS check",
                )
            )
        )
        assert f"**Surface Hoar:** {risk}" in out


def test_tactical_alpspass_omitted_unless_notably_better():
    verdict = TacticalVerdict(
        verdict="GO",
        headline="Stay local",
        executive_summary=["Summary."],
        webcam_assessment="Clear.",
        terrain_and_touring_notes="Notes.",
        alpspass_recommendation="Andermatt has +15 cm more 72h snow.",
    )
    local_snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 23, 7, 30, tzinfo=ZoneInfo("Europe/Zurich")),
        analytics=AnalyticsSummary(
            alpspass=[
                AlpsPassComparison(
                    resort_key="andermatt",
                    resort_name="Andermatt-Sedrun",
                    elevation_m=2200,
                    snow_72h_cm=10.0,
                    is_notably_better=False,
                )
            ]
        ),
    )
    local_names = [
        f["name"]
        for f in build_discord_payload(local_snap, verdict, TokenUsage())["embeds"][0]["fields"]
    ]
    assert "AlpsPass" not in local_names

    better_snap = local_snap.model_copy(
        update={
            "analytics": AnalyticsSummary(
                alpspass=[
                    AlpsPassComparison(
                        resort_key="andermatt",
                        resort_name="Andermatt-Sedrun",
                        elevation_m=2200,
                        snow_72h_cm=30.0,
                        is_notably_better=True,
                        reason="+15cm more 72h snow than Engelberg",
                    )
                ]
            )
        }
    )
    better_fields = {
        f["name"]: f["value"]
        for f in build_discord_payload(better_snap, verdict, TokenUsage())["embeds"][0]["fields"]
    }
    assert better_fields["AlpsPass"] == "Andermatt has +15 cm more 72h snow."


def test_tactical_foehn_compact_thresholds():
    from freeride_brief.discord_notifier import _format_foehn_compact
    from freeride_brief.models import FoehnStatus

    neutral = AnalyticsSummary(foehn_status=FoehnStatus(regime="Neutral", live_delta_hpa=1.2, live_is_stale=False))
    assert _format_foehn_compact(neutral) == "Neutral"

    weak_stau = AnalyticsSummary(foehn_status=FoehnStatus(regime="North Stau", live_delta_hpa=-2.5, live_is_stale=False))
    assert _format_foehn_compact(weak_stau) == "North Stau"

    active_foehn = AnalyticsSummary(
        foehn_status=FoehnStatus(regime="Moderate South Föhn", live_delta_hpa=5.2, live_is_stale=False)
    )
    assert _format_foehn_compact(active_foehn) == "Moderate South Föhn (South–North ΔP +5.2 hPa)"

    strong_stau = AnalyticsSummary(
        foehn_status=FoehnStatus(regime="North Stau", live_delta_hpa=-6.8, live_is_stale=False)
    )
    assert _format_foehn_compact(strong_stau) == "North Stau (South–North ΔP -6.8 hPa)"


def test_tactical_nogo_verdict_adaptive_compaction():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from freeride_brief.models import AspectCondition, BrunniLiveStatus, IntraDayWindow

    now = datetime(2026, 12, 28, 7, 30, tzinfo=ZoneInfo("Europe/Zurich"))
    aspects = [
        AspectCondition(aspect="N", solar_load="Low", wind_effect="Sheltered", surface_outlook="Cold / Preserved")
    ]
    brunni = BrunniLiveStatus(status_note="Open today", is_stale=False)

    # 1. NO-GO with both AM & PM unskiable (High wind-hold or Whiteout) -> omits Aspect Matrix, Brunni Ops, AM vs PM
    bad_wins = [
        IntraDayWindow(window_label="AM", elevation_m=2428, station_name="Stand", snow_cm=0.0, max_gust_kmh=75.0, visibility_class="Whiteout / In Cloud"),
        IntraDayWindow(window_label="PM", elevation_m=2428, station_name="Stand", snow_cm=0.0, max_gust_kmh=70.0, visibility_class="Whiteout / In Cloud"),
    ]
    snap_bad = FreerideSnapshot(
        mode="tactical",
        generated_at=now,
        is_evening_preview=False,
        brunni_live=brunni,
        analytics=AnalyticsSummary(aspect_conditions=aspects, intraday_windows=bad_wins),
    )
    v_nogo = TacticalVerdict(
        verdict="NO-GO",
        headline="Storm hold",
        executive_summary=["Too windy."],
        webcam_assessment="Whiteout.",
        intraday_plan="Abort.",
        terrain_and_touring_notes="Skip.",
        alpspass_recommendation="Stay home.",
    )
    bad_names = [f["name"] for f in build_discord_payload(snap_bad, v_nogo, TokenUsage())["embeds"][0]["fields"]]
    assert "Aspect Matrix (2428m · 35°)" not in bad_names
    assert "Brunni Ops" not in bad_names
    assert "AM vs. PM Window" not in bad_names

    # 2. NO-GO with PM clearing below High wind-hold & non-Whiteout -> keeps AM vs. PM Window
    clearing_wins = [
        IntraDayWindow(window_label="AM", elevation_m=2428, station_name="Stand", snow_cm=0.0, max_gust_kmh=75.0, visibility_class="Whiteout / In Cloud"),
        IntraDayWindow(window_label="PM", elevation_m=2428, station_name="Stand", snow_cm=0.0, max_gust_kmh=40.0, visibility_class="Flat Light / Variable"),
    ]
    snap_clear = snap_bad.model_copy(
        update={"analytics": AnalyticsSummary(aspect_conditions=aspects, intraday_windows=clearing_wins)}
    )
    clear_names = [f["name"] for f in build_discord_payload(snap_clear, v_nogo, TokenUsage())["embeds"][0]["fields"]]
    assert "Aspect Matrix (2428m · 35°)" not in clear_names
    assert "Brunni Ops" not in clear_names
    assert "AM vs. PM Window" in clear_names

    # 3. GO keeps all fields
    v_go = v_nogo.model_copy(update={"verdict": "GO"})
    go_names = [f["name"] for f in build_discord_payload(snap_bad, v_go, TokenUsage())["embeds"][0]["fields"]]
    assert "Aspect Matrix (2428m · 35°)" in go_names
    assert "Brunni Ops" in go_names
    assert "AM vs. PM Window" in go_names


def test_guide_report_note_strips_duplicate_prefix():
    from datetime import date, datetime
    from zoneinfo import ZoneInfo
    from freeride_brief.discord_notifier import _format_guide_report_note
    from freeride_brief.models import GuideFieldReport

    snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 28, 7, 30, tzinfo=ZoneInfo("Europe/Zurich")),
        guide_report=GuideFieldReport(
            source_name="engelberg.guide",
            title="Conditions Update",
            url="https://engelberg.guide/en/conditions/",
            report_date=date(2026, 12, 28),
            age_days=0,
            excerpt="Thin exits.",
        ),
    )
    verdict = TacticalVerdict(
        verdict="MARGINAL",
        headline="Thin base",
        executive_summary=["Summary."],
        webcam_assessment="Flat.",
        intraday_plan="Stay high.",
        terrain_and_touring_notes="Watch rocks.",
        alpspass_recommendation="Stay local.",
        field_report_summary="Engelberg.guide (Dec 28): Lower exits bare.",
    )
    note = _format_guide_report_note(snap, verdict)
    assert note == "**engelberg.guide (Dec 28, 0d ago):** Lower exits bare."


def test_storm_confidence_collapses_degenerate_ranges():
    from freeride_brief.discord_notifier import _format_storm_confidence
    from freeride_brief.models import ModelSpread, StormConfidence

    a = AnalyticsSummary(
        model_spread=ModelSpread(
            confidence="High",
            min_72h_cm=4.0,
            max_72h_cm=4.0,
            median_72h_cm=4.0,
            min_144h_cm=15.0,
            max_144h_cm=25.0,
            median_144h_cm=21.0,
        ),
        storm_confidence=StormConfidence(
            storm_signal="SIGNIFICANT",
            confidence_tier="MEDIUM",
            h72_p25_cm=4.0,
            h72_p50_cm=4.0,
            h72_p75_cm=4.0,
            d4_6_p25_cm=15.0,
            d4_6_p50_cm=21.0,
            d4_6_p75_cm=25.0,
            h144_p25_cm=15.0,
            h144_p50_cm=21.0,
            h144_p75_cm=25.0,
        ),
    )
    out = _format_storm_confidence(a)
    assert out is not None
    assert "`~4 cm`" in out
    assert "`4–4 cm`" not in out
    assert "`15–25 cm` (med `21 cm`)" in out


def test_strategic_top_pto_tags_prefix_strip_and_bluebird_dedupe():
    from freeride_brief.models import BluebirdCandidate

    snap = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 28, 8, 0, tzinfo=ZoneInfo("Europe/Zurich")),
        analytics=AnalyticsSummary(
            bluebird_candidates=[
                BluebirdCandidate(
                    date="2027-01-02",
                    prior_72h_snow_cm=30.0,
                    cloud_cover_pct=10.0,
                    sunshine_hours=7.0,
                    max_gust_kmh=20.0,
                    score=80.0,
                ),
                BluebirdCandidate(
                    date="2027-01-03",
                    prior_72h_snow_cm=25.0,
                    cloud_cover_pct=15.0,
                    sunshine_hours=6.0,
                    max_gust_kmh=18.0,
                    score=75.0,
                ),
            ]
        ),
    )
    verdict = StrategicVerdict(
        verdict="WATCH",
        headline="New Year window",
        executive_summary=["Summary."],
        alpspass_recommendation="Stay local.",
        best_pto_days=[
            PTODay(date="2026-12-30", confidence="High", rationale="Weekday (PTO): Deepest cold snow."),
            PTODay(date="2027-01-01", confidence="Medium", rationale="Swiss Holiday (No PTO needed): Fresh morning reset."),
            PTODay(date="2027-01-02", confidence="High", rationale="Weekend & Swiss Holiday (No PTO needed): Sunny post-storm lap."),
        ],
    )
    fields = {
        f["name"]: f["value"]
        for f in build_discord_payload(snap, verdict, TokenUsage())["embeds"][0]["fields"]
    }
    pto_val = fields["Top PTO Windows"]
    assert "• **Wed Dec 30 · PTO** (High): Deepest cold snow." in pto_val
    assert "• **Fri Jan 1 · Holiday** (Medium): Fresh morning reset." in pto_val
    assert "• **Sat Jan 2 · Wknd** (High): Sunny post-storm lap." in pto_val
    assert "No PTO needed" not in pto_val
    assert "Bluebird Candidates:** Sun Jan 3" in pto_val
    assert "Bluebird Candidates:** Sat Jan 2" not in pto_val


def test_strategic_foehn_status_drops_live_and_today_stau():
    from freeride_brief.models import FoehnStatus

    snap = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 28, 8, 0, tzinfo=ZoneInfo("Europe/Zurich")),
        analytics=AnalyticsSummary(
            foehn_status=FoehnStatus(
                regime="North Stau → South Föhn",
                live_delta_hpa=-7.5,
                live_stations="LUG-ALT",
                live_is_stale=False,
                forecast_min_delta_hpa=-8.2,
                forecast_peak_delta_hpa=11.9,
                stau_day="Mon Dec 28",
                peak_day="Fri Jan 1",
            )
        ),
    )
    verdict = StrategicVerdict(
        verdict="WATCH",
        headline="Föhn shift",
        executive_summary=["Summary."],
        alpspass_recommendation="Stay local.",
    )
    fields = {
        f["name"]: f["value"]
        for f in build_discord_payload(snap, verdict, TokenUsage())["embeds"][0]["fields"]
    }
    merged = fields["Base, SLF & Regime"]
    assert "Live LUG-ALT" not in merged
    assert "Mon Dec 28" not in merged
    assert "South Föhn peak `+11.9 hPa` (Fri Jan 1)" in merged
