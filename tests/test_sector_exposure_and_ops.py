"""Unit tests for Titlis Live-Ticker, Brunni live fetcher, SLF-gated sector exposure, and Discord payload."""

from datetime import datetime
from zoneinfo import ZoneInfo
import httpx

from freeride_brief.analytics import compute_sector_exposure
from freeride_brief.discord_notifier import build_discord_payload
from freeride_brief.fetchers.brunni_live import fetch_brunni_live
from freeride_brief.fetchers.titlis_live import fetch_titlis_live
from freeride_brief.models import (
    AnalyticsSummary,
    BrunniLiveStatus,
    FreerideSnapshot,
    LiftStatus,
    SLFAvalancheBulletin,
    SnowfallRollup,
    TacticalVerdict,
    TitlisLiveStatus,
    TokenUsage,
)


def _mock_client(html: str, status_code: int = 200) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text=html)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_titlis_fetch_skips_when_webcams_disabled():
    status, warnings = fetch_titlis_live(fetch_webcams=False, client=_mock_client("unused"))
    assert status is None
    assert warnings == []


def test_brunni_live_parsing_and_fallback():
    html = """
    <html><body>
      <div><strong>Wednesday, 16 December 2026: The cable car operates every 20 minutes from 8:20 am to 5:00 pm. The chairlift is open.</strong></div>
    </body></html>
    """
    status, warnings = fetch_brunni_live(client=_mock_client(html))
    assert status is not None
    assert status.ristis_cablecar_open is True
    assert status.brunnihuette_chair_open is True
    assert "cable car operates" in (status.status_note or "")

    # Graceful None fallback when missing
    status_missing, warn_missing = fetch_brunni_live(client=_mock_client("<html><body>No info</body></html>"))
    assert status_missing is None
    assert warn_missing


def test_sector_exposure_slf_gate_and_ticker_caution():
    # SLF >= 3 + heavy snow elevates Brunni and tags Big 5 lee bowls
    se_storm = compute_sector_exposure(
        slf_bulletin=SLFAvalancheBulletin(danger_rating=3, problems=["wind_slab"]),
        titlis_live=TitlisLiveStatus(live_ticker="Normalbetrieb."),
        brunni_live=BrunniLiveStatus(valley_run_open=True),
        wind_hold_risk="Low",
        foehn_status=None,
        stand_snow=SnowfallRollup(h24_cm=25.0),
        fz_range=(1000.0, 1400.0),
        snow_quality_flag="Dry / Cold Powder",
    )
    assert "SLF Caution" in se_storm.snow_preservation_line
    assert "Brunni: Brunnihütte → Ristis" in se_storm.sheltered_fallback_line
    assert "Brunni: Ristis → Valley Station" in se_storm.sheltered_fallback_line
    assert "(check lower snow/valley run)" not in se_storm.sheltered_fallback_line
    assert se_storm.ops_caution_line is not None
    assert "SLF Level 3" in se_storm.ops_caution_line

    # Titlis Live-Ticker mentioning wind delay triggers ops_caution_line even if lift map says Open
    se_ticker = compute_sector_exposure(
        slf_bulletin=SLFAvalancheBulletin(danger_rating=2, problems=[]),
        titlis_live=TitlisLiveStatus(
            live_ticker="Donnerstag: Wegen Wind verspätete Öffnung am Rotair.",
            lifts=[LiftStatus(name="Rotair", status="Open", is_critical=True)],
        ),
        brunni_live=BrunniLiveStatus(valley_run_open=False),
        wind_hold_risk="Low",
        foehn_status=None,
        stand_snow=SnowfallRollup(h24_cm=5.0),
        fz_range=(1200.0, 1500.0),
        snow_quality_flag="Dry / Cold Powder",
    )
    assert se_ticker.ops_caution_line is not None
    assert "Titlis Live-Ticker" in se_ticker.ops_caution_line
    assert "(check lower snow/valley run)" in se_ticker.sheltered_fallback_line


def test_tactical_discord_payload_includes_sector_exposure_and_ops():
    now = datetime(2026, 12, 17, 7, 15, tzinfo=ZoneInfo("Europe/Zurich"))
    se = compute_sector_exposure(
        slf_bulletin=SLFAvalancheBulletin(danger_rating=3, problems=["wind_slab"]),
        titlis_live=TitlisLiveStatus(live_ticker="Vorschau für Donnerstag: Erste Bergfahrt 08.30 Uhr."),
        brunni_live=BrunniLiveStatus(status_note="Cable car operates every 20 min. Chairlift is open."),
        wind_hold_risk="Moderate",
        foehn_status=None,
        stand_snow=SnowfallRollup(h24_cm=22.0),
        fz_range=(1100.0, 1400.0),
        snow_quality_flag="Dry / Cold Powder",
    )
    snapshot = FreerideSnapshot(
        mode="tactical",
        generated_at=now,
        titlis_live=TitlisLiveStatus(live_ticker="Vorschau für Donnerstag: Erste Bergfahrt 08.30 Uhr."),
        brunni_live=BrunniLiveStatus(status_note="Cable car operates every 20 min. Chairlift is open."),
        analytics=AnalyticsSummary(sector_exposure=se),
    )
    verdict = TacticalVerdict(
        verdict="MARGINAL",
        headline="Stormy, SLF 3 — stick to sheltered Brunni & Trübsee trees.",
        executive_summary=["SLF 3 wind slab.", "Brunni open."],
        webcam_assessment="Flat light.",
        intraday_plan="AM sheltered trees.",
        terrain_and_touring_notes="Avoid steep lee bowls.",
        alpspass_recommendation="Stay in Engelberg.",
    )
    payload = build_discord_payload(snapshot, verdict, TokenUsage())
    embed = payload["embeds"][0]
    field_map = {f["name"]: f["value"] for f in embed["fields"]}

    assert not any(k.startswith("Sector Exposure") for k in field_map)

    assert "Brunni Ops" in field_map
    assert "Brunni" in field_map["Brunni Ops"]
    assert "• **Titlis:**" not in field_map["Brunni Ops"]

    assert "[Brunni Live](https://brunni.ch/en/Info/open-today)" in field_map["Quick Links"]

    total_chars = len(embed.get("title", "")) + len(embed.get("description", "")) + sum(
        len(f["name"]) + len(f["value"]) for f in embed["fields"]
    )
    assert total_chars <= 5800


def test_brunni_strips_nav_and_titlis_ops_always_present():
    from bs4 import BeautifulSoup
    from freeride_brief.fetchers.brunni_live import _extract_status_note
    from freeride_brief.discord_notifier import _format_titlis_and_brunni_ops
    from freeride_brief.models import FreerideSnapshot, AnalyticsSummary, BrunniLiveStatus

    html = """
    <html><body>
      <header><nav>menu DE Open today Webcam / Weather cable car</nav></header>
      <main><p>Tuesday, 17 February 2026: Cable car Engelberg–Ristis open.</p></main>
    </body></html>
    """
    note = _extract_status_note(BeautifulSoup(html, "html.parser"))
    assert note is not None
    assert "menu DE" not in note
    assert "Cable car Engelberg" in note

    snap = FreerideSnapshot(
        mode="tactical",
        generated_at="2026-02-17T06:00:00Z",
        analytics=AnalyticsSummary(),
        titlis_live=None,
        brunni_live=BrunniLiveStatus(status_note=note),
    )
    ops = _format_titlis_and_brunni_ops(snap)
    assert ops is not None
    assert "Titlis" not in ops
    assert "• **Brunni:**" in ops


def test_brunni_strips_wrapped_nav_and_returns_clean_ops():
    from bs4 import BeautifulSoup
    from freeride_brief.fetchers.brunni_live import _extract_status_note

    html = """
    <html><body>
      <div class="wrap-body">
        <div class="nav"><ul><li>menu</li><li>DE</li><li>Open today</li><li>Webcam / Weather</li><li>Tickets</li><li>Arrival / timetable</li><li>Shop</li><li>Open today</li></ul></div>
        <div id="content">
          <div class="content-padding">
            <div>News</div>
            <div>The cable car operates every 20 minutes from 8:20 am to 5:00 pm. The chairlift is running.</div>
            <div>Last update: Thursday, 17. December 2026, Condition: 07:21 AM</div>
          </div>
        </div>
      </div>
    </body></html>
    """
    soup = BeautifulSoup(html, "html.parser")
    note = _extract_status_note(soup)
    assert note is not None
    assert "menu" not in note.lower()
    assert "webcam" not in note.lower()
    assert "The cable car operates every 20 minutes" in note
