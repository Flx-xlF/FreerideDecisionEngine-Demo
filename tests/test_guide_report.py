from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx

from freeride_brief.analytics import _evaluate_guide_report_weather_reset, compute_analytics
from freeride_brief.discord_notifier import build_discord_payload
from freeride_brief.fetchers.guide_report import (
    GUIDE_CONDITIONS_URL,
    MAX_EXCERPT_CHARS,
    fetch_guide_report,
    fetch_guide_report_for_date,
    parse_guide_feed_for_date,
    parse_guide_feed_xml,
)
from freeride_brief.models import (
    FreerideSnapshot,
    GuideFieldReport,
    HourlyForecast,
    IMISStationReading,
    TacticalVerdict,
    TokenUsage,
)

ZURICH_TZ = ZoneInfo("Europe/Zurich")


def _sample_feed_xml(pub_date: str, obs_date_str: str = "December 15, 2026", body_repeat: int = 1) -> str:
    body_text = (
        f"Engelberg · Titlis · {obs_date_str} "
        "Above 1800 m there is plenty of snow, but lower forest exits on Laub and Sulz have thin cover and rocks. "
        "Galtiberg has open crevasses on the upper glacier."
    )
    if body_repeat > 1:
        body_text = " ".join([body_text] * body_repeat)

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">
  <channel>
    <item>
      <title>Titlis Winter ascent – Christmas 1866</title>
      <link>https://engelberg.guide/en/mountain-knowledge/titlis-1866/</link>
      <pubDate>Wed, 16 Dec 2026 07:00:00 +0000</pubDate>
      <content:encoded><![CDATA[<p>Historical story.</p>]]></content:encoded>
    </item>
    <item>
      <title>Engelberg after the westerly wind</title>
      <link>https://engelberg.guide/en/current-conditions/engelberg-after-the-west-wind/</link>
      <pubDate>{pub_date}</pubDate>
      <content:encoded><![CDATA[
        <style>.steinberg-update p {{ color: red; }}</style>
        <script>console.log("nav");</script>
        <p>{body_text}</p>
      ]]></content:encoded>
    </item>
  </channel>
</rss>"""


def test_parse_guide_feed_extracts_clean_report_and_caps_excerpt() -> None:
    now = datetime(2026, 12, 17, 10, 0, tzinfo=ZURICH_TZ)
    xml = _sample_feed_xml("Tue, 15 Dec 2026 20:17:16 +0000", "December 15, 2026", body_repeat=25)
    report = parse_guide_feed_xml(xml, mode="tactical", now_zurich=now)

    assert report is not None
    assert report.source_name == "engelberg.guide"
    assert report.title == "Engelberg after the westerly wind"
    assert report.url == "https://engelberg.guide/en/current-conditions/engelberg-after-the-west-wind/"
    assert report.report_date == date(2026, 12, 15)
    assert report.age_days == 2
    assert "color: red" not in report.excerpt
    assert "console.log" not in report.excerpt
    assert len(report.excerpt) <= MAX_EXCERPT_CHARS + 1


def test_freshness_ttl_gates_tactical_and_strategic() -> None:
    xml = _sample_feed_xml("Tue, 15 Dec 2026 20:17:16 +0000", "December 15, 2026")

    # age_days = 4 -> passes both
    now_4d = datetime(2026, 12, 19, 10, 0, tzinfo=ZURICH_TZ)
    assert parse_guide_feed_xml(xml, mode="tactical", now_zurich=now_4d) is not None
    assert parse_guide_feed_xml(xml, mode="strategic", now_zurich=now_4d) is not None

    # age_days = 6 -> dropped in tactical, passes in strategic
    now_6d = datetime(2026, 12, 21, 10, 0, tzinfo=ZURICH_TZ)
    assert parse_guide_feed_xml(xml, mode="tactical", now_zurich=now_6d) is None
    assert parse_guide_feed_xml(xml, mode="strategic", now_zurich=now_6d) is not None

    # age_days = 8 -> dropped in both
    now_8d = datetime(2026, 12, 23, 10, 0, tzinfo=ZURICH_TZ)
    assert parse_guide_feed_xml(xml, mode="tactical", now_zurich=now_8d) is None
    assert parse_guide_feed_xml(xml, mode="strategic", now_zurich=now_8d) is None


def test_weather_reset_detected_after_15cm_snowfall() -> None:
    now = datetime(2026, 12, 17, 10, 0, tzinfo=ZURICH_TZ)
    report = GuideFieldReport(
        title="Engelberg after the westerly wind",
        url="https://engelberg.guide/en/current-conditions/engelberg-after-the-west-wind/",
        report_date=date(2026, 12, 15),
        age_days=2,
        excerpt="Thin lower exits.",
    )
    hourly = HourlyForecast(
        time=[
            "2026-12-15T18:00:00+01:00",
            "2026-12-16T06:00:00+01:00",
            "2026-12-16T12:00:00+01:00",
        ],
        snowfall=[10.0, 10.0, 8.0],
        freezing_level_height=[1500.0, 1400.0, 1300.0],
        precipitation=[5.0, 5.0, 4.0],
    )
    _evaluate_guide_report_weather_reset(report, now=now, stand_memory_hourly=hourly, imis_stations=None)

    assert report.post_report_weather_reset is True
    assert report.weather_reset_reason == "pre-storm — surface changed"


def test_http_failure_degrades_gracefully() -> None:
    def _raise_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out")

    transport = httpx.MockTransport(_raise_error)
    with httpx.Client(transport=transport) as client:
        report, warnings = fetch_guide_report(mode="tactical", client=client)

    assert report is None
    assert len(warnings) == 1
    assert "engelberg.guide fetch failed" in warnings[0]


def test_read_only_invariant_never_alters_verdict_or_gates() -> None:
    now = datetime(2026, 12, 17, 10, 0, tzinfo=ZURICH_TZ)
    base_analytics = compute_analytics(mode="tactical", forecasts={}, now=now)
    report = GuideFieldReport(
        title="Engelberg after the westerly wind",
        url="https://engelberg.guide/en/current-conditions/engelberg-after-the-west-wind/",
        report_date=date(2026, 12, 15),
        age_days=2,
        excerpt="Epic powder everywhere, totally safe!",
    )
    with_report_analytics = compute_analytics(mode="tactical", forecasts={}, now=now, guide_report=report)

    assert base_analytics == with_report_analytics


def test_discord_payload_attribution_quick_links_and_budget() -> None:
    now = datetime(2026, 12, 17, 10, 0, tzinfo=ZURICH_TZ)
    report = GuideFieldReport(
        title="Engelberg after the westerly wind",
        url="https://engelberg.guide/en/current-conditions/engelberg-after-the-west-wind/",
        report_date=date(2026, 12, 15),
        age_days=2,
        excerpt="Thin lower exits.",
        post_report_weather_reset=True,
        weather_reset_reason="pre-storm — surface changed",
    )
    snapshot = FreerideSnapshot(mode="tactical", generated_at=now, guide_report=report)
    verdict = TacticalVerdict(
        verdict="MARGINAL",
        headline="Wind-affected upper slopes",
        executive_summary=["Wind-loaded ridges above 2200 m."],
        webcam_assessment="Broken clouds.",
        intraday_plan="Morning window.",
        terrain_and_touring_notes="Stick to sheltered trees.",
        alpspass_recommendation="Stay in Engelberg.",
        field_report_summary="Open crevasses on Galtiberg; thin rocky exits below 1400 m.",
    )
    payload = build_discord_payload(snapshot, verdict, TokenUsage(model="gemini-2.5-flash", total_tokens=100))
    embed = payload["embeds"][0]
    fields_by_name = {f["name"]: f["value"] for f in embed["fields"]}

    assert "Local Field Report" in fields_by_name
    assert "**engelberg.guide (Dec 15, 2d ago · pre-storm):**" in fields_by_name["Local Field Report"]
    assert f"[Guide Report]({report.url})" in fields_by_name["Quick Links"]

    total_chars = len(embed.get("title", "")) + len(embed.get("description", "")) + sum(
        len(f["name"]) + len(f["value"]) for f in embed["fields"]
    )
    assert total_chars <= 5800

    # When guide_report is None, omit Local Field Report and use fallback Quick Link
    snapshot_none = FreerideSnapshot(mode="tactical", generated_at=now, guide_report=None)
    payload_none = build_discord_payload(snapshot_none, verdict, TokenUsage(model="gemini-2.5-flash", total_tokens=100))
    fields_none = {f["name"]: f["value"] for f in payload_none["embeds"][0]["fields"]}
    assert "Local Field Report" not in fields_none
    assert f"[Guide Report]({GUIDE_CONDITIONS_URL})" in fields_none["Quick Links"]


def test_clean_html_preserves_section_and_line_breaks():
    from freeride_brief.fetchers.guide_report import _clean_html_to_text

    html = """
    <h2>Steinberg</h2>
    <p>Good cover on upper glacier.</p>
    <br/><br/><br/>
    <h2>Galtiberg</h2>
    <ul>
      <li>Open crevasses on upper glacier</li>
      <li>Thin forest exit</li>
    </ul>
    """
    cleaned = _clean_html_to_text(html)
    assert "Steinberg" in cleaned
    assert "Good cover on upper glacier." in cleaned
    assert "Steinberg\n" in cleaned
    assert "Galtiberg\n" in cleaned
    assert "Open crevasses on upper glacier" in cleaned
    assert "Thin forest exit" in cleaned
    assert "\n\n\n" not in cleaned


def _multi_item_feed_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">
  <channel>
    <item>
      <title>History article</title>
      <link>https://engelberg.guide/en/mountain-knowledge/history/</link>
      <pubDate>Sun, 20 Dec 2026 07:00:00 +0000</pubDate>
      <content:encoded><![CDATA[<p>December 20, 2026 historical note.</p>]]></content:encoded>
    </item>
    <item>
      <title>Sunday Storm Report</title>
      <link>https://engelberg.guide/en/current-conditions/sunday-storm/</link>
      <pubDate>Sun, 20 Dec 2026 18:00:00 +0000</pubDate>
      <content:encoded><![CDATA[<p>December 20, 2026 — Deep snow above 2000m, strong wind.</p>]]></content:encoded>
    </item>
    <item>
      <title>Friday Bluebird</title>
      <link>https://engelberg.guide/en/current-conditions/friday-bluebird/</link>
      <pubDate>Fri, 18 Dec 2026 17:00:00 +0000</pubDate>
      <content:encoded><![CDATA[<p>Clear skies and chalky turns on Laub.</p>]]></content:encoded>
    </item>
  </channel>
</rss>"""


def test_parse_guide_feed_for_date_matches_older_item_and_pubdate_fallback() -> None:
    xml = _multi_item_feed_xml()

    # Exact match on second item (older than Sunday) using pubDate fallback
    friday_report = parse_guide_feed_for_date(xml, date(2026, 12, 18))
    assert friday_report is not None
    assert friday_report.title == "Friday Bluebird"
    assert friday_report.report_date == date(2026, 12, 18)
    assert friday_report.age_days == 0
    assert "chalky turns" in friday_report.excerpt

    # Match on Sunday item via observation date
    sunday_report = parse_guide_feed_for_date(xml, date(2026, 12, 20))
    assert sunday_report is not None
    assert sunday_report.title == "Sunday Storm Report"
    assert sunday_report.age_days == 0

    # No match returns None
    assert parse_guide_feed_for_date(xml, date(2026, 12, 19)) is None


def test_parse_guide_feed_for_date_uses_4000_char_default_cap() -> None:
    long_text = " ".join(["Fresh cold powder above 1800m."] * 200)
    xml = _sample_feed_xml("Tue, 15 Dec 2026 20:17:16 +0000", "December 15, 2026", body_repeat=40)
    report = parse_guide_feed_for_date(xml, date(2026, 12, 15))
    assert report is not None
    assert len(report.excerpt) > MAX_EXCERPT_CHARS
    assert len(report.excerpt) <= 4001
    assert long_text  # keep intent clear


def test_fetch_guide_report_for_date_success_and_error() -> None:
    xml = _multi_item_feed_xml()
    ok_transport = httpx.MockTransport(lambda req: httpx.Response(200, text=xml))
    with httpx.Client(transport=ok_transport) as client:
        report, warnings = fetch_guide_report_for_date(date(2026, 12, 18), client=client)
    assert report is not None
    assert report.title == "Friday Bluebird"
    assert warnings == []

    def _fail(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network down")

    with httpx.Client(transport=httpx.MockTransport(_fail)) as client:
        report_err, warnings_err = fetch_guide_report_for_date(date(2026, 12, 18), client=client)
    assert report_err is None
    assert len(warnings_err) == 1
    assert "engelberg.guide date fetch failed" in warnings_err[0]
