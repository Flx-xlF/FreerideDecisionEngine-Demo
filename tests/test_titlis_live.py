"""Tests for Roundshot-only Titlis webcam fetcher, link-only Discord ops, and synthesizer."""

import io
from datetime import datetime
from types import SimpleNamespace

import httpx
from PIL import Image

from freeride_brief.config import Settings
from freeride_brief.discord_notifier import _format_quick_links, _format_titlis_and_brunni_ops
from freeride_brief.fetchers.titlis_live import TITLIS_LIVE_URL, fetch_titlis_live
from freeride_brief.models import (
    AnalyticsSummary,
    FreerideSnapshot,
    SnowfallRollup,
    TacticalVerdict,
    TitlisLiveStatus,
)
from freeride_brief.synthesizer import synthesize_brief


def _tiny_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), color=(200, 210, 220)).save(buf, format="JPEG")
    return buf.getvalue()


def test_fetch_titlis_live_false_makes_zero_http_calls():
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(500)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        status, warnings = fetch_titlis_live(fetch_webcams=False, client=client)

    assert status is None
    assert warnings == []
    assert seen_urls == []


def test_fetch_titlis_live_fetches_only_roundshot_webcams():
    jpg = _tiny_jpeg()
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_urls.append(url)
        if "roundshot.com" in url:
            return httpx.Response(200, content=jpg)
        return httpx.Response(500)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        status, warnings = fetch_titlis_live(fetch_webcams=True, client=client)

    assert status is not None
    assert status.source_url == TITLIS_LIVE_URL
    assert TITLIS_LIVE_URL == "https://www.titlis.ch/en/live"
    assert status.lifts == []
    assert status.live_ticker is None
    assert len(status.webcams) == 3
    assert all("titlis.ch" not in u and "infosnow.ch" not in u for u in seen_urls)
    assert warnings == []


def test_discord_ops_formatting_and_quick_links():
    snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 21, 7, 30),
        titlis_live=None,
        analytics=AnalyticsSummary(
            truebsee_snow=SnowfallRollup(location_name="Trübsee", elevation_m=1800),
            stand_snow=SnowfallRollup(location_name="Stand", elevation_m=2428),
        ),
    )
    ops = _format_titlis_and_brunni_ops(snap)
    assert ops is None

    links = _format_quick_links()
    assert "[Titlis Live](https://www.titlis.ch/en/live)" in links
    assert "[Webcams](https://titlis.roundshot.com/)" in links
    assert "infosnow.ch" not in links


def test_synthesizer_excludes_warnings_from_gemini_payload(monkeypatch):
    captured_contents: list = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            captured_contents.extend(contents)
            verdict = TacticalVerdict(
                verdict="MARGINAL",
                headline="Test headline",
                executive_summary=["Summary line."],
                webcam_assessment="Check cams.",
                intraday_plan="Ski AM.",
                terrain_and_touring_notes="Watch wind.",
                alpspass_recommendation="Stay local.",
            )
            return SimpleNamespace(
                text=verdict.model_dump_json(),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=10, candidates_token_count=10, total_token_count=20
                ),
                model_version="gemini-helium",
            )

    class FakeClient:
        def __init__(self, *args, **kwargs):
            self.models = FakeModels()

    monkeypatch.setattr("freeride_brief.synthesizer.genai.Client", FakeClient)

    snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 21, 7, 30),
        warnings=["SECRET_SCRAPE_WARNING_12345"],
        analytics=AnalyticsSummary(
            truebsee_snow=SnowfallRollup(location_name="Trübsee", elevation_m=1800),
            stand_snow=SnowfallRollup(location_name="Stand", elevation_m=2428),
        ),
    )
    settings = Settings(gemini_api_key="test-key", gemini_model_cascade="gemini-helium")
    synthesize_brief(snap, settings)
    assert captured_contents
    assert "SECRET_SCRAPE_WARNING_12345" not in captured_contents[0]



def _make_valid_jpeg_bytes() -> bytes:
    from io import BytesIO
    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (64, 48), color=(100, 150, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def test_titlis_live_retries_roundshot_disconnect(monkeypatch):
    import httpx
    from freeride_brief.fetchers.titlis_live import fetch_titlis_live

    jpeg_bytes = _make_valid_jpeg_bytes()
    jochpass_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal jochpass_attempts
        url = str(request.url)
        if "titlis.ch" in url:
            return httpx.Response(200, text="<html><body></body></html>")
        if "/2065/" in url:
            jochpass_attempts += 1
            if jochpass_attempts == 1:
                raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return httpx.Response(200, content=jpeg_bytes, headers={"content-type": "image/jpeg"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    live, warnings = fetch_titlis_live(client=client)
    assert live is not None
    assert len(live.webcams) == 3
    assert warnings == []
    assert jochpass_attempts == 2


def test_titlis_live_logs_webcam_decode_failure():
    import httpx
    from freeride_brief.fetchers.titlis_live import fetch_titlis_live

    jpeg_bytes = _make_valid_jpeg_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "titlis.ch" in url:
            return httpx.Response(200, text="<html><body></body></html>")
        if "/2065/" in url:
            return httpx.Response(
                200,
                content=b"<html>maintenance</html>",
                headers={"content-type": "text/html"},
            )
        return httpx.Response(200, content=jpeg_bytes, headers={"content-type": "image/jpeg"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    live, warnings = fetch_titlis_live(client=client)
    assert live is not None
    assert len(live.webcams) == 2
    assert any(
        "Webcam image decode failed" in w and "Jochpass" in w and "content-type=text/html" in w
        for w in warnings
    )
