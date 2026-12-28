from datetime import date, datetime
from zoneinfo import ZoneInfo

import httpx

from freeride_brief.discord_notifier import _format_titlis_and_brunni_ops
from freeride_brief.fetchers.brunni_live import fetch_brunni_live
from freeride_brief.models import AnalyticsSummary, BrunniLiveStatus, FreerideSnapshot

ZURICH_TZ = ZoneInfo("Europe/Zurich")


def _mock_client(html: str) -> httpx.Client:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=html))
    return httpx.Client(transport=transport)


def test_brunni_news_same_day_not_stale():
    html = """
    <div class="content-padding">
      <h2 class="title">News</h2>
      <div><strong>Thursday, 17 December 2026: Cable car open every 20 minutes.</strong></div>
      <div>Last update: Thursday, 17. December 2026, Condition: 07:21 AM</div>
    </div>
    """
    now_zurich = datetime(2026, 12, 17, 9, 0, tzinfo=ZURICH_TZ)
    with _mock_client(html) as client:
        status, warnings = fetch_brunni_live(client=client, now_zurich=now_zurich)

    assert not warnings
    assert status is not None
    assert status.status_note == "Thursday, 17 December 2026: Cable car open every 20 minutes."
    assert status.updated_at_text == "Dec 17, 07:21"
    assert status.updated_date == date(2026, 12, 17)
    assert status.is_stale is False

    snap = FreerideSnapshot(
        mode="tactical",
        generated_at=now_zurich,
        analytics=AnalyticsSummary(),
        brunni_live=status,
    )
    ops = _format_titlis_and_brunni_ops(snap)
    assert ops is not None
    assert "• **Brunni:** Cable car open every 20 minutes. *(upd Dec 17, 07:21)*" in ops


def test_brunni_news_previous_day_marked_stale():
    html = """
    <div class="content-padding">
      <h2 class="title">News</h2>
      <div><strong>Wednesday, 16 December 2026: Chairlift closed due to wind.</strong></div>
      <div>Last update: Wednesday, 16. December 2026, Condition: 07:21 AM</div>
    </div>
    """
    now_zurich = datetime(2026, 12, 17, 4, 45, tzinfo=ZURICH_TZ)
    with _mock_client(html) as client:
        status, warnings = fetch_brunni_live(client=client, now_zurich=now_zurich)

    assert not warnings
    assert status is not None
    assert status.updated_at_text == "Dec 16, 07:21"
    assert status.updated_date == date(2026, 12, 16)
    assert status.is_stale is True

    snap = FreerideSnapshot(
        mode="tactical",
        generated_at=now_zurich,
        analytics=AnalyticsSummary(),
        brunni_live=status,
    )
    ops = _format_titlis_and_brunni_ops(snap)
    assert ops is None


def test_brunni_news_missing_last_update_degrades_gracefully():
    html = """
    <div class="content-padding">
      <h2 class="title">News</h2>
      <div><strong>Thursday, 17 December 2026: Cable car open.</strong></div>
    </div>
    """
    now_zurich = datetime(2026, 12, 17, 9, 0, tzinfo=ZURICH_TZ)
    with _mock_client(html) as client:
        status, warnings = fetch_brunni_live(client=client, now_zurich=now_zurich)

    assert not warnings
    assert status is not None
    assert status.status_note == "Thursday, 17 December 2026: Cable car open."
    assert status.updated_at_text is None
    assert status.updated_date is None
    assert status.is_stale is None
