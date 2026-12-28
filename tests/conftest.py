"""Shared pytest fixtures."""

import pytest


@pytest.fixture(autouse=True)
def _no_http_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("freeride_brief.fetchers._http.time.sleep", lambda _s: None)
