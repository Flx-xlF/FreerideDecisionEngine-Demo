"""Shared HTTP GET retry helper for transient network and upstream 5xx errors."""

from __future__ import annotations

import time
from typing import Any

import httpx

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    httpx.TimeoutException,
    httpx.RemoteProtocolError,
    httpx.ConnectError,
    httpx.ReadError,
    httpx.WriteError,
)
DEFAULT_RETRY_DELAYS_S: tuple[float, ...] = (1.0, 2.5)


def get_with_retry(
    client: httpx.Client,
    url: str,
    *,
    max_retries: int = 2,
    retry_delays_s: tuple[float, ...] = DEFAULT_RETRY_DELAYS_S,
    **kwargs: Any,
) -> httpx.Response:
    """Execute client.get() with bounded retries on timeouts, disconnects, and 5xx/429."""
    for attempt in range(max_retries + 1):
        try:
            resp = client.get(url, **kwargs)
        except RETRYABLE_EXCEPTIONS:
            if attempt >= max_retries:
                raise
            delay = retry_delays_s[min(attempt, len(retry_delays_s) - 1)]
            time.sleep(delay)
            continue

        if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
            resp.close()
            delay = retry_delays_s[min(attempt, len(retry_delays_s) - 1)]
            time.sleep(delay)
            continue

        return resp

    raise RuntimeError("Unreachable retry loop exit")
