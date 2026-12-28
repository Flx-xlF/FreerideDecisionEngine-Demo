"""Brunni-Bahnen live lift and daily status fetcher."""

import re
from datetime import date, datetime
from typing import Optional
from zoneinfo import ZoneInfo
import httpx

from freeride_brief.fetchers._http import get_with_retry
from bs4 import BeautifulSoup

from freeride_brief.models import BrunniLiveStatus

BRUNNI_LIVE_URL = "https://brunni.ch/en/Info/open-today"
ZURICH_TZ = ZoneInfo("Europe/Zurich")


def _parse_bool_mention(text: str, keywords: tuple[str, ...]) -> Optional[bool]:
    """Check if any keyword appears near an open/closed indicator."""
    lower = text.lower()
    for kw in keywords:
        idx = lower.find(kw)
        if idx == -1:
            continue
        snippet = lower[max(0, idx - 20) : min(len(lower), idx + len(kw) + 80)]
        if any(neg in snippet for neg in ("closed", "not operating", "out of service", "suspended")):
            return False
        if any(pos in snippet for pos in ("open", "operates", "operating", "in operation")):
            return True
    return None


def _parse_last_update(
    text: str,
    now_zurich: Optional[datetime] = None,
) -> tuple[Optional[str], Optional[date], Optional[bool]]:
    """Parse 'Last update: Thursday, 17. December 2026, Condition: 07:21 AM'."""
    if not text:
        return None, None, None
    date_match = re.search(r"(\d{1,2})\.\s*([A-Za-z]+)\s+(\d{4})", text)
    if not date_match:
        return None, None, None

    day_str, month_str, year_str = date_match.groups()
    parsed_date: Optional[date] = None
    for fmt in ("%d %B %Y", "%d %b %Y"):
        try:
            parsed_date = datetime.strptime(f"{day_str} {month_str} {year_str}", fmt).date()
            break
        except ValueError:
            continue
    if parsed_date is None:
        return None, None, None

    time_str: Optional[str] = None
    time_match = re.search(r"(\d{1,2}:\d{2}\s*(?:AM|PM)?)", text, re.I)
    if time_match:
        raw_time = re.sub(r"\s+", " ", time_match.group(1).strip().upper())
        for tfmt in ("%I:%M %p", "%H:%M"):
            try:
                parsed_time = datetime.strptime(raw_time, tfmt).time()
                time_str = parsed_time.strftime("%H:%M")
                break
            except ValueError:
                continue

    date_label = parsed_date.strftime("%b %-d") if hasattr(parsed_date, "strftime") else f"{parsed_date.month}/{parsed_date.day}"
    updated_at_text = f"{date_label}, {time_str}" if time_str else date_label

    ref_now = now_zurich or datetime.now(ZURICH_TZ)
    is_stale = parsed_date < ref_now.date()
    return updated_at_text, parsed_date, is_stale


def _extract_news_block(
    soup: BeautifulSoup,
    now_zurich: Optional[datetime] = None,
) -> tuple[Optional[str], Optional[str], Optional[date], Optional[bool]]:
    """Extract status note and Last update metadata from the News content-padding block."""
    def _clean(text: str) -> str:
        t = re.sub(r"\s+", " ", text).strip()
        t = re.sub(r"^(?:News\s+)+", "", t, flags=re.I).strip()
        if len(t) > 220:
            t = t[:217].rstrip() + "..."
        return t

    for block in soup.select("div.content-padding"):
        heading = block.find("h2", class_="title")
        if not heading or heading.get_text(strip=True).lower() != "news":
            continue

        status_note: Optional[str] = None
        last_update_raw: Optional[str] = None
        for div in block.find_all("div", recursive=False):
            txt = re.sub(r"\s+", " ", div.get_text(" ", strip=True)).strip()
            if not txt:
                continue
            if txt.lower().startswith("last update:"):
                last_update_raw = txt
            elif div.find("strong") and status_note is None:
                status_note = _clean(div.find("strong").get_text(" ", strip=True))
            elif status_note is None:
                status_note = _clean(txt)

        if status_note:
            updated_at_text, updated_date, is_stale = _parse_last_update(last_update_raw or "", now_zurich=now_zurich)
            return status_note, updated_at_text, updated_date, is_stale

    return None, None, None, None


def _extract_status_note(soup: BeautifulSoup) -> Optional[str]:
    """Extract the daily operational status note from Brunni's Open today page."""
    for el in soup(["nav", "header", "footer", "script", "style"]):
        el.decompose()
    root = soup.select_one("div.content-padding, div.col-content-1, div#content, main") or soup
    date_pattern = re.compile(
        r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),\s+\d{1,2}\s+\w+\s+\d{4}:",
        re.I,
    )

    def _clean(text: str) -> str:
        t = re.sub(r"\s+", " ", text).strip()
        t = re.sub(r"^(?:News\s+)+", "", t, flags=re.I).strip()
        if len(t) > 220:
            t = t[:217].rstrip() + "..."
        return t

    # Prefer leaf/shortest matching blocks so outer wrapper divs never win
    candidates: list[str] = []
    for tag in root.find_all(["strong", "p", "div"]):
        txt = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
        if date_pattern.search(txt) and len(txt) < 600:
            candidates.append(txt)
    if candidates:
        return _clean(min(candidates, key=len))

    # Fallback: look for cable car / chairlift status sentence
    fallback_candidates: list[str] = []
    for tag in root.find_all(["strong", "p", "div"]):
        txt = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
        if ("cable car" in txt.lower() or "chairlift" in txt.lower()) and len(txt) < 500:
            fallback_candidates.append(txt)
    if fallback_candidates:
        return _clean(min(fallback_candidates, key=len))
    return None


def fetch_brunni_live(
    timeout_s: float = 25.0,
    client: Optional[httpx.Client] = None,
    now_zurich: Optional[datetime] = None,
) -> tuple[Optional[BrunniLiveStatus], list[str]]:
    """Fetch Brunni-Bahnen daily operational status."""
    warnings: list[str] = []
    own_client = client is None
    if own_client:
        client = httpx.Client(
            timeout=timeout_s,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (compatible; FreerideBrief/0.1)"},
        )

    try:
        resp = get_with_retry(client, BRUNNI_LIVE_URL)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for el in soup(["nav", "header", "footer", "script", "style"]):
            el.decompose()
        status_note, updated_at_text, updated_date, is_stale = _extract_news_block(soup, now_zurich=now_zurich)
        if not status_note:
            status_note = _extract_status_note(soup)
        if not status_note:
            warnings.append("Brunni live status note not found on page.")
            return None, warnings

        ristis_open = _parse_bool_mention(status_note, ("cable car", "engelberg–ristis", "engelberg-ristis", "ristis"))
        chair_open = _parse_bool_mention(status_note, ("chairlift", "brunnihütte", "brunnihuette"))
        valley_open = _parse_bool_mention(status_note, ("valley", "talabfahrt", "descent"))

        parts: list[str] = []
        if ristis_open is True:
            parts.append("Ristis cable car open")
        elif ristis_open is False:
            parts.append("Ristis cable car closed")
        if chair_open is True:
            parts.append("Brunnihütte chair open")
        elif chair_open is False:
            parts.append("Brunnihütte chair closed")
        if valley_open is True:
            parts.append("Valley run open")
        elif valley_open is False:
            parts.append("Valley run closed")

        return (
            BrunniLiveStatus(
                status_note=status_note,
                updated_at_text=updated_at_text,
                updated_date=updated_date,
                is_stale=is_stale,
                ristis_cablecar_open=ristis_open,
                brunnihuette_chair_open=chair_open,
                valley_run_open=valley_open,
                open_lifts_summary=", ".join(parts) if parts else None,
            ),
            warnings,
        )
    except Exception as exc:
        warnings.append(f"Brunni live error: {exc}")
        return None, warnings
    finally:
        if own_client:
            client.close()
