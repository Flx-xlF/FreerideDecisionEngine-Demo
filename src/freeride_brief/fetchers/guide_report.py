from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from html import unescape
from typing import Optional
from zoneinfo import ZoneInfo

import httpx

from freeride_brief.fetchers._http import get_with_retry

from freeride_brief.models import GuideFieldReport

ZURICH_TZ = ZoneInfo("Europe/Zurich")
GUIDE_FEED_URL = "https://engelberg.guide/en/feed/"
GUIDE_CONDITIONS_URL = "https://engelberg.guide/en/conditions/"
MAX_EXCERPT_CHARS = 1800

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
}

_DATE_PATTERNS = [
    # e.g. "December 15, 2026" or "Dec 15, 2026"
    re.compile(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2}),\s+(\d{4})\b"
    ),
]


def _clean_html_to_text(raw_html: str) -> str:
    """Strip style/script blocks and HTML tags, preserving block-level line breaks."""
    cleaned = re.sub(r"<style[^>]*>.*?</style>", " ", raw_html, flags=re.S | re.I)
    cleaned = re.sub(r"<script[^>]*>.*?</script>", " ", cleaned, flags=re.S | re.I)
    cleaned = re.sub(
        r"<br\s*/?>|</?(?:p|div|h[1-6]|li|ul|ol|blockquote|section|article|header|footer|tr|hr)[^>]*>",
        "\n",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    cleaned = unescape(cleaned)
    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in cleaned.splitlines()]
    lines = [
        line
        for line in lines
        if "whatsapp groups" not in line.lower() and "meteo morris" not in line.lower()
    ]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _truncate_excerpt(plain_text: str, max_chars: int = MAX_EXCERPT_CHARS) -> str:
    """Truncate excerpt cleanly on a line, sentence, or word boundary."""
    if len(plain_text) <= max_chars:
        return plain_text.strip()
    head = plain_text[:max_chars].rstrip()
    last_nl = head.rfind("\n")
    if last_nl >= max_chars // 2:
        return head[:last_nl].rstrip() + "\n…"
    last_period = head.rfind(". ")
    if last_period >= max_chars // 2:
        return head[: last_period + 1].rstrip() + " …"
    return head.rsplit(" ", 1)[0].rstrip(" ,;:") + "…"


def _parse_observation_date(title: str, text_head: str) -> Optional[date]:
    """Extract an explicit English observation date from title or leading article text."""
    for candidate in (title, text_head[:400]):
        for pattern in _DATE_PATTERNS:
            match = pattern.search(candidate)
            if not match:
                continue
            date_str = f"{match.group(1)} {match.group(2)}, {match.group(3)}"
            for fmt in ("%B %d, %Y", "%b %d, %Y"):
                try:
                    return datetime.strptime(date_str, fmt).date()
                except ValueError:
                    continue
    return None


def _parse_pub_date_zurich(pub_date_str: Optional[str]) -> Optional[date]:
    if not pub_date_str:
        return None
    try:
        dt = parsedate_to_datetime(pub_date_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ZoneInfo("UTC"))
        return dt.astimezone(ZURICH_TZ).date()
    except (TypeError, ValueError):
        return None


def parse_guide_feed_xml(
    xml_text: str,
    mode: str,
    now_zurich: Optional[datetime] = None,
) -> Optional[GuideFieldReport]:
    """Parse engelberg.guide RSS XML and return the latest fresh current-conditions report."""
    now_dt = now_zurich.astimezone(ZURICH_TZ) if now_zurich else datetime.now(ZURICH_TZ)
    today_zurich = now_dt.date()
    max_age_days = 5 if mode == "tactical" else 7

    root = ET.fromstring(xml_text)
    ns = {"content": "http://purl.org/rss/1.0/modules/content/"}

    for item in root.findall("./channel/item"):
        link = (item.findtext("link") or "").strip()
        if "/en/current-conditions/" not in link:
            continue

        title = unescape((item.findtext("title") or "").strip())
        if not title or not link:
            continue

        raw_content = (
            item.findtext("content:encoded", namespaces=ns)
            or item.findtext("description")
            or ""
        )
        plain_text = _clean_html_to_text(raw_content)

        report_date = _parse_observation_date(title, plain_text) or _parse_pub_date_zurich(
            item.findtext("pubDate")
        )
        if report_date is None:
            continue

        age_days = (today_zurich - report_date).days
        if age_days < 0 or age_days > max_age_days:
            return None

        excerpt = _truncate_excerpt(plain_text, MAX_EXCERPT_CHARS)

        return GuideFieldReport(
            source_name="engelberg.guide",
            title=title,
            url=link,
            report_date=report_date,
            age_days=age_days,
            excerpt=excerpt,
        )

    return None


def fetch_guide_report(
    mode: str,
    now_zurich: Optional[datetime] = None,
    client: Optional[httpx.Client] = None,
    timeout_s: float = 25.0,
) -> tuple[Optional[GuideFieldReport], list[str]]:
    """Fetch the latest engelberg.guide current-conditions report, gated by freshness TTL."""
    try:
        if client is not None:
            resp = get_with_retry(
                client, GUIDE_FEED_URL, headers=_HEADERS, timeout=timeout_s, follow_redirects=True
            )
            resp.raise_for_status()
            xml_text = resp.text
        else:
            with httpx.Client(headers=_HEADERS, timeout=timeout_s, follow_redirects=True) as own_client:
                resp = get_with_retry(own_client, GUIDE_FEED_URL, timeout=timeout_s)
                resp.raise_for_status()
                xml_text = resp.text

        report = parse_guide_feed_xml(xml_text, mode=mode, now_zurich=now_zurich)
        return report, []
    except Exception as exc:
        return None, [f"engelberg.guide fetch failed ({type(exc).__name__}: {exc})"]


def parse_guide_feed_for_date(
    xml_text: str,
    target_date: date,
    max_chars: int = 4000,
) -> Optional[GuideFieldReport]:
    """Parse engelberg.guide RSS XML and return the current-conditions report matching target_date."""
    root = ET.fromstring(xml_text)
    ns = {"content": "http://purl.org/rss/1.0/modules/content/"}

    for item in root.findall("./channel/item"):
        link = (item.findtext("link") or "").strip()
        if "/en/current-conditions/" not in link:
            continue

        title = unescape((item.findtext("title") or "").strip())
        if not title or not link:
            continue

        raw_content = (
            item.findtext("content:encoded", namespaces=ns)
            or item.findtext("description")
            or ""
        )
        plain_text = _clean_html_to_text(raw_content)

        report_date = _parse_observation_date(title, plain_text) or _parse_pub_date_zurich(
            item.findtext("pubDate")
        )
        if report_date != target_date:
            continue

        excerpt = _truncate_excerpt(plain_text, max_chars)

        return GuideFieldReport(
            source_name="engelberg.guide",
            title=title,
            url=link,
            report_date=report_date,
            age_days=0,
            excerpt=excerpt,
        )

    return None


def fetch_guide_report_for_date(
    target_date: date,
    client: Optional[httpx.Client] = None,
    timeout_s: float = 25.0,
) -> tuple[Optional[GuideFieldReport], list[str]]:
    """Fetch the engelberg.guide current-conditions report matching target_date."""
    try:
        if client is not None:
            resp = get_with_retry(
                client, GUIDE_FEED_URL, headers=_HEADERS, timeout=timeout_s, follow_redirects=True
            )
            resp.raise_for_status()
            xml_text = resp.text
        else:
            with httpx.Client(headers=_HEADERS, timeout=timeout_s, follow_redirects=True) as own_client:
                resp = get_with_retry(own_client, GUIDE_FEED_URL, timeout=timeout_s)
                resp.raise_for_status()
                xml_text = resp.text

        report = parse_guide_feed_for_date(xml_text, target_date=target_date)
        return report, []
    except Exception as exc:
        return None, [f"engelberg.guide date fetch failed ({type(exc).__name__}: {exc})"]
