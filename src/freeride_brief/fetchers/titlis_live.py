"""Roundshot webcam JPEG fetcher for Engelberg-Titlis."""

import io
import logging
import re
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

import httpx

from freeride_brief.fetchers._http import get_with_retry
from PIL import Image

from freeride_brief.config import TITLIS_ROUNDSHOT_WEBCAMS
from freeride_brief.models import TitlisLiveStatus, WebcamSnapshot

logger = logging.getLogger(__name__)

# Link-only constant (we do NOT scrape titlis.ch or infosnow.ch).
TITLIS_LIVE_URL = "https://www.titlis.ch/en/live"

_ROUNDSHOT_TS_RE = re.compile(r"/(\d{4}-\d{2}-\d{2})/(\d{2}-\d{2}-\d{2})/")
_ZURICH_TZ = ZoneInfo("Europe/Zurich")


def _resize_jpeg(raw_bytes: bytes, max_width: int = 800, quality: int = 80) -> Optional[bytes]:
    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        if img.width > max_width:
            ratio = max_width / float(img.width)
            new_h = int(img.height * ratio)
            img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=quality, optimize=True)
        return out.getvalue()
    except Exception:
        return None


def _fetch_roundshot_webcams(
    client: httpx.Client,
    warnings: list[str],
    now_zurich: Optional[datetime] = None,
) -> list[WebcamSnapshot]:
    """Fetch live timestamped Roundshot webcam JPEGs, skipping stale (>2h) images."""
    ref_now = now_zurich or datetime.now(_ZURICH_TZ)
    webcams: list[WebcamSnapshot] = []
    for idx, (cam_name, elev_m, cam_url) in enumerate(TITLIS_ROUNDSHOT_WEBCAMS):
        try:
            img_resp = get_with_retry(client, cam_url, headers={"Connection": "close"})
            img_resp.raise_for_status()
            final_url = str(img_resp.url)
            ts_match = _ROUNDSHOT_TS_RE.search(final_url)
            if ts_match:
                dt_str = f"{ts_match.group(1)} {ts_match.group(2).replace('-', ':')}"
                cam_dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=_ZURICH_TZ)
                age_hours = (ref_now - cam_dt).total_seconds() / 3600.0
                if age_hours > 2.0:
                    warnings.append(f"Webcam stale ({cam_name}, {age_hours:.1f}h ago); skipped.")
                    continue
            resized = _resize_jpeg(img_resp.content)
            if resized:
                webcams.append(
                    WebcamSnapshot(
                        name=cam_name,
                        elevation_m=elev_m,
                        url=final_url,
                        image_bytes=resized,
                        cid=f"webcam_{idx + 1}@freeride.brief",
                    )
                )
            else:
                ctype = img_resp.headers.get("content-type", "unknown")
                warnings.append(
                    f"Webcam image decode failed ({cam_name}, {len(img_resp.content)} bytes, content-type={ctype}); skipped."
                )
        except Exception as exc:
            warnings.append(f"Webcam download failed ({cam_name}): {exc}")
    return webcams


def fetch_titlis_live(
    fetch_webcams: bool = True,
    timeout_s: float = 25.0,
    client: Optional[httpx.Client] = None,
) -> tuple[Optional[TitlisLiveStatus], list[str]]:
    """Fetch live Roundshot webcam JPEGs for Titlis (no lift scraping)."""
    if not fetch_webcams:
        return None, []

    warnings: list[str] = []
    own_client = client is None
    if own_client:
        client = httpx.Client(
            timeout=timeout_s,
            follow_redirects=True,
        )

    try:
        webcams = _fetch_roundshot_webcams(client, warnings)
        if not webcams:
            return None, warnings
        return (
            TitlisLiveStatus(
                live_ticker=None,
                lifts=[],
                webcams=webcams,
                source_url=TITLIS_LIVE_URL,
            ),
            warnings,
        )
    except Exception as exc:
        warnings.append(f"Roundshot webcam error: {exc}")
        return None, warnings
    finally:
        if own_client:
            client.close()
