"""MeteoSwiss OGD live 10-minute station fetcher via STAC API."""

import csv
import io
from datetime import datetime, timedelta, timezone
from typing import Optional
import httpx

from freeride_brief.fetchers._http import get_with_retry

from freeride_brief.models import MeteoSwissObservation, ValleySnowTelemetry

STAC_ITEM_URL = (
    "https://data.geo.admin.ch/api/stac/v1/collections/"
    "ch.meteoschweiz.ogd-smn/items/{station_id}"
)


def _to_float(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    val = val.strip()
    if not val or val == "-":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _compute_age_hours(ts_str: str, now_utc: Optional[datetime] = None) -> Optional[float]:
    if not ts_str:
        return None
    now = now_utc or datetime.now(timezone.utc)
    for fmt in ("%d.%m.%Y %H:%M", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S%z"):
        try:
            dt = datetime.strptime(ts_str.strip(), fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return round((now - dt.astimezone(timezone.utc)).total_seconds() / 3600.0, 2)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(ts_str.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return round((now - dt.astimezone(timezone.utc)).total_seconds() / 3600.0, 2)
    except ValueError:
        return None


def fetch_meteoswiss_station(
    station_id: str = "tit",
    station_name: str = "Titlis",
    timeout_s: float = 25.0,
    client: Optional[httpx.Client] = None,
) -> tuple[Optional[MeteoSwissObservation], list[str]]:
    """Fetch latest 10-minute (or hourly fallback) observation from MeteoSwiss OGD."""
    warnings: list[str] = []
    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=timeout_s, follow_redirects=True)

    try:
        stac_resp = get_with_retry(client, STAC_ITEM_URL.format(station_id=station_id.lower()))
        stac_resp.raise_for_status()
        assets = stac_resp.json().get("assets", {})

        # Prefer 10-min 't_now.csv', fallback to hourly 'h_now.csv'
        csv_url = None
        for suffix in ("_t_now.csv", "_h_now.csv"):
            for key, asset in assets.items():
                if key.endswith(suffix) and "href" in asset:
                    csv_url = asset["href"]
                    break
            if csv_url:
                break

        if not csv_url:
            warnings.append(f"MeteoSwiss OGD: no now.csv asset found for {station_id}")
            return None, warnings

        csv_resp = get_with_retry(client, csv_url)
        csv_resp.raise_for_status()
        text = csv_resp.content.decode("windows-1252", errors="replace")

        reader = csv.DictReader(io.StringIO(text), delimiter=";")
        rows = list(reader)
        if not rows:
            warnings.append(f"MeteoSwiss OGD: empty CSV for {station_id}")
            return None, warnings

        latest = rows[-1]
        for candidate in reversed(rows[-7:]):
            c_temp = _to_float(candidate.get("tre200s0") or candidate.get("tre200h0"))
            c_gust = _to_float(candidate.get("fu3010z0") or candidate.get("fu3010h0"))
            if c_temp is not None or c_gust is not None:
                latest = candidate
                break
        # Support both 10-min (*z0 / *s0) and hourly (*h0) column names
        temp = _to_float(latest.get("tre200s0") or latest.get("tre200h0"))
        wind_ms = _to_float(latest.get("fkl010z0") or latest.get("fkl010h0"))
        gust_ms = _to_float(latest.get("fu3010z0") or latest.get("fu3010h0"))
        wind_dir = _to_float(latest.get("dkl010z0") or latest.get("dkl010h0"))
        sunshine = _to_float(latest.get("sre000z0") or latest.get("sre000h0"))
        humidity = _to_float(latest.get("ure200s0") or latest.get("ure200h0"))
        pressure_qff = _to_float(latest.get("pp0qffs0") or latest.get("pp0qffh0"))

        ts_str = latest.get("reference_timestamp", "")
        age_hours = _compute_age_hours(ts_str)
        is_stale = age_hours is None or age_hours > 2.0

        obs = MeteoSwissObservation(
            station_id=station_id.upper(),
            station_name=station_name,
            timestamp=ts_str,
            temperature_c=temp,
            wind_speed_kmh=round(wind_ms * 3.6, 1) if wind_ms is not None else None,
            wind_gust_kmh=round(gust_ms * 3.6, 1) if gust_ms is not None else None,
            wind_direction_deg=wind_dir,
            sunshine_min=sunshine,
            humidity_pct=humidity,
            pressure_qff_hpa=pressure_qff,
            age_hours=age_hours,
            is_stale=is_stale,
        )
        return obs, warnings
    except Exception as exc:
        warnings.append(f"MeteoSwiss OGD error ({station_id}): {exc}")
        return None, warnings
    finally:
        if own_client:
            client.close()


def fetch_foehn_stations(
    timeout_s: float = 25.0,
    client: Optional[httpx.Client] = None,
) -> tuple[Optional[MeteoSwissObservation], Optional[MeteoSwissObservation], list[str]]:
    """Fetch live Lugano (LUG) and Altdorf (ALT, fallback KLO) QFF observations."""
    warnings: list[str] = []
    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=timeout_s, follow_redirects=True)
    try:
        lug, w1 = fetch_meteoswiss_station("lug", "Lugano", timeout_s=timeout_s, client=client)
        warnings.extend(w1)
        alt, w2 = fetch_meteoswiss_station("alt", "Altdorf", timeout_s=timeout_s, client=client)
        warnings.extend(w2)
        north = alt
        if north is None or north.is_stale or north.pressure_qff_hpa is None:
            klo, w3 = fetch_meteoswiss_station("klo", "Zurich/Kloten", timeout_s=timeout_s, client=client)
            warnings.extend(w3)
            if north is None or north.pressure_qff_hpa is None:
                if klo is not None and klo.pressure_qff_hpa is not None:
                    north = klo
            elif klo is not None and not klo.is_stale and klo.pressure_qff_hpa is not None:
                north = klo
        return lug, north, warnings
    finally:
        if own_client:
            client.close()


def _parse_ogd_dt(ts_str: str) -> Optional[datetime]:
    if not ts_str:
        return None
    for fmt in ("%d.%m.%Y %H:%M", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S%z"):
        try:
            dt = datetime.strptime(ts_str.strip(), fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            continue
    return None


def parse_valley_snow_csv(
    text: str,
    station_id: str = "ENG",
    elevation_m: int = 1036,
    now_utc: Optional[datetime] = None,
) -> tuple[Optional[ValleySnowTelemetry], list[str]]:
    """Parse MeteoSwiss OGD recent CSV for valley snow depth, 24h delta, and temp."""
    warnings: list[str] = []
    reader = csv.DictReader(io.StringIO(text), delimiter=";")
    rows = list(reader)
    if not rows:
        warnings.append(f"WARN: MeteoSwiss OGD empty CSV for {station_id}")
        return None, warnings

    latest = rows[-1]
    hs_now: Optional[float] = None
    for candidate in reversed(rows[-6:]):
        val = _to_float(candidate.get("htoauts0") or candidate.get("htoautd0") or candidate.get("hto000h0"))
        if val is not None:
            latest = candidate
            hs_now = val
            break
    ts_str = latest.get("reference_timestamp", "")
    latest_dt = _parse_ogd_dt(ts_str)
    temp_c = _to_float(latest.get("tre200s0") or latest.get("tre200h0"))
    if temp_c is None:
        for candidate in reversed(rows[-6:]):
            t_val = _to_float(candidate.get("tre200s0") or candidate.get("tre200h0"))
            if t_val is not None:
                temp_c = t_val
                break

    if hs_now is None:
        warnings.append(f"WARN: MeteoSwiss OGD snow sensor empty/null for {station_id}")
        return None, warnings

    hs_24h_delta: Optional[float] = None
    if latest_dt is not None:
        target_dt = latest_dt - timedelta(hours=24)
        best_row = None
        best_diff_s = 7200.0  # within 2h of 24h ago
        for row in rows[:-1]:
            dt = _parse_ogd_dt(row.get("reference_timestamp", ""))
            if dt is None:
                continue
            diff_s = abs((dt - target_dt).total_seconds())
            if diff_s <= best_diff_s:
                hs_prev = _to_float(row.get("htoauts0") or row.get("htoautd0") or row.get("hto000h0"))
                if hs_prev is not None:
                    best_diff_s = diff_s
                    best_row = hs_prev
        if best_row is not None:
            hs_24h_delta = round(hs_now - best_row, 1)

    now = now_utc or datetime.now(timezone.utc)
    age_hours = (
        round((now - latest_dt).total_seconds() / 3600.0, 2)
        if latest_dt is not None
        else None
    )
    is_stale = age_hours is None or age_hours > 2.0

    return (
        ValleySnowTelemetry(
            station_id=station_id.upper(),
            elevation_m=elevation_m,
            snow_depth_cm=round(hs_now, 1),
            snow_depth_change_24h_cm=hs_24h_delta,
            temp_c=round(temp_c, 1) if temp_c is not None else None,
            timestamp_utc=latest_dt,
            is_stale=is_stale,
        ),
        warnings,
    )


def fetch_meteoswiss_valley_snow(
    station_id: str = "eng",
    elevation_m: int = 1036,
    timeout_s: float = 25.0,
    client: Optional[httpx.Client] = None,
) -> tuple[Optional[ValleySnowTelemetry], list[str]]:
    """Fetch MeteoSwiss OGD recent CSV for ENG valley snow depth and temperature."""
    warnings: list[str] = []
    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=timeout_s, follow_redirects=True)
    try:
        stac_resp = get_with_retry(client, STAC_ITEM_URL.format(station_id=station_id.lower()))
        stac_resp.raise_for_status()
        assets = stac_resp.json().get("assets", {})

        now_url = None
        recent_url = None
        for key, asset in assets.items():
            if "href" not in asset:
                continue
            if key.endswith("_t_now.csv") and not now_url:
                now_url = asset["href"]
            elif key.endswith("_t_recent.csv") and not recent_url:
                recent_url = asset["href"]

        if not now_url and not recent_url:
            for key, asset in assets.items():
                if key.endswith("_h_recent.csv") and "href" in asset:
                    recent_url = asset["href"]
                    break

        if not now_url and not recent_url:
            warnings.append(f"WARN: MeteoSwiss OGD no now/recent.csv asset found for {station_id}")
            return None, warnings

        def _fetch_csv_rows(url: str) -> tuple[list[str], list[dict[str, str]]]:
            resp = get_with_retry(client, url)
            resp.raise_for_status()
            txt = resp.content.decode("windows-1252", errors="replace")
            rdr = csv.DictReader(io.StringIO(txt), delimiter=";")
            return list(rdr.fieldnames or []), list(rdr)

        fieldnames: list[str] = []
        by_ts: dict[str, dict[str, str]] = {}
        if recent_url:
            fn, r_rows = _fetch_csv_rows(recent_url)
            fieldnames = fn or fieldnames
            for r in r_rows:
                ts = (r.get("reference_timestamp") or "").strip()
                if ts:
                    by_ts[ts] = r
        if now_url:
            fn, n_rows = _fetch_csv_rows(now_url)
            fieldnames = fn or fieldnames
            for r in n_rows:
                ts = (r.get("reference_timestamp") or "").strip()
                if ts:
                    by_ts[ts] = r  # _t_now.csv takes precedence

        def _ts_sort_key(ts_val: str) -> datetime:
            return _parse_ogd_dt(ts_val) or datetime.min.replace(tzinfo=timezone.utc)

        merged_rows = [by_ts[k] for k in sorted(by_ts.keys(), key=_ts_sort_key)]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged_rows)
        return parse_valley_snow_csv(buf.getvalue(), station_id=station_id.upper(), elevation_m=elevation_m)
    except Exception as exc:
        warnings.append(f"WARN: MeteoSwiss OGD valley snow error ({station_id}): {exc}")
        return None, warnings
    finally:
        if own_client:
            client.close()
