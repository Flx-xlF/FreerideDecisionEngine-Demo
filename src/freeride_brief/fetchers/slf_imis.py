"""SLF IMIS ground-truth snow & wind station fetcher."""

import math
from datetime import datetime, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo
import httpx

from freeride_brief.fetchers._http import get_with_retry

from freeride_brief.models import IMISStationReading

IMIS_STATIONS_URL = "https://measurement-api.slf.ch/public/api/imis/stations"
IMIS_MEASUREMENTS_URL = (
    "https://measurement-api.slf.ch/public/api/imis/station/{code}/measurements"
)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _get_field(row: dict[str, Any], *keys: str) -> Any:
    """Return the first non-None value for the given candidate keys."""
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return None


def _sanitize_snow_depth(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if f < 0 or f > 800:
            return None
        return round(f, 1)
    except (TypeError, ValueError):
        return None


def _parse_imis_dt(ts_str: Optional[str]) -> Optional[datetime]:
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(ts_str.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _magnus_dew_point_c(temp_c: float, rh_pct: float) -> Optional[float]:
    if rh_pct <= 0 or rh_pct > 100:
        return None
    a, b = 17.625, 243.04
    alpha = math.log(rh_pct / 100.0) + (a * temp_c) / (b + temp_c)
    return round((b * alpha) / (a - alpha), 1)


def _extract_overnight_physics(m_data: list[dict[str, Any]]) -> dict[str, Optional[float]]:
    zurich = ZoneInfo("Europe/Zurich")
    recent = m_data[-48:]
    overnight_tss: list[float] = []
    overnight_ta: list[float] = []
    overnight_wind: list[float] = []
    overnight_dp: list[float] = []
    daytime_ta: list[float] = []
    daytime_tss: list[float] = []
    paired_grads: list[float] = []
    hoar_qualifying_rows = 0

    for row in recent:
        dt = _parse_imis_dt(row.get("measure_date"))
        ta = _get_field(row, "TA", "TA_30MIN_MEAN", "TA_1H_MEAN")
        tss = _get_field(row, "TSS", "TSS_30MIN_MEAN", "TSS_1H_MEAN")
        rh = _get_field(row, "RH", "RH_30MIN_MEAN", "RH_1H_MEAN")
        vw = _get_field(row, "VW", "VW_30MIN_MEAN", "VW_1H_MEAN")
        if ta is not None:
            daytime_ta.append(float(ta))
        if dt is not None:
            hr = dt.astimezone(zurich).hour
            if 10 <= hr <= 16 and tss is not None:
                daytime_tss.append(float(tss))
            if hr >= 22 or hr < 6:
                if tss is not None:
                    overnight_tss.append(float(tss))
                if ta is not None:
                    overnight_ta.append(float(ta))
                wind_kmh = round(float(vw) * 3.6, 1) if vw is not None else None
                if wind_kmh is not None:
                    overnight_wind.append(wind_kmh)
                dp = _magnus_dew_point_c(float(ta), float(rh)) if (ta is not None and rh is not None) else None
                if dp is not None:
                    overnight_dp.append(dp)
                if ta is not None and tss is not None:
                    ta_f, tss_f = float(ta), float(tss)
                    grad = ta_f - tss_f
                    paired_grads.append(grad)
                    if dp is not None and wind_kmh is not None and grad >= 4.0 and tss_f <= dp + 1.0 and wind_kmh < 15.0:
                        hoar_qualifying_rows += 1

    return {
        "overnight_tss_min_c": min(overnight_tss) if overnight_tss else None,
        "overnight_ta_min_c": min(overnight_ta) if overnight_ta else None,
        "daytime_ta_max_c": max(daytime_ta) if daytime_ta else None,
        "daytime_tss_max_c": round(max(daytime_tss), 1) if daytime_tss else None,
        "overnight_wind_max_kmh": max(overnight_wind) if overnight_wind else None,
        "overnight_dew_point_c": min(overnight_dp) if overnight_dp else None,
        "overnight_hoar_hours": round(hoar_qualifying_rows * 0.5, 1) if paired_grads else None,
        "overnight_max_ta_tss_grad_c": round(max(paired_grads), 1) if paired_grads else None,
    }


def fetch_imis_stations(
    lat: float = 46.7945,
    lon: float = 8.3930,
    max_stations: int = 4,
    timeout_s: float = 25.0,
    client: Optional[httpx.Client] = None,
) -> tuple[list[IMISStationReading], list[str]]:
    """Fetch latest measurements from the nearest SLF IMIS stations."""
    warnings: list[str] = []
    readings: list[IMISStationReading] = []
    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=timeout_s, follow_redirects=True)

    try:
        resp = get_with_retry(client, IMIS_STATIONS_URL)
        resp.raise_for_status()
        stations = resp.json()
        if not isinstance(stations, list) or not stations:
            warnings.append("SLF IMIS: empty stations list")
            return readings, warnings

        # Sort by distance to Engelberg/Trübsee
        with_dist = []
        for s in stations:
            slat, slon = s.get("lat"), s.get("lon")
            if slat is not None and slon is not None:
                with_dist.append((_haversine_km(lat, lon, slat, slon), s))
        with_dist.sort(key=lambda x: x[0])

        for _, st in with_dist[:max_stations]:
            code = st.get("code")
            if not code:
                continue
            try:
                m_resp = get_with_retry(client, IMIS_MEASUREMENTS_URL.format(code=code))
                m_resp.raise_for_status()
                m_data = m_resp.json()
                if not isinstance(m_data, list) or not m_data:
                    continue
                latest = m_data[-1]
                hs_now = _sanitize_snow_depth(_get_field(latest, "HS", "HS_30MIN_MEAN"))
                # Estimate 24h delta if enough points exist (~48 half-hour steps)
                hs_24h = None
                if len(m_data) >= 48 and hs_now is not None:
                    hs_prev = _sanitize_snow_depth(_get_field(m_data[-48], "HS", "HS_30MIN_MEAN"))
                    if hs_prev is not None:
                        hs_24h = round(hs_now - hs_prev, 1)

                vw = _get_field(latest, "VW", "VW_30MIN_MEAN", "VW_1H_MEAN")
                vw_max = _get_field(latest, "VW_MAX", "VW_30MIN_MAX", "VW_1H_MAX")
                ts_str = latest.get("measure_date")
                dt_latest = _parse_imis_dt(ts_str)
                age_hours = (
                    round((datetime.now(timezone.utc) - dt_latest.astimezone(timezone.utc)).total_seconds() / 3600.0, 2)
                    if dt_latest is not None
                    else None
                )
                is_stale = age_hours is None or age_hours > 2.0
                phys = _extract_overnight_physics(m_data)

                readings.append(
                    IMISStationReading(
                        station_code=code,
                        station_name=st.get("label", code),
                        elevation_m=int(st["elevation"]) if st.get("elevation") else None,
                        timestamp=ts_str,
                        snow_depth_cm=hs_now,
                        snow_depth_24h_delta_cm=hs_24h,
                        air_temp_c=_get_field(latest, "TA", "TA_30MIN_MEAN", "TA_1H_MEAN"),
                        surface_temp_c=_get_field(latest, "TSS", "TSS_30MIN_MEAN", "TSS_1H_MEAN"),
                        wind_speed_kmh=round(float(vw) * 3.6, 1) if vw is not None else None,
                        wind_gust_kmh=round(float(vw_max) * 3.6, 1) if vw_max is not None else None,
                        wind_direction_deg=_get_field(latest, "DW", "DW_30MIN_MEAN", "DW_1H_MEAN"),
                        humidity_pct=_get_field(latest, "RH", "RH_30MIN_MEAN", "RH_1H_MEAN"),
                        age_hours=age_hours,
                        is_stale=is_stale,
                        **phys,
                    )
                )
            except Exception as exc:
                warnings.append(f"SLF IMIS measurement error ({code}): {exc}")
    except Exception as exc:
        warnings.append(f"SLF IMIS error: {exc}")
    finally:
        if own_client:
            client.close()

    return readings, warnings
