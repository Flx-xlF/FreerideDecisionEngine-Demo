"""Open-Meteo multi-elevation and multi-model fetcher."""

from typing import Optional
import httpx

from freeride_brief.fetchers._http import get_with_retry

from freeride_brief.config import ALPSPASS_POINTS, ENGELBERG_POINTS, GeoPoint
from freeride_brief.models import HourlyForecast, OpenMeteoPointForecast

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"

ASPECT_AZIMUTHS: dict[str, int] = {
    "N": 180,
    "E": -90,
    "S": 0,
    "W": 90,
}

FOEHN_LUGANO = (46.0037, 8.9511)
FOEHN_ALTDORF = (46.8804, 8.6444)

HOURLY_VARS = [
    "temperature_2m",
    "freezing_level_height",
    "precipitation",
    "snowfall",
    "rain",
    "precipitation_probability",
    "snow_depth",
    "wind_speed_10m",
    "wind_gusts_10m",
    "wind_direction_10m",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "visibility",
    "sunshine_duration",
]


def _fetch_point_model(
    client: httpx.Client,
    point_key: str,
    point: GeoPoint,
    model: str,
    forecast_days: int,
    warnings: list[str],
    past_days: int = 0,
) -> Optional[OpenMeteoPointForecast]:
    params: dict[str, Any] = {
        "latitude": point.lat,
        "longitude": point.lon,
        "elevation": point.elevation_m,
        "hourly": ",".join(HOURLY_VARS),
        "models": model,
        "forecast_days": forecast_days,
        "timezone": "Europe/Zurich",
    }
    if past_days > 0:
        params["past_days"] = past_days
    try:
        resp = get_with_retry(client, OPEN_METEO_URL, params=params)
        resp.raise_for_status()
        data = resp.json()
        hourly_raw = data.get("hourly")
        if not hourly_raw or not hourly_raw.get("time"):
            warnings.append(f"Open-Meteo empty hourly data for {point.name} ({model})")
            return None
        fz_raw = hourly_raw.get("freezing_level_height")
        temps_raw = hourly_raw.get("temperature_2m")
        if (not fz_raw or all(v is None for v in fz_raw)) and temps_raw:
            hourly_raw["freezing_level_height"] = [
                round(point.elevation_m + t / 0.0065, 1) if t is not None else None
                for t in temps_raw
            ]
        return OpenMeteoPointForecast(
            point_key=point_key,
            name=point.name,
            elevation_m=point.elevation_m,
            model=model,
            hourly=HourlyForecast(**hourly_raw),
        )
    except Exception as exc:
        warnings.append(f"Open-Meteo error for {point.name} ({model}): {exc}")
        return None


def fetch_all_open_meteo(
    mode: str,
    timeout_s: float = 25.0,
    client: Optional[httpx.Client] = None,
) -> tuple[dict[str, OpenMeteoPointForecast], list[str]]:
    """Fetch Open-Meteo forecasts for Engelberg profile and AlpsPass resorts."""
    warnings: list[str] = []
    results: dict[str, OpenMeteoPointForecast] = {}

    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=timeout_s)

    try:
        # 1. Engelberg vertical profile
        if mode == "tactical":
            for key, pt in ENGELBERG_POINTS.items():
                fc = _fetch_point_model(
                    client, key, pt, "meteoswiss_icon_seamless", 2, warnings, past_days=1
                )
                if fc is None:
                    fc = _fetch_point_model(
                        client, key, pt, "icon_seamless", 2, warnings, past_days=1
                    )
                if fc:
                    results[f"{key}_icon_ch1"] = fc
            # Also fetch ICON-CH2 for 72h context at Trübsee & Stand
            for key in ("truebsee", "stand"):
                fc = _fetch_point_model(
                    client, key, ENGELBERG_POINTS[key], "meteoswiss_icon_ch2", 5, warnings
                )
                if fc:
                    results[f"{key}_icon_ch2"] = fc
        else:
            # Strategic mode: ICON-CH2 (5d) + ECMWF & GFS (14d) at Trübsee & Stand
            for key in ("truebsee", "stand"):
                pt = ENGELBERG_POINTS[key]
                for model, days in (
                    ("meteoswiss_icon_ch2", 5),
                    ("ecmwf_ifs", 14),
                    ("gfs_seamless", 14),
                ):
                    fc = _fetch_point_model(client, key, pt, model, days, warnings)
                    if fc:
                        results[f"{key}_{model}"] = fc

        # 2. AlpsPass comparison points (72h/144h)
        alps_days = 4 if mode == "tactical" else 7
        alps_model = "meteoswiss_icon_ch2" if mode == "tactical" else "ecmwf_ifs"
        for key, pt in ALPSPASS_POINTS.items():
            fc = _fetch_point_model(client, key, pt, alps_model, alps_days, warnings)
            if fc:
                results[f"alpspass_{key}"] = fc
    finally:
        if own_client:
            client.close()

    return results, warnings


def fetch_open_meteo_ensemble(
    timeout_s: float = 25.0,
    client: Optional[httpx.Client] = None,
) -> tuple[Optional[dict], list[str]]:
    """Fetch Days 1-10 hourly ECMWF IFS ensemble snowfall at Stand (2428 m)."""
    warnings: list[str] = []
    stand = ENGELBERG_POINTS["stand"]
    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=timeout_s)
    try:
        resp = get_with_retry(
            client,
            OPEN_METEO_ENSEMBLE_URL,
            params={
                "latitude": stand.lat,
                "longitude": stand.lon,
                "elevation": stand.elevation_m,
                "hourly": "snowfall",
                "models": "ecmwf_ifs025",
                "forecast_days": 10,
                "timezone": "Europe/Zurich",
            },
        )
        resp.raise_for_status()
        hourly = resp.json().get("hourly")
        if not hourly or not hourly.get("time"):
            warnings.append("Open-Meteo ensemble: empty hourly data")
            return None, warnings
        return hourly, warnings
    except Exception as exc:
        warnings.append(f"Open-Meteo ensemble error: {exc}")
        return None, warnings
    finally:
        if own_client:
            client.close()


def fetch_stand_memory(
    timeout_s: float = 25.0,
    client: Optional[httpx.Client] = None,
) -> tuple[Optional[HourlyForecast], list[str]]:
    """Fetch past_days=7 hourly temperature, snowfall, and gusts at Stand (2428 m)."""
    warnings: list[str] = []
    stand = ENGELBERG_POINTS["stand"]
    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=timeout_s)
    try:
        resp = get_with_retry(
            client,
            OPEN_METEO_URL,
            params={
                "latitude": stand.lat,
                "longitude": stand.lon,
                "elevation": stand.elevation_m,
                "hourly": "temperature_2m,snowfall,precipitation,freezing_level_height,wind_gusts_10m",
                "past_days": 7,
                "forecast_days": 1,
                "timezone": "Europe/Zurich",
            },
        )
        resp.raise_for_status()
        hourly = resp.json().get("hourly")
        if not hourly or not hourly.get("time"):
            warnings.append("Open-Meteo 7d memory: empty hourly data")
            return None, warnings
        return HourlyForecast(**hourly), warnings
    except Exception as exc:
        warnings.append(f"Open-Meteo 7d memory error: {exc}")
        return None, warnings
    finally:
        if own_client:
            client.close()


def fetch_aspect_gti(
    timeout_s: float = 25.0,
    client: Optional[httpx.Client] = None,
) -> tuple[Optional[dict[str, list[Optional[float]]]], list[str]]:
    """Fetch today's hourly global_tilted_irradiance at Stand (2428m, tilt=35) for N/E/S/W."""
    warnings: list[str] = []
    stand = ENGELBERG_POINTS["stand"]
    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=timeout_s)
    try:
        result: dict[str, list[Optional[float]]] = {}
        for aspect, azimuth in ASPECT_AZIMUTHS.items():
            resp = get_with_retry(
                client,
                OPEN_METEO_URL,
                params={
                    "latitude": stand.lat,
                    "longitude": stand.lon,
                    "elevation": stand.elevation_m,
                    "hourly": "global_tilted_irradiance",
                    "tilt": 35,
                    "azimuth": azimuth,
                    "forecast_days": 2,
                    "timezone": "Europe/Zurich",
                },
            )
            resp.raise_for_status()
            hourly = resp.json().get("hourly", {})
            if "time" not in result and hourly.get("time"):
                result["time"] = hourly["time"]
            gti = hourly.get("global_tilted_irradiance")
            if not gti:
                warnings.append(f"Open-Meteo GTI empty for aspect {aspect}")
                return None, warnings
            result[aspect] = gti
        return result, warnings
    except Exception as exc:
        warnings.append(f"Open-Meteo GTI error: {exc}")
        return None, warnings
    finally:
        if own_client:
            client.close()


def fetch_foehn_forecast(
    forecast_days: int = 3,
    timeout_s: float = 25.0,
    client: Optional[httpx.Client] = None,
) -> tuple[Optional[dict], list[str]]:
    """Batch-fetch hourly pressure_msl for Lugano & Altdorf to compute ΔP = P_Lugano - P_Altdorf."""
    warnings: list[str] = []
    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=timeout_s)
    try:
        resp = get_with_retry(
            client,
            OPEN_METEO_URL,
            params={
                "latitude": f"{FOEHN_LUGANO[0]},{FOEHN_ALTDORF[0]}",
                "longitude": f"{FOEHN_LUGANO[1]},{FOEHN_ALTDORF[1]}",
                "hourly": "pressure_msl",
                "forecast_days": forecast_days,
                "timezone": "Europe/Zurich",
            },
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list) or len(data) < 2:
            warnings.append("Open-Meteo Foehn forecast: unexpected response shape")
            return None, warnings
        lug_h = data[0].get("hourly", {})
        alt_h = data[1].get("hourly", {})
        times = lug_h.get("time") or alt_h.get("time") or []
        lug_p = lug_h.get("pressure_msl") or []
        alt_p = alt_h.get("pressure_msl") or []
        if not times or not lug_p or not alt_p:
            warnings.append("Open-Meteo Foehn forecast: missing pressure_msl")
            return None, warnings
        return {"time": times, "lugano": lug_p, "altdorf": alt_p}, warnings
    except Exception as exc:
        warnings.append(f"Open-Meteo Foehn forecast error: {exc}")
        return None, warnings
    finally:
        if own_client:
            client.close()
