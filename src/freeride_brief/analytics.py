"""Deterministic freeride analytics: snow rollups, wind-hold, aspect loading, bluebird & AlpsPass."""

from collections import defaultdict
from datetime import date, datetime, time, timedelta
import math
from statistics import median
from typing import Optional
from zoneinfo import ZoneInfo

from freeride_brief.config import (
    ALPSPASS_POINTS,
    ALPSPASS_SNOW_DELTA_CM,
    BLUEBIRD_MAX_CLOUD_COVER_PCT,
    BLUEBIRD_MAX_GUST_KMH,
    BLUEBIRD_MIN_PRIOR_SNOW_CM,
    FREEZING_LEVEL_BORDERLINE_MAX_M,
    FREEZING_LEVEL_COLD_MAX_M,
    RAIN_CRUST_ELEVATION_M,
    WIND_HOLD_LOW_MAX_KMH,
    WIND_HOLD_MODERATE_MAX_KMH,
)
from freeride_brief.models import (
    AlpsPassComparison,
    AnalyticsSummary,
    AspectCondition,
    BluebirdCandidate,
    BrunniLiveStatus,
    DailyOutlookRow,
    ElevationBandSummary,
    EnsembleDay,
    FoehnStatus,
    GuideFieldReport,
    HourlyForecast,
    IMISStationReading,
    IntraDayWindow,
    MeteoSwissObservation,
    ModelSpread,
    OpenMeteoPointForecast,
    SLFAvalancheBulletin,
    SectorExposureSummary,
    ValleySnowTelemetry,
    SevenDayMemory,
    SnowfallRollup,
    StormConfidence,
    SurfacePhysicsSummary,
    TitlisLiveStatus,
    WindLoadingSummary,
)


UNBURIED_CRUST_MAX_OVERNIGHT_SNOW_CM = 8.0


def _day_indices(
    times: list[str], target_date: Optional[date], fallback_len: int = 24
) -> list[int]:
    """Return hourly indices matching target_date (YYYY-MM-DD), falling back to 0..fallback_len."""
    if target_date is not None and times:
        prefix = target_date.strftime("%Y-%m-%d")
        idxs = [i for i, ts in enumerate(times) if ts.startswith(prefix)]
        if idxs:
            return idxs[:24]
    return list(range(min(fallback_len, len(times)))) if times else list(range(fallback_len))


def _sum_slice(values: list[Optional[float]], start: int, end: int) -> float:
    return round(sum(v for v in values[start:end] if v is not None), 1)


def _start_index_for_now(times: list[str], now: datetime) -> int:
    """Return first index >= now floored to the hour, with synthetic-fixture fallback."""
    if not times:
        return 0
    now_hour = now.replace(minute=0, second=0, microsecond=0, tzinfo=None)
    parsed: list[Optional[datetime]] = []
    for t_str in times:
        try:
            dt = datetime.fromisoformat(t_str).replace(tzinfo=None)
            parsed.append(dt)
        except ValueError:
            parsed.append(None)

    start_idx = 0
    found = False
    for i, dt in enumerate(parsed):
        if dt is not None and dt >= now_hour:
            start_idx = i
            found = True
            break

    if not found:
        return 0
    if len(times) <= 24 and not any(dt is not None and dt.date() < now_hour.date() for dt in parsed):
        return 0
    return start_idx


def _compute_snow_rollup(
    hourly: HourlyForecast, now: datetime, target_date: Optional[date] = None
) -> SnowfallRollup:
    snow = hourly.snowfall
    times = hourly.time
    if target_date is not None:
        day_start = datetime.combine(target_date, time(0, 0), tzinfo=now.tzinfo)
        start_idx = _start_index_for_now(times, day_start)
        overnight_day = target_date
        yesterday = overnight_day - timedelta(days=1)
        day_idxs = _day_indices(times, target_date)
        h24 = round(sum((snow[i] or 0.0) for i in day_idxs if i < len(snow)), 1)
    else:
        start_idx = _start_index_for_now(times, now)
        overnight_day = now.date()
        yesterday = overnight_day - timedelta(days=1)
        h24 = _sum_slice(snow, start_idx, start_idx + 24)

    # Overnight: 18:00 (target-1) to 07:00 target
    # Ski Day: 08:00 to 16:59 on target
    overnight = 0.0
    ski_day = 0.0
    for t_str, val in zip(times, snow):
        if val is None:
            continue
        try:
            dt = datetime.fromisoformat(t_str)
            if (dt.date() == yesterday and dt.hour >= 18) or (
                dt.date() == overnight_day and dt.hour <= 7
            ):
                overnight += val
            elif dt.date() == overnight_day and 8 <= dt.hour <= 16:
                ski_day += val
        except ValueError:
            pass

    return SnowfallRollup(
        overnight_cm=round(overnight, 1),
        ski_day_cm=round(ski_day, 1),
        h24_cm=h24,
        h48_cm=_sum_slice(snow, start_idx, start_idx + 48),
        h72_cm=_sum_slice(snow, start_idx, start_idx + 72),
        h144_cm=_sum_slice(snow, start_idx, start_idx + 144),
    )


def _extract_prior_day_melt_signal(
    truebsee_h: Optional[HourlyForecast],
    stand_h: Optional[HourlyForecast],
    stand_memory_hourly: Optional[HourlyForecast],
    imis_stations: Optional[list[IMISStationReading]],
    target_date: date,
    is_evening_preview: bool = False,
) -> dict:
    """Inspect ONLY explicit prev_day (target_date - 1) timestamps plus IMIS daytime readings."""
    prev_day = target_date - timedelta(days=1)
    prev_str = prev_day.strftime("%Y-%m-%d")
    target_str = target_date.strftime("%Y-%m-%d")

    def _hour_of(ts: str) -> Optional[int]:
        if len(ts) >= 13 and ts[11:13].isdigit():
            return int(ts[11:13])
        return None

    def _prev_day_indices(h: Optional[HourlyForecast]) -> list[int]:
        if not h or not h.time:
            return []
        return [i for i, ts in enumerate(h.time) if ts.startswith(prev_str)]

    def _overnight_min_temp(h: Optional[HourlyForecast]) -> tuple[Optional[float], bool]:
        if not h or not h.time:
            return None, False
        ov_temps: list[float] = []
        em_temps: list[float] = []
        for i, ts in enumerate(h.time):
            t = h.temperature_2m[i] if i < len(h.temperature_2m) else None
            if t is None:
                continue
            hr = _hour_of(ts)
            if hr is None:
                continue
            if (ts.startswith(prev_str) and hr >= 22) or (ts.startswith(target_str) and hr <= 6):
                ov_temps.append(t)
            if ts.startswith(target_str) and 0 <= hr <= 8:
                em_temps.append(t)
        all_temps = ov_temps + em_temps
        return (min(all_temps) if all_temps else None), bool(ov_temps or em_temps)

    ordered_imis = sorted(
        imis_stations or [],
        key=lambda s: (0 if s.station_code == "TIT2" else (1 if s.station_code == "GAD2" else 2)),
    )
    phys_st = next((s for s in ordered_imis if s.overnight_tss_min_c is not None), None) or next(
        (
            s
            for s in ordered_imis
            if s.daytime_ta_max_c is not None or s.daytime_tss_max_c is not None
        ),
        None,
    )

    st_prev = _prev_day_indices(stand_h)
    tb_prev = _prev_day_indices(truebsee_h)
    mem_prev = _prev_day_indices(stand_memory_hourly)

    # Prior alpine rain
    prior_alpine_rain = False
    if stand_h and st_prev:
        for i in st_prev:
            r = stand_h.rain[i] if i < len(stand_h.rain) else None
            t = stand_h.temperature_2m[i] if i < len(stand_h.temperature_2m) else None
            fz = stand_h.freezing_level_height[i] if i < len(stand_h.freezing_level_height) else None
            if (r or 0.0) > 0.2 and ((t is not None and t > 0.5) or (fz is not None and fz > 2300.0)):
                prior_alpine_rain = True
                break
    if not prior_alpine_rain and stand_memory_hourly and mem_prev:
        for i in mem_prev:
            p = stand_memory_hourly.precipitation[i] if i < len(stand_memory_hourly.precipitation) else None
            fz = stand_memory_hourly.freezing_level_height[i] if i < len(stand_memory_hourly.freezing_level_height) else None
            if (p or 0.0) >= 1.0 and fz is not None and fz > 2350.0:
                prior_alpine_rain = True
                break

    # Prior alpine melt
    st_day_temps = [
        stand_h.temperature_2m[i]
        for i in st_prev
        if stand_h
        and (_hour_of(stand_h.time[i]) is not None and 8 <= _hour_of(stand_h.time[i]) <= 17)
        and i < len(stand_h.temperature_2m)
        and stand_h.temperature_2m[i] is not None
    ]
    st_prev_fzs = [
        stand_h.freezing_level_height[i]
        for i in st_prev
        if stand_h
        and i < len(stand_h.freezing_level_height)
        and stand_h.freezing_level_height[i] is not None
    ]
    mem_prev_fzs = [
        stand_memory_hourly.freezing_level_height[i]
        for i in mem_prev
        if stand_memory_hourly
        and i < len(stand_memory_hourly.freezing_level_height)
        and stand_memory_hourly.freezing_level_height[i] is not None
    ]
    imis_day_ta_warm = bool(
        phys_st is not None
        and (not phys_st.is_stale or not is_evening_preview)
        and phys_st.daytime_ta_max_c is not None
        and phys_st.daytime_ta_max_c > 0.0
    )
    prior_alpine_melt = bool(
        prior_alpine_rain
        or (st_day_temps and max(st_day_temps) > 0.0)
        or (st_prev_fzs and max(st_prev_fzs) > 2350.0)
        or (mem_prev_fzs and max(mem_prev_fzs) > 2350.0)
        or imis_day_ta_warm
    )

    # Solar surface melt (captures cold air + sunny snow surface)
    solar_surface_melt = bool(
        phys_st is not None
        and (not phys_st.is_stale or not is_evening_preview)
        and phys_st.daytime_tss_max_c is not None
        and phys_st.daytime_tss_max_c >= -0.5
    )

    # Prior mid-mountain rain (Trübsee 1800 m)
    prior_mid_rain = False
    if truebsee_h and tb_prev:
        for i in tb_prev:
            r = truebsee_h.rain[i] if i < len(truebsee_h.rain) else None
            t = truebsee_h.temperature_2m[i] if i < len(truebsee_h.temperature_2m) else None
            fz = truebsee_h.freezing_level_height[i] if i < len(truebsee_h.freezing_level_height) else None
            if (r or 0.0) > 0.5 and ((t is not None and t > 0.5) or (fz is not None and fz > 1700.0)):
                prior_mid_rain = True
                break
    if not prior_mid_rain and stand_memory_hourly and mem_prev:
        for i in mem_prev:
            p = stand_memory_hourly.precipitation[i] if i < len(stand_memory_hourly.precipitation) else None
            fz = stand_memory_hourly.freezing_level_height[i] if i < len(stand_memory_hourly.freezing_level_height) else None
            if (p or 0.0) >= 1.0 and fz is not None and fz > 1900.0:
                prior_mid_rain = True
                break

    # Prior mid-mountain melt
    tb_day_temps = [
        truebsee_h.temperature_2m[i]
        for i in tb_prev
        if truebsee_h
        and (_hour_of(truebsee_h.time[i]) is not None and 8 <= _hour_of(truebsee_h.time[i]) <= 17)
        and i < len(truebsee_h.temperature_2m)
        and truebsee_h.temperature_2m[i] is not None
    ]
    tb_day_fzs = [
        truebsee_h.freezing_level_height[i]
        for i in tb_prev
        if truebsee_h
        and (_hour_of(truebsee_h.time[i]) is not None and 8 <= _hour_of(truebsee_h.time[i]) <= 17)
        and i < len(truebsee_h.freezing_level_height)
        and truebsee_h.freezing_level_height[i] is not None
    ]
    st_day_fzs = [
        stand_h.freezing_level_height[i]
        for i in st_prev
        if stand_h
        and (_hour_of(stand_h.time[i]) is not None and 8 <= _hour_of(stand_h.time[i]) <= 17)
        and i < len(stand_h.freezing_level_height)
        and stand_h.freezing_level_height[i] is not None
    ]
    mem_day_fzs = [
        stand_memory_hourly.freezing_level_height[i]
        for i in mem_prev
        if stand_memory_hourly
        and (_hour_of(stand_memory_hourly.time[i]) is not None and 8 <= _hour_of(stand_memory_hourly.time[i]) <= 17)
        and i < len(stand_memory_hourly.freezing_level_height)
        and stand_memory_hourly.freezing_level_height[i] is not None
    ]
    prior_mid_melt = bool(
        prior_mid_rain
        or (tb_day_temps and max(tb_day_temps) > 1.0)
        or (tb_day_fzs and max(tb_day_fzs) > 1900.0)
        or (st_day_fzs and max(st_day_fzs) > 1900.0)
        or (mem_day_fzs and max(mem_day_fzs) > 1900.0)
    )

    # Prior day Stand snowfall
    st_snow = (
        round(sum((stand_h.snowfall[i] or 0.0) for i in st_prev if i < len(stand_h.snowfall)), 1)
        if stand_h and st_prev
        else 0.0
    )
    mem_snow = (
        round(
            sum(
                (stand_memory_hourly.snowfall[i] or 0.0)
                for i in mem_prev
                if i < len(stand_memory_hourly.snowfall)
            ),
            1,
        )
        if stand_memory_hourly and mem_prev
        else 0.0
    )
    prior_day_snow_cm = max(st_snow, mem_snow)

    # Overnight freeze checks
    st_ov_min, _ = _overnight_min_temp(stand_h)
    overnight_froze_alpine = bool(
        (
            not is_evening_preview
            and phys_st is not None
            and phys_st.overnight_tss_min_c is not None
            and phys_st.overnight_tss_min_c <= -2.0
        )
        or (st_ov_min is not None and st_ov_min <= -2.0)
    )

    tb_ov_min, tb_has_ov = _overnight_min_temp(truebsee_h)
    tb_prev_temps = [
        truebsee_h.temperature_2m[i]
        for i in tb_prev
        if truebsee_h and i < len(truebsee_h.temperature_2m) and truebsee_h.temperature_2m[i] is not None
    ]
    overnight_froze_mid = bool(
        (tb_ov_min is not None and tb_ov_min <= -1.5)
        or (not tb_has_ov and overnight_froze_alpine and tb_prev_temps and min(tb_prev_temps) <= -1.5)
    )

    reason_bits: list[str] = []
    if prior_alpine_rain:
        reason_bits.append("prior-day rain")
    elif prior_alpine_melt:
        reason_bits.append("prior-day thaw")
    if (prior_mid_rain or prior_mid_melt) and not (prior_alpine_rain or prior_alpine_melt):
        reason_bits.append("prior-day mid-mtn thaw/rain")
    if solar_surface_melt and phys_st is not None and phys_st.daytime_tss_max_c is not None:
        reason_bits.append(f"solar snow-surface max {phys_st.daytime_tss_max_c:+.1f}°C")

    return {
        "prior_alpine_rain": prior_alpine_rain,
        "prior_alpine_melt": prior_alpine_melt,
        "solar_surface_melt": solar_surface_melt,
        "prior_mid_rain": prior_mid_rain,
        "prior_mid_melt": prior_mid_melt,
        "prior_day_snow_cm": prior_day_snow_cm,
        "overnight_froze_alpine": overnight_froze_alpine,
        "overnight_froze_mid": overnight_froze_mid,
        "reason_bits": reason_bits,
    }


def _assess_snow_quality(
    truebsee: Optional[HourlyForecast],
    stand: Optional[HourlyForecast],
    now: Optional[datetime] = None,
    horizon_hours: int = 24,
    target_date: Optional[date] = None,
    prior_day_signal: Optional[dict] = None,
    overnight_snow_cm: float = 0.0,
) -> tuple[str, tuple[Optional[float], Optional[float]]]:
    fz_vals: list[float] = []
    rain_crust = False

    def _idxs(h: HourlyForecast) -> list[int]:
        if target_date is not None:
            return _day_indices(h.time, target_date)
        s_idx = _start_index_for_now(h.time, now) if now else 0
        return list(range(s_idx, min(s_idx + horizon_hours, len(h.time))))

    def _fz_idxs(h: HourlyForecast) -> list[int]:
        all_idxs = _idxs(h)
        if target_date is not None:
            ski = [
                i for i in all_idxs
                if len(h.time[i]) >= 13 and h.time[i][11:13].isdigit() and 8 <= int(h.time[i][11:13]) <= 17
            ]
            return ski if ski else all_idxs
        return all_idxs

    for h in (truebsee, stand):
        if not h:
            continue
        for i in _fz_idxs(h):
            fz = h.freezing_level_height[i] if i < len(h.freezing_level_height) else None
            if fz is not None:
                fz_vals.append(fz)
        for i in _idxs(h):
            fz = h.freezing_level_height[i] if i < len(h.freezing_level_height) else None
            rain = h.rain[i] if i < len(h.rain) else None
            if fz is not None and fz > RAIN_CRUST_ELEVATION_M and (rain or 0.0) > 0.2:
                rain_crust = True

    fz_range = (round(min(fz_vals)), round(max(fz_vals))) if fz_vals else (None, None)
    if rain_crust:
        return "Rain Crust Risk", fz_range

    max_fz = max(fz_vals) if fz_vals else None
    stand_idxs = _idxs(stand) if stand else []
    stand_temps = [
        stand.temperature_2m[i]
        for i in stand_idxs
        if stand and i < len(stand.temperature_2m) and stand.temperature_2m[i] is not None
    ]
    max_stand_temp = max(stand_temps) if stand_temps else None

    snow_24h = 0.0
    if stand and stand.snowfall:
        snow_24h = max(
            snow_24h, round(sum((stand.snowfall[i] or 0.0) for i in stand_idxs if i < len(stand.snowfall)), 1)
        )
    if truebsee and truebsee.snowfall:
        tb_idxs = _idxs(truebsee)
        snow_24h = max(
            snow_24h, round(sum((truebsee.snowfall[i] or 0.0) for i in tb_idxs if i < len(truebsee.snowfall)), 1)
        )

    gusts = [
        stand.wind_gusts_10m[i]
        for i in stand_idxs
        if stand and i < len(stand.wind_gusts_10m) and stand.wind_gusts_10m[i] is not None
    ]
    max_gust = max(gusts) if gusts else 0.0

    if snow_24h >= 5.0:
        if (max_fz is not None and 1900 < max_fz <= 2300) or (
            max_stand_temp is not None and -2.0 <= max_stand_temp <= 0.0
        ):
            return "Dense / Heavy Powder", fz_range
        if (max_fz is not None and max_fz > 2300) or (
            max_stand_temp is not None and max_stand_temp > 0.0
        ):
            return "Heavy / Borderline", fz_range
        if snow_24h >= 10.0:
            return "Dry / Cold Powder", fz_range
        return "Cold / Fresh Top-Up", fz_range

    if (
        prior_day_signal is not None
        and overnight_snow_cm < UNBURIED_CRUST_MAX_OVERNIGHT_SNOW_CM
    ):
        if (
            (prior_day_signal["prior_alpine_rain"] or prior_day_signal["prior_mid_rain"])
            and (prior_day_signal["overnight_froze_alpine"] or prior_day_signal["overnight_froze_mid"])
        ):
            return "Rain Crust Risk", fz_range
        if (
            (prior_day_signal["prior_alpine_melt"] or prior_day_signal["solar_surface_melt"])
            and prior_day_signal["overnight_froze_alpine"]
        ):
            return "Melt-Freeze / Crust", fz_range

    if max_gust >= 50.0 and (max_stand_temp is None or max_stand_temp <= 0.0):
        return "Wind-Pressed / Variable", fz_range
    if (max_fz is not None and max_fz > 2000) or (
        max_stand_temp is not None and max_stand_temp > 0.0
    ):
        return "Melt-Freeze / Crust", fz_range
    if max_gust >= 50.0:
        return "Wind-Pressed / Variable", fz_range
    return "Cold / Dry (Chalk / Packed)", fz_range


def _map_aspect_loading(wind_dir_deg: Optional[float]) -> str:
    if wind_dir_deg is None:
        return "Wind direction unavailable; check local ridge plumes."
    d = wind_dir_deg % 360
    if 292.5 <= d or d < 22.5:
        return "N/NW winds loading S/SE lee slopes (check Laub & Sulz)."
    if 22.5 <= d < 112.5:
        return "NE/E winds loading W/SW aspects."
    if 112.5 <= d < 202.5:
        return "S/SE (Föhn) winds scouring ridges and loading N/NW aspects."
    return "W/SW winds loading E/NE lee slopes (watch wind slabs on Laub & Jochstock)."


def _circular_mean_deg(dirs: list[float]) -> Optional[float]:
    if not dirs:
        return None
    sin_sum = sum(math.sin(math.radians(d)) for d in dirs)
    cos_sum = sum(math.cos(math.radians(d)) for d in dirs)
    if math.hypot(sin_sum, cos_sum) / len(dirs) < 1e-6:
        return None
    return math.degrees(math.atan2(sin_sum, cos_sum)) % 360.0


_WIND_TIER_RANK: dict[str, int] = {"Low": 0, "Moderate": 1, "High": 2}


def _wind_hold_tier(gust_kmh: float) -> str:
    if gust_kmh >= WIND_HOLD_MODERATE_MAX_KMH:
        return "High"
    if gust_kmh >= WIND_HOLD_LOW_MAX_KMH:
        return "Moderate"
    return "Low"


def _assess_wind(
    stand: Optional[HourlyForecast],
    titlis: Optional[HourlyForecast],
    now: Optional[datetime] = None,
    horizon_hours: int = 36,
    ski_hours_only: bool = False,
    target_date: Optional[date] = None,
    is_evening_preview: bool = False,
) -> tuple[str, float, Optional[float], str]:
    gusts: list[float] = []
    dirs: list[float] = []
    for h in (titlis, stand):
        if not h:
            continue
        s_idx = _start_index_for_now(h.time, now) if now else 0
        if ski_hours_only and (target_date is not None or now is not None):
            resolved_day = target_date or now.date()
            target_day = resolved_day.strftime("%Y-%m-%d")
            if (
                not is_evening_preview
                and now is not None
                and now.date() == resolved_day
                and 8 < now.hour <= 17
            ):
                min_hr = now.hour
            else:
                min_hr = 8
            if not any(t.startswith(target_day) for t in h.time):
                target_day = h.time[0][:10] if h.time else target_day
                min_hr = 8
            idxs = [
                i
                for i, t in enumerate(h.time)
                if t.startswith(target_day) and len(t) >= 13 and min_hr <= int(t[11:13]) <= 17
            ]
            if not idxs:
                idxs = list(range(s_idx, min(s_idx + horizon_hours, len(h.time))))
            gusts.extend(h.wind_gusts_10m[i] for i in idxs if i < len(h.wind_gusts_10m) and h.wind_gusts_10m[i] is not None)
            dirs.extend(h.wind_direction_10m[i] for i in idxs if i < len(h.wind_direction_10m) and h.wind_direction_10m[i] is not None)
        else:
            gusts.extend(g for g in h.wind_gusts_10m[s_idx : s_idx + horizon_hours] if g is not None)
            dirs.extend(d for d in h.wind_direction_10m[s_idx : s_idx + horizon_hours] if d is not None)

    max_gust = round(max(gusts), 1) if gusts else 0.0
    c_mean = _circular_mean_deg(dirs)
    dom_dir = round(c_mean, 0) if c_mean is not None else None

    if max_gust >= WIND_HOLD_MODERATE_MAX_KMH:
        risk = "High"
    elif max_gust >= WIND_HOLD_LOW_MAX_KMH:
        risk = "Moderate"
    else:
        risk = "Low"

    return risk, max_gust, dom_dir, _map_aspect_loading(dom_dir)


_WEEKDAYS_2 = ("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su")


def _gregorian_easter(year: int) -> date:
    """Compute Gregorian Easter Sunday using the Meeus/Jones/Butcher algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def is_swiss_holiday(d: date) -> bool:
    """Return True for fixed CH winter public holidays and Easter Good Friday / Easter Monday."""
    if (d.month, d.day) in ((12, 25), (12, 26), (1, 1), (1, 2)):
        return True
    easter = _gregorian_easter(d.year)
    return d in (easter - timedelta(days=2), easter + timedelta(days=1))


def _is_severe_rain_crust(r: DailyOutlookRow) -> bool:
    """True when Trübsee rain is heavy enough or warm enough to ruin alpine snow (not brief lower-mountain rain)."""
    return r.truebsee_rain_risk and (
        r.truebsee_rain_mm >= 5.0
        or r.freezing_level_m is None
        or r.freezing_level_m >= 1950.0
    )


def _max_ski_hour_gust(
    hourly: Optional[HourlyForecast], start_idx: int, horizon_hours: int = 72
) -> float:
    """Return max wind gust over ski hours (08:00–17:00) within [start_idx, start_idx + horizon_hours)."""
    if not hourly or not hourly.wind_gusts_10m:
        return 0.0
    end_idx = min(start_idx + horizon_hours, len(hourly.time) or len(hourly.wind_gusts_10m))
    ski_gusts = [
        hourly.wind_gusts_10m[i]
        for i in range(start_idx, min(end_idx, len(hourly.wind_gusts_10m)))
        if i < len(hourly.time)
        and len(hourly.time[i]) >= 13
        and hourly.time[i][11:13].isdigit()
        and 8 <= int(hourly.time[i][11:13]) <= 17
        and hourly.wind_gusts_10m[i] is not None
    ]
    if ski_gusts:
        return round(max(ski_gusts), 1)
    all_gusts = [
        g
        for g in hourly.wind_gusts_10m[start_idx:end_idx]
        if g is not None
    ]
    return round(max(all_gusts), 1) if all_gusts else 0.0


def _compute_daily_outlook(
    icon: Optional[HourlyForecast],
    ecmwf: Optional[HourlyForecast],
    gfs: Optional[HourlyForecast],
    truebsee_icon: Optional[HourlyForecast] = None,
    truebsee_ecmwf: Optional[HourlyForecast] = None,
    truebsee_gfs: Optional[HourlyForecast] = None,
    now: Optional[datetime] = None,
) -> list[DailyOutlookRow]:
    today_iso = now.date().isoformat() if now is not None else None
    now_hour = now.hour if now is not None else None

    def _by_day(h: Optional[HourlyForecast]) -> dict[str, dict[str, list]]:
        days: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        if not h:
            return days
        has_remaining_today = False
        if today_iso is not None and now_hour is not None:
            for t_str in h.time:
                if t_str.startswith(today_iso):
                    hr = int(t_str[11:13]) if len(t_str) >= 13 and t_str[11:13].isdigit() else None
                    if hr is not None and hr >= now_hour:
                        has_remaining_today = True
                        break
        for i, t_str in enumerate(h.time):
            day = t_str[:10]
            hr = int(t_str[11:13]) if len(t_str) >= 13 and t_str[11:13].isdigit() else None
            if (
                has_remaining_today
                and today_iso is not None
                and now_hour is not None
                and day == today_iso
                and hr is not None
                and hr < now_hour
            ):
                continue
            is_ski_hr = hr is not None and 8 <= hr <= 17
            snow = h.snowfall[i] if i < len(h.snowfall) else None
            rain = h.rain[i] if i < len(h.rain) else None
            precip = h.precipitation[i] if i < len(h.precipitation) else None
            if precip is None and (rain is not None or snow is not None):
                precip = (rain or 0.0) + (snow or 0.0)
            fz = h.freezing_level_height[i] if i < len(h.freezing_level_height) else None
            sun = h.sunshine_duration[i] if i < len(h.sunshine_duration) else None
            gust = h.wind_gusts_10m[i] if i < len(h.wind_gusts_10m) else None

            if snow is not None:
                days[day]["snow"].append(snow)
            if rain is not None:
                days[day]["rain"].append(rain)
            if precip is not None:
                days[day]["precip"].append(precip)
            if fz is not None:
                days[day]["fz"].append(fz)
                if is_ski_hr:
                    days[day]["fz_day"].append(fz)
                if precip is not None and precip > 0.0:
                    days[day]["fz_precip"].append((fz, precip))
            if sun is not None:
                days[day]["sun"].append(sun)
            if gust is not None:
                days[day]["gust"].append(gust)
                if is_ski_hr:
                    days[day]["gust_ski"].append(gust)
        return days

    d_icon = _by_day(icon)
    d_ecmwf = _by_day(ecmwf)
    d_gfs = _by_day(gfs)
    tb_ecmwf = _by_day(truebsee_ecmwf)
    tb_icon = _by_day(truebsee_icon)
    tb_gfs = _by_day(truebsee_gfs)
    all_days = sorted(set(d_icon) | set(d_ecmwf) | set(d_gfs))[:14]

    rows: list[DailyOutlookRow] = []
    for day in all_days:
        try:
            dt_obj = date.fromisoformat(day)
            weekday = _WEEKDAYS_2[dt_obj.weekday()]
            is_weekend = dt_obj.weekday() >= 5
            is_holiday = is_swiss_holiday(dt_obj)
        except ValueError:
            weekday = ""
            is_weekend = False
            is_holiday = False

        ref = d_ecmwf.get(day) or d_gfs.get(day) or d_icon.get(day) or {}
        daily_precip = sum(ref.get("precip", []))
        fz_precip: list[tuple[float, float]] = ref.get("fz_precip", [])
        fz_day: list[float] = ref.get("fz_day", [])
        fz_all: list[float] = ref.get("fz", [])

        fz_mean: Optional[float] = None
        fz_max: Optional[float] = None
        if daily_precip >= 2.0 and fz_precip:
            total_w = sum(w for _, w in fz_precip)
            if total_w > 0:
                fz_mean = round(sum(f * w for f, w in fz_precip) / total_w)
                fz_max = round(max(f for f, _ in fz_precip))
        elif fz_day:
            fz_mean = round(sum(fz_day) / len(fz_day))
            fz_max = round(max(fz_day))
        elif fz_all:
            fz_mean = round(sum(fz_all) / len(fz_all))
            fz_max = round(max(fz_all))

        sun_list = ref.get("sun", [])
        gust_list = ref.get("gust_ski") or ref.get("gust", [])

        tb_ref = tb_ecmwf.get(day) or tb_icon.get(day) or tb_gfs.get(day) or {}
        tb_rain_list = tb_ref.get("rain", [])
        tb_rain_mm = round(sum(tb_rain_list), 1) if tb_rain_list else 0.0
        tb_rain_risk = tb_rain_mm >= 2.0 and (fz_max is None or fz_max >= 1650.0)

        icon_snow = d_icon.get(day, {}).get("snow")
        ecmwf_snow = d_ecmwf.get(day, {}).get("snow")
        gfs_snow = d_gfs.get(day, {}).get("snow")
        rows.append(
            DailyOutlookRow(
                date=day,
                weekday=weekday,
                is_weekend=is_weekend,
                is_holiday=is_holiday,
                snow_icon_cm=round(sum(icon_snow), 1) if icon_snow else None,
                snow_ecmwf_cm=round(sum(ecmwf_snow), 1) if ecmwf_snow else None,
                snow_gfs_cm=round(sum(gfs_snow), 1) if gfs_snow else None,
                freezing_level_m=fz_mean,
                freezing_level_max_m=fz_max,
                sunshine_hours=round(sum(sun_list) / 3600.0, 1),
                max_gust_kmh=round(max(gust_list), 1) if gust_list else 0.0,
                truebsee_rain_mm=tb_rain_mm,
                truebsee_rain_risk=tb_rain_risk,
            )
        )
    return rows


def _row_median_snow(row: DailyOutlookRow) -> float:
    vals = [v for v in (row.snow_icon_cm, row.snow_ecmwf_cm, row.snow_gfs_cm) if v is not None]
    return float(median(vals)) if vals else 0.0


def _detect_bluebird_days(
    ecmwf: Optional[HourlyForecast],
    daily_rows: list[DailyOutlookRow],
    seven_day_memory: Optional[SevenDayMemory] = None,
) -> list[BluebirdCandidate]:
    if not ecmwf or len(daily_rows) < 2:
        return []

    cloud_by_day: dict[str, list[float]] = defaultdict(list)
    gust_by_day: dict[str, list[float]] = defaultdict(list)
    for i, t_str in enumerate(ecmwf.time):
        is_daytime = len(t_str) >= 13 and t_str[11:13].isdigit() and 8 <= int(t_str[11:13]) <= 16
        if not is_daytime:
            continue
        day = t_str[:10]
        if i < len(ecmwf.cloud_cover) and ecmwf.cloud_cover[i] is not None:
            cloud_by_day[day].append(ecmwf.cloud_cover[i])
        if i < len(ecmwf.wind_gusts_10m) and ecmwf.wind_gusts_10m[i] is not None:
            gust_by_day[day].append(ecmwf.wind_gusts_10m[i])
    if not cloud_by_day:
        for t_str, cc in zip(ecmwf.time, ecmwf.cloud_cover):
            if cc is not None:
                cloud_by_day[t_str[:10]].append(cc)

    candidates: list[BluebirdCandidate] = []
    max_idx = min(9, len(daily_rows) - 1)  # Days 2–10 only (idx 1..9)
    for idx in range(1, max_idx + 1):
        row = daily_rows[idx]
        if _is_severe_rain_crust(row):
            continue
        prior_window = daily_rows[max(0, idx - 3) : idx]
        prior_snow = sum(_row_median_snow(r) for r in prior_window)
        if (
            idx in (1, 2)
            and seven_day_memory is not None
            and seven_day_memory.snowfall_7d_cm >= 15.0
            and seven_day_memory.max_gust_kmh < 70.0
        ):
            prior_snow = max(prior_snow, seven_day_memory.snowfall_7d_cm)

        # Disqualify unburied severe rain-crust days from prior 2 storm days
        prior_2 = daily_rows[max(0, idx - 2) : idx]
        last_rain_pos = None
        for p_i, pr in enumerate(prior_2):
            if _is_severe_rain_crust(pr):
                last_rain_pos = p_i
        if last_rain_pos is not None:
            cold_resurface = sum(
                _row_median_snow(r)
                for r in prior_2[last_rain_pos + 1 :]
                if not _is_severe_rain_crust(r) and (r.freezing_level_m is None or r.freezing_level_m <= 1900.0)
            )
            if (row.freezing_level_m is not None and row.freezing_level_m > 1900.0) or cold_resurface < 10.0:
                continue

        cc_list = cloud_by_day.get(row.date, [])
        avg_cc = round(sum(cc_list) / len(cc_list), 1) if cc_list else 50.0
        day_gust = round(max(gust_by_day[row.date]), 1) if gust_by_day.get(row.date) else row.max_gust_kmh
        if (
            prior_snow >= BLUEBIRD_MIN_PRIOR_SNOW_CM
            and avg_cc <= BLUEBIRD_MAX_CLOUD_COVER_PCT
            and day_gust <= BLUEBIRD_MAX_GUST_KMH
        ):
            if idx <= 4:
                lead_mult = 1.0
            elif idx <= 7:
                lead_mult = 0.85
            else:
                lead_mult = 0.70
            base_score = prior_snow + (100.0 - avg_cc) * 0.3 + row.sunshine_hours * 2.0
            score = round(base_score * lead_mult, 1)
            candidates.append(
                BluebirdCandidate(
                    date=row.date,
                    prior_72h_snow_cm=round(prior_snow, 1),
                    cloud_cover_pct=avg_cc,
                    sunshine_hours=row.sunshine_hours,
                    max_gust_kmh=day_gust,
                    score=score,
                )
            )
    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[:3]


def _classify_visibility(
    vis_vals: list[Optional[float]],
    cloud_low_vals: list[Optional[float]],
    cloud_mid_vals: list[Optional[float]],
) -> tuple[str, Optional[float], Optional[float]]:
    vis_clean = [v for v in vis_vals if v is not None]
    avg_vis = round(sum(vis_clean) / len(vis_clean), 0) if vis_clean else None
    clouds = []
    for lo, mid in zip(cloud_low_vals, cloud_mid_vals):
        vals = [c for c in (lo, mid) if c is not None]
        if vals:
            clouds.append(max(vals))
    avg_cloud = round(sum(clouds) / len(clouds), 0) if clouds else None

    if (avg_vis is not None and avg_vis < 500) or (avg_cloud is not None and avg_cloud >= 85):
        return "Whiteout / In Cloud", avg_vis, avg_cloud
    if (avg_vis is not None and avg_vis <= 2000) or (avg_cloud is not None and avg_cloud >= 60):
        return "Flat Light / Variable", avg_vis, avg_cloud
    return "Good Contrast", avg_vis, avg_cloud


def _daytime_indices(times: list[str], limit: int = 24) -> list[int]:
    idxs = []
    for i, t in enumerate(times[:limit]):
        try:
            hr = int(t[11:13])
            if 8 <= hr <= 16:
                idxs.append(i)
        except (ValueError, IndexError):
            continue
    return idxs or list(range(min(limit, len(times))))


def _assess_band_surface(
    hourly: HourlyForecast,
    elevation_m: int,
    today_idxs: list[int],
    target_date: Optional[date] = None,
    overnight_snow_cm: float = 0.0,
    solar_surface_melt: bool = False,
) -> str:
    rain_24h = sum((hourly.rain[i] or 0.0) for i in today_idxs if i < len(hourly.rain))
    snow_24h = sum((hourly.snowfall[i] or 0.0) for i in today_idxs if i < len(hourly.snowfall))
    temps = [
        hourly.temperature_2m[i]
        for i in today_idxs
        if i < len(hourly.temperature_2m) and hourly.temperature_2m[i] is not None
    ]
    max_temp = max(temps) if temps else None
    fzs = [
        hourly.freezing_level_height[i]
        for i in today_idxs
        if i < len(hourly.freezing_level_height) and hourly.freezing_level_height[i] is not None
    ]
    max_fz = max(fzs) if fzs else None
    gusts = [
        hourly.wind_gusts_10m[i]
        for i in today_idxs
        if i < len(hourly.wind_gusts_10m) and hourly.wind_gusts_10m[i] is not None
    ]
    max_gust = max(gusts) if gusts else 0.0

    if rain_24h > 0.2 and (
        (max_temp is not None and max_temp > 0.5)
        or (max_fz is not None and max_fz > elevation_m - 100)
    ):
        return "Rain Crust Risk"

    if snow_24h >= 5.0:
        if (max_temp is not None and max_temp > 0.5) or (
            max_fz is not None and max_fz > elevation_m + 100
        ):
            return "Heavy / Borderline"
        if (max_temp is not None and -2.0 <= max_temp <= 0.5) or (
            max_fz is not None and elevation_m - 200 < max_fz <= elevation_m + 100
        ):
            return "Dense / Heavy Powder"
        if snow_24h >= 10.0:
            return "Dry / Cold Powder"
        return "Cold / Fresh Top-Up"

    if (max_temp is not None and max_temp > 0.0) or (
        max_fz is not None
        and max_fz > elevation_m - 100
        and (max_temp is None or max_temp > -1.5)
    ):
        return "Melt-Freeze / Crust"

    if target_date is not None and hourly.time:
        prev_day = target_date - timedelta(days=1)
        prev_str = prev_day.strftime("%Y-%m-%d")
        today_str = target_date.strftime("%Y-%m-%d")
        prev_idxs = [i for i, ts in enumerate(hourly.time) if ts.startswith(prev_str)]
        if prev_idxs:
            def _hr(ts: str) -> Optional[int]:
                return int(ts[11:13]) if len(ts) >= 13 and ts[11:13].isdigit() else None

            prev_rain = sum((hourly.rain[i] or 0.0) for i in prev_idxs if i < len(hourly.rain))
            prev_day_temps = [
                hourly.temperature_2m[i]
                for i in prev_idxs
                if (_hr(hourly.time[i]) is not None and 8 <= _hr(hourly.time[i]) <= 17)
                and i < len(hourly.temperature_2m)
                and hourly.temperature_2m[i] is not None
            ]
            prev_daytime_tmax = max(prev_day_temps) if prev_day_temps else None
            prev_fzs = [
                hourly.freezing_level_height[i]
                for i in prev_idxs
                if (_hr(hourly.time[i]) is not None and 8 <= _hr(hourly.time[i]) <= 17)
                and i < len(hourly.freezing_level_height)
                and hourly.freezing_level_height[i] is not None
            ]
            prev_fz_max = max(prev_fzs) if prev_fzs else None

            ov_temps = [
                hourly.temperature_2m[i]
                for i, ts in enumerate(hourly.time)
                if i < len(hourly.temperature_2m)
                and hourly.temperature_2m[i] is not None
                and _hr(ts) is not None
                and (
                    (ts.startswith(prev_str) and _hr(ts) >= 22)
                    or (ts.startswith(today_str) and _hr(ts) <= 6)
                )
            ]
            if not ov_temps:
                ov_temps = [
                    hourly.temperature_2m[i]
                    for i, ts in enumerate(hourly.time)
                    if i < len(hourly.temperature_2m)
                    and hourly.temperature_2m[i] is not None
                    and _hr(ts) is not None
                    and ts.startswith(today_str)
                    and 0 <= _hr(ts) <= 8
                ]
            band_overnight_min = min(ov_temps) if ov_temps else None

            ov_snow_vals = [
                (hourly.snowfall[i] or 0.0)
                for i, ts in enumerate(hourly.time)
                if i < len(hourly.snowfall)
                and _hr(ts) is not None
                and (
                    (ts.startswith(prev_str) and _hr(ts) >= 18)
                    or (ts.startswith(today_str) and _hr(ts) <= 7)
                )
            ]
            band_overnight_snow = (
                round(sum(ov_snow_vals), 1) if ov_snow_vals else overnight_snow_cm
            )

            if (
                band_overnight_snow < UNBURIED_CRUST_MAX_OVERNIGHT_SNOW_CM
                and band_overnight_min is not None
                and band_overnight_min <= -1.5
            ):
                if prev_rain > 0.2 and (
                    (prev_daytime_tmax is not None and prev_daytime_tmax > 0.5)
                    or (
                        prev_fz_max is not None
                        and prev_fz_max > elevation_m - 100
                        and (prev_daytime_tmax is None or prev_daytime_tmax > -1.5)
                    )
                ):
                    return "Rain Crust Risk"
                if (
                    (prev_daytime_tmax is not None and prev_daytime_tmax > 0.5)
                    or (
                        prev_fz_max is not None
                        and prev_fz_max > elevation_m - 100
                        and (prev_daytime_tmax is None or prev_daytime_tmax > -1.5)
                    )
                    or (elevation_m == 2428 and solar_surface_melt)
                ):
                    return "Melt-Freeze / Crust"

    if max_gust >= 50.0:
        return "Wind-Pressed / Variable"
    return "Cold / Dry (Chalk / Packed)"


def _compute_elevation_matrix(
    truebsee_fc: Optional[OpenMeteoPointForecast],
    stand_fc: Optional[OpenMeteoPointForecast],
    titlis_fc: Optional[OpenMeteoPointForecast],
    now: Optional[datetime] = None,
    prior_day_signal: Optional[dict] = None,
    target_date: Optional[date] = None,
) -> tuple[list[ElevationBandSummary], str]:
    matrix: list[ElevationBandSummary] = []
    resolved_date = target_date or (now.date() if now else None)
    today_str = resolved_date.strftime("%Y-%m-%d") if resolved_date else None
    solar_surface_melt = bool(prior_day_signal and prior_day_signal.get("solar_surface_melt"))
    bands = [
        ("truebsee", "Trübsee", 1800, truebsee_fc),
        ("stand", "Stand", 2428, stand_fc),
        ("titlis", "Titlis", 3020, titlis_fc),
    ]
    for key, name, elev, fc in bands:
        if not fc:
            continue
        h = fc.hourly
        today_idxs = (
            [i for i, ts in enumerate(h.time) if ts.startswith(today_str)]
            if today_str
            else []
        )
        if not today_idxs:
            today_idxs = list(range(min(24, len(h.time))))
        s24 = round(sum((h.snowfall[i] or 0.0) for i in today_idxs if i < len(h.snowfall)), 1)
        r24 = round(sum((h.rain[i] or 0.0) for i in today_idxs if i < len(h.rain)), 1)
        ski_idxs = [
            i for i in today_idxs
            if len(h.time[i]) >= 13 and h.time[i][11:13].isdigit() and 8 <= int(h.time[i][11:13]) <= 17
        ] or today_idxs
        temps = [h.temperature_2m[i] for i in ski_idxs if i < len(h.temperature_2m) and h.temperature_2m[i] is not None]
        t_min = round(min(temps), 1) if temps else None
        t_max = round(max(temps), 1) if temps else None
        surf = _assess_band_surface(
            h,
            elev,
            today_idxs,
            target_date=resolved_date,
            solar_surface_melt=(solar_surface_melt if key == "stand" else False),
        )
        d_idx = [
            i for i in today_idxs
            if len(h.time[i]) >= 13 and h.time[i][11:13].isdigit() and 8 <= int(h.time[i][11:13]) <= 16
        ] or today_idxs
        vis_vals = [h.visibility[i] for i in d_idx if i < len(h.visibility)]
        cl_vals = [h.cloud_cover_low[i] for i in d_idx if i < len(h.cloud_cover_low)]
        cm_vals = [h.cloud_cover_mid[i] for i in d_idx if i < len(h.cloud_cover_mid)]
        vis_cls, vis_m, cloud_pct = _classify_visibility(vis_vals, cl_vals, cm_vals)
        sun_vals = [
            h.sunshine_duration[i]
            for i in ski_idxs
            if i < len(h.sunshine_duration) and h.sunshine_duration[i] is not None
        ]
        sun_hours = round(sum(sun_vals) / 3600.0, 1) if sun_vals else None
        matrix.append(
            ElevationBandSummary(
                band_key=key,
                name=name,
                elevation_m=elev,
                snow_24h_cm=s24,
                rain_24h_mm=r24,
                temp_min_c=t_min,
                temp_max_c=t_max,
                surface_label=surf,
                visibility_class=vis_cls,  # type: ignore[arg-type]
                visibility_m=vis_m,
                cloud_cover_pct=cloud_pct,
                sunshine_hours=sun_hours,
            )
        )

    vis_rec = ""
    if len(matrix) >= 2:
        by_key = {b.band_key: b.visibility_class for b in matrix}
        upper_poor = any(
            by_key.get(k) in ("Whiteout / In Cloud", "Flat Light / Variable")
            for k in ("stand", "titlis")
        )
        if upper_poor and by_key.get("truebsee") == "Good Contrast":
            vis_rec = "Prefer sheltered trees (Trübsee / Gerschnialp) for contrast"
        elif all(b.visibility_class == "Whiteout / In Cloud" for b in matrix):
            vis_rec = "Low contrast across all bands — stick to treed/sheltered runs (Trübsee / Brunni)"
        elif all(b.visibility_class == "Good Contrast" for b in matrix):
            vis_rec = "Good alpine visibility across all bands"
    return matrix, vis_rec


def _compute_intraday_windows(
    stand_fc: Optional[OpenMeteoPointForecast],
    titlis_fc: Optional[OpenMeteoPointForecast],
    now: datetime,
) -> list[IntraDayWindow]:
    windows: list[IntraDayWindow] = []
    for fc, name, elev in ((stand_fc, "Stand", 2428), (titlis_fc, "Titlis", 3020)):
        if not fc or not fc.hourly.time:
            continue
        h = fc.hourly
        target_day = now.strftime("%Y-%m-%d")
        if not any(t.startswith(target_day) for t in h.time):
            target_day = h.time[0][:10]

        for label, hrs in (("AM (08:00–12:00)", (8, 9, 10, 11)), ("PM (12:00–16:00)", (12, 13, 14, 15))):
            idxs = [
                i for i, t in enumerate(h.time)
                if t.startswith(target_day) and len(t) >= 13 and int(t[11:13]) in hrs
            ]
            if not idxs:
                continue
            snow = round(sum(h.snowfall[i] or 0.0 for i in idxs if i < len(h.snowfall)), 1)
            temps = [h.temperature_2m[i] for i in idxs if i < len(h.temperature_2m) and h.temperature_2m[i] is not None]
            temp_c = round(sum(temps) / len(temps), 1) if temps else None
            gusts = [(h.wind_gusts_10m[i] or 0.0, i) for i in idxs if i < len(h.wind_gusts_10m)]
            max_gust, max_i = max(gusts, key=lambda x: x[0]) if gusts else (0.0, idxs[0])
            wdir = h.wind_direction_10m[max_i] if max_i < len(h.wind_direction_10m) else None
            vis_vals = [h.visibility[i] for i in idxs if i < len(h.visibility)]
            cl_vals = [h.cloud_cover_low[i] for i in idxs if i < len(h.cloud_cover_low)]
            cm_vals = [h.cloud_cover_mid[i] for i in idxs if i < len(h.cloud_cover_mid)]
            vis_cls, _, _ = _classify_visibility(vis_vals, cl_vals, cm_vals)
            windows.append(
                IntraDayWindow(
                    window_label=label,
                    elevation_m=elev,
                    station_name=name,
                    snow_cm=snow,
                    temp_c=temp_c,
                    max_gust_kmh=round(max_gust, 1),
                    wind_direction_deg=wdir,
                    visibility_class=vis_cls,  # type: ignore[arg-type]
                )
            )
    return windows


def _check_slf_target_coverage(
    slf_bulletin: Optional[SLFAvalancheBulletin], target_date: date
) -> tuple[Optional[bool], Optional[str]]:
    """Check whether the SLF avalanche bulletin valid_until covers target_date."""
    if not slf_bulletin or not slf_bulletin.valid_until:
        return None, None
    try:
        vu = datetime.fromisoformat(slf_bulletin.valid_until.replace("Z", "+00:00"))
        if vu.tzinfo is None:
            vu = vu.replace(tzinfo=ZoneInfo("Europe/Zurich"))
        vu_zh = vu.astimezone(ZoneInfo("Europe/Zurich"))
    except ValueError:
        return None, None
    tz_abbr = vu_zh.tzname() or "CET"
    if vu_zh.date() >= target_date:
        return True, f"Valid through {vu_zh.strftime('%a %b %-d %H:%M')} {tz_abbr}"
    return (
        False,
        f"⚠️ Today's SLF bulletin expires {vu_zh.strftime('%a %b %-d %H:%M')} — tomorrow's publishes at 17:00 {tz_abbr}",
    )


def _compute_forecast_overnight_refreeze(
    truebsee_fc: Optional[OpenMeteoPointForecast],
    stand_fc: Optional[OpenMeteoPointForecast],
    target_date: date,
    foehn_status: Optional[FoehnStatus] = None,
    prior_day_signal: Optional[dict] = None,
    recent_fresh_snow: bool = False,
    stand_overnight_cm: float = 0.0,
    truebsee_overnight_cm: float = 0.0,
) -> tuple[str, str]:
    """Forecasted overnight refreeze outlook for (target_date-1) 22:00 .. target_date 06:00."""
    prev_day = target_date - timedelta(days=1)

    def _overnight_stats(fc: Optional[OpenMeteoPointForecast]) -> tuple[Optional[float], Optional[float]]:
        if not fc or not fc.hourly.time:
            return None, None
        temps: list[float] = []
        clouds: list[float] = []
        h = fc.hourly
        for i, t_str in enumerate(h.time):
            try:
                dt = datetime.fromisoformat(t_str)
            except ValueError:
                continue
            in_win = (dt.date() == prev_day and dt.hour >= 22) or (
                dt.date() == target_date and dt.hour <= 6
            )
            if not in_win:
                continue
            if i < len(h.temperature_2m) and h.temperature_2m[i] is not None:
                temps.append(h.temperature_2m[i])
            if i < len(h.cloud_cover) and h.cloud_cover[i] is not None:
                clouds.append(h.cloud_cover[i])
        return (
            round(min(temps), 1) if temps else None,
            round(sum(clouds) / len(clouds), 0) if clouds else None,
        )

    st_min, st_cloud = _overnight_stats(stand_fc)
    tb_min, tb_cloud = _overnight_stats(truebsee_fc)

    if st_min is None and tb_min is None:
        return "Forecast Unknown (verify IMIS AM)", ""

    detail_parts = []
    if st_min is not None:
        detail_parts.append(f"Stand {st_min:+.1f}°C")
    if tb_min is not None:
        detail_parts.append(f"Trübsee {tb_min:+.1f}°C")
    detail = f"Fcst tonight min: {', '.join(detail_parts)}"

    overcast = (st_cloud is not None and st_cloud >= 75) or (tb_cloud is not None and tb_cloud >= 75)
    strong_foehn = bool(
        foehn_status
        and (
            (foehn_status.forecast_peak_delta_hpa is not None and foehn_status.forecast_peak_delta_hpa >= 7.0)
            or "Strong South Föhn" in foehn_status.regime
        )
    )

    alpine_soft = bool(
        prior_day_signal
        and (
            prior_day_signal["prior_alpine_melt"]
            or prior_day_signal["prior_alpine_rain"]
            or prior_day_signal["solar_surface_melt"]
        )
    )
    mid_soft = bool(
        prior_day_signal
        and (prior_day_signal["prior_mid_melt"] or prior_day_signal["prior_mid_rain"])
    )
    if (
        alpine_soft
        and st_min is not None
        and st_min <= -2.0
        and not strong_foehn
        and stand_overnight_cm < UNBURIED_CRUST_MAX_OVERNIGHT_SNOW_CM
    ):
        if prior_day_signal and prior_day_signal.get("reason_bits"):
            detail = f"{detail} after {', '.join(prior_day_signal['reason_bits'])}"
        if recent_fresh_snow:
            return "Forecast Refrozen Crust (Breakable Risk — verify IMIS AM)", detail
        return "Forecast Firm Refreeze (verify IMIS AM)", detail
    if (
        mid_soft
        and tb_min is not None
        and tb_min <= -1.5
        and not strong_foehn
        and truebsee_overnight_cm < UNBURIED_CRUST_MAX_OVERNIGHT_SNOW_CM
    ):
        if prior_day_signal and prior_day_signal.get("reason_bits"):
            detail = f"{detail} after {', '.join(prior_day_signal['reason_bits'])}"
        if recent_fresh_snow:
            return "Forecast Mid-Mountain Breakable Crust (below ~2100m)", detail
        return "Forecast Mid-Mountain Refreeze Crust (below ~2100m)", detail

    if st_min is not None and st_min <= -4.0 and (tb_min is None or tb_min <= -2.0):
        return "Forecast Cold Dry Overnight", detail
    if st_min is not None and st_min <= -3.0 and (tb_min is None or tb_min <= -1.5) and not overcast and not strong_foehn:
        return "Forecast Firm Refreeze (verify IMIS AM)", detail
    if st_min is not None and st_min <= -1.5:
        return "Forecast Marginal Refreeze (High-Alpine Only)", detail
    return "Forecast Weak / No Refreeze (Mild Overnight)", detail


def _compute_surface_physics(
    meteoswiss_titlis: Optional[MeteoSwissObservation],
    imis_stations: list[IMISStationReading],
    fz_range: tuple[Optional[float], Optional[float]],
    foehn_status: Optional[FoehnStatus] = None,
    elev_matrix: Optional[list[ElevationBandSummary]] = None,
    max_gust_kmh: float = 0.0,
    truebsee_fc: Optional[OpenMeteoPointForecast] = None,
    stand_fc: Optional[OpenMeteoPointForecast] = None,
    target_date: Optional[date] = None,
    is_evening_preview: bool = False,
    prior_day_signal: Optional[dict] = None,
    recent_fresh_snow: bool = False,
    stand_overnight_cm: float = 0.0,
    truebsee_overnight_cm: float = 0.0,
) -> SurfacePhysicsSummary:
    # Pick best IMIS station for snow-surface physics (TIT2 preferred)
    ordered_imis = sorted(
        imis_stations,
        key=lambda s: (0 if s.station_code == "TIT2" else (1 if s.station_code == "GAD2" else 2)),
    )
    phys_st = next((s for s in ordered_imis if s.overnight_tss_min_c is not None), None)

    refreeze_flag = "Unknown"
    refreeze_detail = ""
    hoar_risk = "Low"
    hoar_detail = ""

    if is_evening_preview and target_date is not None:
        refreeze_flag, refreeze_detail = _compute_forecast_overnight_refreeze(
            truebsee_fc,
            stand_fc,
            target_date,
            foehn_status=foehn_status,
            prior_day_signal=prior_day_signal,
            recent_fresh_snow=recent_fresh_snow,
            stand_overnight_cm=stand_overnight_cm,
            truebsee_overnight_cm=truebsee_overnight_cm,
        )
        hoar_risk = "Pending (AM IMIS)"
        hoar_detail = "Measured overnight at IMIS TIT2 — verify in AM brief"
    elif phys_st and phys_st.overnight_tss_min_c is not None:
        tss_min = phys_st.overnight_tss_min_c
        ta_max = phys_st.daytime_ta_max_c
        tss_max = phys_st.daytime_tss_max_c
        solar_melt = tss_max is not None and tss_max >= -0.5
        alpine_prior_melt = bool(
            prior_day_signal
            and (prior_day_signal["prior_alpine_melt"] or prior_day_signal["prior_alpine_rain"])
        )
        mid_prior_melt = bool(
            prior_day_signal
            and (prior_day_signal["prior_mid_melt"] or prior_day_signal["prior_mid_rain"])
        )
        mild_day = (
            (ta_max is not None and ta_max > 0.0)
            or solar_melt
            or alpine_prior_melt
            or (fz_range[1] is not None and fz_range[1] > 2000.0)
        )
        mid_crust_triggered = False
        if mild_day and tss_min <= -2.0:
            if recent_fresh_snow and stand_overnight_cm < UNBURIED_CRUST_MAX_OVERNIGHT_SNOW_CM:
                refreeze_flag = "Refrozen Crust (Breakable Risk)"
            else:
                refreeze_flag = "Firm Refreeze (Supportable Crust / Hardpack)"
        elif mild_day and tss_min > -1.0:
            refreeze_flag = "Weak / No Refreeze (Early Wet-Snow Risk)"
        elif (
            mid_prior_melt
            and (
                tss_min <= -2.0
                or bool(prior_day_signal and prior_day_signal["overnight_froze_mid"])
            )
            and truebsee_overnight_cm < UNBURIED_CRUST_MAX_OVERNIGHT_SNOW_CM
        ):
            mid_crust_triggered = True
            refreeze_flag = (
                "Mid-Mountain Breakable Crust (below ~2100m)"
                if recent_fresh_snow
                else "Mid-Mountain Refreeze Crust (below ~2100m)"
            )
        elif ta_max is not None and ta_max <= -1.0 and tss_min <= -3.0:
            refreeze_flag = "Cold Dry Surface"
        else:
            refreeze_flag = "Moderate / Variable Surface"
        elev_tag = (
            f" {phys_st.elevation_m}m"
            if phys_st.elevation_m
            else (" 2149m" if phys_st.station_code == "TIT2" else "")
        )
        refreeze_detail = f"{phys_st.station_code}{elev_tag} snow-surface min {tss_min:+.1f}°C"
        solar_detail_added = False
        if solar_melt and (ta_max is None or ta_max <= 0.0):
            refreeze_detail = f"{refreeze_detail}; daytime snow-surface max {tss_max:+.1f}°C"
            solar_detail_added = True
        if (
            prior_day_signal
            and prior_day_signal.get("reason_bits")
            and (
                (alpine_prior_melt and tss_min <= -2.0)
                or mid_crust_triggered
                or (alpine_prior_melt and tss_min > -1.0)
            )
        ):
            extra_bits = [
                b
                for b in prior_day_signal["reason_bits"]
                if not (solar_detail_added and b.startswith("solar snow-surface max"))
            ]
            if extra_bits:
                refreeze_detail = f"{refreeze_detail}; {', '.join(extra_bits)}"

        # Refreeze heuristic gate: never claim Firm Refreeze when live TIT2 > 0°C
        # or when overcast/whiteout coincides with warm/Föhn advection.
        tit2_live = next(
            (s for s in imis_stations if s.station_code == "TIT2" and not s.is_stale and s.air_temp_c is not None),
            None,
        )
        tit2_warm = tit2_live is not None and tit2_live.air_temp_c > 0.0
        overcast_or_whiteout = bool(
            elev_matrix
            and any(
                b.visibility_class in ("Whiteout / In Cloud", "Flat Light / Variable")
                for b in elev_matrix
                if b.band_key in ("truebsee", "stand")
            )
        )
        foehn_strong = bool(
            foehn_status
            and (
                (foehn_status.live_delta_hpa is not None and foehn_status.live_delta_hpa >= 6.0)
                or (foehn_status.forecast_peak_delta_hpa is not None and foehn_status.forecast_peak_delta_hpa >= 7.0)
                or "Strong" in foehn_status.regime
            )
        )
        tb_idxs = _day_indices(truebsee_fc.hourly.time, target_date) if truebsee_fc else []
        tb_temps = [
            truebsee_fc.hourly.temperature_2m[i]
            for i in tb_idxs
            if truebsee_fc and i < len(truebsee_fc.hourly.temperature_2m) and truebsee_fc.hourly.temperature_2m[i] is not None
        ]
        tb_min_warm = bool(tb_temps and min(tb_temps) >= 0.0)
        st_idxs = _day_indices(stand_fc.hourly.time, target_date) if stand_fc else []
        st_temps = [
            stand_fc.hourly.temperature_2m[i]
            for i in st_idxs
            if stand_fc and i < len(stand_fc.hourly.temperature_2m) and stand_fc.hourly.temperature_2m[i] is not None
        ]
        st_stays_cold = bool(st_temps and max(st_temps) <= -1.0)

        if tit2_warm or (overcast_or_whiteout and foehn_strong):
            if st_stays_cold and (tit2_warm or tb_min_warm):
                refreeze_flag = "Marginal Refreeze (High-Alpine Only)"
            else:
                refreeze_flag = "Poor / Weak Refreeze (Warm Föhn / Overcast — Softening below ~2300m)"
            if tit2_warm and tit2_live is not None:
                refreeze_detail = f"{refreeze_detail}; live TIT2 {tit2_live.air_temp_c:+.1f}°C"

        if not phys_st.is_stale:
            if phys_st.overnight_hoar_hours is not None:
                grad_val = phys_st.overnight_max_ta_tss_grad_c or 0.0
                if phys_st.overnight_hoar_hours >= 1.0:
                    hoar_risk = "Elevated Surface Hoar Risk"
                    hoar_detail = f"{phys_st.overnight_hoar_hours:.1f}h qualifying, max TA-TSS {grad_val:.1f}°C"
                else:
                    hoar_risk = "Low"
                    hoar_detail = f"0 qualifying hrs (max TA-TSS {grad_val:.1f}°C)"
            elif (
                phys_st.overnight_ta_min_c is not None
                and phys_st.overnight_dew_point_c is not None
                and phys_st.overnight_wind_max_kmh is not None
            ):
                grad = phys_st.overnight_ta_min_c - tss_min
                if (
                    grad >= 4.0
                    and tss_min <= phys_st.overnight_dew_point_c + 1.0
                    and phys_st.overnight_wind_max_kmh < 15.0
                ):
                    hoar_risk = "Elevated Surface Hoar Risk"
                    hoar_detail = f"TA-TSS {grad:.1f}°C, light wind {phys_st.overnight_wind_max_kmh:.0f} km/h"
                else:
                    hoar_detail = f"TA-TSS {grad:.1f}°C"

        # Surface Hoar Risk Gate: suppress to Low under Föhn, >=20 km/h gusts,
        # overcast/whiteout, or live TIT2 > 0.0°C.
        foehn_mod_or_strong = bool(
            foehn_status
            and (
                (foehn_status.live_delta_hpa is not None and foehn_status.live_delta_hpa >= 4.0)
                or "Moderate" in foehn_status.regime
                or "Strong" in foehn_status.regime
            )
        )
        live_gusts = [
            g for g in (
                meteoswiss_titlis.wind_gust_kmh if meteoswiss_titlis and not meteoswiss_titlis.is_stale else None,
                *(s.wind_gust_kmh for s in imis_stations if not s.is_stale),
                phys_st.overnight_wind_max_kmh,
                max_gust_kmh,
            )
            if g is not None
        ]
        windy_for_hoar = any(g >= 20.0 for g in live_gusts)
        if hoar_risk == "Elevated Surface Hoar Risk" and (
            foehn_mod_or_strong or windy_for_hoar or overcast_or_whiteout or tit2_warm
        ):
            hoar_risk = "Low"
            hoar_detail = "Suppressed (Föhn / wind >=20 km/h / cloud / >0°C)"
    elif not is_evening_preview and prior_day_signal is not None:
        alpine_prior_melt = bool(
            prior_day_signal["prior_alpine_melt"] or prior_day_signal["prior_alpine_rain"]
        )
        mid_prior_melt = bool(
            prior_day_signal["prior_mid_melt"] or prior_day_signal["prior_mid_rain"]
        )
        bits = ", ".join(prior_day_signal.get("reason_bits") or [])
        if (
            alpine_prior_melt
            and prior_day_signal["overnight_froze_alpine"]
            and stand_overnight_cm < UNBURIED_CRUST_MAX_OVERNIGHT_SNOW_CM
        ):
            refreeze_flag = (
                "Refrozen Crust (Breakable Risk)"
                if recent_fresh_snow
                else "Firm Refreeze (Supportable Crust / Hardpack)"
            )
            refreeze_detail = f"No IMIS snow-surface sensor; {bits}" if bits else "No IMIS snow-surface sensor; prior-day alpine melt + overnight freeze"
        elif (
            mid_prior_melt
            and prior_day_signal["overnight_froze_mid"]
            and truebsee_overnight_cm < UNBURIED_CRUST_MAX_OVERNIGHT_SNOW_CM
        ):
            refreeze_flag = (
                "Mid-Mountain Breakable Crust (below ~2100m)"
                if recent_fresh_snow
                else "Mid-Mountain Refreeze Crust (below ~2100m)"
            )
            refreeze_detail = f"No IMIS snow-surface sensor; {bits}" if bits else "No IMIS snow-surface sensor; prior-day mid-mtn melt + overnight freeze"

    # Telemetry staleness guard (> 2h)
    prefix = "Current Baseline" if is_evening_preview else "Live"
    if meteoswiss_titlis is not None and not meteoswiss_titlis.is_stale:
        age_m = int((meteoswiss_titlis.age_hours or 0.0) * 60)
        return SurfacePhysicsSummary(
            overnight_refreeze_flag=refreeze_flag,
            surface_hoar_risk=hoar_risk,  # type: ignore[arg-type]
            refreeze_detail=refreeze_detail,
            hoar_detail=hoar_detail,
            live_station_label=f"{prefix} (MeteoSwiss Titlis, {age_m}m ago)",
            live_temp_c=meteoswiss_titlis.temperature_c,
            live_wind_kmh=meteoswiss_titlis.wind_speed_kmh,
            live_gust_kmh=meteoswiss_titlis.wind_gust_kmh,
            live_is_fresh=True,
            meteoswiss_is_stale=False,
        )

    fresh_imis = next((s for s in ordered_imis if not s.is_stale), None)
    if fresh_imis:
        age_m = int((fresh_imis.age_hours or 0.0) * 60)
        return SurfacePhysicsSummary(
            overnight_refreeze_flag=refreeze_flag,
            surface_hoar_risk=hoar_risk,  # type: ignore[arg-type]
            refreeze_detail=refreeze_detail,
            hoar_detail=hoar_detail,
            live_station_label=f"{prefix} (IMIS {fresh_imis.station_code}, {age_m}m ago)",
            live_temp_c=fresh_imis.air_temp_c,
            live_wind_kmh=fresh_imis.wind_speed_kmh,
            live_gust_kmh=fresh_imis.wind_gust_kmh,
            live_is_fresh=True,
            meteoswiss_is_stale=True,
            telemetry_note=f"MeteoSwiss Titlis stale (>2h); substituted IMIS {fresh_imis.station_code}.",
        )

    if ordered_imis:
        stale_imis = ordered_imis[0]
        age_m = int((stale_imis.age_hours or 0.0) * 60)
        return SurfacePhysicsSummary(
            overnight_refreeze_flag=refreeze_flag,
            surface_hoar_risk=hoar_risk,  # type: ignore[arg-type]
            refreeze_detail=refreeze_detail,
            hoar_detail=hoar_detail,
            live_station_label=f"Stale (IMIS {stale_imis.station_code}, {age_m}m ago)",
            live_temp_c=stale_imis.air_temp_c,
            live_wind_kmh=stale_imis.wind_speed_kmh,
            live_gust_kmh=stale_imis.wind_gust_kmh,
            live_is_fresh=False,
            meteoswiss_is_stale=True,
            telemetry_note=f"MeteoSwiss Titlis and IMIS {stale_imis.station_code} are stale (>2h).",
        )

    return SurfacePhysicsSummary(
        overnight_refreeze_flag=refreeze_flag,
        surface_hoar_risk=hoar_risk,  # type: ignore[arg-type]
        refreeze_detail=refreeze_detail,
        hoar_detail=hoar_detail,
        live_station_label="Telemetry Stale / Unavailable",
        meteoswiss_is_stale=True,
        telemetry_note="MeteoSwiss Titlis and IMIS stations stale (>2h) or unavailable.",
    )


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Linear-interpolation percentile on a pre-sorted non-empty list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 1)
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    val = sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)
    return round(val, 1)


def compute_storm_confidence(
    ensemble_snowfall_hourly: Optional[dict],
    now: Optional[datetime] = None,
) -> Optional[StormConfidence]:
    """Aggregate ECMWF IFS ensemble snowfall into P25/P50/P75 and confidence tier."""
    if not ensemble_snowfall_hourly:
        return None
    times: list[str] = ensemble_snowfall_hourly.get("time") or []
    if not times:
        return None
    member_keys = [k for k in ensemble_snowfall_hourly.keys() if k.startswith("snowfall_member")]
    if not member_keys and "snowfall" in ensemble_snowfall_hourly:
        member_keys = ["snowfall"]
    if not member_keys:
        return None

    day_indices: dict[str, list[int]] = {}
    for idx, ts in enumerate(times):
        day = ts[:10]
        day_indices.setdefault(day, []).append(idx)

    days: list[EnsembleDay] = []
    for day, idxs in sorted(day_indices.items()):
        totals = []
        for mk in member_keys:
            arr = ensemble_snowfall_hourly[mk]
            s = sum((arr[i] or 0.0) for i in idxs if i < len(arr))
            totals.append(s)
        totals.sort()
        days.append(
            EnsembleDay(
                date=day,
                p25_cm=_percentile(totals, 25),
                p50_cm=_percentile(totals, 50),
                p75_cm=_percentile(totals, 75),
                member_count=len(totals),
            )
        )

    start_idx = _start_index_for_now(times, now) if now else 0
    n_t = len(times)
    h72_end = min(start_idx + 72, n_t)
    h144_end = min(start_idx + 144, n_t)
    h240_end = min(start_idx + 240, n_t)

    h72_totals = sorted(
        sum((ensemble_snowfall_hourly[mk][i] or 0.0) for i in range(start_idx, h72_end) if i < len(ensemble_snowfall_hourly[mk]))
        for mk in member_keys
    )
    d4_6_totals = sorted(
        sum((ensemble_snowfall_hourly[mk][i] or 0.0) for i in range(h72_end, h144_end) if i < len(ensemble_snowfall_hourly[mk]))
        for mk in member_keys
    )
    h144_totals = sorted(
        sum((ensemble_snowfall_hourly[mk][i] or 0.0) for i in range(start_idx, h144_end) if i < len(ensemble_snowfall_hourly[mk]))
        for mk in member_keys
    )
    d7_10_totals = sorted(
        sum((ensemble_snowfall_hourly[mk][i] or 0.0) for i in range(h144_end, h240_end) if i < len(ensemble_snowfall_hourly[mk]))
        for mk in member_keys
    )

    h72_p25 = _percentile(h72_totals, 25)
    h72_p50 = _percentile(h72_totals, 50)
    h72_p75 = _percentile(h72_totals, 75)
    d4_6_p25 = _percentile(d4_6_totals, 25)
    d4_6_p50 = _percentile(d4_6_totals, 50)
    d4_6_p75 = _percentile(d4_6_totals, 75)
    h144_p25 = _percentile(h144_totals, 25)
    h144_p50 = _percentile(h144_totals, 50)
    h144_p75 = _percentile(h144_totals, 75)
    d7_10_p50 = _percentile(d7_10_totals, 50)
    d7_10_p75 = _percentile(d7_10_totals, 75)

    n = len(h72_totals) or 1
    prob_15 = round(100.0 * sum(1 for v in h72_totals if v >= 15.0) / n, 1)
    prob_30 = round(100.0 * sum(1 for v in h72_totals if v >= 30.0) / n, 1)
    prob_d4_6_20 = round(
        100.0 * sum(1 for v in d4_6_totals if v >= 20.0) / (len(d4_6_totals) or 1), 1
    )
    prob_144_30 = round(100.0 * sum(1 for v in h144_totals if v >= 30.0) / n, 1)

    block_max = max(h72_p50, d4_6_p50)
    if h144_p50 >= 35.0 or block_max >= 25.0:
        storm_signal = "MAJOR"
    elif h144_p50 >= 20.0 or block_max >= 15.0:
        storm_signal = "SIGNIFICANT"
    elif h144_p50 >= 8.0:
        storm_signal = "MODEST"
    else:
        storm_signal = "NONE"

    peak_window: Optional[str] = None
    if storm_signal != "NONE":
        def _win_label(base: str, s: int, e: int) -> str:
            if s < e <= n_t:
                try:
                    d0_dt = date.fromisoformat(times[s][:10])
                    end_ts = times[e - 1]
                    d1_dt = date.fromisoformat(end_ts[:10])
                    if len(end_ts) >= 13 and end_ts[11:13].isdigit() and int(end_ts[11:13]) < 12 and d1_dt > d0_dt:
                        d1_dt = d1_dt - timedelta(days=1)
                    d0_str = d0_dt.strftime("%b %-d")
                    if d0_dt == d1_dt:
                        return f"{base} ({d0_str})"
                    if d0_dt.month == d1_dt.month:
                        return f"{base} ({d0_str}–{d1_dt.day})"
                    return f"{base} ({d0_str}–{d1_dt.strftime('%b %-d')})"
                except ValueError:
                    return base
            return base

        if h72_p50 >= d4_6_p50:
            peak_window = _win_label("Days 1–3", start_idx, h72_end)
        else:
            peak_window = _win_label("Days 4–6", h72_end, h144_end)

    if h72_p50 >= d4_6_p50:
        primary_p25, primary_p50, primary_p75 = h72_p25, h72_p50, h72_p75
    else:
        primary_p25, primary_p50, primary_p75 = d4_6_p25, d4_6_p50, d4_6_p75

    if (
        h72_p25 >= 15.0
        or d4_6_p25 >= 15.0
        or (primary_p50 >= 20.0 and (primary_p75 - primary_p25) <= primary_p50 * 0.75)
        or (h144_p25 >= 25.0 and (h144_p75 - h144_p25) <= h144_p50 * 0.70)
    ):
        tier = "HIGH"
    elif (
        h72_p50 >= 15.0
        or (d4_6_p50 >= 15.0 and d4_6_p25 >= 8.0)
        or (h144_p50 >= 20.0 and h144_p25 >= 10.0)
    ):
        tier = "MEDIUM"
    else:
        tier = "LOW"

    return StormConfidence(
        h72_p25_cm=h72_p25,
        h72_p50_cm=h72_p50,
        h72_p75_cm=h72_p75,
        d4_6_p25_cm=d4_6_p25,
        d4_6_p50_cm=d4_6_p50,
        d4_6_p75_cm=d4_6_p75,
        h144_p25_cm=h144_p25,
        h144_p50_cm=h144_p50,
        h144_p75_cm=h144_p75,
        d7_10_p50_cm=d7_10_p50,
        d7_10_p75_cm=d7_10_p75,
        prob_72h_ge_15cm=prob_15,
        prob_72h_ge_30cm=prob_30,
        prob_d4_6_ge_20cm=prob_d4_6_20,
        prob_144h_ge_30cm=prob_144_30,
        storm_signal=storm_signal,  # type: ignore[arg-type]
        peak_window=peak_window,
        confidence_tier=tier,  # type: ignore[arg-type]
        days=days,
    )


def compute_seven_day_memory(
    stand_memory_hourly: Optional[HourlyForecast],
    now: datetime,
    target_date: Optional[date] = None,
) -> Optional[SevenDayMemory]:
    """Summarize the 7 days preceding target_date (or today) at Stand (2428 m)."""
    if not stand_memory_hourly or not stand_memory_hourly.time:
        return None
    cutoff_str = (target_date or now.date()).isoformat()
    idxs = [i for i, ts in enumerate(stand_memory_hourly.time) if ts[:10] < cutoff_str]
    if not idxs:
        idxs = list(range(len(stand_memory_hourly.time)))

    snow_7d = round(
        sum((stand_memory_hourly.snowfall[i] or 0.0) for i in idxs if i < len(stand_memory_hourly.snowfall)),
        1,
    )
    temps = [
        stand_memory_hourly.temperature_2m[i]
        for i in idxs
        if i < len(stand_memory_hourly.temperature_2m) and stand_memory_hourly.temperature_2m[i] is not None
    ]
    gusts = [
        stand_memory_hourly.wind_gusts_10m[i]
        for i in idxs
        if i < len(stand_memory_hourly.wind_gusts_10m) and stand_memory_hourly.wind_gusts_10m[i] is not None
    ]
    t_mean = round(sum(temps) / len(temps), 1) if temps else None
    t_min = round(min(temps), 1) if temps else None
    t_max = round(max(temps), 1) if temps else None
    max_gust = round(max(gusts), 1) if gusts else 0.0

    if snow_7d < 10.0 and t_mean is not None and t_mean <= -4.0 and t_max is not None and t_max <= 0.0:
        label = "Cold dry spell (faceting / weak-layer risk)"
    elif snow_7d < 10.0 and t_max is not None and t_max > 1.0:
        label = "Mild dry spell (melt-freeze / crust base)"
    elif snow_7d >= 20.0 and max_gust >= 50.0:
        label = "Recent wind-loaded storm snow"
    elif snow_7d >= 20.0:
        label = "Recent cold storm accumulation"
    else:
        label = "Mixed / transitional 7d base"

    return SevenDayMemory(
        snowfall_7d_cm=snow_7d,
        temp_mean_c=t_mean,
        temp_min_c=t_min,
        temp_max_c=t_max,
        max_gust_kmh=max_gust,
        summary_label=label,
    )


def _deg_to_cardinal(deg: float) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return dirs[int((deg + 22.5) // 45) % 8]


def _closest_cardinal_4(deg: float) -> str:
    dirs = ["N", "E", "S", "W"]
    return dirs[int((deg + 45.0) // 90) % 4]


def compute_aspect_matrix(
    aspect_gti_hourly: Optional[dict],
    stand_fc: Optional[OpenMeteoPointForecast],
    titlis_fc: Optional[OpenMeteoPointForecast],
    dom_dir: Optional[float],
    max_gust: float,
    stand_snow_72h: float,
    seven_day_memory: Optional[SevenDayMemory],
    fz_range: tuple[Optional[float], Optional[float]],
    stand_snow_24h: float = 0.0,
    snow_quality_flag: str = "",
    target_date: Optional[date] = None,
    slf_bulletin: Optional[SLFAvalancheBulletin] = None,
    tit2_snow_depth_cm: Optional[float] = None,
    stand_cloud_cover_pct: Optional[float] = None,
    stand_sunshine_hours: Optional[float] = None,
) -> tuple[list[AspectCondition], Optional[WindLoadingSummary]]:
    """Compute 4-aspect solar load, wind-loading vector, and surface outlook."""
    if not aspect_gti_hourly:
        return [], None

    times: list[str] = aspect_gti_hourly.get("time") or []
    gti_day_idxs = _day_indices(times, target_date, fallback_len=len(times)) if times else []
    wind_fc = titlis_fc or stand_fc
    wind_idxs = _day_indices(wind_fc.hourly.time, target_date) if wind_fc else []
    wind_speeds = [
        wind_fc.hourly.wind_speed_10m[i]
        for i in wind_idxs
        if wind_fc and i < len(wind_fc.hourly.wind_speed_10m) and wind_fc.hourly.wind_speed_10m[i] is not None
    ]
    max_wind_speed = max(wind_speeds) if wind_speeds else 0.0

    stand_idxs = _day_indices(stand_fc.hourly.time, target_date) if stand_fc else []
    stand_temps = [
        stand_fc.hourly.temperature_2m[i]
        for i in stand_idxs
        if stand_fc and i < len(stand_fc.hourly.temperature_2m) and stand_fc.hourly.temperature_2m[i] is not None
    ]
    stand_temp_max = max(stand_temps) if stand_temps else -2.0
    fz_max = fz_range[1] if fz_range[1] is not None else 2000.0

    slf_wind_active = bool(
        slf_bulletin
        and any(p.lower() in ("wind_slab", "new_snow") for p in (slf_bulletin.problems or []))
    )
    snow_available = (
        (seven_day_memory is not None and seven_day_memory.snowfall_7d_cm >= 5.0)
        or stand_snow_24h >= 5.0
        or (snow_quality_flag in ("Dry / Cold Powder", "Dense / Heavy Powder"))
        or slf_wind_active
        or (tit2_snow_depth_cm is not None and tit2_snow_depth_cm >= 30.0 and max_gust >= 50.0)
    )
    transport_active = snow_available and (max_wind_speed >= 25.0 or max_gust >= 35.0)
    heavy_slab_risk = snow_available and (max_wind_speed >= 45.0 or max_gust >= 60.0)

    windward_4 = _closest_cardinal_4(dom_dir) if dom_dir is not None else None
    lee_dir = (dom_dir + 180.0) % 360.0 if dom_dir is not None else None
    lee_4 = _closest_cardinal_4(lee_dir) if lee_dir is not None else None
    lee_sector = _deg_to_cardinal(lee_dir) if lee_dir is not None else "N/A"

    wind_summary = WindLoadingSummary(
        dominant_wind_dir_deg=dom_dir,
        lee_sector=lee_sector,
        transport_active=transport_active,
        heavy_slab_risk=heavy_slab_risk,
    )

    slf_aspect_problems: dict[str, list[str]] = {}
    if slf_bulletin:
        if slf_bulletin.problem_details:
            for pd in slf_bulletin.problem_details:
                ptype = (pd.problem_type or "").lower()
                for a in pd.aspects or []:
                    slf_aspect_problems.setdefault(a.upper(), []).append(ptype)
        elif slf_bulletin.aspects:
            fallback_p = (slf_bulletin.problems[0].lower() if slf_bulletin.problems else "caution")
            for a in slf_bulletin.aspects:
                slf_aspect_problems.setdefault(a.upper(), []).append(fallback_p)

    overcast_sky = (
        (stand_sunshine_hours is not None and stand_sunshine_hours < 1.0)
        or (stand_cloud_cover_pct is not None and stand_cloud_cover_pct >= 85.0)
    )

    conditions: list[AspectCondition] = []
    for asp in ("N", "E", "S", "W"):
        gti_vals = aspect_gti_hourly.get(asp) or []
        valid_gti = [
            gti_vals[i]
            for i in (gti_day_idxs if gti_day_idxs else range(len(gti_vals)))
            if i < len(gti_vals) and gti_vals[i] is not None
        ]
        peak_gti = round(max(valid_gti), 1) if valid_gti else 0.0

        am_vals = [
            gti_vals[i]
            for i in gti_day_idxs
            if i < len(gti_vals) and gti_vals[i] is not None and len(times[i]) >= 13 and times[i][11:13].isdigit() and 8 <= int(times[i][11:13]) < 12
        ]
        pm_vals = [
            gti_vals[i]
            for i in gti_day_idxs
            if i < len(gti_vals) and gti_vals[i] is not None and len(times[i]) >= 13 and times[i][11:13].isdigit() and 12 <= int(times[i][11:13]) < 16
        ]
        am_mean = sum(am_vals) / len(am_vals) if am_vals else 0.0
        pm_mean = sum(pm_vals) / len(pm_vals) if pm_vals else 0.0

        if overcast_sky or peak_gti < 250.0:
            solar_load = "Low"
        elif peak_gti <= 500.0:
            if asp == "E":
                solar_load = "Mod AM"
            elif asp == "W":
                solar_load = "Mod PM"
            else:
                solar_load = "Mod AM" if am_mean >= pm_mean else "Mod PM"
        else:
            solar_load = "High"

        if not transport_active or dom_dir is None:
            wind_effect = "Sheltered"
        elif asp == windward_4:
            wind_effect = "Scoured"
        elif asp == lee_4:
            wind_effect = "Lee-Loaded"
        else:
            wind_effect = "Cross-Load"

        if wind_effect == "Lee-Loaded" and heavy_slab_risk:
            outlook = "Cold / Slab Risk"
        elif wind_effect == "Cross-Load" and heavy_slab_risk:
            outlook = "Wind-Pressed / Slab Risk"
        elif wind_effect == "Scoured":
            outlook = "Wind-Pressed"
        elif solar_load == "High" and (stand_temp_max > 1.0 or fz_max > 2500.0):
            outlook = "Breakable Crust"
        elif solar_load.startswith("Mod") and (stand_temp_max > -1.0 or fz_max > 2300.0):
            outlook = "AM Crust -> Soft"
        else:
            outlook = "Cold / Preserved"

        if asp in slf_aspect_problems and "Slab Risk" not in outlook:
            ptypes = slf_aspect_problems[asp]
            if any("wind_slab" in p for p in ptypes):
                tag = "SLF Wind Slab"
            elif any("new_snow" in p for p in ptypes):
                tag = "SLF New Snow"
            elif any("persistent" in p for p in ptypes):
                tag = "SLF Persistent"
            elif any("wet" in p for p in ptypes):
                tag = "SLF Wet Snow"
            else:
                tag = "SLF Caution"
            if outlook == "Cold / Preserved":
                outlook = f"Cold · {tag}"
            else:
                outlook = f"{outlook} · {tag}"

        conditions.append(
            AspectCondition(
                aspect=asp,  # type: ignore[arg-type]
                peak_gti_wm2=peak_gti,
                solar_load=solar_load,
                wind_effect=wind_effect,
                surface_outlook=outlook,
            )
        )

    return conditions, wind_summary


def compute_foehn_status(
    meteoswiss_lugano: Optional[MeteoSwissObservation],
    meteoswiss_north_foehn: Optional[MeteoSwissObservation],
    foehn_forecast_hourly: Optional[dict],
    target_date: Optional[date] = None,
    now: Optional[datetime] = None,
    is_evening_preview: bool = False,
) -> Optional[FoehnStatus]:
    """Classify Cross-Alpine Föhn / Stau regime from ΔP = P_Lugano - P_Altdorf."""
    live_delta: Optional[float] = None
    live_stations: Optional[str] = None
    live_is_stale = False

    if (
        meteoswiss_lugano
        and meteoswiss_north_foehn
        and meteoswiss_lugano.pressure_qff_hpa is not None
        and meteoswiss_north_foehn.pressure_qff_hpa is not None
    ):
        live_is_stale = meteoswiss_lugano.is_stale or meteoswiss_north_foehn.is_stale
        live_delta = round(
            meteoswiss_lugano.pressure_qff_hpa - meteoswiss_north_foehn.pressure_qff_hpa, 1
        )
        live_stations = f"{meteoswiss_lugano.station_id}-{meteoswiss_north_foehn.station_id}"

    fc_peak: Optional[float] = None
    fc_min: Optional[float] = None
    peak_idx: Optional[int] = None
    min_idx: Optional[int] = None
    peak_day: Optional[str] = None
    stau_day: Optional[str] = None
    if foehn_forecast_hourly:
        lug_p = foehn_forecast_hourly.get("lugano") or []
        alt_p = foehn_forecast_hourly.get("altdorf") or []
        f_times = foehn_forecast_hourly.get("time") or []
        if f_times and target_date is not None:
            f_idxs = _day_indices(f_times, target_date, fallback_len=min(len(lug_p), len(alt_p)))
        elif f_times and now is not None:
            s_idx = _start_index_for_now(f_times, now)
            f_idxs = list(range(s_idx, min(s_idx + 144, len(lug_p), len(alt_p))))
        else:
            f_idxs = list(range(min(144, len(lug_p), len(alt_p))))
        pairs = [
            (i, round(lug_p[i] - alt_p[i], 1))
            for i in f_idxs
            if i < len(lug_p) and i < len(alt_p) and lug_p[i] is not None and alt_p[i] is not None
        ]
        if pairs:
            peak_idx, fc_peak = max(pairs, key=lambda x: x[1])
            min_idx, fc_min = min(pairs, key=lambda x: x[1])
            if target_date is None and f_times:
                if fc_peak >= 4.0 and peak_idx < len(f_times):
                    try:
                        peak_day = date.fromisoformat(f_times[peak_idx][:10]).strftime("%a %b %-d")
                    except ValueError:
                        pass
                if fc_min <= -4.0 and min_idx < len(f_times):
                    try:
                        stau_day = date.fromisoformat(f_times[min_idx][:10]).strftime("%a %b %-d")
                    except ValueError:
                        pass

    if live_delta is None and fc_peak is None:
        return None

    if (is_evening_preview or target_date is None) and fc_peak is not None:
        ref_peak = fc_peak
        ref_min = fc_min if fc_min is not None else fc_peak
    else:
        ref_peak = max(
            [v for v in (live_delta if not live_is_stale else None, fc_peak) if v is not None],
            default=0.0,
        )
        ref_min = min(
            [v for v in (live_delta if not live_is_stale else None, fc_min) if v is not None],
            default=0.0,
        )

    if (
        target_date is None
        and ref_peak >= 4.0
        and ref_min <= -4.0
        and peak_idx is not None
        and min_idx is not None
    ):
        if peak_idx < min_idx:
            regime = (
                "Strong South Föhn → North Stau"
                if ref_peak > 8.0
                else "South Föhn → North Stau"
            )
        else:
            regime = "North Stau → South Föhn"
    elif ref_peak > 8.0:
        regime = "Strong South Föhn"
    elif ref_peak >= 4.0:
        regime = "Moderate South Föhn"
    elif ref_min < -4.0:
        regime = "North Stau"
    else:
        regime = "Neutral"

    parts = []
    if live_delta is not None:
        stale_tag = " (stale)" if live_is_stale else ""
        parts.append(f"Live {live_stations}: {live_delta:+.1f} hPa{stale_tag}")
    if target_date is None and (peak_day or stau_day):
        fc_bits = []
        if peak_day and fc_peak is not None:
            fc_bits.append(f"Peak {fc_peak:+.1f} hPa ({peak_day})")
        if stau_day and fc_min is not None:
            fc_bits.append(f"North Stau {fc_min:+.1f} hPa ({stau_day})")
        parts.append(" · ".join(fc_bits))
    elif fc_peak is not None and fc_min is not None:
        parts.append(f"Fcst range: {fc_min:+.1f} to {fc_peak:+.1f} hPa")
    summary = " | ".join(parts)

    return FoehnStatus(
        live_delta_hpa=live_delta,
        live_stations=live_stations,
        live_is_stale=live_is_stale,
        forecast_peak_delta_hpa=fc_peak,
        forecast_min_delta_hpa=fc_min,
        peak_day=peak_day,
        stau_day=stau_day,
        regime=regime,
        summary=summary,
    )


ENGELBERG_SECTORS: dict[str, list[dict[str, str]]] = {
    "high_alpine": [
        {"name": "Titlis Glacier / Steinberg", "aspect": "N/NE", "elev": "2400–3020m"},
    ],
    "mid_alpine": [
        {"name": "Laub", "aspect": "NW", "elev": "1800–2500m"},
        {"name": "Jochstock / Sulz", "aspect": "N/NW", "elev": "2200–2560m"},
        {"name": "Steintal", "aspect": "S/SE", "elev": "2000–2500m"},
    ],
    "sheltered": [
        {"name": "Trübsee trees & Älplerseil", "aspect": "Var", "elev": "1800–2200m"},
        {"name": "Brunni: Brunnihütte → Ristis", "aspect": "S/SE", "elev": "1600–1860m"},
        {"name": "Brunni: Ristis → Valley Station", "aspect": "S/SE", "elev": "1000–1600m"},
    ],
}

_TICKER_CAUTION_KEYWORDS = ("verspät", "geschlossen", "wind", "sturm", "delay", "closed")
_SLF_LEE_PROBLEMS = {"wind_slab", "persistent_weak_layers", "new_snow"}


def compute_sector_exposure(
    slf_bulletin: Optional[SLFAvalancheBulletin],
    titlis_live: Optional[TitlisLiveStatus],
    brunni_live: Optional[BrunniLiveStatus],
    wind_hold_risk: str,
    foehn_status: Optional[FoehnStatus],
    stand_snow: SnowfallRollup,
    fz_range: tuple[Optional[float], Optional[float]],
    snow_quality_flag: str,
    valley_snow: Optional[ValleySnowTelemetry] = None,
    is_evening_preview: bool = False,
) -> SectorExposureSummary:
    """Compute deterministic, SLF-gated sector exposure & sheltered fallback summary."""
    danger = slf_bulletin.danger_rating if slf_bulletin else None
    problems = {p.lower() for p in (slf_bulletin.problems or [])} if slf_bulletin else set()
    slf_high = (danger is not None and danger >= 3) or bool(problems & _SLF_LEE_PROBLEMS)

    ticker_text = (titlis_live.live_ticker or "") if titlis_live else ""
    ticker_caution = (
        False
        if is_evening_preview
        else any(kw in ticker_text.lower() for kw in _TICKER_CAUTION_KEYWORDS)
    )

    foehn_strong = bool(
        foehn_status and any(k in foehn_status.regime.lower() for k in ("strong", "active"))
    )
    heavy_snow = max(stand_snow.h24_cm, stand_snow.overnight_cm) >= 20.0
    storm_or_hold = (
        wind_hold_risk == "High"
        or foehn_strong
        or ticker_caution
        or (heavy_snow and danger is not None and danger >= 3)
    )

    # 1. Snow preservation line (never prescriptive "safe to ski")
    if slf_high:
        snow_preservation_line = (
            "N/NE high-alpine & NW bowls (Steinberg, Laub, Sulz): best cold-snow preservation, "
            "but SLF Caution — lee/slab risk on steep terrain."
        )
    else:
        snow_preservation_line = (
            "N/NE & NW aspects (Steinberg 2400–3020m, Laub 1800–2500m, Sulz 2200–2560m) "
            "hold the least wind-scoured / coldest snow; Steintal (S/SE) sees earlier solar softening."
        )

    # 2. Sheltered / storm-day fallback line (explicitly including Brunni)
    valley_rain_out = snow_quality_flag == "Rain Crust Risk" or (
        fz_range[1] is not None and fz_range[1] > 1600.0
    )
    valley_closed = (
        False
        if is_evening_preview
        else (brunni_live is not None and brunni_live.valley_run_open is False)
    )
    valley_label = "Brunni: Ristis → Valley Station (1000–1600m)"
    valley_exit_note: Optional[str] = None

    include_valley_in_fallback = True
    if valley_snow is not None and valley_snow.snow_depth_cm is not None:
        hs = valley_snow.snow_depth_cm
        dh = valley_snow.snow_depth_change_24h_cm or 0.0
        temp = valley_snow.temp_c
        hs_str = f"{hs:.0f}"

        if hs < 15.0:
            include_valley_in_fallback = False
            valley_exit_note = (
                f"Thin/bare valley exits ({hs_str} cm at ENG 1036m — "
                f"Brunni valley run & lower Galtiberg forest trail unskiable/rocky)."
            )
        elif temp is not None and temp > 2.0 and valley_rain_out:
            include_valley_in_fallback = False
            valley_exit_note = (
                f"Warm/wet valley exits ({hs_str} cm, {temp:+.1f}°C at ENG 1036m — "
                f"Brunni valley run & lower Galtiberg forest trail unskiable/wet)."
            )
        elif (hs >= 30.0 or (hs >= 20.0 and dh >= 15.0)) and (temp is None or temp <= 1.5):
            if valley_closed:
                valley_label += " (closed per Brunni live)"
        elif 15.0 <= hs < 30.0 and (temp is None or temp <= 2.0):
            valley_label += f" (thin valley base: {hs_str} cm at ENG 1036m)"
        else:
            valley_label += " (warm/wet at ENG 1036m)"

        if 15.0 <= hs < 20.0:
            valley_exit_note = (
                f"Thin valley exits ({hs_str} cm at ENG 1036m — "
                f"expect thin cover/sharks on lower Galtiberg forest trail & Brunni valley exit)."
            )
    else:
        if valley_closed or valley_rain_out:
            valley_label += " (check lower snow/valley run)"

    if not is_evening_preview and brunni_live is not None and not brunni_live.is_stale:
        if brunni_live.ristis_cablecar_open is False:
            brunni_fallback_str = None
            brunni_closed_note = " (Brunni cable car closed today per live status)"
        elif brunni_live.brunnihuette_chair_open is False:
            brunni_fallback_str = "Brunni: Ristis / Klostermatte"
            brunni_closed_note = ""
        else:
            brunni_fallback_str = "Brunni: Brunnihütte → Ristis (1600–1860m)"
            brunni_closed_note = ""
    else:
        brunni_fallback_str = "Brunni: Brunnihütte → Ristis (1600–1860m)"
        brunni_closed_note = ""

    fallback_spots = ["Trübsee trees & Älplerseil (1800–2200m)"]
    if brunni_fallback_str:
        fallback_spots.append(brunni_fallback_str)
    if include_valley_in_fallback:
        fallback_spots.append(valley_label)

    if len(fallback_spots) > 1:
        spots_text = ", ".join(fallback_spots[:-1]) + ", and " + fallback_spots[-1]
    else:
        spots_text = fallback_spots[0]

    if storm_or_hold:
        sheltered_fallback_line = (
            f"Storm/wind-hold priority: {spots_text} "
            f"for wind shelter & flat-light contrast.{brunni_closed_note}"
        )
    else:
        sheltered_fallback_line = (
            f"{spots_text} offer sheltered tree/meadow contrast.{brunni_closed_note}"
        )

    # 3. Ops / SLF gate caution line
    caution_reasons: list[str] = []
    if danger is not None and danger >= 3:
        caution_reasons.append(f"SLF Level {danger}")
    if wind_hold_risk == "High":
        caution_reasons.append("High wind-hold")
    if ticker_caution:
        caution_reasons.append("Titlis Live-Ticker flags wind/delays")

    ops_caution_line = (
        f"Gate active ({', '.join(caution_reasons)}): prioritize sheltered/low-angle fallbacks."
        if caution_reasons
        else None
    )

    return SectorExposureSummary(
        snow_preservation_line=snow_preservation_line,
        sheltered_fallback_line=sheltered_fallback_line,
        ops_caution_line=ops_caution_line,
        valley_exit_note=valley_exit_note,
    )


def _evaluate_guide_report_weather_reset(
    guide_report: Optional[GuideFieldReport],
    now: datetime,
    stand_memory_hourly: Optional[HourlyForecast],
    imis_stations: Optional[list[IMISStationReading]],
) -> None:
    """Tag guide_report with post_report_weather_reset if significant snow or warm rain occurred after report_date."""
    if guide_report is None:
        return

    now_zurich = now.astimezone(ZoneInfo("Europe/Zurich")) if now.tzinfo else now.replace(tzinfo=ZoneInfo("Europe/Zurich"))
    today_zurich = now_zurich.date()

    snow_after_report_cm = 0.0
    warm_rain_after_report = False
    warm_hours = 0
    max_post_gust = 0.0

    if stand_memory_hourly and stand_memory_hourly.time:
        for idx, t_str in enumerate(stand_memory_hourly.time):
            t_dt = datetime.fromisoformat(t_str)
            t_date = t_dt.astimezone(ZoneInfo("Europe/Zurich")).date() if t_dt.tzinfo else t_dt.date()
            if guide_report.report_date < t_date <= today_zurich:
                sf = (
                    stand_memory_hourly.snowfall[idx]
                    if idx < len(stand_memory_hourly.snowfall)
                    else None
                )
                if sf is not None and sf > 0:
                    snow_after_report_cm += sf
                fl = (
                    stand_memory_hourly.freezing_level_height[idx]
                    if idx < len(stand_memory_hourly.freezing_level_height)
                    else None
                )
                pr = (
                    stand_memory_hourly.precipitation[idx]
                    if idx < len(stand_memory_hourly.precipitation)
                    else None
                )
                if fl is not None and pr is not None and fl > 2400.0 and pr >= 1.0:
                    warm_rain_after_report = True
                t2m = (
                    stand_memory_hourly.temperature_2m[idx]
                    if idx < len(stand_memory_hourly.temperature_2m)
                    else None
                )
                if t2m is not None and t2m > 2.0:
                    warm_hours += 1
                wg = (
                    stand_memory_hourly.wind_gusts_10m[idx]
                    if idx < len(stand_memory_hourly.wind_gusts_10m)
                    else None
                )
                if wg is not None and wg > max_post_gust:
                    max_post_gust = wg

    tit2_delta = None
    if guide_report.age_days >= 1 and imis_stations:
        for st in imis_stations:
            if st.station_code == "TIT2" and st.snow_depth_24h_delta_cm is not None:
                tit2_delta = st.snow_depth_24h_delta_cm
                break

    if snow_after_report_cm >= 15.0 or (tit2_delta is not None and tit2_delta >= 15.0):
        guide_report.post_report_weather_reset = True
        guide_report.weather_reset_reason = "pre-storm — surface changed"
    elif warm_rain_after_report:
        guide_report.post_report_weather_reset = True
        guide_report.weather_reset_reason = "pre-storm — warm/rain reset"
    elif max_post_gust >= 70.0:
        guide_report.post_report_weather_reset = True
        guide_report.weather_reset_reason = "post-report Föhn/wind reset"
    elif warm_hours >= 6:
        guide_report.post_report_weather_reset = True
        guide_report.weather_reset_reason = "post-report warm reset"


def compute_analytics(
    mode: str,
    forecasts: dict[str, OpenMeteoPointForecast],
    now: Optional[datetime] = None,
    meteoswiss_titlis: Optional[MeteoSwissObservation] = None,
    imis_stations: Optional[list[IMISStationReading]] = None,
    ensemble_snowfall_hourly: Optional[dict] = None,
    stand_memory_hourly: Optional[HourlyForecast] = None,
    aspect_gti_hourly: Optional[dict] = None,
    foehn_forecast_hourly: Optional[dict] = None,
    meteoswiss_lugano: Optional[MeteoSwissObservation] = None,
    meteoswiss_north_foehn: Optional[MeteoSwissObservation] = None,
    slf_bulletin: Optional[SLFAvalancheBulletin] = None,
    titlis_live: Optional[TitlisLiveStatus] = None,
    brunni_live: Optional[BrunniLiveStatus] = None,
    valley_snow: Optional[ValleySnowTelemetry] = None,
    guide_report: Optional[GuideFieldReport] = None,
    target_date: Optional[date] = None,
    is_evening_preview: bool = False,
) -> AnalyticsSummary:
    """Compute all deterministic freeride metrics from Open-Meteo forecasts."""
    now = now or datetime.now()
    resolved_target = target_date or now.date()
    evening_preview = bool(
        is_evening_preview or (mode == "tactical" and resolved_target > now.date())
    )
    day_start = (
        datetime.combine(resolved_target, time(0, 0), tzinfo=now.tzinfo)
        if mode == "tactical"
        else now
    )
    anchor_now = day_start if mode == "tactical" else now
    tactical_target = resolved_target if mode == "tactical" else None

    if mode == "strategic":
        truebsee_fc = (
            forecasts.get("truebsee_ecmwf_ifs")
            or forecasts.get("truebsee_gfs_seamless")
            or forecasts.get("truebsee_meteoswiss_icon_ch2")
        )
        stand_fc = (
            forecasts.get("stand_ecmwf_ifs")
            or forecasts.get("stand_gfs_seamless")
            or forecasts.get("stand_meteoswiss_icon_ch2")
        )
    else:
        truebsee_fc = (
            forecasts.get("truebsee_icon_ch1")
            or forecasts.get("truebsee_icon_ch2")
            or forecasts.get("truebsee_meteoswiss_icon_ch2")
            or forecasts.get("truebsee_ecmwf_ifs")
        )
        stand_fc = (
            forecasts.get("stand_icon_ch1")
            or forecasts.get("stand_icon_ch2")
            or forecasts.get("stand_meteoswiss_icon_ch2")
            or forecasts.get("stand_ecmwf_ifs")
        )
    titlis_fc = forecasts.get("titlis_icon_ch1")

    truebsee_h = truebsee_fc.hourly if truebsee_fc else None
    stand_h = stand_fc.hourly if stand_fc else None
    titlis_h = titlis_fc.hourly if titlis_fc else None

    truebsee_roll = (
        _compute_snow_rollup(truebsee_h, anchor_now, target_date=tactical_target)
        if truebsee_h
        else SnowfallRollup()
    )
    stand_roll = (
        _compute_snow_rollup(stand_h, anchor_now, target_date=tactical_target)
        if stand_h
        else SnowfallRollup()
    )

    if mode == "tactical":
        tb_ch2 = forecasts.get("truebsee_icon_ch2")
        if tb_ch2 and truebsee_h:
            rem_tb = len(truebsee_h.time) - _start_index_for_now(truebsee_h.time, anchor_now)
            if rem_tb < 72:
                tb_ch2_roll = _compute_snow_rollup(tb_ch2.hourly, anchor_now, target_date=tactical_target)
                if rem_tb < 48:
                    truebsee_roll.h48_cm = tb_ch2_roll.h48_cm
                truebsee_roll.h72_cm = tb_ch2_roll.h72_cm
                truebsee_roll.h144_cm = tb_ch2_roll.h144_cm
        st_ch2 = forecasts.get("stand_icon_ch2")
        if st_ch2 and stand_h:
            rem_st = len(stand_h.time) - _start_index_for_now(stand_h.time, anchor_now)
            if rem_st < 72:
                st_ch2_roll = _compute_snow_rollup(st_ch2.hourly, anchor_now, target_date=tactical_target)
                if rem_st < 48:
                    stand_roll.h48_cm = st_ch2_roll.h48_cm
                stand_roll.h72_cm = st_ch2_roll.h72_cm
                stand_roll.h144_cm = st_ch2_roll.h144_cm

    # Seven-day memory & prior-day melt signal (computed early for snow quality, matrix, physics & bluebird)
    seven_day_memory = compute_seven_day_memory(stand_memory_hourly, now, target_date=tactical_target)
    prior_day_signal = (
        _extract_prior_day_melt_signal(
            truebsee_h,
            stand_h,
            stand_memory_hourly,
            imis_stations,
            resolved_target,
            is_evening_preview=evening_preview,
        )
        if mode == "tactical"
        else None
    )
    tit2_delta = next(
        (
            s.snow_depth_24h_delta_cm
            for s in (imis_stations or [])
            if s.station_code == "TIT2" and s.snow_depth_24h_delta_cm is not None
        ),
        None,
    )
    recent_fresh_snow = bool(
        (seven_day_memory is not None and seven_day_memory.snowfall_7d_cm >= 10.0)
        or (tit2_delta is not None and tit2_delta >= 10.0)
        or (prior_day_signal is not None and prior_day_signal["prior_day_snow_cm"] >= 10.0)
    )

    quality_flag, fz_range = _assess_snow_quality(
        truebsee_h,
        stand_h,
        anchor_now,
        horizon_hours=24 if mode == "tactical" else 48,
        target_date=tactical_target,
        prior_day_signal=prior_day_signal,
        overnight_snow_cm=stand_roll.overnight_cm,
    )
    wind_risk, max_gust, dom_dir, aspect_note = _assess_wind(
        stand_h,
        titlis_h,
        now,
        horizon_hours=24 if mode == "tactical" else 36,
        ski_hours_only=(mode == "tactical"),
        target_date=tactical_target,
        is_evening_preview=evening_preview,
    )

    # Model spread & daily outlook (strategic)
    model_spread = None
    daily_outlook: list[DailyOutlookRow] = []
    bluebird: list[BluebirdCandidate] = []

    if mode == "strategic":
        icon_h = forecasts["stand_meteoswiss_icon_ch2"].hourly if "stand_meteoswiss_icon_ch2" in forecasts else None
        ecmwf_h = forecasts["stand_ecmwf_ifs"].hourly if "stand_ecmwf_ifs" in forecasts else None
        gfs_h = forecasts["stand_gfs_seamless"].hourly if "stand_gfs_seamless" in forecasts else None
        tb_icon_h = forecasts["truebsee_meteoswiss_icon_ch2"].hourly if "truebsee_meteoswiss_icon_ch2" in forecasts else None
        tb_ecmwf_h = forecasts["truebsee_ecmwf_ifs"].hourly if "truebsee_ecmwf_ifs" in forecasts else None
        tb_gfs_h = forecasts["truebsee_gfs_seamless"].hourly if "truebsee_gfs_seamless" in forecasts else None

        icon_72h = (
            _sum_slice(icon_h.snowfall, _start_index_for_now(icon_h.time, anchor_now), _start_index_for_now(icon_h.time, anchor_now) + 72)
            if icon_h
            else None
        )
        ecmwf_72h = (
            _sum_slice(ecmwf_h.snowfall, _start_index_for_now(ecmwf_h.time, anchor_now), _start_index_for_now(ecmwf_h.time, anchor_now) + 72)
            if ecmwf_h
            else None
        )
        gfs_72h = (
            _sum_slice(gfs_h.snowfall, _start_index_for_now(gfs_h.time, anchor_now), _start_index_for_now(gfs_h.time, anchor_now) + 72)
            if gfs_h
            else None
        )
        ecmwf_144h = (
            _sum_slice(ecmwf_h.snowfall, _start_index_for_now(ecmwf_h.time, anchor_now), _start_index_for_now(ecmwf_h.time, anchor_now) + 144)
            if ecmwf_h
            else None
        )
        gfs_144h = (
            _sum_slice(gfs_h.snowfall, _start_index_for_now(gfs_h.time, anchor_now), _start_index_for_now(gfs_h.time, anchor_now) + 144)
            if gfs_h
            else None
        )
        s72 = [v for v in (icon_72h, ecmwf_72h, gfs_72h) if v is not None]
        s144 = [v for v in (ecmwf_144h, gfs_144h) if v is not None]
        if s72:
            spread72 = max(s72) - min(s72)
            ratio72 = spread72 / max(median(s72), 10.0)
            conf_72 = "High" if (spread72 < 8.0 or ratio72 < 0.25) else ("Medium" if ratio72 < 0.50 else "Low")
            conf = conf_72
            if len(s144) >= 2 and max(s144) >= 15.0:
                spread144 = max(s144) - min(s144)
                ratio144 = spread144 / max(median(s144), 10.0)
                conf_144 = "High" if (spread144 < 10.0 or ratio144 < 0.25) else ("Medium" if ratio144 < 0.55 else "Low")
                rank = {"Low": 0, "Medium": 1, "High": 2}
                conf = conf_144 if rank[conf_144] < rank[conf_72] else conf_72
            model_spread = ModelSpread(
                min_72h_cm=min(s72),
                median_72h_cm=round(median(s72), 1),
                max_72h_cm=max(s72),
                min_144h_cm=min(s144) if s144 else min(s72),
                median_144h_cm=round(median(s144), 1) if s144 else round(median(s72), 1),
                max_144h_cm=max(s144) if s144 else max(s72),
                icon_72h_cm=icon_72h,
                ecmwf_72h_cm=ecmwf_72h,
                gfs_72h_cm=gfs_72h,
                ecmwf_144h_cm=ecmwf_144h,
                gfs_144h_cm=gfs_144h,
                confidence=conf,
            )
        daily_outlook = _compute_daily_outlook(
            icon_h,
            ecmwf_h,
            gfs_h,
            truebsee_icon=tb_icon_h,
            truebsee_ecmwf=tb_ecmwf_h,
            truebsee_gfs=tb_gfs_h,
            now=anchor_now,
        )
        bluebird = _detect_bluebird_days(
            ecmwf_h or gfs_h or icon_h,
            daily_outlook,
            seven_day_memory=seven_day_memory,
        )

    # AlpsPass comparison
    alpspass: list[AlpsPassComparison] = []
    eng_72h = stand_roll.h72_cm
    eng_144h = stand_roll.h144_cm
    eng_gust_72h = (
        _max_ski_hour_gust(stand_h, _start_index_for_now(stand_h.time, anchor_now), 72)
        if mode == "strategic" and stand_h
        else max_gust
    )
    for key, pt in ALPSPASS_POINTS.items():
        fc = forecasts.get(f"alpspass_{key}")
        if not fc:
            continue
        ap_start = _start_index_for_now(fc.hourly.time, anchor_now)
        s72 = _sum_slice(fc.hourly.snowfall, ap_start, ap_start + 72)
        s144 = _sum_slice(fc.hourly.snowfall, ap_start, ap_start + 144)
        if mode == "tactical":
            target_day_str = resolved_target.strftime("%Y-%m-%d")
            ski_idxs = [
                i
                for i, t in enumerate(fc.hourly.time)
                if t.startswith(target_day_str) and len(t) >= 13 and t[11:13].isdigit() and 8 <= int(t[11:13]) <= 17
            ]
            gusts = [
                fc.hourly.wind_gusts_10m[i]
                for i in (ski_idxs or range(ap_start, min(ap_start + 24, len(fc.hourly.wind_gusts_10m))))
                if i < len(fc.hourly.wind_gusts_10m) and fc.hourly.wind_gusts_10m[i] is not None
            ]
            mg = round(max(gusts), 1) if gusts else 0.0
            delta = round(s72 - eng_72h, 1)
            delta_144 = None
            better = delta >= ALPSPASS_SNOW_DELTA_CM or (wind_risk == "High" and mg < WIND_HOLD_LOW_MAX_KMH)
            reason = None
            if delta >= ALPSPASS_SNOW_DELTA_CM:
                reason = f"+{delta:.0f}cm more 72h snow than Engelberg"
            elif wind_risk == "High" and mg < WIND_HOLD_LOW_MAX_KMH:
                reason = f"Calmer winds ({mg:.0f} km/h gusts vs Titlis {max_gust:.0f} km/h)"
        else:
            mg = _max_ski_hour_gust(fc.hourly, ap_start, 72)
            delta = round(s72 - eng_72h, 1)
            delta_144 = round(s144 - eng_144h, 1)
            eng_windy = eng_gust_72h >= WIND_HOLD_MODERATE_MAX_KMH
            better = (
                delta >= ALPSPASS_SNOW_DELTA_CM
                or delta_144 >= ALPSPASS_SNOW_DELTA_CM
                or (eng_windy and mg < WIND_HOLD_LOW_MAX_KMH)
            )
            reason = None
            if delta >= ALPSPASS_SNOW_DELTA_CM:
                reason = f"+{delta:.0f}cm more 72h snow than Engelberg"
            elif delta_144 >= ALPSPASS_SNOW_DELTA_CM:
                reason = f"+{delta_144:.0f}cm more 144h snow than Engelberg"
            elif eng_windy and mg < WIND_HOLD_LOW_MAX_KMH:
                reason = f"Calmer winds ({mg:.0f} km/h gusts vs Engelberg {eng_gust_72h:.0f} km/h)"
        alpspass.append(
            AlpsPassComparison(
                resort_key=key,
                resort_name=pt.name,
                elevation_m=pt.elevation_m,
                snow_72h_cm=s72,
                snow_144h_cm=s144,
                max_gust_72h_kmh=mg,
                snow_delta_vs_engelberg_72h_cm=delta,
                snow_delta_vs_engelberg_144h_cm=delta_144,
                is_notably_better=better,
                reason=reason,
            )
        )

    # Wave 1 tactical precision metrics
    elev_matrix, vis_rec = (
        _compute_elevation_matrix(
            truebsee_fc,
            stand_fc,
            titlis_fc,
            anchor_now,
            prior_day_signal=prior_day_signal,
            target_date=resolved_target,
        )
        if mode == "tactical"
        else ([], "")
    )
    intraday = (
        _compute_intraday_windows(stand_fc, titlis_fc, anchor_now)
        if mode == "tactical"
        else []
    )
    foehn_status = compute_foehn_status(
        meteoswiss_lugano=meteoswiss_lugano,
        meteoswiss_north_foehn=meteoswiss_north_foehn,
        foehn_forecast_hourly=foehn_forecast_hourly,
        target_date=tactical_target,
        now=anchor_now,
        is_evening_preview=evening_preview,
    )

    # Föhn Summit Wind-Hold Risk Override: never label Titlis wind risk as Low
    # when Strong South Föhn is active.
    if evening_preview:
        strong_south_foehn = bool(
            foehn_status
            and (
                (foehn_status.forecast_peak_delta_hpa is not None and foehn_status.forecast_peak_delta_hpa >= 7.0)
                or "Strong South Föhn" in foehn_status.regime
            )
        )
    else:
        strong_south_foehn = bool(
            foehn_status
            and (
                (foehn_status.live_delta_hpa is not None and foehn_status.live_delta_hpa >= 6.0)
                or (foehn_status.forecast_peak_delta_hpa is not None and foehn_status.forecast_peak_delta_hpa >= 7.0)
                or "Strong South Föhn" in foehn_status.regime
            )
        )
    if strong_south_foehn:
        live_summit_gust = (
            0.0
            if evening_preview
            else (
                meteoswiss_titlis.wind_gust_kmh
                if meteoswiss_titlis and not meteoswiss_titlis.is_stale and meteoswiss_titlis.wind_gust_kmh is not None
                else 0.0
            )
        )
        if max(max_gust, live_summit_gust) >= WIND_HOLD_MODERATE_MAX_KMH:
            wind_risk = "High"
        elif wind_risk == "Low":
            wind_risk = "Moderate"

    live_wind_warning: Optional[str] = None
    if (
        mode == "tactical"
        and not evening_preview
        and meteoswiss_titlis is not None
        and not meteoswiss_titlis.is_stale
        and meteoswiss_titlis.wind_gust_kmh is not None
    ):
        live_tier = _wind_hold_tier(meteoswiss_titlis.wind_gust_kmh)
        if _WIND_TIER_RANK[live_tier] > _WIND_TIER_RANK[wind_risk]:
            live_wind_warning = (
                f"Live Titlis gust {meteoswiss_titlis.wind_gust_kmh:.0f} km/h ({live_tier} tier) "
                f"exceeds forecast {wind_risk} ({max_gust:.0f} km/h) — verify Titlis Live for upper-lift holds."
            )

    surf_physics = (
        _compute_surface_physics(
            meteoswiss_titlis,
            imis_stations or [],
            fz_range,
            foehn_status=foehn_status,
            elev_matrix=elev_matrix,
            max_gust_kmh=max_gust,
            truebsee_fc=truebsee_fc,
            stand_fc=stand_fc,
            target_date=resolved_target,
            is_evening_preview=evening_preview,
            prior_day_signal=prior_day_signal,
            recent_fresh_snow=recent_fresh_snow,
            stand_overnight_cm=stand_roll.overnight_cm,
            truebsee_overnight_cm=truebsee_roll.overnight_cm,
        )
        if mode == "tactical"
        else None
    )

    storm_confidence = compute_storm_confidence(ensemble_snowfall_hourly, now) if mode == "strategic" else None
    tit2_depth = next(
        (s.snow_depth_cm for s in (imis_stations or []) if s.station_code == "TIT2" and s.snow_depth_cm is not None),
        None,
    )
    stand_band = next((b for b in elev_matrix if b.band_key == "stand"), None)
    aspect_conditions, wind_loading = (
        compute_aspect_matrix(
            aspect_gti_hourly=aspect_gti_hourly,
            stand_fc=stand_fc,
            titlis_fc=titlis_fc,
            dom_dir=dom_dir,
            max_gust=max_gust,
            stand_snow_72h=stand_roll.h72_cm,
            seven_day_memory=seven_day_memory,
            fz_range=fz_range,
            stand_snow_24h=stand_roll.h24_cm,
            snow_quality_flag=quality_flag,
            target_date=resolved_target if mode == "tactical" else None,
            slf_bulletin=slf_bulletin,
            tit2_snow_depth_cm=tit2_depth,
            stand_cloud_cover_pct=stand_band.cloud_cover_pct if stand_band else None,
            stand_sunshine_hours=stand_band.sunshine_hours if stand_band else None,
        )
        if mode == "tactical"
        else ([], None)
    )
    sector_exposure = (
        compute_sector_exposure(
            slf_bulletin=slf_bulletin,
            titlis_live=titlis_live,
            brunni_live=brunni_live,
            wind_hold_risk=wind_risk,
            foehn_status=foehn_status,
            stand_snow=stand_roll,
            fz_range=fz_range,
            snow_quality_flag=quality_flag,
            valley_snow=valley_snow,
            is_evening_preview=evening_preview,
        )
        if mode == "tactical"
        else None
    )

    slf_covers_target_date, slf_validity_note = (
        _check_slf_target_coverage(slf_bulletin, resolved_target)
        if mode == "tactical"
        else (None, None)
    )

    _evaluate_guide_report_weather_reset(
        guide_report=guide_report,
        now=now,
        stand_memory_hourly=stand_memory_hourly,
        imis_stations=imis_stations,
    )

    return AnalyticsSummary(
        truebsee_snow=truebsee_roll,
        stand_snow=stand_roll,
        snow_quality_flag=quality_flag,
        freezing_level_range_m=fz_range,
        wind_hold_risk=wind_risk,
        max_gust_kmh=max_gust,
        live_wind_warning=live_wind_warning,
        dominant_wind_dir_deg=dom_dir,
        aspect_loading_note=aspect_note,
        model_spread=model_spread,
        bluebird_candidates=bluebird,
        alpspass=alpspass,
        daily_outlook=daily_outlook,
        elevation_matrix=elev_matrix,
        visibility_recommendation=vis_rec,
        intraday_windows=intraday,
        surface_physics=surf_physics,
        storm_confidence=storm_confidence,
        seven_day_memory=seven_day_memory,
        aspect_conditions=aspect_conditions,
        wind_loading=wind_loading,
        foehn_status=foehn_status,
        sector_exposure=sector_exposure,
        slf_covers_target_date=slf_covers_target_date,
        slf_validity_note=slf_validity_note,
    )
