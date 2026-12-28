"""Automated outcome collector and forward-logged backtest scorer."""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import httpx

from freeride_brief.config import (
    BACKTEST_SCORECARD_URL,
    ENGELBERG_POINTS,
    WIND_HOLD_LOW_MAX_KMH,
    WIND_HOLD_MODERATE_MAX_KMH,
    get_settings,
)
from freeride_brief.fetchers.guide_report import fetch_guide_report_for_date
from freeride_brief.fetchers.meteoswiss_ogd import (
    fetch_meteoswiss_station,
    fetch_meteoswiss_valley_snow,
)
from freeride_brief.fetchers.open_meteo import OPEN_METEO_URL
from freeride_brief.fetchers.slf_avalanche import fetch_slf_bulletin
from freeride_brief.fetchers.slf_imis import fetch_imis_stations
from freeride_brief.fetchers.titlis_live import fetch_titlis_live
from freeride_brief.guide_outcome import extract_guide_outcome
from freeride_brief.history import (
    DailyOutcomeRecord,
    GuideOutcomeRecord,
    ManualOutcomeRecord,
    SavedAnalysisRecord,
    guide_outcome_relative_path,
    load_analyses,
    load_guide_outcomes,
    load_manual_outcomes,
    load_outcomes,
    outcome_relative_path,
    save_guide_outcome_record,
    save_outcome_record,
    write_json_atomic,
)

ZURICH = ZoneInfo("Europe/Zurich")
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
RAIN_EVENT_THRESHOLD_MM = 0.2


def _fetch_point_day_hourly(
    client: httpx.Client,
    point_key: str,
    target_date: date,
    now_zurich: datetime,
    warnings: list[str],
) -> tuple[Optional[dict[str, list[Any]]], Optional[str]]:
    """Fetch hourly weather for one Engelberg point on target_date (past_days first, archive fallback)."""
    pt = ENGELBERG_POINTS[point_key]
    age_days = (now_zurich.date() - target_date).days
    date_str = target_date.isoformat()

    hourly_vars = (
        "temperature_2m,precipitation,snowfall,rain,wind_gusts_10m,"
        "cloud_cover,sunshine_duration"
    )
    if 0 <= age_days <= 7:
        try:
            resp = client.get(
                OPEN_METEO_URL,
                params={
                    "latitude": pt.lat,
                    "longitude": pt.lon,
                    "elevation": pt.elevation_m,
                    "hourly": hourly_vars + ",freezing_level_height",
                    "past_days": max(age_days, 1),
                    "forecast_days": 1,
                    "timezone": "Europe/Zurich",
                },
            )
            resp.raise_for_status()
            hourly = resp.json().get("hourly", {})
            if hourly.get("time") and any(t.startswith(date_str) for t in hourly["time"]):
                return hourly, "open_meteo_past_days"
        except Exception as exc:
            warnings.append(f"outcome open_meteo_past_days {point_key}: {exc}")

    try:
        resp = client.get(
            OPEN_METEO_ARCHIVE_URL,
            params={
                "latitude": pt.lat,
                "longitude": pt.lon,
                "elevation": pt.elevation_m,
                "start_date": date_str,
                "end_date": date_str,
                "hourly": hourly_vars,
                "timezone": "Europe/Zurich",
            },
        )
        resp.raise_for_status()
        hourly = resp.json().get("hourly", {})
        if hourly.get("time") and any(t.startswith(date_str) for t in hourly["time"]):
            return hourly, "open_meteo_archive"
    except Exception as exc:
        warnings.append(f"outcome open_meteo_archive {point_key}: {exc}")

    return None, None


def _summarize_point_day(hourly: dict[str, list[Any]], target_date: date) -> dict[str, Optional[float]]:
    prefix = target_date.isoformat()
    times = hourly.get("time") or []
    idxs = [i for i, ts in enumerate(times) if ts.startswith(prefix)]
    if not idxs:
        return {}

    def _vals(key: str) -> list[float]:
        seq = hourly.get(key) or []
        return [float(seq[i]) for i in idxs if i < len(seq) and seq[i] is not None]

    snow = _vals("snowfall")
    rain = _vals("rain")
    temps = _vals("temperature_2m")
    gusts = _vals("wind_gusts_10m")
    gust_seq = hourly.get("wind_gusts_10m") or []
    ski_gusts = [
        float(gust_seq[i])
        for i in idxs
        if i < len(gust_seq)
        and gust_seq[i] is not None
        and len(times[i]) >= 13
        and times[i][11:13].isdigit()
        and 8 <= int(times[i][11:13]) <= 17
    ]
    fz = _vals("freezing_level_height")
    sun = _vals("sunshine_duration")
    clouds = _vals("cloud_cover")

    return {
        "snow_cm": round(sum(snow), 1) if snow else None,
        "rain_mm": round(sum(rain), 1) if rain else None,
        "temp_min_c": round(min(temps), 1) if temps else None,
        "temp_max_c": round(max(temps), 1) if temps else None,
        "max_gust_kmh": round(max(gusts), 1) if gusts else None,
        "ski_hours_max_gust_kmh": round(max(ski_gusts), 1) if ski_gusts else None,
        "freezing_level_max_m": round(max(fz), 0) if fz else None,
        "sunshine_hours": round(sum(sun) / 3600.0, 1) if sun else None,
        "avg_cloud_cover_pct": round(sum(clouds) / len(clouds), 1) if clouds else None,
    }


def _imis_timestamp_within_target_eod(ts_str: Optional[str], target_date: date, max_hours: float = 12.0) -> bool:
    """Return True if IMIS reading timestamp is within max_hours of target_date end-of-day."""
    if not ts_str:
        return False
    try:
        dt = datetime.fromisoformat(ts_str.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ZURICH)
        else:
            dt = dt.astimezone(ZURICH)
    except ValueError:
        return False
    eod = datetime.combine(target_date, time(23, 59, 59), tzinfo=ZURICH)
    return abs((dt - eod).total_seconds()) <= max_hours * 3600.0


def _merge_outcome(
    existing: Optional[DailyOutcomeRecord],
    incoming: DailyOutcomeRecord,
) -> DailyOutcomeRecord:
    """Merge a fresh collection with an existing outcome without wiping captured live telemetry."""
    if existing is None:
        return incoming

    merged_sources = sorted(set(existing.sources) | set(incoming.sources))
    merged_lifts = dict(existing.titlis_lifts_summary)
    merged_lifts.update(incoming.titlis_lifts_summary)
    merged_closed = sorted(set(existing.titlis_critical_lifts_closed) | set(incoming.titlis_critical_lifts_closed))

    def _pick(new_val: Any, old_val: Any) -> Any:
        return new_val if new_val is not None else old_val

    def _pick_max(new_val: Optional[float], old_val: Optional[float]) -> Optional[float]:
        if new_val is None:
            return old_val
        if old_val is None:
            return new_val
        return round(max(new_val, old_val), 1)

    return DailyOutcomeRecord(
        outcome_date=incoming.outcome_date,
        collected_at=incoming.collected_at,
        sources=merged_sources,
        truebsee_snow_cm=_pick(incoming.truebsee_snow_cm, existing.truebsee_snow_cm),
        stand_snow_cm=_pick(incoming.stand_snow_cm, existing.stand_snow_cm),
        titlis_snow_cm=_pick(incoming.titlis_snow_cm, existing.titlis_snow_cm),
        truebsee_rain_mm=_pick(incoming.truebsee_rain_mm, existing.truebsee_rain_mm),
        truebsee_temp_min_c=_pick(incoming.truebsee_temp_min_c, existing.truebsee_temp_min_c),
        truebsee_temp_max_c=_pick(incoming.truebsee_temp_max_c, existing.truebsee_temp_max_c),
        stand_temp_min_c=_pick(incoming.stand_temp_min_c, existing.stand_temp_min_c),
        stand_temp_max_c=_pick(incoming.stand_temp_max_c, existing.stand_temp_max_c),
        max_gust_kmh=_pick_max(incoming.max_gust_kmh, existing.max_gust_kmh),
        ski_hours_max_gust_kmh=_pick_max(
            incoming.ski_hours_max_gust_kmh, existing.ski_hours_max_gust_kmh
        ),
        freezing_level_max_m=_pick(incoming.freezing_level_max_m, existing.freezing_level_max_m),
        sunshine_hours=_pick(incoming.sunshine_hours, existing.sunshine_hours),
        avg_cloud_cover_pct=_pick(incoming.avg_cloud_cover_pct, existing.avg_cloud_cover_pct),
        imis_snow_depth_24h_delta_cm=_pick(
            incoming.imis_snow_depth_24h_delta_cm, existing.imis_snow_depth_24h_delta_cm
        ),
        imis_stations=incoming.imis_stations or existing.imis_stations,
        meteoswiss_titlis=incoming.meteoswiss_titlis or existing.meteoswiss_titlis,
        valley_snow=incoming.valley_snow or existing.valley_snow,
        titlis_critical_lifts_closed=merged_closed,
        titlis_lifts_summary=merged_lifts,
        slf_danger_rating=_pick(incoming.slf_danger_rating, existing.slf_danger_rating),
        warnings=list(incoming.warnings),
    )


def collect_outcome(
    target_date: date,
    history_dir: Path,
    now_zurich: Optional[datetime] = None,
    timeout_s: float = 20.0,
) -> Path:
    """Collect observed weather & optional live station/lift telemetry for target_date."""
    now = now_zurich or datetime.now(ZURICH)
    warnings: list[str] = []
    sources: list[str] = []
    age_days = (now.date() - target_date).days

    point_stats: dict[str, dict[str, Optional[float]]] = {}
    with httpx.Client(timeout=timeout_s) as client:
        for key in ("truebsee", "stand", "titlis"):
            hourly, src = _fetch_point_day_hourly(client, key, target_date, now, warnings)
            if hourly and src:
                if src not in sources:
                    sources.append(src)
                point_stats[key] = _summarize_point_day(hourly, target_date)

    truebsee = point_stats.get("truebsee", {})
    stand = point_stats.get("stand", {})
    titlis = point_stats.get("titlis", {})

    imis_stations = []
    imis_delta: Optional[float] = None
    meteoswiss_titlis = None
    valley_snow = None
    titlis_closed: list[str] = []
    titlis_lifts_summary: dict[str, str] = {}
    slf_danger: Optional[int] = None

    # Live station/lift APIs only expose short rolling windows.
    # Never merge today's live MeteoSwiss wind/snow sensors into yesterday's outcome.
    if 0 <= age_days <= 1:
        stations, imis_warn = fetch_imis_stations(timeout_s=timeout_s)
        warnings.extend(imis_warn)
        if stations:
            fresh_candidates = [
                s
                for s in stations
                if s.snow_depth_24h_delta_cm is not None
                and not s.is_stale
                and (
                    age_days == 0
                    or _imis_timestamp_within_target_eod(s.timestamp, target_date, max_hours=12.0)
                )
            ]
            if fresh_candidates:
                imis_stations = stations
                sources.append("slf_imis")
                tit2 = next(
                    (s for s in fresh_candidates if s.station_code.upper() == "TIT2"),
                    None,
                )
                if tit2 is not None and tit2.snow_depth_24h_delta_cm is not None:
                    imis_delta = round(tit2.snow_depth_24h_delta_cm, 1)
                else:
                    deltas = [
                        s.snow_depth_24h_delta_cm
                        for s in fresh_candidates
                        if s.snow_depth_24h_delta_cm is not None
                    ]
                    if deltas:
                        imis_delta = round(sum(deltas) / len(deltas), 1)

    if age_days == 0:
        eng, eng_warn = fetch_meteoswiss_valley_snow("eng", elevation_m=1036, timeout_s=timeout_s)
        warnings.extend(eng_warn)
        if eng and not eng.is_stale:
            valley_snow = eng
            sources.append("meteoswiss_eng")

        tit, tit_warn = fetch_meteoswiss_station("tit", "Titlis", timeout_s=timeout_s)
        warnings.extend(tit_warn)
        if tit and not tit.is_stale:
            meteoswiss_titlis = tit
            sources.append("meteoswiss_tit")

        tl, tl_warn = fetch_titlis_live(fetch_webcams=False, timeout_s=timeout_s)
        warnings.extend(tl_warn)
        if tl and tl.lifts:
            sources.append("titlis_live")
            for lift in tl.lifts:
                titlis_lifts_summary[lift.name] = lift.status
                if lift.is_critical and lift.status.lower() == "closed":
                    titlis_closed.append(lift.name)

        slf, slf_warn = fetch_slf_bulletin(timeout_s=timeout_s)
        warnings.extend(slf_warn)
        if slf and slf.danger_rating is not None:
            slf_danger = slf.danger_rating
            sources.append("slf_bulletin")

    gust_candidates = [
        v
        for v in (
            stand.get("max_gust_kmh"),
            titlis.get("max_gust_kmh"),
            meteoswiss_titlis.wind_gust_kmh if meteoswiss_titlis else None,
        )
        if v is not None
    ]
    max_gust = round(max(gust_candidates), 1) if gust_candidates else None

    ski_gust_candidates = [
        v
        for v in (
            stand.get("ski_hours_max_gust_kmh"),
            titlis.get("ski_hours_max_gust_kmh"),
            (
                meteoswiss_titlis.wind_gust_kmh
                if (
                    meteoswiss_titlis is not None
                    and age_days == 0
                    and 8 <= now.hour <= 17
                )
                else None
            ),
        )
        if v is not None
    ]
    ski_hours_max_gust = round(max(ski_gust_candidates), 1) if ski_gust_candidates else None

    incoming = DailyOutcomeRecord(
        outcome_date=target_date,
        collected_at=now,
        sources=sources,
        truebsee_snow_cm=truebsee.get("snow_cm"),
        stand_snow_cm=stand.get("snow_cm"),
        titlis_snow_cm=titlis.get("snow_cm"),
        truebsee_rain_mm=truebsee.get("rain_mm"),
        truebsee_temp_min_c=truebsee.get("temp_min_c"),
        truebsee_temp_max_c=truebsee.get("temp_max_c"),
        stand_temp_min_c=stand.get("temp_min_c"),
        stand_temp_max_c=stand.get("temp_max_c"),
        max_gust_kmh=max_gust,
        ski_hours_max_gust_kmh=ski_hours_max_gust,
        freezing_level_max_m=stand.get("freezing_level_max_m") or truebsee.get("freezing_level_max_m"),
        sunshine_hours=stand.get("sunshine_hours"),
        avg_cloud_cover_pct=stand.get("avg_cloud_cover_pct"),
        imis_snow_depth_24h_delta_cm=imis_delta,
        imis_stations=imis_stations,
        meteoswiss_titlis=meteoswiss_titlis,
        valley_snow=valley_snow,
        titlis_critical_lifts_closed=sorted(set(titlis_closed)),
        titlis_lifts_summary=titlis_lifts_summary,
        slf_danger_rating=slf_danger,
        warnings=warnings,
    )

    existing_path = history_dir / outcome_relative_path(target_date)
    existing = (
        DailyOutcomeRecord.model_validate_json(existing_path.read_text(encoding="utf-8"))
        if existing_path.exists()
        else None
    )
    merged = _merge_outcome(existing, incoming)
    return save_outcome_record(merged, history_dir)


def collect_guide_outcome(
    target_date: date,
    history_dir: Path,
    api_key: Optional[str] = None,
    now_zurich: Optional[datetime] = None,
    timeout_s: float = 20.0,
) -> tuple[Optional[Path], list[str]]:
    """Fetch engelberg.guide report for target_date and persist structured lite-model extraction."""
    dest = history_dir / guide_outcome_relative_path(target_date)
    if dest.exists():
        return dest, []

    report, fetch_warnings = fetch_guide_report_for_date(target_date)
    if report is None:
        return None, fetch_warnings

    settings = get_settings()
    resolved_key = api_key if api_key is not None else (os.environ.get("GEMINI_API_KEY") or settings.gemini_api_key)
    record, ext_warnings = extract_guide_outcome(
        report,
        api_key=resolved_key,
        now_zurich=now_zurich,
        timeout_s=timeout_s,
        models=tuple(settings.get_guide_extractor_models()),
    )
    all_warnings = fetch_warnings + ext_warnings
    if record is None:
        return None, all_warnings

    saved_path = save_guide_outcome_record(record, history_dir)
    return saved_path, all_warnings


def _error_metrics(pairs: list[tuple[float, float]]) -> dict[str, Optional[float]]:
    if not pairs:
        return {"n": 0, "mae": None, "bias": None, "rmse": None}
    diffs = [pred - obs for pred, obs in pairs]
    n = len(diffs)
    return {
        "n": n,
        "mae": round(sum(abs(d) for d in diffs) / n, 2),
        "bias": round(sum(diffs) / n, 2),
        "rmse": round(math.sqrt(sum(d * d for d in diffs) / n), 2),
    }


def _brier_score(pairs: list[tuple[float, bool]]) -> Optional[float]:
    if not pairs:
        return None
    # StormConfidence probabilities are always stored on a 0-100 percentage scale.
    sq_errors = []
    for prob, hit in pairs:
        p = max(0.0, min(1.0, float(prob) / 100.0))
        sq_errors.append((p - (1.0 if hit else 0.0)) ** 2)
    return round(sum(sq_errors) / len(sq_errors), 4)


def _classify_gust_risk(max_gust_kmh: float) -> str:
    if max_gust_kmh >= WIND_HOLD_MODERATE_MAX_KMH:
        return "High"
    if max_gust_kmh >= WIND_HOLD_LOW_MAX_KMH:
        return "Moderate"
    return "Low"


def _window_sum(
    outcomes: dict[date, DailyOutcomeRecord],
    start: date,
    days: int,
    field: str = "stand_snow_cm",
) -> Optional[float]:
    vals: list[float] = []
    for offset in range(days):
        rec = outcomes.get(start + timedelta(days=offset))
        if rec is None:
            return None
        v = getattr(rec, field, None)
        if v is None:
            return None
        vals.append(float(v))
    return round(sum(vals), 1)


def _deduplicate_analyses(analyses: list[SavedAnalysisRecord]) -> list[SavedAnalysisRecord]:
    """Keep 1 canonical record (latest generated_at) per (mode, target_date, is_evening_preview)."""
    latest: dict[tuple[str, date, bool], SavedAnalysisRecord] = {}
    for rec in analyses:
        key_date = rec.target_date or rec.generated_at.astimezone(ZURICH).date()
        key = (rec.mode, key_date, bool(rec.is_evening_preview))
        prev = latest.get(key)
        if prev is None or rec.generated_at >= prev.generated_at:
            latest[key] = rec
    return list(latest.values())


def _select_canonical_tactical_per_date(
    records: list[SavedAnalysisRecord],
) -> list[SavedAnalysisRecord]:
    """Keep 1 canonical tactical brief per target_date, preferring Morning Confirm over Evening Preview."""
    chosen: dict[date, SavedAnalysisRecord] = {}
    for rec in records:
        t_date = rec.target_date or rec.generated_at.astimezone(ZURICH).date()
        prev = chosen.get(t_date)
        if prev is None:
            chosen[t_date] = rec
            continue
        # Prefer Morning Confirm (is_evening_preview=False) over Evening Preview;
        # tie-break by latest generated_at.
        if prev.is_evening_preview and not rec.is_evening_preview:
            chosen[t_date] = rec
        elif prev.is_evening_preview == rec.is_evening_preview and rec.generated_at >= prev.generated_at:
            chosen[t_date] = rec
    return list(chosen.values())


def _score_tactical_subset(
    records: list[SavedAnalysisRecord],
    outcomes: dict[date, DailyOutcomeRecord],
    manual_outcomes: dict[date, ManualOutcomeRecord],
    guide_outcomes: Optional[dict[date, GuideOutcomeRecord]] = None,
) -> dict[str, Any]:
    stand_24h_pairs: list[tuple[float, float]] = []
    truebsee_24h_pairs: list[tuple[float, float]] = []
    imis_24h_pairs: list[tuple[float, float]] = []
    wind_exact = 0
    wind_total = 0
    wind_field_hits = 0
    wind_field_total = 0
    rain_tp = rain_fp = rain_fn = rain_tn = 0
    tactical_verdict_manual: dict[str, dict[str, int]] = {}
    tactical_verdict_guide: dict[str, dict[str, int]] = {}
    visibility_vs_manual: dict[str, dict[str, int]] = {}
    snow_quality_vs_manual: dict[str, dict[str, int]] = {}
    visibility_vs_guide: dict[str, dict[str, int]] = {}
    snow_quality_vs_guide: dict[str, dict[str, int]] = {}
    model_day1_pairs: dict[str, list[tuple[float, float]]] = {}
    paired = 0
    guide_map = guide_outcomes or {}

    for rec in records:
        t_date = rec.target_date or rec.generated_at.astimezone(ZURICH).date()
        obs = outcomes.get(t_date)
        manual = manual_outcomes.get(t_date)
        guide = guide_map.get(t_date)
        verdict_label = str(rec.verdict.get("verdict", "UNKNOWN"))

        if manual is not None:
            bucket = tactical_verdict_manual.setdefault(verdict_label, {})
            bucket[manual.rating] = bucket.get(manual.rating, 0) + 1

            if manual.visibility is not None:
                stand_band = next(
                    (b for b in rec.analytics.elevation_matrix if b.band_key == "stand"),
                    None,
                )
                if stand_band is not None and stand_band.visibility_class:
                    vm_bucket = visibility_vs_manual.setdefault(stand_band.visibility_class, {})
                    vm_bucket[manual.visibility] = vm_bucket.get(manual.visibility, 0) + 1

            if manual.snow_quality is not None and rec.analytics.snow_quality_flag:
                sm_bucket = snow_quality_vs_manual.setdefault(rec.analytics.snow_quality_flag, {})
                sm_bucket[manual.snow_quality] = sm_bucket.get(manual.snow_quality, 0) + 1

        guide_is_leaked = (
            guide is not None
            and rec.guide_report is not None
            and rec.guide_report.url == guide.article_url
        )

        if guide is not None and not guide_is_leaked:
            # Anti-leakage guard: skip circular scoring if this analysis already ingested the same article.
            g_bucket = tactical_verdict_guide.setdefault(verdict_label, {})
            g_bucket[guide.rating] = g_bucket.get(guide.rating, 0) + 1

            if guide.visibility is not None:
                stand_band = next(
                    (b for b in rec.analytics.elevation_matrix if b.band_key == "stand"),
                    None,
                )
                if stand_band is not None and stand_band.visibility_class:
                    v_bucket = visibility_vs_guide.setdefault(stand_band.visibility_class, {})
                    v_bucket[guide.visibility] = v_bucket.get(guide.visibility, 0) + 1

            if guide.snow_quality is not None and rec.analytics.snow_quality_flag:
                s_bucket = snow_quality_vs_guide.setdefault(rec.analytics.snow_quality_flag, {})
                s_bucket[guide.snow_quality] = s_bucket.get(guide.snow_quality, 0) + 1

        obs_wind_hold: Optional[bool]
        if manual is not None and manual.wind_hold is not None:
            obs_wind_hold = manual.wind_hold
        elif guide is not None and guide.wind_hold is not None and not guide_is_leaked:
            obs_wind_hold = guide.wind_hold
        else:
            obs_wind_hold = None

        if obs_wind_hold is not None:
            pred_hold = rec.analytics.wind_hold_risk == "High"
            wind_field_total += 1
            if pred_hold == obs_wind_hold:
                wind_field_hits += 1

        if obs is None:
            continue
        paired += 1

        if obs.stand_snow_cm is not None:
            stand_24h_pairs.append((rec.analytics.stand_snow.h24_cm, obs.stand_snow_cm))
        if obs.truebsee_snow_cm is not None:
            truebsee_24h_pairs.append((rec.analytics.truebsee_snow.h24_cm, obs.truebsee_snow_cm))
        if obs.imis_snow_depth_24h_delta_cm is not None:
            # Clamp negative settlement/melt deltas to 0.0 when scoring fresh snowfall.
            imis_fresh = max(0.0, obs.imis_snow_depth_24h_delta_cm)
            imis_24h_pairs.append((rec.analytics.stand_snow.h24_cm, imis_fresh))

        obs_gust = (
            obs.ski_hours_max_gust_kmh
            if obs.ski_hours_max_gust_kmh is not None
            else obs.max_gust_kmh
        )
        if obs_gust is not None:
            wind_total += 1
            if _classify_gust_risk(obs_gust) == rec.analytics.wind_hold_risk:
                wind_exact += 1

        if obs.truebsee_rain_mm is not None:
            pred_rain = rec.analytics.snow_quality_flag == "Rain Crust Risk" or any(
                b.band_key == "truebsee" and b.rain_24h_mm > RAIN_EVENT_THRESHOLD_MM
                for b in rec.analytics.elevation_matrix
            )
            obs_rain = obs.truebsee_rain_mm > RAIN_EVENT_THRESHOLD_MM
            if pred_rain and obs_rain:
                rain_tp += 1
            elif pred_rain and not obs_rain:
                rain_fp += 1
            elif not pred_rain and obs_rain:
                rain_fn += 1
            else:
                rain_tn += 1

        for model_key, rows in rec.model_daily_totals.items():
            if not model_key.startswith("stand_"):
                continue
            for row in rows:
                if row.date == t_date.isoformat() and obs.stand_snow_cm is not None:
                    model_day1_pairs.setdefault(model_key, []).append((row.snow_cm, obs.stand_snow_cm))

    return {
        "paired": paired,
        "stand_snow_24h": _error_metrics(stand_24h_pairs),
        "truebsee_snow_24h": _error_metrics(truebsee_24h_pairs),
        "stand_vs_imis_24h": _error_metrics(imis_24h_pairs),
        "model_stand_24h": {k: _error_metrics(v) for k, v in sorted(model_day1_pairs.items())},
        "wind_hold_risk_accuracy": (
            round(wind_exact / wind_total, 3) if wind_total else None
        ),
        "wind_hold_risk_n": wind_total,
        "wind_hold_vs_lifts_accuracy": (
            round(wind_field_hits / wind_field_total, 3) if wind_field_total else None
        ),
        "wind_hold_vs_lifts_n": wind_field_total,
        "rain_truebsee_confusion": {
            "tp": rain_tp,
            "fp": rain_fp,
            "fn": rain_fn,
            "tn": rain_tn,
        },
        "verdict_vs_manual_rating": tactical_verdict_manual,
        "verdict_vs_guide_rating": tactical_verdict_guide,
        "visibility_vs_manual": visibility_vs_manual,
        "snow_quality_vs_manual": snow_quality_vs_manual,
        "visibility_vs_guide": visibility_vs_guide,
        "snow_quality_vs_guide": snow_quality_vs_guide,
    }


def score_history(
    analyses: list[SavedAnalysisRecord],
    outcomes: dict[date, DailyOutcomeRecord],
    manual_outcomes: dict[date, ManualOutcomeRecord],
    guide_outcomes: Optional[dict[date, GuideOutcomeRecord]] = None,
) -> dict[str, Any]:
    """Compute forward-logged verification metrics for Tactical and Strategic records."""
    raw_count = len(analyses)
    deduped = _deduplicate_analyses(analyses)
    guide_map = guide_outcomes or {}

    tactical_all = [r for r in deduped if r.mode == "tactical"]
    tactical_morning = [r for r in tactical_all if not r.is_evening_preview]
    tactical_evening = [r for r in tactical_all if r.is_evening_preview]
    tactical_canonical = _select_canonical_tactical_per_date(tactical_all)

    tactical_overall = _score_tactical_subset(
        tactical_canonical, outcomes, manual_outcomes, guide_map
    )
    tactical_overall["morning"] = _score_tactical_subset(
        tactical_morning, outcomes, manual_outcomes, guide_map
    )
    tactical_overall["evening_preview"] = _score_tactical_subset(
        tactical_evening, outcomes, manual_outcomes, guide_map
    )

    strat_72h_pairs: list[tuple[float, float]] = []
    strat_144h_pairs: list[tuple[float, float]] = []
    ens_72h_hits = 0
    ens_72h_total = 0
    ens_144h_hits = 0
    ens_144h_total = 0
    brier_72h_15: list[tuple[float, bool]] = []
    brier_72h_30: list[tuple[float, bool]] = []
    brier_144h_30: list[tuple[float, bool]] = []
    strategic_verdict_snow: dict[str, list[float]] = {}
    strategic_paired = 0

    for rec in deduped:
        if rec.mode != "strategic":
            continue
        local_dt = rec.generated_at.astimezone(ZURICH)
        # Evening Strategic runs anchor forward 72h/144h windows on D+1..D+3 / D+1..D+6.
        start = local_dt.date() + timedelta(days=1) if local_dt.hour >= 12 else local_dt.date()
        obs_72h = _window_sum(outcomes, start, 3, "stand_snow_cm")
        obs_144h = _window_sum(outcomes, start, 6, "stand_snow_cm")
        verdict_label = str(rec.verdict.get("verdict", "UNKNOWN"))
        sc = rec.analytics.storm_confidence

        if obs_72h is not None:
            strategic_paired += 1
            strat_72h_pairs.append((rec.analytics.stand_snow.h72_cm, obs_72h))
            strategic_verdict_snow.setdefault(verdict_label, []).append(obs_72h)
            if sc is not None:
                ens_72h_total += 1
                if sc.h72_p25_cm <= obs_72h <= sc.h72_p75_cm:
                    ens_72h_hits += 1
                brier_72h_15.append((sc.prob_72h_ge_15cm, obs_72h >= 15.0))
                brier_72h_30.append((sc.prob_72h_ge_30cm, obs_72h >= 30.0))

        if obs_144h is not None:
            strat_144h_pairs.append((rec.analytics.stand_snow.h144_cm, obs_144h))
            if sc is not None:
                ens_144h_total += 1
                if sc.h144_p25_cm <= obs_144h <= sc.h144_p75_cm:
                    ens_144h_hits += 1
                brier_144h_30.append((sc.prob_144h_ge_30cm, obs_144h >= 30.0))

    return {
        "generated_at": datetime.now(ZURICH).isoformat(),
        "counts": {
            "raw_analyses_count": raw_count,
            "deduplicated_analyses_count": len(deduped),
            "analyses_total": len(deduped),
            "analyses_tactical": len(tactical_all),
            "analyses_tactical_days": len(tactical_canonical),
            "analyses_tactical_morning": len(tactical_morning),
            "analyses_tactical_evening_preview": len(tactical_evening),
            "analyses_strategic": sum(1 for a in deduped if a.mode == "strategic"),
            "outcomes_daily": len(outcomes),
            "outcomes_manual": len(manual_outcomes),
            "outcomes_guide": len(guide_map),
            "tactical_paired": tactical_overall["paired"],
            "strategic_paired_72h": strategic_paired,
        },
        "tactical": tactical_overall,
        "strategic": {
            "stand_snow_72h": _error_metrics(strat_72h_pairs),
            "stand_snow_144h": _error_metrics(strat_144h_pairs),
            "ensemble_72h_iqr_coverage": (
                round(ens_72h_hits / ens_72h_total, 3) if ens_72h_total else None
            ),
            "ensemble_72h_n": ens_72h_total,
            "ensemble_144h_iqr_coverage": (
                round(ens_144h_hits / ens_144h_total, 3) if ens_144h_total else None
            ),
            "ensemble_144h_n": ens_144h_total,
            "brier_72h_ge_15cm": _brier_score(brier_72h_15),
            "brier_72h_ge_30cm": _brier_score(brier_72h_30),
            "brier_144h_ge_30cm": _brier_score(brier_144h_30),
            "verdict_avg_realized_72h_cm": {
                k: round(sum(v) / len(v), 1) for k, v in sorted(strategic_verdict_snow.items()) if v
            },
        },
    }


def _fmt_err(m: dict[str, Optional[float]]) -> str:
    if not m["n"]:
        return "n=0"
    return f"MAE {m['mae']} cm, bias {m['bias']:+} cm (n={m['n']})"


def _fmt_confusion_inline(mapping: dict[str, dict[str, int]]) -> str:
    parts: list[str] = []
    for pred_key, obs_counts in sorted(mapping.items()):
        obs_summary = ", ".join(f"{k}: {v}" for k, v in sorted(obs_counts.items()))
        parts.append(f"**{pred_key}** → {obs_summary}")
    return " · ".join(parts)


def render_score_markdown(report: dict[str, Any]) -> str:
    c = report["counts"]
    tac = report["tactical"]
    st = report["strategic"]
    tac_days = c.get("analyses_tactical_days", c["analyses_tactical"])
    wind_exact_str = (
        f"**{tac['wind_hold_risk_accuracy'] * 100:.1f}%** (n={tac['wind_hold_risk_n']})"
        if tac["wind_hold_risk_accuracy"] is not None
        else "N/A"
    )
    wind_field_str = (
        f"**{tac['wind_hold_vs_lifts_accuracy'] * 100:.1f}%** (n={tac['wind_hold_vs_lifts_n']})"
        if tac["wind_hold_vs_lifts_accuracy"] is not None
        else "N/A"
    )
    rain = tac["rain_truebsee_confusion"]
    lines = [
        "# Freeride Brief Backtest Report",
        "",
        f"Generated: `{report['generated_at']}`",
        "",
        "## Dataset Summary",
        (
            f"- Analyses: **{c['deduplicated_analyses_count']}** dedup ({c['raw_analyses_count']} raw) — "
            f"{c['analyses_tactical']} tactical ({tac_days}d: {c['analyses_tactical_morning']} AM, "
            f"{c['analyses_tactical_evening_preview']} PM preview), {c['analyses_strategic']} strategic"
        ),
        (
            f"- Outcomes: **{c['outcomes_daily']}** daily · **{c['outcomes_manual']}** `/outcome` · "
            f"**{c.get('outcomes_guide', 0)}** `engelberg.guide` | "
            f"Paired: **{c['tactical_paired']}d** tac, **{c['strategic_paired_72h']}** strat 72h"
        ),
        "",
        "## Tactical Verification",
        f"- Stand 24h (Open-Meteo): {_fmt_err(tac['stand_snow_24h'])}",
        f"- Trübsee 24h (Open-Meteo): {_fmt_err(tac['truebsee_snow_24h'])}",
        f"- Stand 24h (IMIS clamped): {_fmt_err(tac['stand_vs_imis_24h'])}",
        f"- Wind-hold: exact {wind_exact_str} | vs field {wind_field_str}",
        f"- Trübsee rain: TP={rain['tp']} FP={rain['fp']} FN={rain['fn']} TN={rain['tn']}",
    ]

    for label, sub in (("Morning", tac.get("morning")), ("Evening Preview", tac.get("evening_preview"))):
        if sub and sub.get("paired"):
            wind_str = (
                f"{sub['wind_hold_risk_accuracy'] * 100:.1f}%"
                if sub["wind_hold_risk_accuracy"] is not None
                else "N/A"
            )
            lines.append(
                f"- **{label}** (n={sub['paired']}): Stand {_fmt_err(sub['stand_snow_24h'])} | Wind {wind_str}"
            )

    if tac["model_stand_24h"]:
        lines.append("")
        lines.append("### Per-Model Stand 24h Snow")
        for key, err in tac["model_stand_24h"].items():
            lines.append(f"- `{key.removeprefix('stand_')}`: {_fmt_err(err)}")

    has_manual = any(
        tac.get(k)
        for k in ("verdict_vs_manual_rating", "visibility_vs_manual", "snow_quality_vs_manual")
    )
    if has_manual:
        lines.append("")
        lines.append("### vs. Manual `/outcome`")
        if tac.get("verdict_vs_manual_rating"):
            lines.append(f"- **Verdict:** {_fmt_confusion_inline(tac['verdict_vs_manual_rating'])}")
        if tac.get("visibility_vs_manual"):
            lines.append(f"- **Stand Vis:** {_fmt_confusion_inline(tac['visibility_vs_manual'])}")
        if tac.get("snow_quality_vs_manual"):
            lines.append(f"- **Snow Quality:** {_fmt_confusion_inline(tac['snow_quality_vs_manual'])}")

    has_guide = any(
        tac.get(k)
        for k in ("verdict_vs_guide_rating", "visibility_vs_guide", "snow_quality_vs_guide")
    )
    if has_guide:
        lines.append("")
        lines.append("### vs. `engelberg.guide`")
        lines.append("*(Local guide bar vs. Basel commuter bar)*")
        if tac.get("verdict_vs_guide_rating"):
            lines.append(f"- **Verdict:** {_fmt_confusion_inline(tac['verdict_vs_guide_rating'])}")
        if tac.get("visibility_vs_guide"):
            lines.append(f"- **Stand Vis:** {_fmt_confusion_inline(tac['visibility_vs_guide'])}")
        if tac.get("snow_quality_vs_guide"):
            lines.append(f"- **Snow Quality:** {_fmt_confusion_inline(tac['snow_quality_vs_guide'])}")

    lines.extend(["", "## Strategic Verification"])
    has_72h = bool(st["stand_snow_72h"]["n"])
    has_144h = bool(st["stand_snow_144h"]["n"])
    if not has_72h and not has_144h:
        lines.append("- Pending — 0 paired 72h windows yet.")
    else:
        if has_72h:
            lines.append(f"- Stand 72h: {_fmt_err(st['stand_snow_72h'])}")
            if st["ensemble_72h_iqr_coverage"] is not None:
                lines.append(
                    f"- Ens 72h IQR (~50% target): **{st['ensemble_72h_iqr_coverage'] * 100:.1f}%** (n={st['ensemble_72h_n']})"
                )
            b15 = st["brier_72h_ge_15cm"]
            b30 = st["brier_72h_ge_30cm"]
            if b15 is not None or b30 is not None:
                lines.append(
                    f"- Brier 72h: >=15cm {b15 if b15 is not None else 'N/A'} · >=30cm {b30 if b30 is not None else 'N/A'}"
                )
        if has_144h:
            lines.append(f"- Stand 144h: {_fmt_err(st['stand_snow_144h'])}")
            if st["ensemble_144h_iqr_coverage"] is not None:
                lines.append(
                    f"- Ens 144h IQR (~50% target): **{st['ensemble_144h_iqr_coverage'] * 100:.1f}%** (n={st['ensemble_144h_n']})"
                )
            if st["brier_144h_ge_30cm"] is not None:
                lines.append(f"- Brier 144h >=30cm: {st['brier_144h_ge_30cm']}")
        if st["verdict_avg_realized_72h_cm"]:
            verdict_summary = " · ".join(
                f"**{v}** {cm} cm" for v, cm in st["verdict_avg_realized_72h_cm"].items()
            )
            lines.append(f"- **Verdict avg 72h:** {verdict_summary}")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Outcome collector and backtest scorer")
    sub = parser.add_subparsers(dest="command", required=True)

    collect_p = sub.add_parser("collect", help="Collect observed outcome for a date")
    collect_p.add_argument(
        "--date",
        default="yesterday",
        help="Date to collect: YYYY-MM-DD, 'today', or 'yesterday' (Europe/Zurich)",
    )
    collect_p.add_argument("--history-dir", type=Path, default=Path("history_data"))
    collect_p.add_argument(
        "--extract-guide",
        action="store_true",
        help="Also extract engelberg.guide field-report outcome (lite Gemini models only)",
    )

    score_p = sub.add_parser("score", help="Score saved analyses against collected outcomes")
    score_p.add_argument("--history-dir", type=Path, default=Path("history_data"))
    score_p.add_argument("--format", choices=["markdown", "json"], default="markdown")
    score_p.add_argument("--out-md", type=Path, default=None)
    score_p.add_argument("--out-json", type=Path, default=None)

    digest_p = sub.add_parser("digest", help="Send or preview monthly backtest digest for Discord")
    digest_p.add_argument("--history-dir", type=Path, default=Path("history_data"))
    digest_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print formatted Discord digest JSON without posting",
    )
    digest_p.add_argument("--scorecard-url", type=str, default=BACKTEST_SCORECARD_URL)

    args = parser.parse_args()
    now_zurich = datetime.now(ZURICH)

    if args.command == "collect":
        if args.date == "today":
            target = now_zurich.date()
        elif args.date == "yesterday":
            target = now_zurich.date() - timedelta(days=1)
        else:
            target = date.fromisoformat(args.date)
        dest = collect_outcome(target, args.history_dir, now_zurich=now_zurich)
        print(f"Collected outcome for {target.isoformat()} -> {dest}")
        if args.extract_guide:
            guide_dest, guide_warnings = collect_guide_outcome(
                target,
                args.history_dir,
                now_zurich=now_zurich,
            )
            if guide_dest is not None:
                print(f"Guide outcome for {target.isoformat()} -> {guide_dest}")
            else:
                print(f"No guide outcome extracted for {target.isoformat()}")
            for warn in guide_warnings:
                print(f"WARN: {warn}")
    elif args.command == "digest":
        from freeride_brief.discord_notifier import (
            build_backtest_digest_payload,
            send_backtest_digest,
        )

        analyses = load_analyses(args.history_dir)
        outcomes = load_outcomes(args.history_dir)
        manual_outcomes = load_manual_outcomes(args.history_dir)
        guide_outcomes = load_guide_outcomes(args.history_dir)
        report = score_history(analyses, outcomes, manual_outcomes, guide_outcomes)
        if args.dry_run:
            payload = build_backtest_digest_payload(report, scorecard_url=args.scorecard_url)
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            send_backtest_digest(report, get_settings(), scorecard_url=args.scorecard_url)
            print("Monthly backtest digest sent to Discord.")
    else:
        analyses = load_analyses(args.history_dir)
        outcomes = load_outcomes(args.history_dir)
        manual_outcomes = load_manual_outcomes(args.history_dir)
        guide_outcomes = load_guide_outcomes(args.history_dir)
        report = score_history(analyses, outcomes, manual_outcomes, guide_outcomes)
        md = render_score_markdown(report)
        if args.out_json is not None:
            write_json_atomic(args.out_json, report)
            print(f"JSON report written to {args.out_json}")
        if args.out_md is not None:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(md, encoding="utf-8")
            print(f"Markdown report written to {args.out_md}")
        if args.format == "json":
            print(json.dumps(report, indent=2))
        else:
            print(md)


if __name__ == "__main__":
    main()
