"""Structured history persistence for analyses, observed outcomes, and manual logs."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field

from freeride_brief.models import (
    AnalyticsSummary,
    BrunniLiveStatus,
    FreerideSnapshot,
    GuideFieldReport,
    IMISStationReading,
    MeteoSwissObservation,
    SLFAvalancheBulletin,
    StrategicVerdict,
    TacticalVerdict,
    TokenUsage,
    ValleySnowTelemetry,
)


class ModelDailyTotal(BaseModel):
    date: str
    snow_cm: float = 0.0
    rain_mm: float = 0.0
    temp_min_c: Optional[float] = None
    temp_max_c: Optional[float] = None
    max_gust_kmh: Optional[float] = None
    ski_hours_max_gust_kmh: Optional[float] = None
    freezing_level_max_m: Optional[float] = None
    sunshine_hours: float = 0.0
    avg_cloud_cover_pct: Optional[float] = None


class SavedAnalysisRecord(BaseModel):
    schema_version: int = 1
    record_id: str
    mode: Literal["tactical", "strategic"]
    generated_at: datetime
    target_date: Optional[date] = None
    is_evening_preview: bool = False
    analytics: AnalyticsSummary = Field(default_factory=AnalyticsSummary)
    slf_bulletin: Optional[SLFAvalancheBulletin] = None
    meteoswiss_titlis: Optional[MeteoSwissObservation] = None
    meteoswiss_lugano: Optional[MeteoSwissObservation] = None
    meteoswiss_north_foehn: Optional[MeteoSwissObservation] = None
    valley_snow: Optional[ValleySnowTelemetry] = None
    imis_stations: list[IMISStationReading] = Field(default_factory=list)
    titlis_live_summary: Optional[dict[str, Any]] = None
    brunni_live: Optional[BrunniLiveStatus] = None
    guide_report: Optional[GuideFieldReport] = None
    verdict: dict[str, Any] = Field(default_factory=dict)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    warnings: list[str] = Field(default_factory=list)
    model_daily_totals: dict[str, list[ModelDailyTotal]] = Field(default_factory=dict)


class DailyOutcomeRecord(BaseModel):
    schema_version: int = 1
    outcome_date: date
    collected_at: datetime
    sources: list[str] = Field(default_factory=list)
    truebsee_snow_cm: Optional[float] = None
    stand_snow_cm: Optional[float] = None
    titlis_snow_cm: Optional[float] = None
    truebsee_rain_mm: Optional[float] = None
    truebsee_temp_min_c: Optional[float] = None
    truebsee_temp_max_c: Optional[float] = None
    stand_temp_min_c: Optional[float] = None
    stand_temp_max_c: Optional[float] = None
    max_gust_kmh: Optional[float] = None
    ski_hours_max_gust_kmh: Optional[float] = None
    freezing_level_max_m: Optional[float] = None
    sunshine_hours: Optional[float] = None
    avg_cloud_cover_pct: Optional[float] = None
    imis_snow_depth_24h_delta_cm: Optional[float] = None
    imis_stations: list[IMISStationReading] = Field(default_factory=list)
    meteoswiss_titlis: Optional[MeteoSwissObservation] = None
    valley_snow: Optional[ValleySnowTelemetry] = None
    titlis_critical_lifts_closed: list[str] = Field(default_factory=list)
    titlis_lifts_summary: dict[str, str] = Field(default_factory=dict)
    slf_danger_rating: Optional[int] = None
    warnings: list[str] = Field(default_factory=list)


class ManualOutcomeRecord(BaseModel):
    outcome_date: date
    logged_at: str
    user_id: str
    rating: Literal["epic", "good", "ok", "poor", "skip"]
    wind_hold: Optional[bool] = None
    visibility: Optional[Literal["bluebird", "variable", "whiteout"]] = None
    snow_quality: Optional[Literal["powder", "packed", "heavy", "crust"]] = None
    note: Optional[str] = None


class GuideOutcomeRecord(BaseModel):
    schema_version: int = 1
    outcome_date: date
    collected_at: str
    source_name: str = "engelberg.guide"
    article_title: str
    article_url: str
    rating: Literal["epic", "good", "ok", "poor", "skip"]
    wind_hold: Optional[bool] = None
    visibility: Optional[Literal["bluebird", "variable", "whiteout"]] = None
    snow_quality: Optional[Literal["powder", "packed", "heavy", "crust"]] = None
    observed_new_snow_cm: Optional[float] = None
    note: Optional[str] = None
    extractor_model: Optional[str] = None


def summarize_model_daily_totals(snapshot: FreerideSnapshot) -> dict[str, list[ModelDailyTotal]]:
    """Aggregate hourly forecasts per point/model into compact daily rows for verification."""
    out: dict[str, list[ModelDailyTotal]] = {}
    for key, fc in sorted(snapshot.forecasts.items()):
        h = fc.hourly
        if not h.time:
            continue
        by_day: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for i, ts in enumerate(h.time):
            day_str = ts[:10]
            if len(day_str) != 10:
                continue
            local_hour = int(ts[11:13]) if len(ts) >= 13 and ts[11:13].isdigit() else None
            for field_name in (
                "snowfall",
                "rain",
                "temperature_2m",
                "wind_gusts_10m",
                "freezing_level_height",
                "sunshine_duration",
                "cloud_cover",
            ):
                seq = getattr(h, field_name, [])
                if i < len(seq) and seq[i] is not None:
                    val = float(seq[i])
                    by_day[day_str][field_name].append(val)
                    if field_name == "wind_gusts_10m" and local_hour is not None and 8 <= local_hour <= 17:
                        by_day[day_str]["ski_hours_wind_gusts_10m"].append(val)

        rows: list[ModelDailyTotal] = []
        for day_str in sorted(by_day):
            bucket = by_day[day_str]
            temps = bucket.get("temperature_2m", [])
            gusts = bucket.get("wind_gusts_10m", [])
            ski_gusts = bucket.get("ski_hours_wind_gusts_10m", [])
            fz = bucket.get("freezing_level_height", [])
            clouds = bucket.get("cloud_cover", [])
            rows.append(
                ModelDailyTotal(
                    date=day_str,
                    snow_cm=round(sum(bucket.get("snowfall", [])), 1),
                    rain_mm=round(sum(bucket.get("rain", [])), 1),
                    temp_min_c=round(min(temps), 1) if temps else None,
                    temp_max_c=round(max(temps), 1) if temps else None,
                    max_gust_kmh=round(max(gusts), 1) if gusts else None,
                    ski_hours_max_gust_kmh=round(max(ski_gusts), 1) if ski_gusts else None,
                    freezing_level_max_m=round(max(fz), 0) if fz else None,
                    sunshine_hours=round(sum(bucket.get("sunshine_duration", [])) / 3600.0, 1),
                    avg_cloud_cover_pct=round(sum(clouds) / len(clouds), 1) if clouds else None,
                )
            )
        if rows:
            out[key] = rows
    return out


def build_titlis_live_summary(snapshot: FreerideSnapshot) -> Optional[dict[str, Any]]:
    """Strip image_bytes and keep only structured Titlis ticker/lift status."""
    tl = snapshot.titlis_live
    if tl is None:
        return None
    critical_closed = [
        lift.name for lift in tl.lifts if lift.is_critical and lift.status.lower() == "closed"
    ]
    return {
        "live_ticker": tl.live_ticker,
        "source_url": tl.source_url,
        "critical_lifts_closed": critical_closed,
        "lifts": [
            {"name": lift.name, "status": lift.status, "is_critical": lift.is_critical}
            for lift in tl.lifts
        ],
        "webcam_count": len(tl.webcams),
    }


def build_saved_analysis_record(
    snapshot: FreerideSnapshot,
    verdict: Union[TacticalVerdict, StrategicVerdict],
    usage: TokenUsage,
) -> SavedAnalysisRecord:
    """Convert a live pipeline snapshot/verdict/usage into a compact JSON-safe record."""
    gen_utc = snapshot.generated_at.astimezone(timezone.utc)
    ts_slug = gen_utc.strftime("%Y-%m-%dT%H-%M-%SZ")
    target = snapshot.target_date or snapshot.generated_at.date()
    record_id = f"{snapshot.mode}_{target.isoformat()}_{ts_slug}"

    return SavedAnalysisRecord(
        record_id=record_id,
        mode=snapshot.mode,
        generated_at=snapshot.generated_at,
        target_date=snapshot.target_date,
        is_evening_preview=snapshot.is_evening_preview,
        analytics=snapshot.analytics,
        slf_bulletin=snapshot.slf_bulletin,
        meteoswiss_titlis=snapshot.meteoswiss_titlis,
        meteoswiss_lugano=snapshot.meteoswiss_lugano,
        meteoswiss_north_foehn=snapshot.meteoswiss_north_foehn,
        valley_snow=snapshot.valley_snow,
        imis_stations=snapshot.imis_stations,
        titlis_live_summary=build_titlis_live_summary(snapshot),
        brunni_live=snapshot.brunni_live,
        guide_report=snapshot.guide_report,
        verdict=verdict.model_dump(mode="json"),
        usage=usage,
        warnings=list(snapshot.warnings),
        model_daily_totals=summarize_model_daily_totals(snapshot),
    )


def analysis_relative_path(record: SavedAnalysisRecord) -> Path:
    ref_date = record.target_date or record.generated_at.date()
    return Path("analyses") / f"{ref_date.year:04d}" / f"{ref_date.month:02d}" / f"{record.record_id}.json"


def outcome_relative_path(outcome_date: date) -> Path:
    return Path("outcomes") / f"{outcome_date.year:04d}" / f"{outcome_date.month:02d}" / f"{outcome_date.isoformat()}.json"


def manual_outcome_relative_path(outcome_date: date) -> Path:
    return (
        Path("manual_outcomes")
        / f"{outcome_date.year:04d}"
        / f"{outcome_date.month:02d}"
        / f"{outcome_date.isoformat()}.json"
    )


def guide_outcome_relative_path(outcome_date: date) -> Path:
    return (
        Path("guide_outcomes")
        / f"{outcome_date.year:04d}"
        / f"{outcome_date.month:02d}"
        / f"{outcome_date.isoformat()}.json"
    )


def write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(path)
    return path


def save_analysis_record(record: SavedAnalysisRecord, history_dir: Path) -> Path:
    dest = history_dir / analysis_relative_path(record)
    return write_json_atomic(dest, record.model_dump(mode="json"))


def save_outcome_record(record: DailyOutcomeRecord, history_dir: Path) -> Path:
    dest = history_dir / outcome_relative_path(record.outcome_date)
    return write_json_atomic(dest, record.model_dump(mode="json"))


def save_guide_outcome_record(record: GuideOutcomeRecord, history_dir: Path) -> Path:
    dest = history_dir / guide_outcome_relative_path(record.outcome_date)
    return write_json_atomic(dest, record.model_dump(mode="json"))


def load_analyses(history_dir: Path) -> list[SavedAnalysisRecord]:
    base = history_dir / "analyses"
    if not base.exists():
        return []
    records: list[SavedAnalysisRecord] = []
    for path in sorted(base.rglob("*.json")):
        try:
            records.append(SavedAnalysisRecord.model_validate_json(path.read_text(encoding="utf-8")))
        except Exception as exc:
            print(f"WARN: skipping malformed analysis file {path.name}: {exc}", file=sys.stderr)
    return records


def load_outcomes(history_dir: Path) -> dict[date, DailyOutcomeRecord]:
    base = history_dir / "outcomes"
    if not base.exists():
        return {}
    records: dict[date, DailyOutcomeRecord] = {}
    for path in sorted(base.rglob("*.json")):
        try:
            rec = DailyOutcomeRecord.model_validate_json(path.read_text(encoding="utf-8"))
            records[rec.outcome_date] = rec
        except Exception as exc:
            print(f"WARN: skipping malformed outcome file {path.name}: {exc}", file=sys.stderr)
    return records


def load_manual_outcomes(history_dir: Path) -> dict[date, ManualOutcomeRecord]:
    base = history_dir / "manual_outcomes"
    if not base.exists():
        return {}
    records: dict[date, ManualOutcomeRecord] = {}
    for path in sorted(base.rglob("*.json")):
        try:
            rec = ManualOutcomeRecord.model_validate_json(path.read_text(encoding="utf-8"))
            records[rec.outcome_date] = rec
        except Exception as exc:
            print(f"WARN: skipping malformed manual outcome file {path.name}: {exc}", file=sys.stderr)
    return records


def load_guide_outcomes(history_dir: Path) -> dict[date, GuideOutcomeRecord]:
    base = history_dir / "guide_outcomes"
    if not base.exists():
        return {}
    records: dict[date, GuideOutcomeRecord] = {}
    for path in sorted(base.rglob("*.json")):
        try:
            rec = GuideOutcomeRecord.model_validate_json(path.read_text(encoding="utf-8"))
            records[rec.outcome_date] = rec
        except Exception as exc:
            print(f"WARN: skipping malformed guide outcome file {path.name}: {exc}", file=sys.stderr)
    return records
