"""Historical Open-Meteo Previous-Runs replay script for threshold & model calibration."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

import httpx

from freeride_brief.config import (
    ENGELBERG_POINTS,
    WIND_HOLD_LOW_MAX_KMH,
    WIND_HOLD_MODERATE_MAX_KMH,
)

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
DEFAULT_MODELS = ("icon_seamless", "ecmwf_ifs", "gfs_seamless")
DEFAULT_LEADS = (1, 3, 5)
CHUNK_DAYS = 30
RAIN_MM_THRESHOLD = 0.2
RAIN_TEMP_THRESHOLD_C = 0.5


def _iter_date_chunks(start: date, end: date, chunk_days: int = CHUNK_DAYS) -> list[tuple[date, date]]:
    chunks: list[tuple[date, date]] = []
    cur = start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=chunk_days - 1), end)
        chunks.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)
    return chunks


def _build_hourly_vars(leads: list[int]) -> list[str]:
    base_vars = ("snowfall", "precipitation", "temperature_2m", "wind_gusts_10m")
    vars_out = list(base_vars)
    for lead in leads:
        for base in base_vars:
            vars_out.append(f"{base}_previous_day{lead}")
    return vars_out


def fetch_previous_runs_chunk(
    client: httpx.Client,
    point_key: str,
    model: str,
    start: date,
    end: date,
    leads: list[int],
) -> dict[str, list[Any]]:
    """Fetch hourly lead-0 and lagged previous-day forecasts from Open-Meteo Previous Runs API."""
    pt = ENGELBERG_POINTS[point_key]
    resp = client.get(
        PREVIOUS_RUNS_URL,
        params={
            "latitude": pt.lat,
            "longitude": pt.lon,
            "elevation": pt.elevation_m,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "hourly": ",".join(_build_hourly_vars(leads)),
            "models": model,
            "timezone": "Europe/Zurich",
        },
    )
    resp.raise_for_status()
    return resp.json().get("hourly", {})


def aggregate_daily_by_lead(hourly: dict[str, list[Any]], leads: list[int]) -> dict[str, dict[int, dict[str, Optional[float]]]]:
    """Roll hourly previous-runs data into daily totals per lead day (0 = analysis/reference)."""
    times = hourly.get("time") or []
    all_leads = [0] + list(leads)
    day_buckets: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    day_rain_hours: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    day_rain_valid_hours: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))

    for i, ts in enumerate(times):
        day_str = ts[:10]
        if len(day_str) != 10:
            continue
        for lead in all_leads:
            suffix = "" if lead == 0 else f"_previous_day{lead}"
            for var in ("snowfall", "precipitation", "temperature_2m", "wind_gusts_10m"):
                seq = hourly.get(f"{var}{suffix}") or []
                if i < len(seq) and seq[i] is not None:
                    day_buckets[day_str][lead][var].append(float(seq[i]))
            # Infer liquid rain hour from precip > 0.2mm while temp > 0.5C
            # (rain_previous_day* is often null on ICON in previous-runs-api).
            p_seq = hourly.get(f"precipitation{suffix}") or []
            t_seq = hourly.get(f"temperature_2m{suffix}") or []
            if (
                i < len(p_seq)
                and i < len(t_seq)
                and p_seq[i] is not None
                and t_seq[i] is not None
            ):
                day_rain_valid_hours[day_str][lead] += 1
                if float(p_seq[i]) > RAIN_MM_THRESHOLD and float(t_seq[i]) > RAIN_TEMP_THRESHOLD_C:
                    day_rain_hours[day_str][lead] += 1

    out: dict[str, dict[int, dict[str, Optional[float]]]] = {}
    for day_str in sorted(day_buckets):
        out[day_str] = {}
        for lead in all_leads:
            b = day_buckets[day_str][lead]
            snow = b.get("snowfall", [])
            gusts = b.get("wind_gusts_10m", [])
            temps = b.get("temperature_2m", [])
            valid_rain_n = day_rain_valid_hours[day_str][lead]
            out[day_str][lead] = {
                "snow_cm": round(sum(snow), 1) if snow else None,
                "max_gust_kmh": round(max(gusts), 1) if gusts else None,
                "temp_max_c": round(max(temps), 1) if temps else None,
                "rain_risk": (
                    (1.0 if day_rain_hours[day_str][lead] > 0 else 0.0)
                    if valid_rain_n > 0
                    else None
                ),
            }
    return out


def _err_stats(pairs: list[tuple[float, float]]) -> dict[str, Optional[float]]:
    if not pairs:
        return {"n": 0, "mae": None, "bias": None, "rmse": None}
    diffs = [p - o for p, o in pairs]
    n = len(diffs)
    return {
        "n": n,
        "mae": round(sum(abs(d) for d in diffs) / n, 2),
        "bias": round(sum(diffs) / n, 2),
        "rmse": round(math.sqrt(sum(d * d for d in diffs) / n), 2),
    }


def _classify_gust_risk(max_gust_kmh: float) -> str:
    if max_gust_kmh >= WIND_HOLD_MODERATE_MAX_KMH:
        return "High"
    if max_gust_kmh >= WIND_HOLD_LOW_MAX_KMH:
        return "Moderate"
    return "Low"


def _simulate_deterministic_verdict(snow_cm: float, max_gust_kmh: float, rain_risk: bool) -> str:
    """Simple threshold-only baseline verdict for lead-stability replay."""
    if max_gust_kmh >= WIND_HOLD_MODERATE_MAX_KMH or rain_risk:
        return "NO-GO"
    if snow_cm >= 10.0 and max_gust_kmh < WIND_HOLD_LOW_MAX_KMH:
        return "GO"
    return "MARGINAL"


def score_replay_series(
    daily_by_model_point: dict[str, dict[str, dict[str, dict[int, dict[str, Optional[float]]]]]],
    leads: list[int],
) -> dict[str, Any]:
    """Score lagged forecasts vs lead-0 reference across models, points, and lead days."""
    results: dict[str, Any] = {}
    for model, by_point in sorted(daily_by_model_point.items()):
        results[model] = {}
        stand_days = by_point.get("stand", {})
        truebsee_days = by_point.get("truebsee", {})

        for lead in leads:
            snow_pairs_stand: list[tuple[float, float]] = []
            snow_pairs_truebsee: list[tuple[float, float]] = []
            wind_hits = 0
            wind_total = 0
            rain_tp = rain_fp = rain_fn = rain_tn = 0
            verdict_hits = 0
            verdict_total = 0

            for day_str, lead_map in stand_days.items():
                ref = lead_map.get(0)
                pred = lead_map.get(lead)
                if not ref or not pred:
                    continue
                if ref.get("snow_cm") is not None and pred.get("snow_cm") is not None:
                    snow_pairs_stand.append((float(pred["snow_cm"]), float(ref["snow_cm"])))
                if ref.get("max_gust_kmh") is not None and pred.get("max_gust_kmh") is not None:
                    wind_total += 1
                    if _classify_gust_risk(float(pred["max_gust_kmh"])) == _classify_gust_risk(
                        float(ref["max_gust_kmh"])
                    ):
                        wind_hits += 1

                tb_day = truebsee_days.get(day_str, {})
                tb_ref = tb_day.get(0)
                tb_pred = tb_day.get(lead)
                if tb_ref and tb_pred:
                    if tb_ref.get("snow_cm") is not None and tb_pred.get("snow_cm") is not None:
                        snow_pairs_truebsee.append((float(tb_pred["snow_cm"]), float(tb_ref["snow_cm"])))
                    obs_rain_raw = tb_ref.get("rain_risk")
                    pred_rain_raw = tb_pred.get("rain_risk")
                    if obs_rain_raw is not None and pred_rain_raw is not None:
                        obs_rain = bool(obs_rain_raw)
                        pred_rain = bool(pred_rain_raw)
                        if pred_rain and obs_rain:
                            rain_tp += 1
                        elif pred_rain and not obs_rain:
                            rain_fp += 1
                        elif not pred_rain and obs_rain:
                            rain_fn += 1
                        else:
                            rain_tn += 1

                        if (
                            ref.get("snow_cm") is not None
                            and pred.get("snow_cm") is not None
                            and ref.get("max_gust_kmh") is not None
                            and pred.get("max_gust_kmh") is not None
                        ):
                            verdict_total += 1
                            v_ref = _simulate_deterministic_verdict(
                                float(ref["snow_cm"]), float(ref["max_gust_kmh"]), obs_rain
                            )
                            v_pred = _simulate_deterministic_verdict(
                                float(pred["snow_cm"]), float(pred["max_gust_kmh"]), pred_rain
                            )
                            if v_ref == v_pred:
                                verdict_hits += 1

            results[model][f"lead_{lead}d"] = {
                "stand_snow": _err_stats(snow_pairs_stand),
                "truebsee_snow": _err_stats(snow_pairs_truebsee),
                "wind_hold_match_rate": round(wind_hits / wind_total, 3) if wind_total else None,
                "wind_hold_n": wind_total,
                "rain_truebsee_confusion": {
                    "tp": rain_tp,
                    "fp": rain_fp,
                    "fn": rain_fn,
                    "tn": rain_tn,
                },
                "deterministic_verdict_stability": (
                    round(verdict_hits / verdict_total, 3) if verdict_total else None
                ),
                "verdict_n": verdict_total,
            }
    return results


def render_replay_markdown(
    start: date,
    end: date,
    scores: dict[str, Any],
    warnings: list[str],
) -> str:
    lines = [
        "# Open-Meteo Historical Replay Report",
        "",
        f"Range: `{start.isoformat()}` to `{end.isoformat()}`",
        "",
        "| Model | Lead | Stand MAE (cm) | Stand Bias | Wind Match | Verdict Stability | Rain TP/FP/FN |",
        "|---|---|---|---|---|---|---|",
    ]
    for model, lead_map in sorted(scores.items()):
        for lead_key, m in lead_map.items():
            s = m["stand_snow"]
            mae = f"{s['mae']}" if s["mae"] is not None else "N/A"
            bias = f"{s['bias']:+}" if s["bias"] is not None else "N/A"
            wm = f"{m['wind_hold_match_rate'] * 100:.1f}%" if m["wind_hold_match_rate"] is not None else "N/A"
            vs = (
                f"{m['deterministic_verdict_stability'] * 100:.1f}%"
                if m["deterministic_verdict_stability"] is not None
                else "N/A"
            )
            rc = m["rain_truebsee_confusion"]
            lines.append(
                f"| `{model}` | {lead_key} | {mae} | {bias} | {wm} | {vs} | {rc['tp']}/{rc['fp']}/{rc['fn']} |"
            )

    if warnings:
        lines.extend(["", "## Warnings"])
        for w in warnings:
            lines.append(f"- {w}")
    return "\n".join(lines) + "\n"


def run_replay(
    start: date,
    end: date,
    models: list[str],
    leads: list[int],
    timeout_s: float = 30.0,
) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    chunks = _iter_date_chunks(start, end)
    daily_all: dict[str, dict[str, dict[str, dict[int, dict[str, Optional[float]]]]]] = {}

    with httpx.Client(timeout=timeout_s) as client:
        for model in models:
            daily_all[model] = {}
            for point_key in ("stand", "truebsee"):
                merged_days: dict[str, dict[int, dict[str, Optional[float]]]] = {}
                for c_start, c_end in chunks:
                    try:
                        hourly = fetch_previous_runs_chunk(client, point_key, model, c_start, c_end, leads)
                        chunk_days = aggregate_daily_by_lead(hourly, leads)
                        merged_days.update(chunk_days)
                    except Exception as exc:
                        warnings.append(f"{model} {point_key} {c_start}..{c_end}: {exc}")
                daily_all[model][point_key] = merged_days

    return score_replay_series(daily_all, leads), warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Historical Open-Meteo Previous-Runs replay scorer")
    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated Open-Meteo models (default: icon_seamless,ecmwf_ifs,gfs_seamless)",
    )
    parser.add_argument(
        "--lead-days",
        default=",".join(str(d) for d in DEFAULT_LEADS),
        help="Comma-separated lead days to compare against lead-0 (default: 1,3,5)",
    )
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    leads = [int(d.strip()) for d in args.lead_days.split(",") if d.strip()]

    scores, warnings = run_replay(start, end, models, leads, timeout_s=args.timeout)
    payload = {
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "models": models,
        "leads": leads,
        "scores": scores,
        "warnings": warnings,
    }
    md = render_replay_markdown(start, end, scores, warnings)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"JSON replay report written to {args.out_json}")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
        print(f"Markdown replay report written to {args.out_md}")
    print(md)


if __name__ == "__main__":
    main()
