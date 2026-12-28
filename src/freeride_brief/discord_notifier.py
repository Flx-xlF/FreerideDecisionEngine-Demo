"""Discord webhook notifier for Engelberg Freeride Decision Engine."""

from __future__ import annotations

import json
import re
from datetime import date as _date, datetime as _datetime
from typing import Any, Optional, Union
from zoneinfo import ZoneInfo

import httpx

from .analytics import _deg_to_cardinal, is_swiss_holiday
from .config import (
    BACKTEST_SCORECARD_URL,
    DEEP_DIVE_LINKS,
    WIND_HOLD_MODERATE_MAX_KMH,
    Settings,
)
from .models import FreerideSnapshot, StrategicVerdict, TacticalVerdict, TokenUsage

VERDICT_COLORS: dict[str, int] = {
    "GO": 0x1E7E34,
    "MARGINAL": 0xD97706,
    "WATCH": 0xD97706,
    "NO-GO": 0xC53030,
    "BOOK PTO": 0x1D4ED8,
    "HOLD": 0x64748B,
}

MAX_TITLE_LEN = 256
MAX_DESC_LEN = 4000
MAX_FIELD_LEN = 1024


def _truncate(text: str, limit: int) -> str:
    """Truncate text to at most `limit` characters, adding ellipsis if needed."""
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    return text[: limit - 3].rstrip() + "..."


def _field(name: str, value: str, inline: bool = True) -> dict:
    return {
        "name": _truncate(name, 256),
        "value": _truncate(value or "—", MAX_FIELD_LEN),
        "inline": inline,
    }


_SLF_PROBLEM_LABELS: dict[str, str] = {
    "wind_slab": "Wind Slab",
    "gliding_snow": "Gliding Snow",
    "persistent_weak_layers": "Persistent Weak Layers",
    "new_snow": "New Snow",
    "wet_snow": "Wet Snow",
}


def _format_slf_problem(slug: str) -> str:
    return _SLF_PROBLEM_LABELS.get(slug, slug.replace("_", " ").title())


_ALL_8_ASPECTS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def _format_aspects_compact(aspects: list[str]) -> str:
    if not aspects:
        return ""
    aset = {a.upper() for a in aspects if a.upper() in _ALL_8_ASPECTS}
    if not aset:
        return "/".join(aspects)
    ordered = [a for a in _ALL_8_ASPECTS if a in aset]
    if len(ordered) == 8:
        return "All aspects"
    if len(ordered) == 7:
        missing = [a for a in _ALL_8_ASPECTS if a not in aset]
        return f"All exc. {missing[0]}"
    if len(ordered) <= 2:
        return "/".join(ordered)

    # Check if present aspects form a single contiguous arc on the 8-point compass
    present = [a in aset for a in _ALL_8_ASPECTS]
    transitions = sum(1 for i in range(8) if present[i] != present[(i + 1) % 8])
    if transitions == 2:
        # Find the start of the contiguous present arc (first True after a False)
        start_idx = next(i for i in range(8) if present[i] and not present[(i - 1) % 8])
        arc = [_ALL_8_ASPECTS[(start_idx + k) % 8] for k in range(len(ordered))]
        if len(arc) >= 4:
            return f"{arc[0]}–{arc[(len(arc) - 1) // 2]}–{arc[-1]}"
        return f"{arc[0]}–{arc[-1]}"

    return "/".join(ordered)


def _format_slf_danger(snapshot: FreerideSnapshot) -> str:
    b = snapshot.slf_bulletin
    if not b or b.danger_rating is None:
        return "Unavailable"
    sub = f" ({b.subdivision})" if b.subdivision else ""
    parts = [f"Level {b.danger_rating}{sub}"]
    details = getattr(b, "problem_details", None) or []
    if details:
        p_strs = []
        for d in details:
            lbl = _format_slf_problem(d.problem_type)
            meta = []
            if d.danger_rating is not None and d.danger_rating != b.danger_rating:
                meta.append(f"Lvl {d.danger_rating}")
            if d.elevation_bound:
                meta.append(d.elevation_bound)
            if d.aspects:
                meta.append(_format_aspects_compact(d.aspects))
            p_strs.append(f"{lbl} ({', '.join(meta)})" if meta else lbl)
        parts.append(" · ".join(p_strs))
    else:
        if b.elevation_bound:
            parts.append(b.elevation_bound)
        if b.problems:
            parts.append("Problems: " + ", ".join(_format_slf_problem(p) for p in b.problems))
    out = " · ".join(parts)
    if (
        snapshot.mode == "tactical"
        and getattr(snapshot.analytics, "slf_covers_target_date", None) is False
    ):
        out = f"⏳ **Pre-17:00 (Today's Bulletin):** {out}"
        if getattr(snapshot.analytics, "slf_validity_note", None):
            out += f"\n{snapshot.analytics.slf_validity_note}"
    return out


def _format_sector_exposure(a) -> str | None:
    se = a.sector_exposure
    if not se:
        return None
    lines = [
        f"• **Snow Preservation:** {se.snow_preservation_line}",
        f"• **Sheltered / Fallback:** {se.sheltered_fallback_line}",
    ]
    if getattr(se, "valley_exit_note", None):
        lines.append(f"• **Valley Exits:** {se.valley_exit_note}")
    return "\n".join(lines)


def _format_titlis_and_brunni_ops(snapshot: FreerideSnapshot) -> str | None:
    if not snapshot.brunni_live:
        return None
    b = snapshot.brunni_live
    if b.is_stale:
        return None
    brunni_str = b.status_note or b.open_lifts_summary
    if not brunni_str:
        return None
    brunni_str = re.sub(
        r"^(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),\s+\d{1,2}\s+\w+\s+\d{4}:\s*",
        "",
        brunni_str,
        flags=re.I,
    ).strip()
    if len(brunni_str) > 200:
        brunni_str = brunni_str[:197].rstrip() + "..."
    tag = ""
    if b.updated_at_text:
        tag = f" *(upd {b.updated_at_text})*"
    return f"• **Brunni:** {brunni_str}{tag}"


_WEEKDAYS_2 = ("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su")


def _format_daily_table(snapshot: FreerideSnapshot) -> str:
    from datetime import date as _date

    rows = snapshot.analytics.daily_outlook[:14]
    if not rows:
        return "No daily outlook data."
    header = "Day   I/ E/ G FzLvl Gst Sn"
    lines = [header]
    any_rain_risk = False

    def _fmt_snow(val: Optional[float]) -> str:
        return f"{val:>2.0f}" if val is not None else " —"

    for r in rows:
        wd = r.weekday
        if not wd:
            try:
                wd = _WEEKDAYS_2[_date.fromisoformat(r.date[:10]).weekday()]
            except ValueError:
                wd = "  "
        unit = "r" if r.truebsee_rain_risk else "m"
        if r.freezing_level_m is None:
            fz = "—"
        elif r.freezing_level_m <= 0:
            fz = f"<0{unit}"
        else:
            fz = f"{r.freezing_level_m:.0f}{unit}"
        sun = f"{r.sunshine_hours:.0f}h"
        line = (
            f"{wd}{r.date[8:10]} {_fmt_snow(r.snow_icon_cm)}/{_fmt_snow(r.snow_ecmwf_cm)}/{_fmt_snow(r.snow_gfs_cm)}"
            f" {fz:>5} {r.max_gust_kmh:>3.0f} {sun:>2}"
        )
        # Reserve space for closing ```
        candidate = "```\n" + "\n".join(lines + [line]) + "\n```"
        if len(candidate) > MAX_FIELD_LEN:
            break
        if r.truebsee_rain_risk:
            any_rain_risk = True
        lines.append(line)
    out = "```\n" + "\n".join(lines) + "\n```"
    if any_rain_risk:
        out += "\n*r = rain risk at Trübsee 1800m*"
    return out


_LIGHT_LABELS = {
    "Whiteout / In Cloud": "Whiteout",
    "Flat Light / Variable": "Flat",
    "Good Contrast": "Good",
}


def _fmt_temp(val: float) -> str:
    rounded = round(val)
    if rounded == 0:
        rounded = 0
    return f"{rounded:.0f}"


_SURFACE_LABELS: dict[str, str] = {
    "Cold / Dry (Chalk / Packed)": "Cold/Chalk",
    "Cold / Fresh Top-Up": "Fresh Top-Up",
    "Dry / Cold Powder": "Dry Powder",
    "Dense / Heavy Powder": "Dense Pow",
    "Heavy / Borderline": "Heavy/Wet",
    "Wind-Pressed / Variable": "Wind-Press",
    "Melt-Freeze / Crust": "Crust",
    "Rain Crust Risk": "Rain Crust",
}


def _format_elevation_matrix(a, include_vis_rec: bool = True) -> str:
    if not a.elevation_matrix:
        return "No 3-band elevation data."
    intraday_lights: dict[int, list[str]] = {}
    for w in getattr(a, "intraday_windows", None) or []:
        short_l = _LIGHT_LABELS.get(w.visibility_class, w.visibility_class.split("/")[0].strip()[:9])
        intraday_lights.setdefault(w.elevation_m, []).append(short_l)

    lines = []
    for b in a.elevation_matrix:
        t_str = (
            f"{_fmt_temp(b.temp_min_c)}..{_fmt_temp(b.temp_max_c)}°"
            if b.temp_min_c is not None and b.temp_max_c is not None
            else "—"
        )
        s_str = f"{b.snow_24h_cm:.0f}cm" if b.rain_24h_mm < 1.0 else f"{b.snow_24h_cm:.0f}c/{b.rain_24h_mm:.0f}r"
        surf = _SURFACE_LABELS.get(b.surface_label, b.surface_label.split("/")[0].strip()[:12])
        wl = intraday_lights.get(b.elevation_m, [])
        if len(wl) >= 2 and wl[0] != wl[1]:
            light = f"{wl[0]}→{wl[1]}"
        else:
            light = _LIGHT_LABELS.get(b.visibility_class, b.visibility_class.split("/")[0].strip()[:9])
        sky_bits: list[str] = []
        if getattr(b, "cloud_cover_pct", None) is not None:
            sky_bits.append(f"{b.cloud_cover_pct:.0f}% cld")
        if getattr(b, "sunshine_hours", None) is not None:
            sun_s = f"{b.sunshine_hours:.1f}".rstrip("0").rstrip(".")
            sky_bits.append(f"{sun_s}h sun")
        sky_suffix = f" ({', '.join(sky_bits)})" if sky_bits else ""
        lines.append(f"• **{b.elevation_m}m** · `{t_str}` · `{s_str}` · {surf} · {light}{sky_suffix}")
    out = "\n".join(lines)
    if include_vis_rec and a.visibility_recommendation:
        out += f"\n*{a.visibility_recommendation}*"
    return out


def _format_intraday_windows(a, plan: str) -> str:
    parts = []
    titlis_by_lbl = {
        ("AM" if "AM" in w.window_label else "PM"): w
        for w in a.intraday_windows
        if w.elevation_m == 3020
    }
    for w in a.intraday_windows:
        if w.elevation_m == 2428:
            lbl = "AM" if "AM" in w.window_label else "PM"
            light = w.visibility_class.split("/")[0].strip()
            t_win = titlis_by_lbl.get(lbl)
            t_str = f" (Titlis {t_win.max_gust_kmh:.0f} km/h)" if t_win else ""
            parts.append(
                f"**{lbl} (Stand):** {w.snow_cm:.0f}cm, gusts {w.max_gust_kmh:.0f} km/h{t_str}, {light}"
            )
    if plan:
        parts.append(f"**Plan:** {plan}")
    return "\n".join(parts) if parts else "No intra-day window data."


def _format_snow_base_line(snapshot: Optional[FreerideSnapshot]) -> str | None:
    if not snapshot:
        return None
    parts: list[str] = []
    any_stale = False

    vs = getattr(snapshot, "valley_snow", None)
    if vs is not None and vs.snow_depth_cm is not None:
        hs = 0.0 if abs(vs.snow_depth_cm) < 0.5 else vs.snow_depth_cm
        sub_bits: list[str] = []
        if vs.snow_depth_change_24h_cm is not None:
            dh = 0.0 if abs(vs.snow_depth_change_24h_cm) < 0.5 else vs.snow_depth_change_24h_cm
            sub_bits.append(f"{dh:+.0f} cm 24h" if dh != 0.0 else "+0 cm 24h")
        if vs.temp_c is not None:
            t = 0.0 if abs(vs.temp_c) < 0.05 else vs.temp_c
            sub_bits.append(f"{t:+.1f}°C")
        if snapshot.mode == "tactical":
            if hs < 15.0:
                sub_bits.append("exits bare/unskiable")
            elif 15.0 <= hs < 20.0:
                sub_bits.append("thin exits")
            elif (
                vs.temp_c is not None
                and vs.temp_c > 2.0
                and getattr(getattr(snapshot, "analytics", None), "snow_quality_flag", "") == "Rain Crust Risk"
            ):
                sub_bits.append("exits wet/unskiable")
        if getattr(vs, "is_stale", False):
            sub_bits.append("stale")
            any_stale = True
        sub_str = f" ({', '.join(sub_bits)})" if sub_bits else ""
        parts.append(f"Valley {vs.station_id} {vs.elevation_m}m: {hs:.0f} cm{sub_str}")

    tit2 = next(
        (s for s in (getattr(snapshot, "imis_stations", None) or []) if s.station_code == "TIT2"),
        None,
    )
    if tit2 is not None and tit2.snow_depth_cm is not None:
        hs = 0.0 if abs(tit2.snow_depth_cm) < 0.5 else tit2.snow_depth_cm
        sub_bits = []
        if tit2.snow_depth_24h_delta_cm is not None:
            dh = 0.0 if abs(tit2.snow_depth_24h_delta_cm) < 0.5 else tit2.snow_depth_24h_delta_cm
            sub_bits.append(f"{dh:+.0f} cm 24h" if dh != 0.0 else "+0 cm 24h")
        if getattr(tit2, "is_stale", False):
            sub_bits.append("stale")
            any_stale = True
        dh_str = f" ({', '.join(sub_bits)})" if sub_bits else ""
        parts.append(f"Mid TIT2 {tit2.elevation_m or 2149}m: {hs:.0f} cm{dh_str}")

    if not parts:
        return None
    if snapshot.mode == "tactical":
        mem = getattr(getattr(snapshot, "analytics", None), "seven_day_memory", None)
        if mem is not None:
            parts.append(f"Recent 7d (Stand): {mem.snowfall_7d_cm:.0f} cm")
    if any_stale:
        label = "**Snow Base:** "
    elif snapshot.is_evening_preview:
        label = "**Snow Base (Current Baseline):** "
    else:
        label = "**Snow Base (Live):** "
    return label + " · ".join(parts)


def _format_surface_physics(a, snapshot: Optional[FreerideSnapshot] = None) -> str:
    sp = a.surface_physics
    if not sp:
        return "No surface physics data."
    refreeze_line = f"**Refreeze:** {sp.overnight_refreeze_flag}"
    if sp.refreeze_detail:
        refreeze_line += f" *({sp.refreeze_detail})*"
    lines = [refreeze_line]
    if sp.surface_hoar_risk not in ("Low", "Unknown"):
        hoar_line = f"**Surface Hoar:** {sp.surface_hoar_risk}"
        if sp.surface_hoar_risk == "Pending (AM IMIS)" and sp.hoar_detail:
            hoar_line += f" *({sp.hoar_detail})*"
        lines.append(hoar_line)
    if sp.live_station_label:
        station_lbl = sp.live_station_label
        if snapshot and snapshot.is_evening_preview and station_lbl.startswith("Live ("):
            station_lbl = "Current Baseline (" + station_lbl[len("Live (") :]
        obs_bits = []
        if sp.live_temp_c is not None:
            obs_bits.append(f"{sp.live_temp_c:+.1f}°C")
        if sp.live_wind_kmh is not None:
            obs_bits.append(f"wind {sp.live_wind_kmh:.0f} km/h")
        if sp.live_gust_kmh is not None:
            obs_bits.append(f"gust {sp.live_gust_kmh:.0f} km/h")
        obs_str = ", ".join(obs_bits) if obs_bits else "—"
        lines.append(f"**{station_lbl}:** {obs_str}")
    if sp.telemetry_note:
        lines.append(f"*{sp.telemetry_note}*")
    snow_base = _format_snow_base_line(snapshot)
    if snow_base:
        lines.append(snow_base)
    return "\n".join(lines)


def _format_foehn_compact(a) -> str | None:
    fs = getattr(a, "foehn_status", None)
    if not fs:
        return None
    if (
        not fs.live_is_stale
        and fs.live_delta_hpa is not None
        and (fs.live_delta_hpa >= 4.0 or fs.live_delta_hpa <= -6.0)
    ):
        return f"{fs.regime} (South–North ΔP {fs.live_delta_hpa:+.1f} hPa)"
    if (
        (fs.forecast_peak_delta_hpa is not None and fs.forecast_peak_delta_hpa >= 4.0)
        or (fs.forecast_min_delta_hpa is not None and fs.forecast_min_delta_hpa <= -6.0)
    ):
        if fs.forecast_min_delta_hpa is not None and fs.forecast_peak_delta_hpa is not None:
            return f"{fs.regime} (fcst ΔP {fs.forecast_min_delta_hpa:+.1f}..{fs.forecast_peak_delta_hpa:+.1f} hPa)"
        if fs.forecast_peak_delta_hpa is not None:
            return f"{fs.regime} (fcst ΔP {fs.forecast_peak_delta_hpa:+.1f} hPa)"
    return fs.regime


def _should_show_intraday_window(a, verdict) -> bool:
    if verdict.verdict != "NO-GO":
        return True
    stand_wins = [w for w in (getattr(a, "intraday_windows", None) or []) if w.elevation_m == 2428]
    return any(
        w.max_gust_kmh < WIND_HOLD_MODERATE_MAX_KMH
        and w.visibility_class != "Whiteout / In Cloud"
        for w in stand_wins
    )


def _format_foehn_status(a, today_label: Optional[str] = None) -> str | None:
    fs = getattr(a, "foehn_status", None)
    if not fs:
        return None
    parts = [f"**{fs.regime}**"]
    timing_bits: list[str] = []
    if fs.peak_day and fs.forecast_peak_delta_hpa is not None:
        timing_bits.append(f"South Föhn peak `{fs.forecast_peak_delta_hpa:+.1f} hPa` ({fs.peak_day})")
    if fs.stau_day and fs.forecast_min_delta_hpa is not None and fs.stau_day != today_label:
        timing_bits.append(f"North Stau `{fs.forecast_min_delta_hpa:+.1f} hPa` ({fs.stau_day})")
    if timing_bits:
        parts.append(" · ".join(timing_bits))
    elif (
        (fs.forecast_peak_delta_hpa is not None and fs.forecast_peak_delta_hpa >= 4.0)
        or (fs.forecast_min_delta_hpa is not None and fs.forecast_min_delta_hpa <= -6.0)
    ):
        if fs.forecast_peak_delta_hpa is not None and fs.forecast_min_delta_hpa is not None:
            parts.append(f"Fcst: `{fs.forecast_min_delta_hpa:+.1f}..{fs.forecast_peak_delta_hpa:+.1f} hPa`")
        elif fs.forecast_peak_delta_hpa is not None:
            parts.append(f"Fcst Peak: `{fs.forecast_peak_delta_hpa:+.1f} hPa`")
    return " · ".join(parts)


_SOLAR_LABELS = {
    "Low": "Low sun",
    "High": "High sun",
}


def _format_aspect_matrix(a) -> str | None:
    aspects = getattr(a, "aspect_conditions", None) or []
    if not aspects:
        return None
    if all(ac.solar_load == "Low" for ac in aspects):
        by_effect: dict[str, list[str]] = {}
        for ac in aspects:
            eff = ac.wind_effect.replace("->", "→")
            by_effect.setdefault(eff, []).append(ac.aspect)
        if list(by_effect.keys()) == ["Sheltered"]:
            out = "Low sun → All aspects sheltered"
        else:
            parts = [f"{'/'.join(asp_list)} {eff.lower()}" for eff, asp_list in by_effect.items()]
            out = "Low sun → " + " · ".join(parts)
        if any("Slab Risk" in ac.surface_outlook for ac in aspects):
            out += " *(heavy slab risk)*"
        return out
    grouped: dict[tuple[str, str, str], list[str]] = {}
    for ac in aspects:
        key = (ac.solar_load, ac.wind_effect, ac.surface_outlook)
        grouped.setdefault(key, []).append(ac.aspect)
    lines = []
    for (solar_load, wind_effect, surface_outlook), asp_list in grouped.items():
        solar = _SOLAR_LABELS.get(solar_load, solar_load)
        asp_str = "/".join(asp_list)
        lines.append(
            f"• **{asp_str}** · {solar} · {wind_effect.replace('->', '→')} → *{surface_outlook.replace('->', '→')}*"
        )
    return "\n".join(lines)


def _fmt_cm_range(lo: float, hi: float, med: float) -> str:
    if round(lo) == round(hi):
        return f"`~{round(med):.0f} cm`"
    return f"`{lo:.0f}–{hi:.0f} cm` (med `{med:.0f} cm`)"


def _format_storm_confidence(a) -> str | None:
    sc = getattr(a, "storm_confidence", None)
    ms = getattr(a, "model_spread", None)
    lines: list[str] = []
    if ms:
        if ms.ecmwf_144h_cm is not None and ms.gfs_144h_cm is not None:
            m144_str = f"144h: `ECMWF {ms.ecmwf_144h_cm:.0f} · GFS {ms.gfs_144h_cm:.0f} cm`"
        else:
            m144_str = f"144h: {_fmt_cm_range(ms.min_144h_cm, ms.max_144h_cm, ms.median_144h_cm)}"
        lines.append(
            f"Models (ICON/ECMWF/GFS) · Agreement: **{ms.confidence}**\n"
            f"• 72h: {_fmt_cm_range(ms.min_72h_cm, ms.max_72h_cm, ms.median_72h_cm)} · "
            f"{m144_str}"
        )
    if sc:
        win_suffix = f" · {sc.peak_window}" if getattr(sc, "peak_window", None) else ""
        sig = getattr(sc, "storm_signal", "NONE")
        p72_str = f" · `{sc.prob_72h_ge_15cm:.0f}% >= 15 cm`" if getattr(sc, "prob_72h_ge_15cm", 0.0) >= 15.0 else ""
        pd46_str = f" · `{sc.prob_d4_6_ge_20cm:.0f}% >= 20 cm`" if getattr(sc, "prob_d4_6_ge_20cm", 0.0) > 0 else ""
        p144_str = f" · `{sc.prob_144h_ge_30cm:.0f}% >= 30 cm`" if getattr(sc, "prob_144h_ge_30cm", 0.0) > 0 else ""
        d46_active = (
            getattr(sc, "d4_6_p50_cm", 0.0) >= 10.0
            or getattr(sc, "d4_6_p75_cm", 0.0) >= 20.0
            or getattr(sc, "prob_d4_6_ge_20cm", 0.0) >= 20.0
        )
        sc_lines = [
            f"ECMWF Ensemble · **{sig}** · **{sc.confidence_tier}**{win_suffix}",
            f"• 72h: {_fmt_cm_range(sc.h72_p25_cm, sc.h72_p75_cm, sc.h72_p50_cm)}{p72_str}",
        ]
        if d46_active:
            sc_lines.append(
                f"• D4–6 (72–144h): {_fmt_cm_range(sc.d4_6_p25_cm, sc.d4_6_p75_cm, sc.d4_6_p50_cm)}{pd46_str}"
            )
        sc_lines.append(
            f"• 144h: {_fmt_cm_range(sc.h144_p25_cm, sc.h144_p75_cm, sc.h144_p50_cm)}{p144_str}"
        )
        if getattr(sc, "d7_10_p50_cm", 0.0) >= 10.0 or getattr(sc, "d7_10_p75_cm", 0.0) >= 20.0:
            sc_lines.append(
                f"• D7–10 Watch: med `{sc.d7_10_p50_cm:.0f} cm` (P75 `{sc.d7_10_p75_cm:.0f} cm`)"
            )
        lines.append("\n".join(sc_lines))
    return "\n".join(lines) if lines else None


def _format_seven_day_memory(a) -> str | None:
    mem = getattr(a, "seven_day_memory", None)
    if not mem:
        return None
    t_str = f"{mem.temp_mean_c:+.1f}°C avg" if mem.temp_mean_c is not None else "N/A"
    return f"{mem.summary_label} ({mem.snowfall_7d_cm:.0f} cm, {t_str}, max gust {mem.max_gust_kmh:.0f} km/h)"


def _format_quick_links(guide_url: Optional[str] = None, mode: str = "tactical") -> str:
    """Format key deep-dive links as compact clickable Discord Markdown."""
    links_by_name = dict(DEEP_DIVE_LINKS)
    guide_link = ("Guide Report", guide_url or "https://engelberg.guide/en/conditions/")
    if mode == "strategic":
        selected = [
            ("SLF Bulletin", links_by_name["SLF Avalanche Bulletin"]),
            ("MeteoSwiss", links_by_name["MeteoSwiss"]),
            ("SLF IMIS", links_by_name["SLF IMIS Stations"]),
            guide_link,
        ]
    else:
        selected = [
            ("SLF Bulletin", links_by_name["SLF Avalanche Bulletin"]),
            ("Titlis Live", links_by_name["Titlis Live"]),
            ("Webcams", links_by_name["Titlis Webcams"]),
            ("Brunni Live", links_by_name["Brunni Live"]),
            ("MeteoSwiss", links_by_name["MeteoSwiss"]),
            ("SLF IMIS", links_by_name["SLF IMIS Stations"]),
            guide_link,
        ]
    return " · ".join(f"[{label}]({url})" for label, url in selected)


def _format_human_date(
    raw_date: str, *, tag_weekday_pto: bool = False
) -> tuple[str, Optional[str]]:
    """Format an ISO date string into 'Thu Dec 24', 'Thu Dec 24 · PTO', 'Fri Dec 25 · Holiday', or 'Sat Dec 26 · Wknd', returning (label, iso_date)."""
    m = re.search(r"\d{4}-\d{2}-\d{2}", raw_date or "")
    if not m:
        return raw_date, None
    iso = m.group(0)
    try:
        dt = _date.fromisoformat(iso)
        lbl = f"{dt.strftime('%a %b')} {dt.day}"
        if dt.weekday() >= 5:
            lbl += " · Wknd"
        elif is_swiss_holiday(dt):
            lbl += " · Holiday"
        elif tag_weekday_pto:
            lbl += " · PTO"
        return lbl, iso
    except ValueError:
        return raw_date, iso


def _format_guide_report_note(
    snapshot: FreerideSnapshot,
    verdict: Union[TacticalVerdict, StrategicVerdict],
) -> Optional[str]:
    report = snapshot.guide_report
    summary = (getattr(verdict, "field_report_summary", None) or "").strip()
    if report is None or not summary:
        return None
    summary = re.sub(
        r"^(?:engelberg\.guide)\s*(?:\([^)]*\))?\s*[:—–-]\s*",
        "",
        summary,
        flags=re.I,
    ).strip()
    if not summary:
        return None
    date_label = report.report_date.strftime("%b %-d")
    age_label = f"{report.age_days}d ago"
    if report.post_report_weather_reset:
        return f"**{report.source_name} ({date_label}, {age_label} · pre-storm):** {summary}"
    return f"**{report.source_name} ({date_label}, {age_label}):** {summary}"


def build_discord_payload(
    snapshot: FreerideSnapshot,
    verdict: Union[TacticalVerdict, StrategicVerdict],
    usage: TokenUsage,
    has_strategic_chart: bool = False,
) -> dict:
    """Build the Discord webhook JSON payload with a color-coded embed."""
    if snapshot.mode == "tactical" and snapshot.target_date is not None:
        day_str = f"{snapshot.target_date.strftime('%a %b')} {snapshot.target_date.day}"
        gen_hour = (
            snapshot.generated_at.astimezone(ZoneInfo("Europe/Zurich")).hour
            if snapshot.generated_at.tzinfo
            else snapshot.generated_at.hour
        )
        if not snapshot.is_evening_preview:
            phase_lbl = "AM Confirm"
        elif snapshot.analytics.slf_covers_target_date is False:
            phase_lbl = "Preview · Pre-17:00 SLF"
        elif gen_hour < 17:
            phase_lbl = "Next-Day Preview"
        else:
            phase_lbl = "Eve Preview"
        mode_label = f"TACTICAL · {phase_lbl} · {day_str}"
    else:
        mode_label = snapshot.mode.upper()
    title = _truncate(f"[{mode_label}] {verdict.verdict} — {verdict.headline}", MAX_TITLE_LEN)
    description = _truncate(
        "\n".join(f"• {item}" for item in verdict.executive_summary),
        MAX_DESC_LEN,
    )
    color = VERDICT_COLORS.get(verdict.verdict, 0x64748B)

    fields: list[dict] = []

    if snapshot.mode == "tactical":
        a = snapshot.analytics
        fz0, fz1 = a.freezing_level_range_m
        fz_str = f" · FzLvl {fz0:.0f}–{fz1:.0f}m" if fz0 is not None and fz1 is not None else ""
        conditions_field_name = (
            "Forecast Conditions"
            if snapshot.is_evening_preview
            else "Conditions"
        )
        if a.dominant_wind_dir_deg is not None:
            cardinal = _deg_to_cardinal(a.dominant_wind_dir_deg)
            wind_val = f"{a.wind_hold_risk} risk (max {a.max_gust_kmh:.0f} km/h · {cardinal})"
        else:
            wind_val = f"{a.wind_hold_risk} risk (max {a.max_gust_kmh:.0f} km/h)"
        foehn_compact = _format_foehn_compact(a)
        foehn_suffix = f" · {foehn_compact}" if foehn_compact else ""
        conditions_lines = [
            f"**Snow (1800/2428m):** Overnight {a.truebsee_snow.overnight_cm:.0f}/{a.stand_snow.overnight_cm:.0f} cm · "
            f"Ski Day {a.truebsee_snow.ski_day_cm:.0f}/{a.stand_snow.ski_day_cm:.0f} cm",
            f"**Surface:** {a.snow_quality_flag}{fz_str}",
            f"**Alpine Gusts:** {wind_val}{foehn_suffix}",
        ]
        if not snapshot.is_evening_preview and a.live_wind_warning:
            conditions_lines.append(f"⚠️ {a.live_wind_warning}")
        fields.append(_field(conditions_field_name, "\n".join(conditions_lines), inline=False))

        is_pre_slf = a.slf_covers_target_date is False
        slf_field_name = (
            "SLF Danger (Today's · Updates 17:00)" if is_pre_slf else "SLF Danger"
        )
        fields.append(_field(slf_field_name, _format_slf_danger(snapshot), inline=False))
        aspect_text = _format_aspect_matrix(a)
        if verdict.verdict != "NO-GO" and aspect_text:
            fields.append(_field("Aspect Matrix (2428m · 35°)", aspect_text, inline=False))
        has_webcam_read = bool(
            not snapshot.is_evening_preview and getattr(verdict, "webcam_assessment", None)
        )
        fields.append(
            _field(
                "Altitude Matrix (1800 / 2428 / 3020 m)",
                _format_elevation_matrix(a, include_vis_rec=not has_webcam_read),
                inline=False,
            )
        )
        if _should_show_intraday_window(a, verdict):
            fields.append(
                _field(
                    "AM vs. PM Window",
                    _format_intraday_windows(a, getattr(verdict, "intraday_plan", "")),
                    inline=False,
                )
            )
        fields.append(
            _field("Surface Physics & Telemetry", _format_surface_physics(a, snapshot), inline=False)
        )
        if has_webcam_read:
            fields.append(_field("Webcam Read", verdict.webcam_assessment, inline=False))
        any_notably_better = any(
            getattr(ap, "is_notably_better", False) for ap in (a.alpspass or [])
        )
        if any_notably_better:
            fields.append(_field("AlpsPass", verdict.alpspass_recommendation, inline=False))
        if not snapshot.is_evening_preview and verdict.verdict != "NO-GO":
            ops_text = _format_titlis_and_brunni_ops(snapshot)
            if ops_text:
                fields.append(_field("Brunni Ops", ops_text, inline=False))
    else:
        a = snapshot.analytics
        sc_text = _format_storm_confidence(a)
        if sc_text:
            fields.append(_field("Stand Snow & Storm Confidence", sc_text, inline=False))
        else:
            fields.append(
                _field(
                    "Stand 72h / 144h Snow",
                    f"72h: {a.stand_snow.h72_cm:.0f} cm · 144h: {a.stand_snow.h144_cm:.0f} cm",
                    inline=True,
                )
            )
        mem_lines: list[str] = []
        mem_text = _format_seven_day_memory(a)
        if mem_text:
            mem_lines.append(mem_text)
        base_line = _format_snow_base_line(snapshot)
        if base_line:
            mem_lines.append(base_line)
        slf_b = snapshot.slf_bulletin
        if slf_b and slf_b.danger_rating is not None:
            problems = [p.lower() for p in (slf_b.problems or [])]
            if "persistent_weak_layers" in problems:
                mem_lines.append(
                    f"**SLF Snowpack:** Level {slf_b.danger_rating} · Persistent Weak Layers active"
                )
            else:
                prob_str = (
                    " · " + ", ".join(_format_slf_problem(p) for p in slf_b.problems)
                    if slf_b.problems
                    else ""
                )
                mem_lines.append(f"**SLF Snowpack:** Level {slf_b.danger_rating}{prob_str}")
        gen_zh = (
            snapshot.generated_at.astimezone(ZoneInfo("Europe/Zurich"))
            if snapshot.generated_at.tzinfo
            else snapshot.generated_at
        )
        today_label = f"{gen_zh.strftime('%a %b')} {gen_zh.day}"
        foehn_text = _format_foehn_status(a, today_label=today_label)
        if foehn_text:
            mem_lines.append(f"**Föhn / Stau (6d):** {foehn_text}")
        if mem_lines:
            fields.append(_field("Base, SLF & Regime", "\n".join(mem_lines), inline=False))
        pto_lines: list[str] = []
        listed_pto_isos: set[str] = set()
        outlook_by_date = {r.date: r for r in a.daily_outlook}
        if isinstance(verdict, StrategicVerdict) and verdict.best_pto_days:
            for d in verdict.best_pto_days[:5]:
                d_label, d_iso = _format_human_date(d.date, tag_weekday_pto=True)
                if d_iso:
                    listed_pto_isos.add(d_iso)
                warn_bits: list[str] = []
                row = outlook_by_date.get(d_iso) if d_iso else None
                if row is not None:
                    if row.truebsee_rain_risk:
                        warn_bits.append("⚠️ Trübsee rain")
                    if row.max_gust_kmh >= WIND_HOLD_MODERATE_MAX_KMH:
                        warn_bits.append(f"⚠️ {row.max_gust_kmh:.0f} km/h gusts")
                warn_str = f" [{' · '.join(warn_bits)}]" if warn_bits else ""
                rationale = re.sub(
                    r"^(?:\*\*)?(?:Weekday|Weekend|Swiss Holiday)(?:\s*(?:&|/|and)\s*(?:Weekday|Weekend|Swiss Holiday))*(?:\s*\([^)]*\))?(?:\*\*)?\s*(?:\s*/\s*(?:\*\*)?(?:Weekday|Weekend|Swiss Holiday)(?:\s*\([^)]*\))?(?:\*\*)?)*\s*[:.—–-]\s*",
                    "",
                    (d.rationale or "").strip(),
                    flags=re.I,
                ).strip() or d.rationale
                pto_lines.append(f"• **{d_label}** ({d.confidence}){warn_str}: {rationale}")
        if a.bluebird_candidates:
            bb_items = []
            for b in a.bluebird_candidates[:3]:
                b_label, b_iso = _format_human_date(b.date)
                if b_iso and b_iso in listed_pto_isos:
                    continue
                bb_items.append(f"{b_label} ({b.sunshine_hours:.0f}h sun, {b.max_gust_kmh:.0f} km/h)")
            if bb_items:
                pto_lines.append(f"• **Bluebird Candidates:** {', '.join(bb_items)}")
        if pto_lines:
            fields.append(_field("Top PTO Windows", "\n".join(pto_lines), inline=False))

        if a.alpspass and any(getattr(ap, "is_notably_better", False) for ap in a.alpspass):
            ap_lines = [
                f"• **Engelberg (Stand):** {a.stand_snow.h72_cm:.0f}cm (72h) / {a.stand_snow.h144_cm:.0f}cm (144h) *(Baseline)*"
            ]
            for ap in a.alpspass:
                note = f" — *{ap.reason}*" if ap.reason else ""
                ap_lines.append(
                    f"• **{ap.resort_name}**: {ap.snow_72h_cm:.0f}cm (72h) / {ap.snow_144h_cm:.0f}cm (144h) · max {ap.max_gust_72h_kmh:.0f} km/h{note}"
                )
            if verdict.alpspass_recommendation:
                ap_lines.append(f"• **Takeaway:** {verdict.alpspass_recommendation}")
            fields.append(_field("AlpsPass 72h / 144h", "\n".join(ap_lines), inline=False))

        fields.append(
            _field("14-Day Outlook (Stand 2428m)", _format_daily_table(snapshot), inline=False)
        )

    if snapshot.mode == "tactical":
        guide_note = _format_guide_report_note(snapshot, verdict)
        if guide_note:
            fields.append(_field("Local Field Report", guide_note, inline=False))

    guide_url = snapshot.guide_report.url if snapshot.guide_report else None
    fields.append(
        _field("Quick Links", _format_quick_links(guide_url=guide_url, mode=snapshot.mode), inline=False)
    )

    footer_text = (
        f"SLF (www.slf.ch, CC BY 4.0) · MeteoSwiss · Open-Meteo | "
        f"Model: {usage.model or 'N/A'} | Tokens: {usage.total_tokens}"
    )

    embed = {
        "title": title,
        "description": description,
        "color": color,
        "fields": fields,
        "footer": {"text": _truncate(footer_text, 2048)},
    }
    if snapshot.mode == "strategic" and has_strategic_chart:
        embed["image"] = {"url": "attachment://strategic_outlook.png"}
    _enforce_embed_budget(embed, max_chars=5800)
    payload: dict = {"embeds": [embed]}
    suppress_pre_slf_ping = (
        snapshot.mode == "tactical"
        and snapshot.analytics.slf_covers_target_date is False
    )
    if verdict.verdict in ("GO", "BOOK PTO") and not suppress_pre_slf_ping:
        payload["content"] = "@here"
        payload["allowed_mentions"] = {"parse": ["everyone"]}
    return payload


def _enforce_embed_budget(embed: dict, max_chars: int = 5800) -> None:
    """Trim verbose text fields if total serialized embed length approaches Discord's 6000-char limit."""
    import json

    def _size() -> int:
        return len(json.dumps(embed, ensure_ascii=False))

    if _size() <= max_chars:
        return
    trim_order = (
        "Terrain & Aspect Notes",
        "AlpsPass Recommendation",
        "AlpsPass",
        "Conditions",
        "Forecast Conditions",
        "AM vs. PM Window",
        "Surface Physics & Telemetry",
        "Local Field Report",
        "AlpsPass 72h / 144h",
        "Top PTO Windows",
        "Base, SLF & Regime",
        "Stand Snow & Storm Confidence",
    )
    for fname in trim_order:
        for f in embed.get("fields", []):
            if f.get("name") == fname and len(f.get("value", "")) > 240:
                f["value"] = _truncate(f["value"], 240)
                if _size() <= max_chars:
                    return
    if len(embed.get("description", "")) > 400:
        embed["description"] = _truncate(embed["description"], 400)
        if _size() <= max_chars:
            return
    # Final safety fallback: trim the longest non-table fields iteratively
    while _size() > max_chars:
        candidates = [
            f
            for f in embed.get("fields", [])
            if f.get("name") != "14-Day Outlook (Stand 2428m)"
            and len(f.get("value", "")) > 80
        ]
        if not candidates:
            break
        longest = max(candidates, key=lambda f: len(f.get("value", "")))
        new_limit = max(80, len(longest["value"]) - 120)
        longest["value"] = _truncate(longest["value"], new_limit)


def send_discord_brief(
    snapshot: FreerideSnapshot,
    verdict: Union[TacticalVerdict, StrategicVerdict],
    usage: TokenUsage,
    settings: Settings,
) -> None:
    """Send the freeride briefing to a Discord webhook."""
    webhook_url = settings.get_discord_webhook_url(snapshot.mode)
    if not webhook_url:
        raise RuntimeError(
            f"No Discord webhook URL configured for mode '{snapshot.mode}' "
            "(set DISCORD_WEBHOOK_URL or the mode-specific override)."
        )

    chart_bytes: bytes | None = None
    if snapshot.mode == "strategic":
        from freeride_brief.charts import render_strategic_chart

        chart_bytes = render_strategic_chart(snapshot)

    payload = build_discord_payload(
        snapshot, verdict, usage, has_strategic_chart=chart_bytes is not None
    )

    webcams = []
    if snapshot.mode == "tactical" and snapshot.titlis_live:
        webcams = [
            w
            for w in snapshot.titlis_live.webcams
            if w.image_bytes
            and (w.image_bytes.startswith(b"\xff\xd8\xff") or w.image_bytes.startswith(b"\x89PNG"))
        ]

    if webcams:
        files = {
            f"files[{idx}]": (f"webcam_{idx}.jpg", wc.image_bytes, "image/jpeg")
            for idx, wc in enumerate(webcams)
        }
        response = httpx.post(
            webhook_url,
            data={"payload_json": json.dumps(payload)},
            files=files,
            timeout=settings.http_timeout_s,
        )
    elif chart_bytes is not None:
        response = httpx.post(
            webhook_url,
            data={"payload_json": json.dumps(payload)},
            files={"files[0]": ("strategic_outlook.png", chart_bytes, "image/png")},
            timeout=settings.http_timeout_s,
        )
    else:
        response = httpx.post(
            webhook_url,
            json=payload,
            timeout=settings.http_timeout_s,
        )

    if response.status_code < 200 or response.status_code >= 300:
        print(f"Discord webhook error ({response.status_code}): {response.text}")
        raise RuntimeError(
            f"Discord webhook failed with status {response.status_code}: {response.text}"
        )


def _fmt_digest_err(m: Optional[dict[str, Any]]) -> str:
    if not m or not m.get("n"):
        return "n=0"
    mae = m.get("mae")
    bias = m.get("bias")
    mae_s = f"{mae}" if mae is not None else "—"
    bias_s = f"{bias:+}" if bias is not None else "—"
    return f"MAE `{mae_s}` cm · bias `{bias_s}` cm (n={m['n']})"


def _fmt_digest_rating_map(mapping: dict[str, dict[str, int]]) -> str:
    lines: list[str] = []
    for key, counts in sorted(mapping.items()):
        summary = ", ".join(f"{label}: {cnt}" for label, cnt in sorted(counts.items()))
        lines.append(f"• **{key}**: {summary}")
    return "\n".join(lines)


def build_backtest_digest_payload(
    report: dict[str, Any],
    scorecard_url: str = BACKTEST_SCORECARD_URL,
) -> dict:
    """Build a single-embed Discord payload summarizing the monthly backtest report (no @here)."""
    zurich = ZoneInfo("Europe/Zurich")
    month_dt: Optional[_datetime] = None
    raw_gen = report.get("generated_at")
    if isinstance(raw_gen, str) and raw_gen.strip():
        try:
            parsed = _datetime.fromisoformat(raw_gen.strip().replace("Z", "+00:00"))
            month_dt = parsed.astimezone(zurich) if parsed.tzinfo else parsed.replace(tzinfo=zurich)
        except ValueError:
            month_dt = None
    if month_dt is None:
        month_dt = _datetime.now(zurich)

    title = _truncate(
        f"📊 Monthly Freeride Backtest Digest — {month_dt.strftime('%B %Y')}",
        MAX_TITLE_LEN,
    )

    c = report.get("counts") or {}
    tac = report.get("tactical") or {}
    st = report.get("strategic") or {}

    desc_lines = [
        (
            f"**Analyses:** {c.get('deduplicated_analyses_count', 0)} dedup "
            f"({c.get('analyses_tactical', 0)} tactical / {c.get('analyses_strategic', 0)} strategic)"
        ),
        (
            f"**Observed:** {c.get('outcomes_daily', 0)} daily · "
            f"Paired: {c.get('tactical_paired', 0)} tac days, "
            f"{c.get('strategic_paired_72h', 0)} strat 72h"
        ),
        (
            f"**Field reports:** {c.get('outcomes_manual', 0)} Discord `/outcome` · "
            f"{c.get('outcomes_guide', 0)} `engelberg.guide`"
        ),
    ]
    description = _truncate("\n".join(desc_lines), MAX_DESC_LEN)

    fields: list[dict] = []

    # 1. Tactical Snow & Gates
    rain_cm = tac.get("rain_truebsee_confusion") or {}
    wind_acc = tac.get("wind_hold_risk_accuracy")
    wind_n = tac.get("wind_hold_risk_n", 0)
    wind_str = f"`{wind_acc * 100:.1f}%` (n={wind_n})" if wind_acc is not None else "N/A"
    tac_lines = [
        f"• **Stand 24h (Open-Meteo):** {_fmt_digest_err(tac.get('stand_snow_24h'))}",
        f"• **Stand 24h (SLF IMIS clamped):** {_fmt_digest_err(tac.get('stand_vs_imis_24h'))}",
        f"• **Wind-hold exact:** {wind_str}",
        (
            f"• **Trübsee rain:** TP={rain_cm.get('tp', 0)} "
            f"FP={rain_cm.get('fp', 0)} FN={rain_cm.get('fn', 0)} TN={rain_cm.get('tn', 0)}"
        ),
    ]
    model_stand = tac.get("model_stand_24h") or {}
    if model_stand:
        model_parts = [
            f"`{k.removeprefix('stand_')}` {m['mae']}cm (n={m['n']})"
            for k, m in sorted(model_stand.items())
            if m and m.get("n") and m.get("mae") is not None
        ]
        if model_parts:
            tac_lines.append("• **Per-model Stand 24h MAE:** " + " · ".join(model_parts))
    fields.append(_field("Tactical Snow & Gates", "\n".join(tac_lines), inline=False))

    # 2. Verdict vs Field Outcomes (strictly separate Manual /outcome vs engelberg.guide)
    v_manual = tac.get("verdict_vs_manual_rating") or {}
    v_guide = tac.get("verdict_vs_guide_rating") or {}
    if v_manual or v_guide:
        outcome_sections: list[str] = []
        if v_manual:
            outcome_sections.append("**Manual `/outcome`:**\n" + _fmt_digest_rating_map(v_manual))
        if v_guide:
            outcome_sections.append("**`engelberg.guide`:**\n" + _fmt_digest_rating_map(v_guide))
        fields.append(
            _field("Verdict vs Field Outcomes", "\n".join(outcome_sections), inline=False)
        )

    # 3. Visibility & Snow Quality vs engelberg.guide
    vis_guide = tac.get("visibility_vs_guide") or {}
    sq_guide = tac.get("snow_quality_vs_guide") or {}
    if vis_guide or sq_guide:
        guide_sections: list[str] = []
        if vis_guide:
            guide_sections.append("**Stand Visibility:**\n" + _fmt_digest_rating_map(vis_guide))
        if sq_guide:
            guide_sections.append("**Snow Quality:**\n" + _fmt_digest_rating_map(sq_guide))
        fields.append(
            _field(
                "Visibility & Snow Quality vs `engelberg.guide`",
                "\n".join(guide_sections),
                inline=False,
            )
        )

    # 4. Strategic 72h / 144h
    iqr_72 = st.get("ensemble_72h_iqr_coverage")
    iqr_72_n = st.get("ensemble_72h_n", 0)
    iqr_str = f"`{iqr_72 * 100:.1f}%` (n={iqr_72_n})" if iqr_72 is not None else "N/A"
    b15 = st.get("brier_72h_ge_15cm")
    b30 = st.get("brier_72h_ge_30cm")
    brier_str = (
        f"72h>=15cm: `{b15}`" if b15 is not None else "72h>=15cm: N/A"
    ) + " · " + (
        f"72h>=30cm: `{b30}`" if b30 is not None else "72h>=30cm: N/A"
    )
    st_lines = [
        f"• **Stand 72h:** {_fmt_digest_err(st.get('stand_snow_72h'))}",
        f"• **Stand 144h:** {_fmt_digest_err(st.get('stand_snow_144h'))}",
        f"• **Ensemble 72h IQR coverage:** {iqr_str}",
        f"• **Brier scores:** {brier_str}",
    ]
    fields.append(_field("Strategic 72h / 144h", "\n".join(st_lines), inline=False))

    # 5. Scorecard & Logging
    fields.append(
        _field(
            "Scorecard & Logging",
            f"[Open full latest_backtest.md]({scorecard_url}) · Log personal ski days with `/outcome`",
            inline=False,
        )
    )

    embed: dict[str, Any] = {
        "title": title,
        "url": scorecard_url,
        "color": 0x1D4ED8,
        "description": description,
        "fields": fields,
        "footer": {"text": "Engelberg Freeride Decision Engine · Monthly Backtest Digest"},
    }
    _enforce_embed_budget(embed, max_chars=5800)
    return {"embeds": [embed]}


def send_backtest_digest(
    report: dict[str, Any],
    settings: Settings,
    scorecard_url: str = BACKTEST_SCORECARD_URL,
) -> None:
    """Send the monthly backtest digest embed to the resolved Discord webhook."""
    webhook_url = settings.get_discord_webhook_url("digest")
    if not webhook_url:
        raise RuntimeError(
            "No Discord webhook URL configured for mode 'digest' "
            "(set DISCORD_WEBHOOK_URL, DISCORD_WEBHOOK_STRATEGIC_URL, or DISCORD_WEBHOOK_TACTICAL_URL)."
        )

    payload = build_backtest_digest_payload(report, scorecard_url=scorecard_url)
    response = httpx.post(
        webhook_url,
        json=payload,
        timeout=settings.http_timeout_s,
    )
    if response.status_code < 200 or response.status_code >= 300:
        print(f"Discord webhook error ({response.status_code}): {response.text}")
        raise RuntimeError(
            f"Discord webhook failed with status {response.status_code}: {response.text}"
        )
