"""Gemini multimodal synthesis using google-genai structured outputs."""

import json
import logging
import re
import time
from typing import Union
from zoneinfo import ZoneInfo
import httpx
from google import genai
from google.genai import types

from freeride_brief.config import (
    MODEL_PRICING_USD_PER_1M,
    Settings,
    USD_TO_CHF,
    WIND_HOLD_MODERATE_MAX_KMH,
)
from freeride_brief.discord_notifier import _format_slf_problem
from freeride_brief.models import (
    FreerideSnapshot,
    StrategicVerdict,
    TacticalVerdict,
    TokenUsage,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an expert Engelberg-Titlis freeride and ski-touring meteorologist. "
    "Analyze the provided deterministic metrics, SLF avalanche bulletin, live station "
    "observations, and (in tactical mode) webcam images. "
    "In tactical mode, provide a crisp 1-sentence AM vs. PM execution plan in intraday_plan "
    "focused strictly on timing and terrain/zone shifts (do NOT re-recite temps, trace flurries, "
    "forecast gusts, or stale Brunni lift status shown elsewhere). "
    "Be concise, objective, and safety-conscious. Never override SLF avalanche warnings "
    "or personal terrain assessment."
)


def _estimate_cost(
    model: str,
    prompt_tokens: int,
    output_tokens: int,
    thoughts_tokens: int = 0,
) -> tuple[float, float]:
    in_price, out_price = MODEL_PRICING_USD_PER_1M.get(model, (0.25, 1.50))
    usd = (
        (prompt_tokens / 1_000_000) * in_price
        + ((output_tokens + thoughts_tokens) / 1_000_000) * out_price
    )
    chf = usd * USD_TO_CHF
    return round(usd, 6), round(chf, 6)


def _fallback_verdict(snapshot: FreerideSnapshot, reason: str) -> Union[TacticalVerdict, StrategicVerdict]:
    if snapshot.mode == "tactical":
        return TacticalVerdict(
            verdict="MARGINAL",
            headline=f"Automated fallback ({reason}): check SLF & Titlis live.",
            executive_summary=[
                f"Trübsee 24h snow: {snapshot.analytics.truebsee_snow.h24_cm} cm; Stand 24h: {snapshot.analytics.stand_snow.h24_cm} cm.",
                f"Wind-hold risk: {snapshot.analytics.wind_hold_risk} (max gusts {snapshot.analytics.max_gust_kmh} km/h).",
                f"Snow quality: {snapshot.analytics.snow_quality_flag}.",
            ],
            webcam_assessment=(
                "Next-day preview — check live webcams on ski morning."
                if snapshot.is_evening_preview
                else "Webcam AI vision unavailable; inspect attached images directly."
            ),
            intraday_plan=snapshot.analytics.visibility_recommendation
            or "Check AM vs. PM wind & visibility windows below.",
            terrain_and_touring_notes=snapshot.analytics.aspect_loading_note,
            alpspass_recommendation="Review AlpsPass comparison table below.",
        )
    sc = snapshot.analytics.storm_confidence
    if sc is not None:
        sig_line = f"Storm signal: {sc.storm_signal} | Ensemble confidence: {sc.confidence_tier}."
    else:
        sig_line = "Ensemble confidence unavailable."
    return StrategicVerdict(
        verdict="WATCH",
        headline=f"Automated fallback ({reason}): review 14-day model table.",
        executive_summary=[
            f"Stand 72h snow: {snapshot.analytics.stand_snow.h72_cm} cm; 144h: {snapshot.analytics.stand_snow.h144_cm} cm.",
            sig_line,
        ],
        alpspass_recommendation="Review AlpsPass comparison table below.",
        best_pto_days=[],
    )


_EXCLUDED_MODEL_TOKENS = ("tts", "audio", "image", "live", "transcribe", "embedding")


def _classify_error(exc: Exception) -> str:
    """Classify an API/network exception into auth, timeout, transient, skip, or not_found."""
    code = getattr(exc, "code", None)
    msg = str(exc).lower()

    if code == 401 or "401" in msg or "invalid api key" in msg or "api_key_invalid" in msg:
        return "auth"
    if (
        code == 504
        or isinstance(exc, (TimeoutError, httpx.TimeoutException, httpx.ReadTimeout))
        or any(s in msg for s in ("504", "deadline_exceeded", "deadline expired", "timeout", "timed out"))
    ):
        return "timeout"
    if code == 503 or "503" in msg or "unavailable" in msg:
        return "unavailable"
    if code == 500 or "500" in msg:
        return "transient"
    if code == 404 or "404" in msg or "not found" in msg or "deprecated" in msg:
        return "not_found"
    if code in (429, 400, 403) or any(s in msg for s in ("429", "400", "403", "quota", "rate limit", "resource_exhausted")):
        return "skip"
    return "skip"


def _discover_flash_model(client: genai.Client) -> str | None:
    """Last-resort discovery of an active gemini-*flash* model supporting generateContent."""
    try:
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").removeprefix("models/")
            lower = name.lower()
            if not lower.startswith("gemini-") or "flash" not in lower:
                continue
            if any(tok in lower for tok in _EXCLUDED_MODEL_TOKENS):
                continue
            actions = getattr(m, "supported_actions", None) or []
            if "generateContent" in actions or not actions:
                return name
    except Exception:
        return None
    return None


def _is_thinking_v4_model(model_name: str) -> bool:
    """Return True for Gemini Helium and Gemini 4 models using thinking_level."""
    lower = model_name.lower()
    return lower.startswith("gemini-helium") or lower.startswith("gemini-4-")


def _call_model(
    client: genai.Client,
    model_name: str,
    contents: list,
    schema: type[Union[TacticalVerdict, StrategicVerdict]],
) -> tuple[Union[TacticalVerdict, StrategicVerdict], TokenUsage]:
    """Execute a single generate_content call and parse verdict + TokenUsage."""
    logger.info("Attempting Gemini model: %s", model_name)
    if _is_thinking_v4_model(model_name):
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=schema,
            max_output_tokens=8192,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MEDIUM
            ),
        )
    else:
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=schema,
            max_output_tokens=1500,
        )
    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=config,
    )
    usage_meta = response.usage_metadata
    p_tok = getattr(usage_meta, "prompt_token_count", 0) or 0
    o_tok = getattr(usage_meta, "candidates_token_count", 0) or 0
    th_tok = getattr(usage_meta, "thoughts_token_count", 0) or 0
    t_tok = getattr(usage_meta, "total_token_count", p_tok + o_tok + th_tok) or (
        p_tok + o_tok + th_tok
    )
    served_model = getattr(response, "model_version", None) or model_name
    cost_usd, cost_chf = _estimate_cost(model_name, p_tok, o_tok, th_tok)
    usage = TokenUsage(
        prompt_tokens=p_tok,
        output_tokens=o_tok,
        thoughts_tokens=th_tok,
        total_tokens=t_tok,
        estimated_cost_usd=cost_usd,
        estimated_cost_chf=cost_chf,
        model=served_model,
    )
    verdict = schema.model_validate_json(response.text)
    return verdict, usage


def _apply_strategic_pto_gate(
    snapshot: FreerideSnapshot, verdict: Union[TacticalVerdict, StrategicVerdict]
) -> Union[TacticalVerdict, StrategicVerdict]:
    """Downgrade BOOK PTO to WATCH when ensemble confidence is LOW, storm signal is weak, or all PTO days hit rain/wind-hold."""
    if (
        snapshot.mode != "strategic"
        or not isinstance(verdict, StrategicVerdict)
        or verdict.verdict != "BOOK PTO"
    ):
        return verdict

    sc = snapshot.analytics.storm_confidence
    if sc is not None and sc.confidence_tier == "LOW":
        verdict.verdict = "WATCH"
        verdict.executive_summary.append(
            "Downgraded from BOOK PTO to WATCH: ensemble storm confidence is LOW."
        )
        return verdict

    if sc is not None and sc.storm_signal in ("NONE", "MODEST"):
        verdict.verdict = "WATCH"
        verdict.executive_summary.append(
            f"Downgraded from BOOK PTO to WATCH: ensemble storm signal is {sc.storm_signal}."
        )
        return verdict

    if not verdict.best_pto_days:
        verdict.verdict = "WATCH"
        verdict.executive_summary.append(
            "Downgraded from BOOK PTO to WATCH: no specific PTO days were recommended."
        )
        return verdict

    if snapshot.analytics.daily_outlook:
        by_date = {r.date: r for r in snapshot.analytics.daily_outlook}
        matched_rows = []
        for d in verdict.best_pto_days:
            m = re.search(r"\d{4}-\d{2}-\d{2}", d.date)
            if m and m.group(0) in by_date:
                matched_rows.append(by_date[m.group(0)])
        if matched_rows and all(
            r.max_gust_kmh >= WIND_HOLD_MODERATE_MAX_KMH
            or (
                r.truebsee_rain_risk
                and (
                    r.truebsee_rain_mm >= 5.0
                    or r.freezing_level_m is None
                    or r.freezing_level_m >= 1950.0
                )
            )
            for r in matched_rows
        ):
            verdict.verdict = "WATCH"
            verdict.executive_summary.append(
                "Downgraded from BOOK PTO to WATCH: all recommended PTO days face Trübsee rain risk or high wind-hold gusts."
            )
    return verdict


def _apply_tactical_slf_preview_guard(
    snapshot: FreerideSnapshot, verdict: Union[TacticalVerdict, StrategicVerdict]
) -> Union[TacticalVerdict, StrategicVerdict]:
    """Ensure pre-17:00 next-day tactical previews explicitly flag today's expiring SLF bulletin."""
    if (
        snapshot.mode == "tactical"
        and snapshot.is_evening_preview
        and isinstance(verdict, TacticalVerdict)
        and snapshot.analytics.slf_covers_target_date is False
    ):
        has_note = any(
            ("17:00" in item) or ("5 pm" in item.lower())
            for item in verdict.executive_summary
        )
        if not has_note:
            verdict.executive_summary.insert(
                0,
                "⚠️ Provisional preview: SLF avalanche bulletin for tomorrow publishes at 17:00 CET "
                "(current rating is today's expiring bulletin) — re-verify after 17:00.",
            )
    return verdict


def _apply_tactical_live_wind_guard(
    snapshot: FreerideSnapshot, verdict: Union[TacticalVerdict, StrategicVerdict]
) -> Union[TacticalVerdict, StrategicVerdict]:
    """Ensure AM Confirm verdicts flag fresh live MeteoSwiss Titlis gusts exceeding forecast wind-hold tier."""
    if (
        snapshot.mode == "tactical"
        and not snapshot.is_evening_preview
        and isinstance(verdict, TacticalVerdict)
        and snapshot.analytics.live_wind_warning
    ):
        has_note = any(
            "live" in item.lower() and ("gust" in item.lower() or "km/h" in item.lower())
            for item in verdict.executive_summary
        )
        if not has_note:
            verdict.executive_summary.insert(
                0,
                f"⚠️ {snapshot.analytics.live_wind_warning}",
            )
    return verdict


def _apply_tactical_crust_guard(
    snapshot: FreerideSnapshot, verdict: Union[TacticalVerdict, StrategicVerdict]
) -> Union[TacticalVerdict, StrategicVerdict]:
    """Ensure Tactical verdicts explicitly warn when breakable or mid-mountain refrozen crust is flagged."""
    if (
        snapshot.mode == "tactical"
        and isinstance(verdict, TacticalVerdict)
        and snapshot.analytics.surface_physics is not None
    ):
        flag = snapshot.analytics.surface_physics.overnight_refreeze_flag
        if any(
            tok in flag
            for tok in ("Breakable Risk", "Breakable Crust", "Mid-Mountain Refreeze Crust")
        ):
            has_note = any(
                tok in item.lower()
                for item in verdict.executive_summary
                for tok in ("crust", "refreez", "refroz", "hardpack")
            )
            if not has_note:
                detail = (
                    f" ({snapshot.analytics.surface_physics.refreeze_detail})"
                    if snapshot.analytics.surface_physics.refreeze_detail
                    else ""
                )
                verdict.executive_summary.insert(
                    0,
                    f"⚠️ Overnight crust risk: {flag}{detail} — expect refrozen/breakable crust on affected elevations/aspects.",
                )
    return verdict


def _apply_verdict_guards(
    snapshot: FreerideSnapshot, verdict: Union[TacticalVerdict, StrategicVerdict]
) -> Union[TacticalVerdict, StrategicVerdict]:
    """Apply all deterministic post-processing safety guards to a verdict."""
    verdict = _apply_strategic_pto_gate(snapshot, verdict)
    verdict = _apply_tactical_slf_preview_guard(snapshot, verdict)
    verdict = _apply_tactical_live_wind_guard(snapshot, verdict)
    verdict = _apply_tactical_crust_guard(snapshot, verdict)
    return verdict


def synthesize_brief(
    snapshot: FreerideSnapshot, settings: Settings
) -> tuple[Union[TacticalVerdict, StrategicVerdict], TokenUsage]:
    """Call Gemini with structured output schema, model cascade, and optional webcam images."""
    cascade = settings.get_model_cascade()
    primary_model = cascade[0] if cascade else "none"

    if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
        return _apply_verdict_guards(
            snapshot, _fallback_verdict(snapshot, "no GEMINI_API_KEY")
        ), TokenUsage(model=primary_model)

    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(
            timeout=int(settings.gemini_timeout_s * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    schema = TacticalVerdict if snapshot.mode == "tactical" else StrategicVerdict

    exclude_map: dict = {
        "forecasts": True,
        "ensemble_snowfall_hourly": True,
        "stand_memory_hourly": True,
        "aspect_gti_hourly": True,
        "foehn_forecast_hourly": True,
        "meteoswiss_titlis": True,
        "meteoswiss_lugano": True,
        "meteoswiss_north_foehn": True,
        "imis_stations": True,
        "titlis_live": {"webcams": True, "source_url": True},
        "brunni_live": {"source_url": True},
        "warnings": True,
    }
    if snapshot.mode == "strategic":
        exclude_map["valley_snow"] = True
        exclude_map["slf_bulletin"] = True
        exclude_map["analytics"] = {
            "elevation_matrix": True,
            "intraday_windows": True,
            "visibility_recommendation": True,
            "surface_physics": True,
            "sector_exposure": True,
            "snow_quality_flag": True,
            "wind_hold_risk": True,
            "max_gust_kmh": True,
            "live_wind_warning": True,
            "dominant_wind_dir_deg": True,
            "aspect_loading_note": True,
            "freezing_level_range_m": True,
            "truebsee_snow": True,
            "aspect_conditions": True,
            "wind_loading": True,
            "slf_covers_target_date": True,
            "slf_validity_note": True,
        }

    # Build compact JSON context (exclude raw image bytes and raw hourly/upstream dicts)
    context_dict = snapshot.model_dump(
        mode="json",
        exclude_none=True,
        exclude_defaults=False,
        exclude=exclude_map,
    )
    titlis_ctx = context_dict.get("titlis_live")
    if isinstance(titlis_ctx, dict) and not titlis_ctx.get("lifts") and not titlis_ctx.get("live_ticker"):
        context_dict.pop("titlis_live", None)
    # Format SLF avalanche problems into human-readable Title Case so raw slugs never leak
    slf_ctx = context_dict.get("slf_bulletin")
    if isinstance(slf_ctx, dict) and slf_ctx.get("problems"):
        slf_ctx["problems"] = [
            _format_slf_problem(p) for p in slf_ctx["problems"]
        ]
    if snapshot.mode == "tactical":
        if snapshot.target_date is not None:
            context_dict["target_date"] = (
                f"{snapshot.target_date.isoformat()} ({snapshot.target_date.strftime('%A')})"
            )
        context_dict["is_evening_preview"] = snapshot.is_evening_preview
        gen_hour = (
            snapshot.generated_at.astimezone(ZoneInfo("Europe/Zurich")).hour
            if snapshot.generated_at.tzinfo
            else snapshot.generated_at.hour
        )
        if not snapshot.is_evening_preview:
            brief_phase = "morning_confirm"
        elif snapshot.analytics.slf_covers_target_date is False:
            brief_phase = "next_day_preview_pre_slf"
        elif gen_hour >= 17:
            brief_phase = "evening_preview"
        else:
            brief_phase = "next_day_preview"
        context_dict["brief_phase"] = brief_phase
        tit2 = next(
            (s for s in (snapshot.imis_stations or []) if s.station_code == "TIT2"),
            None,
        )
        if tit2 is not None and tit2.snow_depth_cm is not None:
            context_dict["tit2_snow"] = {
                "station_code": "TIT2",
                "elevation_m": tit2.elevation_m or 2149,
                "snow_depth_cm": round(tit2.snow_depth_cm),
                "snow_depth_24h_delta_cm": tit2.snow_depth_24h_delta_cm,
            }
        phase_guidance = (
            f"PHASE ({brief_phase}): Frame the brief strictly for tomorrow's ski day (target_date). "
            "Use the forecasted overnight refreeze outlook in analytics.surface_physics (do NOT invent realized overnight IMIS measurements). "
            "When analytics.slf_covers_target_date is false, Bullet 1 of executive_summary MUST state that SLF is today's expiring bulletin (updates 17:00 CET); "
            "NEVER present today's expiring SLF danger rating as tomorrow's forecast. "
            "Set webcam_assessment exactly to 'Next-day preview — check live webcams on ski morning.'. "
            "Treat ENG/TIT2/LUG-ALT/Titlis/Brunni live readings strictly as current baseline (today's readings — not tomorrow's), "
            "and do not claim morning lifts are open/closed tomorrow."
            if snapshot.is_evening_preview
            else "PHASE (morning_confirm): Frame the brief as the final same-day execution confirmation for target_date, "
            "combining the fixed Day-D forecast with realized overnight IMIS TIT2 physics, actual overnight snowfall, live morning winds, webcams, and live Brunni lift ops (Titlis lift status is link-only — do NOT mention missing or unavailable Titlis lift telemetry). "
            "If analytics.live_wind_warning is present, explicitly flag the live MeteoSwiss Titlis gust vs. forecast wind-hold tier in executive_summary and intraday_plan. "
            "Refer to Roundshot webcams accurately by name (Titlis 3020m, Jochpass 2207m, Trübsee 1800m — never call Jochpass 'Stand') and keep webcam_assessment to 1–2 concise sentences. "
            "If brunni_live.is_stale is true, NEVER state Brunni lifts are confirmed open without flagging that status is stale."
        )
        mode_guidance = (
            "TACTICAL GUIDANCE: Keep executive_summary to 2-3 concise bullets max. "
            "Use compact compass arcs (e.g. W–N–SE) instead of enumerating 5-6 aspects individually. "
            "NEVER claim AM or PM snowfall in intraday_plan when intraday_windows reports 0.0 cm. "
            "Use analytics.aspect_conditions (N/E/S/W solar load, wind effect, surface outlook), "
            "analytics.wind_loading (lee-loading vector), analytics.foehn_status (live + 24h ΔP), "
            "analytics.sector_exposure, brunni_live, and "
            "analytics.seven_day_memory to sharpen terrain_and_touring_notes and intraday_plan, "
            "cross-checking against SLF avalanche problems. "
            "Cite valley_snow (ENG 1036m) and tit2_snow (TIT2 2149m) base depths when discussing lower exits, "
            "and NEVER declare Galtiberg 'doable' or 'safe' based on snow depth alone (crevasse bridging & overhead hazards remain unmeasured). "
            + phase_guidance
        )
    else:
        vs = snapshot.valley_snow
        tit2 = next(
            (s for s in (snapshot.imis_stations or []) if s.station_code == "TIT2"),
            None,
        )
        snow_base_ctx: dict = {}
        if vs is not None and vs.snow_depth_cm is not None:
            snow_base_ctx["eng_1036m_cm"] = vs.snow_depth_cm
            if vs.snow_depth_change_24h_cm is not None:
                snow_base_ctx["eng_24h_delta_cm"] = vs.snow_depth_change_24h_cm
        if tit2 is not None and tit2.snow_depth_cm is not None:
            snow_base_ctx["tit2_2149m_cm"] = tit2.snow_depth_cm
            if tit2.snow_depth_24h_delta_cm is not None:
                snow_base_ctx["tit2_24h_delta_cm"] = tit2.snow_depth_24h_delta_cm
        if snow_base_ctx:
            context_dict["snow_base"] = snow_base_ctx

        slf = snapshot.slf_bulletin
        if slf is not None:
            slf_compact: dict = {}
            if slf.danger_rating is not None:
                slf_compact["danger_rating"] = slf.danger_rating
            if slf.subdivision:
                slf_compact["subdivision"] = slf.subdivision
            if slf.problems:
                slf_compact["problems"] = [_format_slf_problem(p) for p in slf.problems]
            if slf.problem_details:
                slf_compact["problem_details"] = [
                    {
                        k: v
                        for k, v in {
                            "problem": _format_slf_problem(pd.problem_type),
                            "elevation_bound": pd.elevation_bound,
                            "aspects": pd.aspects or None,
                        }.items()
                        if v is not None
                    }
                    for pd in slf.problem_details
                ]
            if slf.snowpack_stability:
                slf_compact["snowpack_stability"] = slf.snowpack_stability
            if slf.tendency:
                slf_compact["tendency"] = slf.tendency
            if slf_compact:
                context_dict["slf_snowpack"] = slf_compact

        mode_guidance = (
            "STRATEGIC GUIDANCE: Keep executive_summary to 3 concise bullets max (no filler or repetition): "
            "Bullet 1 = core storm window, model range, and ensemble probabilities (with concrete numbers — NEVER paraphrase or repeat the headline); "
            "Bullet 2 = freezing-level trajectory, snow quality, and wind/Föhn timing across storm and clearing days; "
            "Bullet 3 (optional) = key snowpack/base caveat or ensemble-supported Day 7–10 shift (do NOT repeat exact ENG/TIT2 snow depths or SLF level already shown in Base, SLF & Regime). "
            "NEVER mention 'Föhn' or 'post-Föhn' beyond the 6-day `foehn_status` window or when `foehn_status.regime` has no Föhn signal. "
            "Only mention a Day 7–14 watch-list event if supported by ensemble `d7_10` or multi-model agreement (both ECMWF and GFS); "
            "do NOT spend an executive bullet on a Day 11–14 single-model deterministic outlier when an active Day 1–6 storm is already present. "
            "PTO RATIONALES: Keep each best_pto_days rationale to 1 crisp sentence (~15–20 words). "
            "Do NOT prefix rationales with 'Weekday (PTO)', 'Weekend (No PTO needed)', or 'Swiss Holiday (No PTO needed)' — the UI adds calendar tags deterministically. "
            "For Trübsee 1800 m rain-line risk (truebsee_rain_risk = true): on Days 1–3 (0–72h), flag it directly "
            "as an active wet-snow/rain-line threat; on Days 4–6 (beyond 72h), frame it as a borderline freezing-level "
            "risk to monitor rather than a definitive rain-out (medium-range rain-line calls frequently cool back down "
            "inside 48h, and alpine Stand at 2428 m often stays snow when freezing level remains below ~2000 m). "
            "Flag any PTO day with max_gust_kmh >= 65 as a wind-hold risk, and note any active SLF "
            "Persistent Weak Layers (slf_snowpack.problems) or thin ENG/TIT2 base (snow_base) affecting post-storm timing. "
            "PLAIN ENGLISH ONLY: Use plain English only — NEVER output raw JSON field names (such as "
            "`truebsee_rain_risk`, `storm_signal`, or `slf_snowpack`) in headlines, bullets, or PTO rationales. "
            "ENSEMBLE CONFIDENCE ALIGNMENT: Distinguish storm_signal == 'NONE' ('No storm signal / dry pattern') from "
            "an uncertain storm. The headline, executive bullets, and Top PTO Windows MUST match "
            "analytics.storm_confidence.confidence_tier and storm_signal. "
            "Do NOT summarize today's local crust/visibility as an executive bullet. "
            "Use analytics.daily_outlook, analytics.storm_confidence "
            "(h72, d4_6, h144, d7_10, storm_signal, peak_window, confidence_tier), analytics.model_spread, "
            "analytics.seven_day_memory, and analytics.foehn_status (6d ΔP + peak_day/stau_day). "
            "CRITICAL RULE: BOOK PTO requires MEDIUM or HIGH ensemble confidence AND storm_signal in ('SIGNIFICANT', 'MAJOR'). "
            "Never trigger BOOK PTO off a dry pattern or single deterministic outlier."
        )
    guide_guidance = (
        "FIELD REPORT (guide_report): When guide_report is present, set field_report_summary (max ~200 chars, "
        "1-2 crisp sentences) distilling ONLY objective, line-specific ground truth. "
        "ENTITY FIDELITY: Read each newline-separated paragraph/section of guide_report.excerpt independently. "
        "Preserve exact line/glacier names from guide_report verbatim — NEVER swap, merge, "
        "or transfer a hazard (such as open crevasses) from one named line (e.g. Galtiberg) onto another (e.g. Steinberg). "
        "Do NOT copy long prose verbatim. If guide_report.post_report_weather_reset is true, IGNORE surface "
        "snow-quality claims ('powder', 'good snow') and extract ONLY persistent structural hazards (crevasses, "
        "thin forest exits, bare rock bands). Never let guide_report override SLF danger, wind-hold gates, or live "
        "telemetry, and NEVER declare Galtiberg 'doable' or 'safe'. Return field_report_summary = null when "
        "guide_report is absent or contains no relevant terrain hazards. "
        "Do NOT start field_report_summary with 'Engelberg.guide', 'engelberg.guide', or the report date (the UI already prefixes the source and date)."
    )
    slf_grounding_rule = (
        "STRICT GROUNDING RULES:\n"
        "1. SLF PROBLEM FIDELITY (ZERO INVENTION): ONLY name primary avalanche problems explicitly listed in "
        "slf_bulletin.problems / slf_snowpack.problems (e.g. Wind Slab, Gliding Snow) with their exact elevation/aspect bounds from problem_details. "
        "NEVER invent weak layers or facets; you may mention mid-pack facets ONLY if explicitly stated in "
        "slf_bulletin.snowpack_stability / slf_snowpack.snowpack_stability, and clearly label them as secondary snowpack structure rather than a primary SLF problem. "
        "NEVER use the word 'persistent' (e.g., 'persistent wind slabs') unless 'Persistent Weak Layers' is explicitly listed in problems."
    )
    tactical_extra_rules = (
        "\n2. DE-DUPLICATE VALLEY SNOW: Snow Base and Local Field Report "
        "already report ENG valley depth (e.g. 0 cm at ENG 1036m) and lower forest exits. Do NOT repeat valley snow depth "
        "in Executive Summary bullets or Terrain & Aspect Notes; focus Terrain & Aspect Notes on SLF problems, Föhn wind-loading, and elevation/surface physics.\n"
        "3. PHYSICS CONSISTENCY: Ground all surface-condition commentary strictly in analytics.surface_physics "
        "(overnight_refreeze_flag, surface_hoar_risk), analytics.wind_hold_risk, analytics.foehn_status, and live TIT2 temp/wind. "
        "When refreeze indicates 'Poor / Weak Refreeze' (or warm overnight temps / Föhn), describe softening or lack of refreeze — "
        "NEVER describe 'melt-freeze crust development' caused by warm overnight temperatures. "
        "When overnight_refreeze_flag indicates breakable or mid-mountain refrozen crust (or snow_quality_flag is 'Rain Crust Risk' / 'Melt-Freeze / Crust' from a prior-day thaw/rain + overnight freeze), explicitly warn in executive_summary and intraday_plan about crust conditions and state which elevations/aspects still hold cold snow."
        "\n4. VERDICT COHERENCE (NO-GO & CRUST): When verdict == 'NO-GO', write intraday_plan as a crisp 1-sentence abort/pivot call explaining why neither AM nor PM justifies the trip (pointing to calmer AlpsPass alternatives if flagged, or noting any genuine PM clearing window) — NEVER write an all-day Engelberg ski itinerary that contradicts NO-GO. NEVER recommend Trübsee (1800–2200m) to 'avoid rain crust' when the truebsee (1800m) band in analytics.elevation_matrix is itself flagged 'Rain Crust Risk' or 'Melt-Freeze / Crust'."
    )
    grounding_rules = (
        slf_grounding_rule + tactical_extra_rules
        if snapshot.mode == "tactical"
        else slf_grounding_rule
    )
    prompt_parts = [f"Mode: {snapshot.mode.upper()}", mode_guidance, guide_guidance]
    prompt_parts.append(grounding_rules)
    prompt_parts.append(
        f"Structured Data:\n{json.dumps(context_dict, separators=(',', ':'), ensure_ascii=False)}\n\n"
        "Return a structured JSON verdict matching the required schema."
    )
    prompt_text = "\n".join(prompt_parts)

    contents: list = [prompt_text]
    if snapshot.mode == "tactical" and snapshot.titlis_live:
        for cam in snapshot.titlis_live.webcams:
            if cam.image_bytes:
                contents.append(
                    types.Part.from_bytes(data=cam.image_bytes, mime_type="image/jpeg")
                )

    errors: list[str] = []
    all_not_found = bool(cascade)

    for model_name in cascade:
        for attempt in range(2):
            try:
                verdict, usage = _call_model(client, model_name, contents, schema)
                return _apply_verdict_guards(snapshot, verdict), usage
            except Exception as exc:
                kind = _classify_error(exc)
                if kind == "timeout":
                    print(f"WARN: Gemini model {model_name} timed out/504; failing fast to next model.")
                elif kind == "unavailable":
                    print(f"WARN: Gemini model {model_name} returned 503 UNAVAILABLE; failing fast to next model.")
                elif kind != "transient":
                    print(f"WARN: Gemini model {model_name} skipped ({kind}); advancing to next model.")
                else:
                    logger.warning("Gemini model %s failed (%s): %s", model_name, kind, exc)
                if kind == "auth":
                    return _apply_verdict_guards(
                        snapshot, _fallback_verdict(snapshot, f"Gemini auth error: {exc}")
                    ), TokenUsage(model=model_name)
                if kind == "transient" and attempt == 0:
                    time.sleep(2)
                    continue
                if kind != "not_found":
                    all_not_found = False
                errors.append(f"{model_name}: {exc}")
                break

    if all_not_found:
        discovered = _discover_flash_model(client)
        if discovered and discovered not in cascade:
            try:
                verdict, usage = _call_model(client, discovered, contents, schema)
                return _apply_verdict_guards(snapshot, verdict), usage
            except Exception as exc:
                errors.append(f"{discovered}: {exc}")

    summary = "; ".join(errors) if errors else "no models configured"
    return _apply_verdict_guards(
        snapshot, _fallback_verdict(snapshot, f"Gemini cascade failed ({summary})")
    ), TokenUsage(model=primary_model)
