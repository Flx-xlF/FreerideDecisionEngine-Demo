"""Structured extraction of engelberg.guide field reports using lite Gemini models only."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional
from zoneinfo import ZoneInfo

from google import genai
from google.genai import types
from pydantic import BaseModel

from freeride_brief.config import DEFAULT_GUIDE_EXTRACTOR_MODELS
from freeride_brief.history import GuideOutcomeRecord
from freeride_brief.models import GuideFieldReport

ZURICH = ZoneInfo("Europe/Zurich")

# Dedicated 500 RPD free-tier lite cascade — never use gemini-helium or gemini-4-hydrogen here.
GUIDE_EXTRACTOR_MODELS: tuple[str, ...] = tuple(
    m.strip() for m in DEFAULT_GUIDE_EXTRACTOR_MODELS.split(",") if m.strip()
)

_EXCLUDED_MODEL_TOKENS = ("tts", "audio", "image", "live", "transcribe", "embedding")


def _is_allowed_lite_model(model_name: str) -> bool:
    """Allow only text-generation gemini-*flash-lite* models."""
    lower = model_name.strip().lower()
    if not lower.startswith("gemini-") or "flash-lite" not in lower:
        return False
    return not any(tok in lower for tok in _EXCLUDED_MODEL_TOKENS)

_SYSTEM_PROMPT = (
    "Extract a structured Engelberg-Titlis ski condition outcome from this engelberg.guide field report. "
    "Base every field strictly on the provided article text; use null when a field is not stated or unclear. "
    "First decide if this is an actual Engelberg-Titlis ski field report: "
    "set is_titlis_ski_report=false (with a short skip_reason and rating=null) if the article is a "
    "pre-storm weather outlook/forecast without actual skiing observations, a pure avalanche bulletin summary, "
    "non-skiing (e.g., ice climbing), or exclusively about another area (e.g., Bannalp, Engstlensee, Brunni-only, Uri) "
    "without Engelberg-Titlis ski observations. "
    "Otherwise set is_titlis_ski_report=true and populate rating, wind_hold, visibility, snow_quality, "
    "observed_new_snow_cm, and note (<= 200 chars) strictly from the text. "
    "Rating rubric: 'epic' = deep fresh powder & great freeriding; 'good' = enjoyable snow/conditions; "
    "'ok' = mixed or serviceable; 'poor' = crusty, thin, heavy, or high wind/bad visibility; "
    "'skip' = closures, dangerous conditions, or unskiable."
)


class _GuideOutcomePayload(BaseModel):
    is_titlis_ski_report: bool
    skip_reason: Optional[str] = None
    rating: Optional[Literal["epic", "good", "ok", "poor", "skip"]] = None
    wind_hold: Optional[bool] = None
    visibility: Optional[Literal["bluebird", "variable", "whiteout"]] = None
    snow_quality: Optional[Literal["powder", "packed", "heavy", "crust"]] = None
    observed_new_snow_cm: Optional[float] = None
    note: Optional[str] = None


def extract_guide_outcome(
    report: GuideFieldReport,
    api_key: str,
    now_zurich: Optional[datetime] = None,
    timeout_s: float = 20.0,
    models: tuple[str, ...] = GUIDE_EXTRACTOR_MODELS,
) -> tuple[Optional[GuideOutcomeRecord], list[str]]:
    """Extract a GuideOutcomeRecord from a GuideFieldReport using lite Gemini models only."""
    warnings: list[str] = []
    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        return None, ["guide outcome extraction skipped: GEMINI_API_KEY not set"]

    # Hard guard: never consume flagship, full-flash, pro, or non-text model quotas.
    seen: set[str] = set()
    allowed_models: list[str] = []
    for m in models:
        cleaned = m.strip()
        if cleaned and cleaned not in seen and _is_allowed_lite_model(cleaned):
            seen.add(cleaned)
            allowed_models.append(cleaned)
    if not allowed_models:
        return None, ["guide outcome extraction skipped: no allowed lite models configured"]

    collected_at = (now_zurich or datetime.now(ZURICH)).isoformat()
    user_prompt = (
        f"Report Date: {report.report_date.isoformat()}\n"
        f"Title: {report.title}\n"
        f"URL: {report.url}\n\n"
        f"Article Excerpt:\n{report.excerpt}"
    )

    client = genai.Client(
        api_key=cleaned_key,
        http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
    )

    for model_name in allowed_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=_GuideOutcomePayload,
                    max_output_tokens=500,
                ),
            )
            payload = _GuideOutcomePayload.model_validate_json(response.text)
            if not payload.is_titlis_ski_report or payload.rating is None:
                return None, warnings
            note = payload.note[:200] if payload.note else None
            served_model = getattr(response, "model_version", None) or model_name
            record = GuideOutcomeRecord(
                outcome_date=report.report_date,
                collected_at=collected_at,
                source_name=report.source_name or "engelberg.guide",
                article_title=report.title,
                article_url=report.url,
                rating=payload.rating,
                wind_hold=payload.wind_hold,
                visibility=payload.visibility,
                snow_quality=payload.snow_quality,
                observed_new_snow_cm=payload.observed_new_snow_cm,
                note=note,
                extractor_model=served_model,
            )
            return record, warnings
        except Exception as exc:
            warnings.append(f"guide outcome extractor {model_name} failed ({type(exc).__name__}: {exc})")

    return None, warnings
