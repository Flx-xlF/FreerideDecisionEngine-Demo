"""Jinja2 HTML/plain-text email renderer and SMTP_SSL sender."""

from email.message import EmailMessage
from pathlib import Path
import re
import smtplib
from typing import Union
from jinja2 import Environment, FileSystemLoader, select_autoescape

from freeride_brief.config import DEEP_DIVE_LINKS, WIND_HOLD_MODERATE_MAX_KMH, Settings
from freeride_brief.discord_notifier import _format_human_date, _format_slf_problem
from freeride_brief.models import (
    FreerideSnapshot,
    StrategicVerdict,
    TacticalVerdict,
    TokenUsage,
)

TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "templates"


def _tactical_phase_label(snapshot: FreerideSnapshot) -> str:
    if not snapshot.is_evening_preview:
        return "AM Confirm"
    if snapshot.analytics.slf_covers_target_date is False:
        return "Preview · Pre-17:00 SLF"
    if snapshot.generated_at.hour < 17:
        return "Next-Day Preview"
    return "Eve Preview"


def _fmt_day_filter(raw_date: str) -> str:
    label, _ = _format_human_date(raw_date)
    return label


def _extract_iso_date(raw_date: str) -> str:
    m = re.search(r"\d{4}-\d{2}-\d{2}", raw_date or "")
    return m.group(0) if m else ""


def build_subject(
    snapshot: FreerideSnapshot,
    verdict: Union[TacticalVerdict, StrategicVerdict],
) -> str:
    if snapshot.mode == "tactical":
        emoji = {"GO": "🟢", "MARGINAL": "🟡", "NO-GO": "🔴"}.get(verdict.verdict, "⚪")
        overnight = snapshot.analytics.truebsee_snow.overnight_cm
        slf = (
            f"SLF {snapshot.slf_bulletin.danger_rating}"
            if snapshot.slf_bulletin and snapshot.slf_bulletin.danger_rating
            else "SLF ?"
        )
        phase_lbl = _tactical_phase_label(snapshot)
        target_dt = snapshot.target_date or snapshot.generated_at.date()
        day_str = f"{target_dt.strftime('%a %b')} {target_dt.day}"
        return f"[{verdict.verdict} {emoji}] Engelberg {phase_lbl} ({day_str}) — +{overnight}cm overnight, {slf}"
    else:
        emoji = {"BOOK PTO": "❄️", "WATCH": "👀", "HOLD": "⏸️"}.get(verdict.verdict, "📅")
        top_raw = verdict.best_pto_days[0].date if getattr(verdict, "best_pto_days", None) else ""
        top = _fmt_day_filter(top_raw) if top_raw else "TBD"
        s144 = snapshot.analytics.stand_snow.h144_cm
        return f"[{verdict.verdict} {emoji}] Engelberg 14d — Top PTO: {top} (+{s144}cm/6d)"


def render_email_html(
    snapshot: FreerideSnapshot,
    verdict: Union[TacticalVerdict, StrategicVerdict],
    usage: TokenUsage,
) -> str:
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    env.filters["fmt_day"] = _fmt_day_filter
    env.filters["extract_iso"] = _extract_iso_date
    env.filters["fmt_slf_problem"] = _format_slf_problem

    template_name = (
        "email_tactical.html.j2"
        if snapshot.mode == "tactical"
        else "email_strategic.html.j2"
    )
    template = env.get_template(template_name)
    outlook_by_date = {r.date: r for r in snapshot.analytics.daily_outlook}
    tit2_station = next(
        (s for s in (snapshot.imis_stations or []) if s.station_code == "TIT2"),
        None,
    )
    target_dt = snapshot.target_date or snapshot.generated_at.date()
    target_day_str = f"{target_dt.strftime('%a %b')} {target_dt.day}"
    return template.render(
        snapshot=snapshot,
        verdict=verdict,
        usage=usage,
        deep_dive_links=DEEP_DIVE_LINKS,
        outlook_by_date=outlook_by_date,
        wind_hold_moderate_max_kmh=WIND_HOLD_MODERATE_MAX_KMH,
        tactical_phase_label=_tactical_phase_label(snapshot),
        target_day_str=target_day_str,
        tit2_station=tit2_station,
    )


def render_plain_text(
    snapshot: FreerideSnapshot,
    verdict: Union[TacticalVerdict, StrategicVerdict],
    usage: TokenUsage,
) -> str:
    lines = [
        f"ENGELBERG FREERIDE BRIEF ({snapshot.mode.upper()})",
        f"Verdict: {verdict.verdict} — {verdict.headline}",
        "",
        "Executive Summary:",
        *[f"- {b}" for b in verdict.executive_summary],
        "",
        *(
            [f"Terrain & Touring: {verdict.terrain_and_touring_notes}"]
            if getattr(verdict, "terrain_and_touring_notes", None)
            else []
        ),
        f"AlpsPass: {verdict.alpspass_recommendation}",
        "",
        f"Attribution: WSL Institute for Snow and Avalanche Research SLF (www.slf.ch) | MeteoSwiss / Open-Meteo",
        f"Model: {usage.model} | Tokens: {usage.total_tokens} | Est. Cost: ${usage.estimated_cost_usd:.4f} (CHF {usage.estimated_cost_chf:.4f})",
    ]
    return "\n".join(lines)


def send_email(
    subject: str,
    html_body: str,
    text_body: str,
    snapshot: FreerideSnapshot,
    settings: Settings,
) -> None:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = settings.email_from or settings.smtp_user
    msg["To"] = settings.email_to
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")

    if snapshot.mode == "tactical" and snapshot.titlis_live:
        html_part = msg.get_payload()[1]
        for cam in snapshot.titlis_live.webcams:
            if cam.image_bytes and cam.cid:
                html_part.add_related(
                    cam.image_bytes,
                    maintype="image",
                    subtype="jpeg",
                    cid=f"<{cam.cid}>",
                )

    with smtplib.SMTP_SSL(settings.smtp_host, settings.smtp_port) as server:
        server.login(settings.smtp_user, settings.smtp_password)
        server.send_message(msg)
