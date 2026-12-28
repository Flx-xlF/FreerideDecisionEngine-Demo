"""Unit tests for email rendering and subject generation."""

from datetime import datetime
from freeride_brief.emailer import build_subject, render_email_html, render_plain_text
from freeride_brief.models import (
    AnalyticsSummary,
    FreerideSnapshot,
    SLFAvalancheBulletin,
    SnowfallRollup,
    TacticalVerdict,
    TokenUsage,
)


def test_render_tactical_email():
    snapshot = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 16, 6, 15),
        slf_bulletin=SLFAvalancheBulletin(danger_rating=3, subdivision="minus"),
        analytics=AnalyticsSummary(
            truebsee_snow=SnowfallRollup(overnight_cm=22.0, h24_cm=25.0, h72_cm=40.0),
            stand_snow=SnowfallRollup(overnight_cm=28.0, h24_cm=30.0, h72_cm=50.0),
            max_gust_kmh=35.0,
            wind_hold_risk="Low",
        ),
    )
    verdict = TacticalVerdict(
        verdict="GO",
        headline="28cm dry powder overnight with light winds.",
        executive_summary=["Great powder on Laub.", "Rotair expected open."],
        webcam_assessment="Clear skies above 2000m.",
        terrain_and_touring_notes="Watch wind slabs on NE aspects.",
        alpspass_recommendation="Stay in Engelberg.",
    )
    usage = TokenUsage(model="gemini-4-hydrogen", total_tokens=1500, estimated_cost_usd=0.001, estimated_cost_chf=0.0009)

    subject = build_subject(snapshot, verdict)
    assert "GO" in subject
    assert "+22.0cm overnight" in subject

    html = render_email_html(snapshot, verdict, usage)
    assert "Engelberg Tactical · AM Confirm" in html
    assert "06:15" not in subject
    assert "www.slf.ch" in html

    text = render_plain_text(snapshot, verdict, usage)
    assert "GO" in text
    assert "www.slf.ch" in text
