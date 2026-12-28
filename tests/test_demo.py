"""Tests for the offline AI Enablement demo runner and dashboard generator."""

from pathlib import Path

from freeride_brief.demo import render_demo_dashboard, run_demo_proofs


def test_run_demo_proofs_enforces_real_guardrails(tmp_path: Path) -> None:
    bundle = run_demo_proofs(out_dir=tmp_path)

    assert bundle.pto_before_verdict == "BOOK PTO"
    assert bundle.pto_after_verdict == "WATCH"
    assert "LOW" in bundle.pto_guardrail_note

    assert bundle.slf_guard_injected is True
    assert "17:00" in bundle.slf_guard_note

    assert bundle.crust_guard_injected is True
    assert "Overnight crust risk" in bundle.crust_guard_note
    assert "Breakable Risk" in bundle.crust_guard_note

    assert bundle.latest_run["total_tokens"] > 0
    assert bundle.latest_run["available"] is False
    assert len(bundle.replay_rows) >= 1
    assert bundle.replay_rows[0]["is_sample"] is True

    assert bundle.embed_before_chars > 5800
    assert bundle.embed_after_chars <= 5800
    assert len(bundle.synthesis_cascade) >= 1
    assert len(bundle.extractor_cascade) >= 1


def test_render_demo_dashboard_produces_valid_html(tmp_path: Path) -> None:
    (tmp_path / "replay_icon_feb2026.json").write_text(
        '{"scores": {"icon_seamless": {"lead_1d": {"stand_snow": {"mae": 1.77, "bias": 0.86}, '
        '"wind_hold_match_rate": 0.929, "deterministic_verdict_stability": 1.0}}}}',
        encoding="utf-8",
    )
    bundle = run_demo_proofs(out_dir=tmp_path)
    assert len(bundle.replay_rows) == 1
    assert bundle.replay_rows[0]["verdict_stability_pct"] == 100.0
    assert bundle.replay_rows[0]["is_sample"] is False

    html_out = render_demo_dashboard(bundle)

    assert "<!DOCTYPE html>" in html_out
    assert "Engelberg Freeride Decision Engine" in html_out
    assert "BOOK PTO" in html_out
    assert "WATCH" in html_out
    assert "_apply_strategic_pto_gate" in html_out
    assert "_apply_tactical_crust_guard" in html_out
    assert "_enforce_embed_budget" in html_out
    assert "181 Automated Tests" not in html_out
    assert "engelberg-freeride-brief" not in html_out
    assert "icon_seamless" in html_out
    assert "100.0%" in html_out
