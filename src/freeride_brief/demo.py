"""Offline-ready executive demo runner and dashboard generator.

Demonstrates production AI engineering & enablement patterns (deterministic
guardrails, model routing & FinOps, closed-loop evals, and flow-of-work UX)
using real production code paths with zero external API dependencies.
"""

from __future__ import annotations

import argparse
import html
import json
import webbrowser
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from freeride_brief.config import (
    DEFAULT_GUIDE_EXTRACTOR_MODELS,
    Settings,
    get_settings,
)
from freeride_brief.discord_notifier import _enforce_embed_budget
from freeride_brief.models import (
    AnalyticsSummary,
    FreerideSnapshot,
    PTODay,
    StormConfidence,
    StrategicVerdict,
    SurfacePhysicsSummary,
    TacticalVerdict,
)
from freeride_brief.synthesizer import (
    _apply_strategic_pto_gate,
    _apply_tactical_crust_guard,
    _apply_tactical_slf_preview_guard,
)

ZURICH = ZoneInfo("Europe/Zurich")
PUBLIC_SHOWCASE_URL = "https://flx-xlf.github.io/FreerideDecisionEngine-Demo/"


@dataclass
class DemoProofBundle:
    generated_at_iso: str
    pto_before_verdict: str
    pto_after_verdict: str
    pto_guardrail_note: str
    slf_guard_injected: bool
    slf_guard_note: str
    crust_guard_injected: bool
    crust_guard_note: str
    embed_before_chars: int
    embed_after_chars: int
    embed_budget_chars: int
    synthesis_cascade: list[str]
    extractor_cascade: list[str]
    latest_run: dict[str, Any]
    replay_rows: list[dict[str, Any]]
    has_tactical_preview: bool
    has_strategic_preview: bool
    has_strategic_chart: bool


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _extract_latest_run(out_dir: Path) -> dict[str, Any]:
    data = _load_json_safe(out_dir / "history_record.json")
    if not data:
        return {
            "available": False,
            "source": "bundled sample",
            "mode": "tactical",
            "verdict": "MARGINAL",
            "model": "gemini-4-hydrogen",
            "prompt_tokens": 6664,
            "output_tokens": 685,
            "thoughts_tokens": 2224,
            "total_tokens": 9573,
            "estimated_cost_usd": 0.03181,
            "estimated_cost_chf": 0.02800,
            "generated_at": "bundled sample",
        }
    usage = data.get("usage") or {}
    verdict = data.get("verdict") or {}
    return {
        "available": True,
        "source": "local out/",
        "mode": data.get("mode", "tactical"),
        "verdict": verdict.get("verdict", "N/A"),
        "headline": verdict.get("headline", ""),
        "model": usage.get("model", "N/A"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "thoughts_tokens": usage.get("thoughts_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "estimated_cost_usd": usage.get("estimated_cost_usd", 0.0),
        "estimated_cost_chf": usage.get("estimated_cost_chf", 0.0),
        "generated_at": data.get("generated_at", "N/A"),
    }


def _extract_replay_rows(out_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for filename, label in (
        ("replay_winter_2026.json", "Winter 2026 (Jan–Mar)"),
        ("replay_icon_feb2026.json", "ICON Feb 2026"),
    ):
        data = _load_json_safe(out_dir / filename)
        if not data:
            continue
        scores = data.get("scores") or {}
        for model_name, leads in scores.items():
            if not isinstance(leads, dict):
                continue
            for lead_key, vals in leads.items():
                if not isinstance(vals, dict):
                    continue
                stand = vals.get("stand_snow") or {}
                mae = stand.get("mae")
                if mae is None:
                    continue
                wind_rate = vals.get("wind_hold_match_rate")
                stab_rate = vals.get("deterministic_verdict_stability")
                rows.append(
                    {
                        "dataset": label,
                        "model": model_name,
                        "lead": lead_key,
                        "mae_cm": float(mae),
                        "bias_cm": float(stand["bias"]) if stand.get("bias") is not None else None,
                        "wind_match_pct": float(wind_rate) * 100.0 if wind_rate is not None else None,
                        "verdict_stability_pct": float(stab_rate) * 100.0 if stab_rate is not None else None,
                        "is_sample": False,
                    }
                )
    if not rows:
        rows = [
            {
                "dataset": "Baseline sample",
                "model": "gfs_seamless",
                "lead": "lead_1d",
                "mae_cm": 0.70,
                "bias_cm": 0.12,
                "wind_match_pct": 93.3,
                "verdict_stability_pct": 96.7,
                "is_sample": True,
            },
            {
                "dataset": "Baseline sample",
                "model": "icon_seamless",
                "lead": "lead_1d",
                "mae_cm": 1.77,
                "bias_cm": 0.86,
                "wind_match_pct": 92.9,
                "verdict_stability_pct": 100.0,
                "is_sample": True,
            },
        ]
    return rows


def run_demo_proofs(
    out_dir: Path = Path("out"),
    settings: Settings | None = None,
) -> DemoProofBundle:
    """Execute live deterministic guardrails and gather real telemetry/eval artifacts."""
    cfg = settings or get_settings()
    now = datetime.now(ZURICH)

    # Proof 1: Real _apply_strategic_pto_gate() downgrading optimistic LLM BOOK PTO -> WATCH
    storm_snapshot = FreerideSnapshot(
        mode="strategic",
        generated_at=now,
        target_date=now.date(),
        analytics=AnalyticsSummary(
            storm_confidence=StormConfidence(
                h72_p25_cm=4.0,
                h72_p50_cm=18.5,
                h72_p75_cm=41.0,
                h144_p50_cm=26.0,
                prob_72h_ge_15cm=52.0,
                storm_signal="SIGNIFICANT",
                confidence_tier="LOW",
            )
        ),
    )
    optimistic_verdict = StrategicVerdict(
        verdict="BOOK PTO",
        headline="Major mid-week storm cycle building above 2000m.",
        executive_summary=[
            "ECMWF signals 35 cm over 72h, but ensemble spread remains wide (P25=4 cm vs P75=41 cm)."
        ],
        alpspass_recommendation="Engelberg leads regional totals.",
        best_pto_days=[
            PTODay(
                date=date.today().isoformat(),
                confidence="Low",
                rationale="Potential storm clearing window.",
            )
        ],
    )
    pto_before = optimistic_verdict.verdict
    gated_verdict = _apply_strategic_pto_gate(storm_snapshot, optimistic_verdict)
    assert isinstance(gated_verdict, StrategicVerdict)
    pto_after = gated_verdict.verdict
    pto_note = gated_verdict.executive_summary[-1]

    # Proof 2: Real _apply_tactical_slf_preview_guard() injecting provisional safety notice
    preview_snapshot = FreerideSnapshot(
        mode="tactical",
        generated_at=now,
        target_date=now.date(),
        is_evening_preview=True,
        analytics=AnalyticsSummary(slf_covers_target_date=False),
    )
    preview_verdict = TacticalVerdict(
        verdict="GO",
        headline="Cold overnight storm loading upper sectors.",
        executive_summary=["25 cm fresh snow expected at Stand (2428m)."],
        webcam_assessment="Next-day preview — verify webcams in the morning.",
        intraday_plan="Start at Jochpass; move to Laub if winds stay moderate.",
        terrain_and_touring_notes="Watch wind slabs on E/NE aspects.",
        alpspass_recommendation="Stay in Engelberg.",
    )
    guarded_preview = _apply_tactical_slf_preview_guard(preview_snapshot, preview_verdict)
    assert isinstance(guarded_preview, TacticalVerdict)
    slf_note = guarded_preview.executive_summary[0]
    slf_injected = "17:00" in slf_note

    # Proof 3: Real _apply_tactical_crust_guard() injecting overnight breakable-crust warning
    crust_snapshot = FreerideSnapshot(
        mode="tactical",
        generated_at=now,
        target_date=now.date(),
        is_evening_preview=False,
        analytics=AnalyticsSummary(
            surface_physics=SurfacePhysicsSummary(
                overnight_refreeze_flag="Refrozen Crust (Breakable Risk)",
                refreeze_detail="TIT2 2149m snow-surface min -6.0°C; prior-day thaw",
            )
        ),
    )
    crust_verdict = TacticalVerdict(
        verdict="GO",
        headline="Fresh snow above 2200m with clearing afternoon light.",
        executive_summary=["12 cm fresh snow at Stand (2428m) with improving afternoon visibility."],
        webcam_assessment="Upper ridge clear; valley fog below Trübsee.",
        intraday_plan="Start on upper sheltered sectors.",
        terrain_and_touring_notes="Check wind-loaded E/NE slopes.",
        alpspass_recommendation="Stay in Engelberg.",
    )
    guarded_crust = _apply_tactical_crust_guard(crust_snapshot, crust_verdict)
    assert isinstance(guarded_crust, TacticalVerdict)
    crust_note = guarded_crust.executive_summary[0]
    crust_injected = "Overnight crust risk" in crust_note

    # Proof 4: Real _enforce_embed_budget() enforcing Discord 5800-char mobile budget
    oversized_embed = {
        "title": "Engelberg Tactical Brief — GO",
        "description": "Verbose LLM output " + ("detail " * 220),
        "fields": [
            {"name": "Terrain & Aspect Notes", "value": "Wind-loaded slopes. " * 140, "inline": False},
            {"name": "AlpsPass Recommendation", "value": "Regional delta notes. " * 120, "inline": False},
            {"name": "Conditions", "value": "Band telemetry. " * 100, "inline": False},
        ],
    }
    before_chars = len(json.dumps(oversized_embed, ensure_ascii=False))
    _enforce_embed_budget(oversized_embed, max_chars=5800)
    after_chars = len(json.dumps(oversized_embed, ensure_ascii=False))

    extractor_cascade = [
        m.strip()
        for m in (cfg.guide_extractor_models or DEFAULT_GUIDE_EXTRACTOR_MODELS).split(",")
        if m.strip()
    ]

    return DemoProofBundle(
        generated_at_iso=now.strftime("%Y-%m-%d %H:%M %Z"),
        pto_before_verdict=pto_before,
        pto_after_verdict=pto_after,
        pto_guardrail_note=pto_note,
        slf_guard_injected=slf_injected,
        slf_guard_note=slf_note,
        crust_guard_injected=crust_injected,
        crust_guard_note=crust_note,
        embed_before_chars=before_chars,
        embed_after_chars=after_chars,
        embed_budget_chars=5800,
        synthesis_cascade=cfg.get_model_cascade(),
        extractor_cascade=extractor_cascade,
        latest_run=_extract_latest_run(out_dir),
        replay_rows=_extract_replay_rows(out_dir),
        has_tactical_preview=(out_dir / "preview_tactical.html").exists(),
        has_strategic_preview=(out_dir / "preview_strategic.html").exists(),
        has_strategic_chart=(out_dir / "strategic_outlook.png").exists(),
    )


def render_demo_dashboard(bundle: DemoProofBundle) -> str:
    """Render a self-contained, executive-ready HTML showcase dashboard."""
    esc = html.escape
    latest = bundle.latest_run

    cascade_pills = "".join(
        f'<span class="pill{" pill-primary" if idx == 0 else ""}">{idx + 1}. {esc(m)}</span>'
        for idx, m in enumerate(bundle.synthesis_cascade)
    )
    extractor_pills = "".join(
        f'<span class="pill">{esc(m)}</span>' for m in bundle.extractor_cascade
    )

    if bundle.replay_rows:
        replay_trs = "".join(
            f"""
            <tr>
              <td>{esc(str(r["dataset"]))}</td>
              <td><code>{esc(str(r["model"]))}</code></td>
              <td>{esc(str(r["lead"]))}</td>
              <td><strong>{r["mae_cm"]:.2f} cm</strong></td>
              <td>{f'{r["bias_cm"]:+.2f} cm' if r["bias_cm"] is not None else '—'}</td>
              <td>{f'{r["wind_match_pct"]:.1f}%' if r["wind_match_pct"] is not None else '—'}</td>
              <td>{f'{r["verdict_stability_pct"]:.1f}%' if r["verdict_stability_pct"] is not None else '—'}</td>
            </tr>
            """
            for r in bundle.replay_rows
        )
    else:
        replay_trs = '<tr><td colspan="7" class="muted">No local replay JSON files found in <code>out/</code>.</td></tr>'

    preview_links = []
    if bundle.has_tactical_preview:
        preview_links.append('<a class="btn btn-primary" href="preview_tactical.html" target="_blank">Open Tactical Brief HTML</a>')
    if bundle.has_strategic_preview:
        preview_links.append('<a class="btn btn-secondary" href="preview_strategic.html" target="_blank">Open Strategic Planner HTML</a>')
    preview_links.append(f'<a class="btn btn-ghost" href="{esc(PUBLIC_SHOWCASE_URL)}" target="_blank">Interactive Showcase &amp; Scorecard ↗</a>')
    preview_buttons_html = "\n".join(preview_links)

    latest_sample_note = "" if latest.get("available") else ' <span class="muted">(bundled sample)</span>'
    replay_is_sample = any(r.get("is_sample") for r in bundle.replay_rows)
    replay_subtitle_suffix = " (bundled baseline sample)" if replay_is_sample else " (from <code>out/replay_*.json</code>)"

    chart_html = (
        '<div class="chart-wrap"><img src="strategic_outlook.png" alt="14-Day Strategic Ensemble Outlook Chart" /></div>'
        if bundle.has_strategic_chart
        else '<p class="muted">Run strategic dry-run to generate <code>out/strategic_outlook.png</code>.</p>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>FreerideDecisionEngine — Offline Guardrail &amp; Architecture Proof</title>
<style>
  :root {{
    --bg: #f6f7f9;
    --surface: #ffffff;
    --ink: #111827;
    --muted: #4b5563;
    --border: #e5e7eb;
    --accent: #F20587;
    --accent-soft: #fdf2f8;
    --ok: #047857;
    --ok-soft: #ecfdf5;
    --warn: #b45309;
    --warn-soft: #fffbeb;
    --code-bg: #f3f4f6;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.5;
  }}
  .hero {{
    background: #111827;
    color: #ffffff;
    padding: 36px 24px 32px;
    border-bottom: 4px solid var(--accent);
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  .eyebrow {{
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #f9a8d4;
    margin-bottom: 8px;
  }}
  h1 {{ margin: 0 0 10px; font-size: 30px; line-height: 1.2; }}
  .subtitle {{ margin: 0; color: #d1d5db; max-width: 780px; font-size: 15px; }}
  .hero-meta {{
    margin-top: 18px;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 12px;
    color: #e5e7eb;
  }}
  .hero-chip {{
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.16);
    padding: 5px 10px;
    border-radius: 999px;
  }}
  main {{ padding: 28px 24px 56px; }}
  .grid-4 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 16px;
    margin-bottom: 24px;
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 18px;
    margin-bottom: 24px;
  }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
  }}
  .card h2 {{
    margin: 0 0 8px;
    font-size: 17px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .card h3 {{ margin: 0 0 6px; font-size: 14px; color: var(--ink); }}
  .muted {{ color: var(--muted); font-size: 13px; }}
  .kpi-num {{ font-size: 26px; font-weight: 800; color: var(--ink); margin: 4px 0; }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .badge-red {{ background: var(--accent-soft); color: var(--accent); }}
  .badge-warn {{ background: var(--warn-soft); color: var(--warn); }}
  .badge-ok {{ background: var(--ok-soft); color: var(--ok); }}
  .proof-box {{
    background: #f9fafb;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    margin-top: 10px;
    font-size: 13px;
  }}
  .arrow-row {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
    flex-wrap: wrap;
  }}
  .pill {{
    display: inline-block;
    background: var(--code-bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 9px;
    font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    margin: 3px 4px 3px 0;
  }}
  .pill-primary {{
    background: #111827;
    color: #ffffff;
    border-color: #111827;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    margin-top: 10px;
  }}
  th, td {{
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
  }}
  th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); background: #f9fafb; }}
  code {{
    background: var(--code-bg);
    padding: 2px 5px;
    border-radius: 4px;
    font-size: 12px;
  }}
  .btn-row {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; }}
  .btn {{
    display: inline-block;
    text-decoration: none;
    padding: 9px 14px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
  }}
  .btn-primary {{ background: var(--accent); color: #ffffff; }}
  .btn-secondary {{ background: #111827; color: #ffffff; }}
  .btn-ghost {{ background: #f3f4f6; color: var(--ink); border: 1px solid var(--border); }}
  .chart-wrap img {{
    width: 100%;
    height: auto;
    border-radius: 8px;
    border: 1px solid var(--border);
    margin-top: 10px;
  }}
  .pipeline {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-top: 12px;
  }}
  .stage {{
    background: #f9fafb;
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 8px;
    padding: 10px 12px;
    flex: 1 1 160px;
    font-size: 12px;
  }}
  .stage strong {{ display: block; font-size: 13px; margin-bottom: 2px; }}
  footer {{
    text-align: center;
    font-size: 12px;
    color: var(--muted);
    padding: 12px 0 28px;
  }}
</style>
</head>
<body>
<header class="hero">
  <div class="wrap">
    <div class="eyebrow">AI Enablement Architecture Showcase · Offline Live Proof</div>
    <h1>Engelberg Freeride Decision Engine</h1>
    <p class="subtitle">
      A production hybrid-AI intelligence pipeline combining 8+ real-time telemetry &amp; webcam feeds,
      deterministic physics &amp; safety guardrails, multimodal Gemini structured synthesis, and closed-loop
      backtesting — delivered directly in the user's flow of work.
    </p>
    <div class="hero-meta">
      <span class="hero-chip">Generated: {esc(bundle.generated_at_iso)}</span>
      <span class="hero-chip">180+ Automated Tests</span>
      <span class="hero-chip">Zero-API Offline Proof Mode</span>
      <span class="hero-chip">Discord Slash Commands + HTML + PNG Charts</span>
    </div>
  </div>
</header>

<main class="wrap">
  <section class="card" style="margin-bottom: 24px;">
    <h2>Enterprise AI Architecture Pattern</h2>
    <p class="muted" style="margin:0;">
      Instead of a brittle prompt wrapper, deterministic code handles math, physics, safety invariants, and UX budgets — while multimodal LLMs handle visual inspection and executive synthesis.
    </p>
    <div class="pipeline">
      <div class="stage"><strong>1. Multi-Source Ingestion</strong>8+ live APIs &amp; webcams (Open-Meteo, MeteoSwiss, SLF, IMIS, Titlis/Brunni, Guide)</div>
      <div class="stage"><strong>2. Deterministic Analytics</strong>Altitude bands, snow/crust physics, wind-hold tiers, ensemble spread, &gt;2h staleness guards</div>
      <div class="stage"><strong>3. Multimodal LLM Synthesis</strong>Gemini structured JSON (Pydantic) + webcam vision + 5-tier model cascade</div>
      <div class="stage"><strong>4. Post-LLM Safety Gates</strong><code>_apply_strategic_pto_gate()</code>, SLF preview guard, <code>_apply_tactical_crust_guard()</code>, 5800-char embed budget</div>
      <div class="stage"><strong>5. Flow-of-Work &amp; Evals</strong>Cloudflare Worker <code>/brief</code>, <code>/outcome</code> HITL, <code>/scorecard</code>, Brier &amp; MAE backtests</div>
    </div>
  </section>

  <section class="grid-4">
    <div class="card">
      <span class="badge badge-red">Responsible AI</span>
      <div class="kpi-num">{esc(bundle.pto_before_verdict)} &rarr; {esc(bundle.pto_after_verdict)}</div>
      <div class="muted">Deterministic post-LLM guardrail caught low-confidence storm recommendation live.</div>
    </div>
    <div class="card">
      <span class="badge badge-ok">UX Compliance</span>
      <div class="kpi-num">{bundle.embed_before_chars:,} &rarr; {bundle.embed_after_chars:,}</div>
      <div class="muted">Chars auto-trimmed to stay under Discord's {bundle.embed_budget_chars:,}-char mobile budget.</div>
    </div>
    <div class="card">
      <span class="badge badge-warn">AI FinOps</span>
      <div class="kpi-num">${latest["estimated_cost_usd"]:.4f} / run</div>
      <div class="muted">Latest run: <code>{esc(str(latest["model"]))}</code> ({latest["total_tokens"]:,} tokens · CHF {latest["estimated_cost_chf"]:.4f}).</div>
    </div>
    <div class="card">
      <span class="badge badge-ok">Closed-Loop Eval</span>
      <div class="kpi-num">3 Ground Truths</div>
      <div class="muted">Automated weather/IMIS + user <code>/outcome</code> HITL + pro guide reports scored daily.</div>
    </div>
  </section>

  <section class="grid-2">
    <div class="card">
      <h2>Live Guardrail Proofs (Executed Just Now)</h2>
      <p class="muted">Real production functions invoked during this demo run:</p>

      <div class="proof-box">
        <h3>1. Strategic PTO Confidence Gate (<code>_apply_strategic_pto_gate</code>)</h3>
        <div class="arrow-row">
          <span class="badge badge-red">LLM Proposed: {esc(bundle.pto_before_verdict)}</span>
          <span>&rarr;</span>
          <span class="badge badge-warn">Guardrail Enforced: {esc(bundle.pto_after_verdict)}</span>
        </div>
        <div class="muted">{esc(bundle.pto_guardrail_note)}</div>
      </div>

      <div class="proof-box">
        <h3>2. Pre-17:00 Avalanche Bulletin Guard (<code>_apply_tactical_slf_preview_guard</code>)</h3>
        <div class="arrow-row">
          <span class="badge badge-ok">Injected: {"YES" if bundle.slf_guard_injected else "NO"}</span>
        </div>
        <div class="muted">{esc(bundle.slf_guard_note)}</div>
      </div>

      <div class="proof-box">
        <h3>3. Mobile Channel Budget Guard (<code>_enforce_embed_budget</code>)</h3>
        <div class="muted">
          Input payload: <strong>{bundle.embed_before_chars:,} chars</strong> &rarr;
          Enforced output: <strong>{bundle.embed_after_chars:,} chars</strong> (limit {bundle.embed_budget_chars:,}).
          Preserves verdict &amp; safety fields while trimming verbose secondary notes.
        </div>
      </div>

      <div class="proof-box">
        <h3>4. Overnight Breakable-Crust Guard (<code>_apply_tactical_crust_guard</code>)</h3>
        <div class="arrow-row">
          <span class="badge badge-ok">Injected: {"YES" if bundle.crust_guard_injected else "NO"}</span>
        </div>
        <div class="muted">{esc(bundle.crust_guard_note)}</div>
      </div>
    </div>

    <div class="card">
      <h2>Model Routing, Resilience &amp; FinOps</h2>
      <p class="muted">Right-sized model tiering prevents quota outages and controls unit economics:</p>

      <div class="proof-box">
        <h3>Primary Synthesis Cascade (Multimodal + Reasoning)</h3>
        <div>{cascade_pills}</div>
        <div class="muted" style="margin-top:6px;">
          Plus dynamic <code>gemini-*flash*</code> discovery &amp; deterministic fallback verdict if all endpoints fail.
        </div>
      </div>

      <div class="proof-box">
        <h3>Lite Extraction Cascade (<code>engelberg.guide</code> Ground Truth)</h3>
        <div>{extractor_pills}</div>
        <div class="muted" style="margin-top:6px;">
          Cheap, fast models handle structured field-report extraction; thinking models are reserved for synthesis.
        </div>
      </div>

      <div class="proof-box">
        <h3>Latest Captured Run Telemetry{latest_sample_note}</h3>
        <div class="muted">
          Mode: <strong>{esc(str(latest["mode"]).upper())}</strong> ·
          Verdict: <strong>{esc(str(latest["verdict"]))}</strong> ·
          Model: <code>{esc(str(latest["model"]))}</code><br />
          Tokens: {latest["total_tokens"]:,} total (in={latest["prompt_tokens"]:,}, out={latest["output_tokens"]:,}, thoughts={latest["thoughts_tokens"]:,}) ·
          Est. Cost: <strong>${latest["estimated_cost_usd"]:.5f}</strong> (CHF {latest["estimated_cost_chf"]:.5f})
        </div>
      </div>
    </div>
  </section>

  <section class="grid-2">
    <div class="card">
      <h2>Historical Replay &amp; Evaluation Metrics</h2>
      <p class="muted">Empirical accuracy across lead times{replay_subtitle_suffix}:</p>
      <table>
        <thead>
          <tr>
            <th>Dataset</th>
            <th>Model</th>
            <th>Lead</th>
            <th>Stand MAE</th>
            <th>Bias</th>
            <th>Wind Match</th>
            <th>Verdict Stability</th>
          </tr>
        </thead>
        <tbody>
          {replay_trs}
        </tbody>
      </table>
    </div>

    <div class="card">
      <h2>Real Rendered Artifacts (Flow-of-Work Outputs)</h2>
      <p class="muted">Inspect actual generated briefings &amp; ensemble charts from this workspace:</p>
      <div class="btn-row">
        {preview_buttons_html}
      </div>
      {chart_html}
    </div>
  </section>
</main>

<footer>
  FreerideDecisionEngine · schema/f Open-Source Showcase · Zero external API calls
</footer>
</body>
</html>
"""


def _print_cli_summary(bundle: DemoProofBundle, dashboard_path: Path) -> None:
    latest = bundle.latest_run
    print("=" * 72)
    print("  ENGELBERG FREERIDE DECISION ENGINE — AI ENABLEMENT LIVE DEMO PROOF")
    print("=" * 72)
    print(f"Timestamp: {bundle.generated_at_iso}")
    print()
    print("[1] RESPONSIBLE AI — DETERMINISTIC POST-LLM GUARDRAILS")
    print(f"    • Strategic PTO Gate : LLM proposed '{bundle.pto_before_verdict}' -> Downgraded to '{bundle.pto_after_verdict}'")
    print(f"      Reason             : {bundle.pto_guardrail_note}")
    print(f"    • SLF Preview Guard  : Injected={bundle.slf_guard_injected}")
    print(f"      Notice             : {bundle.slf_guard_note}")
    print(f"    • Crust Risk Guard   : Injected={bundle.crust_guard_injected}")
    print(f"      Notice             : {bundle.crust_guard_note}")
    print()
    print("[2] FLOW-OF-WORK UX — MOBILE EMBED BUDGET ENFORCEMENT")
    print(f"    • Discord Payload    : {bundle.embed_before_chars:,} chars -> {bundle.embed_after_chars:,} chars (limit {bundle.embed_budget_chars:,})")
    print()
    print("[3] RESILIENCE & FINOPS — MODEL CASCADE & UNIT ECONOMICS")
    print(f"    • Synthesis Cascade  : {' -> '.join(bundle.synthesis_cascade)}")
    print(f"    • Lite Extractor     : {' -> '.join(bundle.extractor_cascade)}")
    print(
        f"    • Latest Run Cost    : ${latest['estimated_cost_usd']:.5f} / CHF {latest['estimated_cost_chf']:.5f} "
        f"({latest['total_tokens']:,} tokens on {latest['model']})"
    )
    print()
    print("[4] CLOSED-LOOP EVALS — HISTORICAL REPLAY SNAPSHOT")
    if bundle.replay_rows:
        for row in bundle.replay_rows[:6]:
            stab = f"{row['verdict_stability_pct']:.1f}%" if row["verdict_stability_pct"] is not None else "N/A"
            print(
                f"    • {row['model']:13s} {row['lead']:7s} | MAE {row['mae_cm']:.2f} cm | Verdict stability {stab}"
            )
    else:
        print("    • (No local replay JSON files in out/)")
    print()
    print(f"Executive Demo Dashboard written to: {dashboard_path}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the offline AI Enablement demo proofs and generate out/demo_dashboard.html"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("out"),
        help="Output directory containing previews/replays and where demo_dashboard.html is written.",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the generated demo_dashboard.html in the default browser.",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = run_demo_proofs(out_dir=out_dir)
    dashboard_html = render_demo_dashboard(bundle)
    dashboard_path = out_dir / "demo_dashboard.html"
    dashboard_path.write_text(dashboard_html, encoding="utf-8")

    _print_cli_summary(bundle, dashboard_path)

    if args.open:
        webbrowser.open(dashboard_path.resolve().as_uri())


if __name__ == "__main__":
    main()
