# ADR-001: Deterministic Mountain Physics & Post-LLM Safety Guards Over End-to-End LLM Reasoning

- **Status:** Accepted
- **Scope:** `analytics.py`, `synthesizer.py`, `discord_notifier.py`, `backtest.py`, `replay.py`

---

## 1. Context

Alpine freeride go/no-go and PTO booking decisions are poorly suited to pure prompt-driven weather wrappers:

- **Arithmetic & elevation hallucinations:** LLMs frequently misread freezing-level crossovers, miscalculate snowfall totals across time zones, or confuse model timestamps when `past_days > 0`.
- **Over-optimistic verdicts under uncertainty:** When ensemble quantiles diverge (`LOW` confidence), prompt-only instructions still drift toward decisive `BOOK PTO` calls.
- **Uncalibrated multi-model spreads:** Raw weather feeds disagree sharply on alpine rain/snow lines and storm timing; prose synthesis cannot replace deterministic quantile and IQR checks.
- **Missed physical hazards:** Overnight refreeze crusts, sub-zero wind-scoured bands, and live alpine wind-hold spikes are easy to omit during free-form summarization.
- **Fragile mobile formatting under API congestion:** Discord enforces a strict `6000`-char embed ceiling; unconstrained LLM prose triggers silent truncation or HTTP `400` failures, especially on degraded fallback models.

---

## 2. Decision

Separate **quantitative physics and safety enforcement** from **natural-language synthesis**:

1. **Deterministic core before any LLM call (`analytics.py`):** Compute elevation-band visibility and surface ratings (`_compute_elevation_matrix`, `_assess_band_surface`), aspect solar/wind loading (`compute_aspect_matrix`), Föhn/Stau `ΔP` regimes (`compute_foehn_status`), ensemble confidence (`compute_storm_confidence`), and AlpsPass comparisons in Python before invoking Gemini.
2. **Scoped multimodal LLM synthesis (`synthesizer.py`):** Confine the Gemini free-tier model cascade to webcam interpretation and concise prose synthesis constrained by strict Pydantic output schemas (`TacticalVerdict`, `StrategicVerdict` in `models.py`).
3. **Hard post-LLM safety overrides and payload budgets (`synthesizer.py`, `discord_notifier.py`):** Run deterministic guard functions after every LLM call (`_apply_strategic_pto_gate`, `_apply_tactical_slf_preview_guard`, `_apply_tactical_live_wind_guard`, `_apply_tactical_crust_guard`) and enforce Discord's mobile budget in code (`_enforce_embed_budget(..., max_chars=5800)`).
4. **Zero-cost serverless execution:** Run scheduled and on-demand jobs via GitHub Actions, route slash commands through a zero-dependency Cloudflare Worker (`discord_trigger/src/index.js`), and persist history on a dedicated Git `history` branch with no database.

---

## 3. Architecture Right-Sizing Matrix

| Dimension | Deterministic Core + Guardrailed LLM + Serverless Cron/Edge (Chosen) | End-to-End Agentic Weather Loop / Always-On Server (Rejected) |
|---|---|---|
| **Determinism & Safety** | Physics, verdict gates, and formatting budgets enforced in unit-tested Python | High variance; safety invariants depend on prompt compliance |
| **Unit Economics** | Free-tier Gemini cascade + zero-cost GitHub Actions / Cloudflare Workers | Continuous hosting, vector/DB spend, and higher token burn per loop |
| **Operational Footprint** | Stateless cron jobs + Git-backed JSON history; minimal maintenance | Container orchestration, monitoring, and persistent DB backups |
| **Offline Testability** | `181` fast offline `pytest` tests + `<1s` zero-API guardrail runner (`demo.py`) | Hard to mock multi-step tool loops deterministically |
| **Failure Predictability** | Bounded retries (`get_with_retry`), fallback verdicts, and explicit `None` degradation | Unbounded retries, cascading tool failures, or silent partial answers |

---

## 4. Measured Verification & Economics

- **Historical lead-time replay (`replay.py`):** Evaluated against Open-Meteo Previous-Runs archives (`lead-1d` vs. `lead-0d`):
  - `gfs_seamless`: `0.70 cm` MAE / `96.7%` lead-1d verdict stability.
  - `icon_seamless`: `1.77 cm` MAE / `100.0%` lead-1d verdict stability.
- **Per-run FinOps range (`synthesizer.py:_estimate_cost`):** Across the Gemini cascade, typical runs consume `~8k–10k` tokens — ranging from `~$0.0035` on fallback `flash-lite` tiers to `~$0.032` on primary thinking runs.
- **Offline verification:** `181` passing unit tests (`pytest -q`, 2 skipped) with zero network calls, plus the `<1s` zero-API guardrail proof runner (`PYTHONPATH=src python -m freeride_brief.demo`).

---

## 5. Lessons from Live Runs (Mock vs. Reality)

Four production edge cases discovered in live Engelberg runs were converted into permanent deterministic guards with regression tests:

1. **Overcast Whiteout Solar Leak (`analytics.py:compute_aspect_matrix`):** Raw Open-Meteo diffuse GTI produced `S · High sun` and unphysical `E · Mod PM` labels during `100%` cloud / `0h` sun whiteouts.
   - *Fix:* Gate solar load by Stand cloud cover (`>= 85%`) and sunshine duration (`< 1.0h`), and anchor East/West partial-sun timing physically (`E → Mod AM`, `W → Mod PM`).
2. **Sub-Zero High-Alpine Crust False Positive (`analytics.py:_assess_band_surface`):** Midnight freezing-level spikes from 36h earlier stamped sub-zero `3020 m` Titlis bands as `Crust`.
   - *Fix:* Restrict prior-day `prev_fzs` inspection to daytime hours (`08–17`) and require band air-temperature sanity (`> -1.5°C`).
3. **Cold-Day Trübsee Rain Artifacts (`analytics.py:_compute_daily_outlook`):** Coarse ECMWF grid precipitation flagged `r` rain risk at `1210 m`–`1534 m` freezing levels.
   - *Fix:* Gate `truebsee_rain_risk` with `fz_max >= 1650 m`.
4. **Post-LLM Safety & Coherence Overrides (`synthesizer.py`, `discord_notifier.py`):** Hard code guards override optimistic LLM outputs whenever required:
   - `_apply_strategic_pto_gate()` downgrades `BOOK PTO → WATCH` on `LOW` ensemble confidence.
   - `_apply_tactical_slf_preview_guard()` flags pre-17:00 provisional SLF bulletins on evening previews.
   - `_apply_tactical_crust_guard()` injects breakable overnight refreeze crust warnings if omitted.
   - `_enforce_embed_budget(..., max_chars=5800)` + Option C `NO-GO` compaction keep Discord embeds strictly within mobile and API limits.

---

## 6. Consequences & Revisit Triggers

- **Trade-off — threshold calibration:** Hard-coded physics thresholds in `analytics.py` (e.g., wind-hold tiers, freezing-level gates, crust cutoffs) require seasonal review using `backtest.py` once ~15–20 unique paired tactical days accumulate.
- **Trade-off — coupled schema updates:** Adding or changing a decision signal requires synchronized updates across Pydantic schemas (`models.py`), deterministic guards (`synthesizer.py`), and prompt instructions.
- **Revisit trigger:** If forecast volume grows beyond GitHub Actions free minutes or requires sub-minute real-time lift alerts, move ingestion/scheduling to a dedicated worker while keeping the deterministic physics and post-LLM guard layer intact.
