# ⛷️ FreerideDecisionEngine (Demo)

> Automated alpine weather, snowpack, and freeride decision pipeline for Engelberg-Titlis — combining deterministic mountain physics, guardrailed Gemini LLM synthesis, verdict-adaptive mobile Discord briefs, a zero-dependency Cloudflare Worker trigger, and closed-loop forecast backtesting.

[![Live Demo](https://img.shields.io/badge/Live_Demo-GitHub_Pages-F20587?style=flat-square&logo=github)](https://flx-xlf.github.io/FreerideDecisionEngine-Demo/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Pytest-181_Passing-10b981?style=flat-square&logo=pytest&logoColor=white)](tests/)
[![Edge](https://img.shields.io/badge/Edge-Cloudflare_Workers-F38020?style=flat-square&logo=cloudflare&logoColor=white)](discord_trigger/src/index.js)
[![Data](https://img.shields.io/badge/Open_Data-SLF_%C2%B7_MeteoSwiss_%C2%B7_Open--Meteo-18181B?style=flat-square)](src/freeride_brief/fetchers/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)](LICENSE)

---

## 🧭 Live Demo & Architecture Scope

Explore the hosted static showcase directly in your browser (desktop or mobile):
👉 **[https://flx-xlf.github.io/FreerideDecisionEngine-Demo/](https://flx-xlf.github.io/FreerideDecisionEngine-Demo/)**

In production, **FreerideDecisionEngine** runs headlessly via GitHub Actions + a Cloudflare Worker and delivers mobile-optimized embeds to Discord. Because GitHub Pages serves static assets without live API keys or cron runners, it is helpful to distinguish what runs purely client-side in the showcase vs. what requires self-hosting the included Python backend and Worker:

* **Pre-seeded Demo Scenarios (Static JSON + Authentic Chart PNG):**
  * 🔴 **Tactical AM Confirm · `NO-GO`:** High-wind North Stau storm (`97 km/h` live Titlis gusts), whiteout above `2200 m`, breakable overnight rain crust, verdict-adaptive compaction, and an AlpsPass wind-shelter pivot.
  * 🟢 **Tactical AM Confirm · `GO`:** Cold post-storm bluebird clearing showing the full uncompacted layout (`Aspect Matrix`, `AM vs. PM Window`, `Altitude Matrix`, live IMIS telemetry, and `Brunni Ops`).
  * 📅 **Strategic 14-Day · `BOOK PTO`:** High-confidence cold storm + clearing window with deterministic `PTO`/`Wknd`/`Holiday` tagging, 14-day monospace outlook, and an outlier-capped Matplotlib chart generated directly by `charts.py`.
  * 📊 **Backtest Scorecard:** Compact Option C verification summary (per-model MAE/bias, wind-hold accuracy, canonical 1×/day scoring, and `/outcome` calibration).
* **Works Static / on GitHub Pages (`docs/`):**
  * Toggling across all 4 scenarios, switching between the rendered **Discord Brief**, the underlying **Deterministic Physics JSON**, and the **Guardrails Fired** inspector, zooming the 14-day chart PNG, and testing `Mobile (390px)` vs. `Expanded` readability. *(Third-party Roundshot webcam JPEGs and verbatim local guide excerpts are intentionally omitted from the public static dataset.)*
* **Requires the Self-Hosted Pipeline (`src/` + `discord_trigger/` + GitHub Actions):**
  * Live ingestion from SLF, MeteoSwiss, Open-Meteo, Roundshot webcams, and resort status feeds; Gemini free-tier cascade synthesis; Discord webhook delivery and interactive `/brief`, `/outcome`, and `/scorecard` slash commands; automated daily outcome collection and historical replay scoring on a `history` branch.

---

## 🏗️ Architecture & Transferable AI Patterns

```mermaid
flowchart LR
  A["1. Ingestion<br/>SLF · MeteoSwiss · Open-Meteo · Webcams"] --> B["2. Deterministic Physics<br/>Altitude bands · Crust · Wind-holds"]
  B --> C["3. Multimodal Gemini Synthesis<br/>Pydantic JSON · 5-tier cascade"]
  C --> D["4. Post-LLM Safety Gates<br/>PTO Gate · SLF Preview · Crust Guard · 5800-Char Budget"]
  D --> E["5. Flow-of-Work Delivery<br/>Discord /brief · HTML · PNG Charts"]
  E --> F["6. Closed-Loop Evals<br/>/outcome HITL · Replay MAE · Brier"]
```

| Pillar | In This Repo | Enterprise Equivalent |
|---|---|---|
| **Hybrid Determinism + LLM** | `analytics.py` computes elevation bands, crust physics, and wind-holds before Gemini synthesizes the brief | Compute KPIs, risk scores, and business rules in deterministic code; use LLMs for synthesis and explanation |
| **Hard Code-Enforced Guardrails** | `_apply_strategic_pto_gate()`, `_apply_tactical_slf_preview_guard()`, `_apply_tactical_crust_guard()`, `_enforce_embed_budget()` | Enforce compliance, safety disclaimers, and UX budgets in post-LLM code — never rely on prompt politeness alone |
| **Model Routing & FinOps** | 5-tier synthesis cascade + lite extractor models + per-run token/cost tracking in `history_record.json` | Route simple extraction to fast/cheap tiers and reserve reasoning models for high-value synthesis with strict cost visibility |
| **Closed-Loop Evaluation & HITL** | Daily IMIS/Open-Meteo verification, `/outcome` human ratings, Brier scores, and historical lead-time replays | Pair automated telemetry ground truth with lightweight human-in-the-loop feedback before tuning prompts or thresholds |
| **Flow-of-Work Adoption** | Verdict-adaptive mobile Discord embeds, slash commands (`/brief`, `/outcome`, `/scorecard`), and outlier-capped charts | Meet users in their existing communication channels with concise, scannable outputs tailored to decision urgency |
| **Resilient Engineering Rigor** | Bounded HTTP retries, `>2h` staleness guards, graceful `None` degradation, and 181 offline pytest unit tests | Design every external dependency to degrade cleanly with automated offline tests covering failure modes |

### Architecture & Governance Docs
* **[ADR-001: Deterministic Physics & Post-LLM Guards](docs/adr-001-deterministic-physics-guards.md)** — Why core snowpack physics, verdict overrides, and mobile compaction live in deterministic Python rather than end-to-end LLM prompts, backed by live-run edge cases and replay metrics.
* **[Governance & Safety Controls](docs/governance.md)** — Code-enforced safety gates, Cloudflare Worker auth boundaries, untrusted-feed hygiene, and public/private data licensing controls.

---

## ✨ Current Capabilities

### 1. 📡 Multi-Source Alpine Telemetry & Resilient Ingestion
* **Resilient HTTP Layer (`fetchers/_http.py`):** Shared `get_with_retry()` wrapper with bounded backoff (`1.0s`, `2.5s`) across timeouts, server disconnects (`RemoteProtocolError`), and transient `429`/`5xx` errors while failing fast on non-transient `4xx` responses (`http_timeout_s = 25.0s`).
* **Swiss Official Open Data (`slf_avalanche.py`, `slf_imis.py`, `meteoswiss_ogd.py`):** Ingests the SLF CAAML GeoJSON avalanche bulletin (danger levels, sub-ratings, avalanche problems, aspect/elevation exposure), live SLF IMIS station telemetry (`TIT2` at `2149 m` snow depth, air temp, and snow-surface temperature `TSS`), and MeteoSwiss OGD live Titlis wind/temp, valley snow depth (`ENG 1036 m`), and Lugano–Altdorf Föhn/Stau pressure gradients.
* **Multi-Model & Ensemble Forecasts (`open_meteo.py`):** Pulls `ICON-CH1`, `ICON-CH2`, `ECMWF IFS`, `GFS`, 50-member `ECMWF Ensemble` quantiles/exceedance probabilities, 7-day rolling snow memory, 35° aspect solar irradiance (`GTI`), and regional AlpsPass comparisons (Jungfrau Ski Region, Adelboden-Lenk, Aletsch Arena).
* **Optional Resort & Field Context (`titlis_live.py`, `brunni_live.py`, `guide_report.py`):** Supports staleness-checked webcam snapshots (with `Connection: close` and decode-failure logging), Brunni lift/ops status, and local field-report extraction when self-hosted.

### 2. 🧪 Deterministic Mountain Physics & Crust Detection
All quantitative mountain assessments are computed deterministically in `analytics.py` **before** any LLM call:
* **Three-Band Elevation Matrix (`1800 / 2428 / 3020 m`):** Evaluates Trübsee, Stand, and Titlis separately for overnight/ski-day snow, freezing-level exposure, rain-line threat, and visibility (`Bluebird`, `Good Contrast`, `Flat Light`, `Whiteout / In Cloud`), guarding high-alpine sub-zero bands against midnight freezing-level artifacts.
* **Overnight Refreeze & Breakable-Crust Physics:** Combines IMIS `TIT2` overnight minimum snow-surface temperature, daytime solar surface melt (`daytime_tss_max_c`), prior-day alpine/mid-mountain thaw or rain signals, and 7-day fresh-snow depth to distinguish **Breakable Crust Risk**, **Mid-Mountain Refreeze Crust**, **Supportable Crust / Hardpack**, and **Cold Dry Overnight** — with stale-station guards on evening previews.
* **Overcast-Clamped Aspect Matrix (`2428 m · 35°`):** Maps cross-loading, lee-loading, scouring, and solar load across `N/E/S/W` aspects, clamping solar load to `Low` whenever Stand cloud cover is `>= 85%` or sunshine is `< 1.0h` and anchoring East/West partial-sun timing physically (`E → Mod AM`, `W → Mod PM`).
* **Föhn/Stau Regime & AlpsPass Pivot Logic:** Classifies South Föhn vs. North Stau from `ΔP` thresholds and flags calmer or snowier AlpsPass alternatives only when Engelberg faces wind-holds or trails by `>= 10 cm`.

### 3. 🛡️ Guardrailed LLM Synthesis & Deterministic Verdict Overrides
* **Strict Structured Output (`synthesizer.py`, `models.py`):** Enforces typed Pydantic schemas (`BriefVerdict`) across a resilient Gemini free-tier model cascade with fast-fail fallback on `503`/`429` congestion.
* **Post-LLM Safety & Physics Guards:** Deterministic code validates and overrides LLM output whenever needed — enforcing live-wind warnings on AM Confirm, prepending overnight crust warnings if omitted, capping Strategic summaries to 3 concise bullets, preventing contradictory `NO-GO` all-day ski itineraries, and keeping SLF danger ratings authoritative.
* **Plain-English Clarity:** Translates raw telemetry jargon (`TSS`, `LUG-ALT`, raw JSON keys) into direct operational language readable on a lift ride or commuter train.

### 4. 📱 Verdict-Adaptive Mobile Briefs & 14-Day Charting
* **Option C Tactical Compaction (`discord_notifier.py`):** Merges snow, surface, alpine gusts, and significant Föhn/Stau `ΔP` into a single `Conditions` field, keeps `SLF Danger` standalone, folds valley-exit coverage inline onto `Snow Base`, hides stale `Brunni Ops`, and automatically suppresses `Aspect Matrix` and non-improving `AM vs. PM` blocks on `NO-GO` days.
* **Deduplicated Strategic PTO Planning:** Applies deterministic `· PTO`, `· Holiday`, and `· Wknd` tags, deduplicates `Bluebird Candidates` against top PTO days, collapses degenerate snow ranges (`~4 cm`), and omits `AlpsPass 72h / 144h` when Engelberg already leads.
* **Outlier-Capped 14-Day Chart (`charts.py`):** Plots `ICON` / `ECMWF` / `GFS` bars, `Ens P50 (D1–10)` + `P25–P75` band, and dual-axis freezing level (`Trübsee 1800 m` & `Stand 2428 m` lines), automatically capping extreme Day 8–14 single-model spikes with inline `cm↑` annotations so Days 1–7 remain legible.

### 5. 📊 Closed-Loop Forecast Backtesting & Replay
* **Canonical Daily Verification (`backtest.py`):** Scores saved analyses against automated daily Open-Meteo + clamped SLF IMIS outcomes, manual Discord `/outcome` logs (rating, visibility, snow quality, wind-hold), and optional field reports — keeping 1 canonical brief per date (preferring Morning Confirm) while preserving separate AM vs. Evening Preview accuracy splits.
* **Probabilistic & Deterministic Metrics:** Tracks per-model `MAE` / `bias` / `RMSE`, wind-hold confusion accuracy, Trübsee rain-risk confusion matrix, 72h/144h ensemble IQR coverage (~50% target), and Brier scores (`>= 15 cm`, `>= 30 cm`).
* **Historical Lead-Time Replay (`replay.py`):** Evaluates Open-Meteo Previous-Runs archives (`lead-1/3/5` vs. `lead-0`) across custom date ranges before tuning any threshold in `analytics.py`.

### 6. ⚡ Zero-Cost Serverless Ops & Discord Trigger
* **Edge Slash-Command Router (`discord_trigger/src/index.js`):** Zero-runtime-dependency Cloudflare Worker verifying Ed25519 Discord signatures and routing `/brief` (GitHub Actions dispatch), `/outcome` (committing field ratings to the `history` branch), and `/scorecard` (rendering `reports/latest_backtest.md` cleanly as a Discord embed).

---

## 🛠️ Technology Stack

| Layer | Technology | Notes |
|---|---|---|
| **Core Engine** | Python 3.12 (`src/freeride_brief/`) | Typed pipeline with `Pydantic` models and `httpx` retry client |
| **Alpine Data** | SLF · MeteoSwiss OGD · Open-Meteo | Official Swiss avalanche/IMIS/weather open data + multi-model ensembles |
| **Charting** | [Matplotlib](https://matplotlib.org/) | Dark-mode 14-day dual-axis PNG charts with outlier clipping (`charts.py`) |
| **LLM Synthesis** | Google Gemini API (Free-Tier Cascade) | Strict JSON schema output with deterministic post-synthesis guards |
| **Edge Trigger** | [Cloudflare Workers](https://workers.cloudflare.com/) | Zero-dependency JS Worker (`discord_trigger/`) for `/brief`, `/outcome`, `/scorecard` |
| **Automation & History** | GitHub Actions + `history` branch | Zero-database JSON persistence for analyses, outcomes, and backtest reports |
| **Test Suite** | [pytest](https://docs.pytest.org/) | 181 unit tests covering fetchers, physics, guards, charts, Discord, and backtesting |
| **Demo Showcase** | Vanilla HTML/CSS/JS + [GitHub Pages](https://pages.github.com/) | Zero-build static viewer in `docs/` deployed via `.github/workflows/deploy-pages.yml` |

---

## 🚀 Local Development & Self-Hosting

### Offline Guardrail Proof CLI (Zero API Keys)

Execute all 4 real production guardrails (`_apply_strategic_pto_gate`, `_apply_tactical_slf_preview_guard`, `_apply_tactical_crust_guard`, `_enforce_embed_budget`) in `<1s` and write a self-contained dashboard to `out/demo_dashboard.html`:

```bash
PYTHONPATH=src .venv/bin/python -m freeride_brief.demo --open
```

### Static Demo Viewer Only (Zero Dependencies)

```bash
# 1. Clone the repository
git clone https://github.com/Flx-xlF/FreerideDecisionEngine-Demo.git
cd FreerideDecisionEngine-Demo

# 2. Serve the static showcase locally (http://127.0.0.1:8000)
python3 -m http.server 8000 --directory docs
```

### Full Pipeline (Python Backend + Optional Discord Worker)

1. **Create an isolated virtual environment and install dependencies:**
   ```bash
   python3.12 -m venv .venv
   .venv/bin/python -m pip install --upgrade pip
   .venv/bin/pip install -r requirements.txt
   cp .env.example .env
   ```
2. **Run the full test suite (181 tests, zero network calls):**
   ```bash
   .venv/bin/pytest -v
   ```
3. **Run local dry-runs (writes HTML/JSON previews to `out/` without posting to Discord):**
   ```bash
   # Requires GEMINI_API_KEY in .env
   PYTHONPATH=src .venv/bin/python -m freeride_brief.main --mode tactical --dry-run
   PYTHONPATH=src .venv/bin/python -m freeride_brief.main --mode strategic --dry-run
   ```
4. **Run backtest collection, scoring, or historical replay:**
   ```bash
   PYTHONPATH=src .venv/bin/python -m freeride_brief.backtest collect --date yesterday --history-dir ./history_data
   PYTHONPATH=src .venv/bin/python -m freeride_brief.backtest score --history-dir ./history_data
   PYTHONPATH=src .venv/bin/python -m freeride_brief.replay --start 2026-01-01 --end 2026-01-31
   ```
5. **Optional Discord Trigger Worker:** See [`discord_trigger/README.md`](discord_trigger/README.md) for Cloudflare Worker secrets (`DISCORD_PUBLIC_KEY`, `DISCORD_ALLOWED_USER_ID`, `GITHUB_PAT`), slash-command registration, and deployment.

---

## 📄 License & Attribution

Distributed under the **MIT License** — see [LICENSE](LICENSE).

* **Avalanche & IMIS Telemetry:** WSL Institute for Snow and Avalanche Research SLF ([www.slf.ch](https://www.slf.ch), CC BY 4.0)
* **Weather & Station Data:** MeteoSwiss OGD · Open-Meteo

Built with care (and a bit of madness) by [schema/f](https://github.com/Flx-xlF).
