# Governance & Safety Controls

Concise specification of the code-enforced safety, authentication, input-hygiene, and licensing controls in `FreerideDecisionEngine-Demo`.

---

## 1. Decision-Safety & Hallucination Controls

| Risk Surface | Deterministic Control | Code Location | Verification |
|---|---|---|---|
| Optimistic PTO call on weak ensemble confidence | `_apply_strategic_pto_gate()` downgrades `BOOK PTO → WATCH` when confidence is `LOW` | `src/freeride_brief/synthesizer.py` | `tests/test_demo.py`, `tests/test_strategic_upgrade.py` |
| Provisional pre-17:00 SLF bulletin on evening previews | `_apply_tactical_slf_preview_guard()` prepends provisional-bulletin warning | `src/freeride_brief/synthesizer.py` | `tests/test_demo.py`, `tests/test_phase_aware_day_d.py` |
| Omitted overnight breakable-crust hazard | `_apply_tactical_crust_guard()` injects crust warning when physics flags it | `src/freeride_brief/synthesizer.py` | `tests/test_demo.py` |
| Live alpine wind-hold spikes exceeding forecast | `live_wind_warning` + `_apply_tactical_live_wind_guard()` surface live Titlis gust override | `src/freeride_brief/analytics.py`, `src/freeride_brief/synthesizer.py`, `src/freeride_brief/discord_notifier.py` | `tests/test_analytics.py`, `tests/test_synthesizer.py` |
| Over-budget Discord payload truncation failure | `_enforce_embed_budget(..., max_chars=5800)` trims fields safely before POST | `src/freeride_brief/discord_notifier.py` | `tests/test_demo.py`, `tests/test_discord.py` |

---

## 2. Edge Trigger & Secret Hygiene

The Cloudflare Worker router (`discord_trigger/src/index.js`) enforces strict edge security with **zero third-party runtime dependencies**:

- **Signature verification:** `verifyDiscordSignature()` validates every incoming POST request with Web Crypto `Ed25519` (`X-Signature-Ed25519`, `X-Signature-Timestamp`, `DISCORD_PUBLIC_KEY`).
- **Single-user / explicit allowlist:** `isAuthorizedUser()` restricts `/brief`, `/outcome`, and `/scorecard` to IDs listed in `DISCORD_ALLOWED_USER_ID`.
- **Secret isolation:** `DISCORD_PUBLIC_KEY`, `DISCORD_ALLOWED_USER_ID`, and `GITHUB_PAT` are supplied exclusively via Cloudflare Worker secrets and GitHub Actions secrets — never committed to the repository.

---

## 3. Untrusted Input & Third-Party Resilience

- **Bounded HTTP retries:** `src/freeride_brief/fetchers/_http.py:get_with_retry()` applies bounded backoff across timeouts, disconnects, and transient `429`/`5xx` responses while failing fast on non-transient `4xx` errors.
- **Field-report sanitization:** Scraped external report text in `src/freeride_brief/fetchers/guide_report.py` is defensively stripped and bounded before display in `discord_notifier.py`.
- **Strict schema parsing:** All upstream telemetry and LLM outputs are validated through Pydantic models (`src/freeride_brief/models.py`).
- **Graceful degradation:** Optional feeds (webcams, Brunni live ops, local field reports) degrade cleanly to `None` on failure or staleness rather than aborting the brief.

---

## 4. Data Licensing & Public/Private Firewall

- **Open-data attribution:** Brief footers attribute the WSL Institute for Snow and Avalanche Research SLF (`CC BY 4.0`), MeteoSwiss OGD, and Open-Meteo.
- **No third-party redistribution in `docs/`:** Third-party Roundshot webcam JPEGs and verbatim `engelberg.guide` excerpts are excluded from the public static showcase.
- **Public/private separation:** Private operational state (Discord webhooks, personal `/outcome` ski dates, active cron schedules, and `.env` credentials) stays strictly outside this public showcase repository.

---

## 5. Human-in-the-Loop Boundary

Automated briefs synthesize public telemetry strictly for decision support. Official SLF avalanche bulletins and on-mountain human judgment always take precedence over any automated verdict.
