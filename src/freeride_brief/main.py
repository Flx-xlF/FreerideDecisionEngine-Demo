"""CLI entrypoint for Engelberg Freeride Decision Engine."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from freeride_brief.analytics import compute_analytics
from freeride_brief.config import get_settings
from freeride_brief.discord_notifier import send_discord_brief
from freeride_brief.emailer import (
    build_subject,
    render_email_html,
    render_plain_text,
    send_email,
)
from freeride_brief.fetchers.meteoswiss_ogd import (
    fetch_foehn_stations,
    fetch_meteoswiss_station,
    fetch_meteoswiss_valley_snow,
)
from freeride_brief.fetchers.open_meteo import (
    fetch_all_open_meteo,
    fetch_aspect_gti,
    fetch_foehn_forecast,
    fetch_open_meteo_ensemble,
    fetch_stand_memory,
)
from freeride_brief.fetchers.slf_avalanche import fetch_slf_bulletin
from freeride_brief.fetchers.slf_imis import fetch_imis_stations
from freeride_brief.fetchers.brunni_live import fetch_brunni_live
from freeride_brief.fetchers.guide_report import fetch_guide_report
from freeride_brief.fetchers.titlis_live import fetch_titlis_live
from freeride_brief.history import (
    build_saved_analysis_record,
    save_analysis_record,
    write_json_atomic,
)
from freeride_brief.models import FreerideSnapshot
from freeride_brief.synthesizer import synthesize_brief


def resolve_tactical_target_date(choice: str, now_zurich: datetime) -> tuple[date, bool]:
    """Resolve the target ski date and whether this run is an evening preview."""
    if choice == "today":
        return now_zurich.date(), False
    if choice == "tomorrow":
        return now_zurich.date() + timedelta(days=1), True
    if choice == "auto":
        if now_zurich.hour >= 10:
            return now_zurich.date() + timedelta(days=1), True
        return now_zurich.date(), False
    raise ValueError(f"Invalid target_date choice: {choice}")


def run_pipeline(
    mode: str,
    dry_run: bool = False,
    target_date_choice: str = "auto",
    history_dir: Path | None = None,
) -> Path:
    settings = get_settings()
    now = datetime.now(ZoneInfo("Europe/Zurich"))
    target_date, is_evening_preview = (
        resolve_tactical_target_date(target_date_choice, now)
        if mode == "tactical"
        else (now.date(), False)
    )
    warnings: list[str] = []

    import httpx

    with httpx.Client(timeout=settings.http_timeout_s) as om_client:
        forecasts, om_warn = fetch_all_open_meteo(
            mode=mode, timeout_s=settings.http_timeout_s, client=om_client
        )
        warnings.extend(om_warn)

        stand_memory_hourly, mem_warn = fetch_stand_memory(
            timeout_s=settings.http_timeout_s, client=om_client
        )
        warnings.extend(mem_warn)

        foehn_forecast_hourly, ff_warn = fetch_foehn_forecast(
            forecast_days=2 if mode == "tactical" else 7,
            timeout_s=settings.http_timeout_s,
            client=om_client,
        )
        warnings.extend(ff_warn)

        aspect_gti_hourly = None
        ensemble_snowfall_hourly = None
        if mode == "tactical":
            aspect_gti_hourly, gti_warn = fetch_aspect_gti(
                timeout_s=settings.http_timeout_s, client=om_client
            )
            warnings.extend(gti_warn)
        else:
            ensemble_snowfall_hourly, ens_warn = fetch_open_meteo_ensemble(
                timeout_s=settings.http_timeout_s, client=om_client
            )
            warnings.extend(ens_warn)

    slf_bulletin = None
    meteoswiss_titlis = None
    valley_snow = None
    imis_stations = []
    titlis_live = None
    brunni_live = None
    guide_report = None

    with ThreadPoolExecutor(max_workers=6) as pool:
        foehn_fut = pool.submit(fetch_foehn_stations, timeout_s=settings.http_timeout_s)
        slf_fut = pool.submit(fetch_slf_bulletin, timeout_s=settings.http_timeout_s)
        eng_fut = pool.submit(fetch_meteoswiss_valley_snow, "eng", elevation_m=1036, timeout_s=settings.http_timeout_s)
        imis_fut = pool.submit(fetch_imis_stations, timeout_s=settings.http_timeout_s)
        gr_fut = pool.submit(fetch_guide_report, mode=mode, now_zurich=now, timeout_s=settings.http_timeout_s)

        if mode == "tactical":
            tit_fut = pool.submit(fetch_meteoswiss_station, "tit", "Titlis", timeout_s=settings.http_timeout_s)
            tl_fut = pool.submit(
                fetch_titlis_live,
                fetch_webcams=not is_evening_preview,
                timeout_s=settings.http_timeout_s,
            )
            bl_fut = pool.submit(fetch_brunni_live, timeout_s=settings.http_timeout_s)

            meteoswiss_titlis, ms_warn = tit_fut.result()
            warnings.extend(ms_warn)
            titlis_live, tl_warn = tl_fut.result()
            warnings.extend(tl_warn)
            brunni_live, bl_warn = bl_fut.result()
            warnings.extend(bl_warn)

        slf_bulletin, slf_warn = slf_fut.result()
        warnings.extend(slf_warn)
        valley_snow, eng_warn = eng_fut.result()
        warnings.extend(eng_warn)
        imis_stations, imis_warn = imis_fut.result()
        warnings.extend(imis_warn)
        guide_report, gr_warn = gr_fut.result()
        warnings.extend(gr_warn)

        meteoswiss_lugano, meteoswiss_north_foehn, foehn_ms_warn = foehn_fut.result()
        warnings.extend(foehn_ms_warn)

    for w in warnings:
        print(f"WARN: {w}")

    analytics = compute_analytics(
        mode=mode,
        forecasts=forecasts,
        now=now,
        target_date=target_date,
        is_evening_preview=is_evening_preview,
        meteoswiss_titlis=meteoswiss_titlis,
        imis_stations=imis_stations,
        ensemble_snowfall_hourly=ensemble_snowfall_hourly,
        stand_memory_hourly=stand_memory_hourly,
        aspect_gti_hourly=aspect_gti_hourly,
        foehn_forecast_hourly=foehn_forecast_hourly,
        meteoswiss_lugano=meteoswiss_lugano,
        meteoswiss_north_foehn=meteoswiss_north_foehn,
        slf_bulletin=slf_bulletin,
        titlis_live=titlis_live,
        brunni_live=brunni_live,
        valley_snow=valley_snow,
        guide_report=guide_report,
    )

    snapshot = FreerideSnapshot(
        mode=mode,  # type: ignore[arg-type]
        generated_at=now,
        target_date=target_date,
        is_evening_preview=is_evening_preview,
        forecasts=forecasts,
        meteoswiss_titlis=meteoswiss_titlis,
        meteoswiss_lugano=meteoswiss_lugano,
        meteoswiss_north_foehn=meteoswiss_north_foehn,
        valley_snow=valley_snow,
        slf_bulletin=slf_bulletin,
        imis_stations=imis_stations,
        titlis_live=titlis_live,
        brunni_live=brunni_live,
        guide_report=guide_report,
        ensemble_snowfall_hourly=ensemble_snowfall_hourly,
        stand_memory_hourly=stand_memory_hourly,
        aspect_gti_hourly=aspect_gti_hourly,
        foehn_forecast_hourly=foehn_forecast_hourly,
        analytics=analytics,
        warnings=warnings,
    )

    verdict, usage = synthesize_brief(snapshot, settings)
    print(
        f"[{mode.upper()}] Verdict: {verdict.verdict} | "
        f"Model: {usage.model} | Tokens: {usage.total_tokens} "
        f"(in={usage.prompt_tokens}, out={usage.output_tokens}) | "
        f"Est. Cost: ${usage.estimated_cost_usd:.5f} / CHF {usage.estimated_cost_chf:.5f}"
    )

    subject = build_subject(snapshot, verdict)
    html_body = render_email_html(snapshot, verdict, usage)
    text_body = render_plain_text(snapshot, verdict, usage)

    out_dir = Path("out")
    out_dir.mkdir(exist_ok=True)
    preview_path = out_dir / f"preview_{mode}.html"
    preview_path.write_text(html_body, encoding="utf-8")
    print(f"Preview written to {preview_path}")

    history_record = build_saved_analysis_record(snapshot, verdict, usage)
    history_out = out_dir / "history_record.json"
    write_json_atomic(history_out, history_record.model_dump(mode="json"))
    print(f"History record written to {history_out}")
    if history_dir is not None:
        saved_path = save_analysis_record(history_record, history_dir)
        print(f"History record saved to {saved_path}")

    if mode == "strategic":
        from freeride_brief.charts import render_strategic_chart

        chart_bytes = render_strategic_chart(snapshot)
        if chart_bytes:
            chart_path = out_dir / "strategic_outlook.png"
            chart_path.write_bytes(chart_bytes)
            print(f"Chart written to {chart_path}")

    if not dry_run:
        webhook_url = settings.get_discord_webhook_url(mode)
        if webhook_url:
            send_discord_brief(snapshot, verdict, usage, settings)
            print(f"Discord brief sent to webhook (mode={mode})")
        elif settings.smtp_user and settings.smtp_password and settings.email_to:
            send_email(subject, html_body, text_body, snapshot, settings)
            print(f"Email sent: {subject}")
        else:
            raise RuntimeError(
                "A Discord webhook URL (DISCORD_WEBHOOK_URL or mode-specific override) must be set to send briefing (or configure SMTP_USER, SMTP_PASSWORD, and EMAIL_TO)."
            )

    return preview_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Engelberg Freeride Decision Engine")
    parser.add_argument(
        "--mode",
        choices=["tactical", "strategic"],
        required=True,
        help="Operating mode: tactical (morning go/no-go) or strategic (3-14d storm planner)",
    )
    parser.add_argument(
        "--target-date",
        choices=["auto", "today", "tomorrow"],
        default="auto",
        help="Target ski day for tactical mode (auto = tomorrow after 10:00 CET)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Render HTML preview to out/preview_<mode>.html without sending email",
    )
    parser.add_argument(
        "--history-dir",
        type=Path,
        default=None,
        help="Optional directory (e.g. checked-out history branch) to persist structured analysis JSON",
    )
    args = parser.parse_args()
    run_pipeline(
        mode=args.mode,
        dry_run=args.dry_run,
        target_date_choice=args.target_date,
        history_dir=args.history_dir,
    )


if __name__ == "__main__":
    main()
