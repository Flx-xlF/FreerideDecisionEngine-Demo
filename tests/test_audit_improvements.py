"""Unit tests for tactical & strategic brief audit improvements."""

from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import respx

from freeride_brief.analytics import compute_analytics, compute_aspect_matrix
from freeride_brief.charts import render_strategic_chart
from freeride_brief.discord_notifier import _format_aspects_compact, _format_titlis_and_brunni_ops
from freeride_brief.fetchers.titlis_live import _fetch_roundshot_webcams
from freeride_brief.models import (
    AnalyticsSummary,
    DailyOutlookRow,
    EnsembleDay,
    FreerideSnapshot,
    HourlyForecast,
    LiftStatus,
    OpenMeteoPointForecast,
    SLFAvalancheBulletin,
    StormConfidence,
    TitlisLiveStatus,
)

ZURICH = ZoneInfo("Europe/Zurich")


@respx.mock
def test_fetch_roundshot_webcams_skips_stale_images():
    now = datetime(2026, 12, 19, 10, 0, tzinfo=ZURICH)
    # Minimal valid 1x1 JPEG bytes
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (10, 10), color=(200, 200, 200)).save(buf, format="JPEG")
    jpg_bytes = buf.getvalue()

    respx.get("https://titlis.roundshot.com/cams/167/quarter").mock(
        return_value=httpx.Response(
            200,
            content=jpg_bytes,
            request=httpx.Request(
                "GET",
                "https://storage2.roundshot.com/abc/2026-12-19/09-45-00/2026-12-19-09-45-00_quarter.jpg",
            ),
        )
    )
    respx.get("https://titlis.roundshot.com/cams/2065/quarter").mock(
        return_value=httpx.Response(
            302,
            headers={
                "Location": "https://storage4.roundshot.com/def/2026-12-19/06-00-00/2026-12-19-06-00-00_quarter.jpg"
            },
        )
    )
    respx.get(
        "https://storage4.roundshot.com/def/2026-12-19/06-00-00/2026-12-19-06-00-00_quarter.jpg"
    ).mock(return_value=httpx.Response(200, content=jpg_bytes))
    respx.get("https://titlis.roundshot.com/cams/2064/quarter").mock(
        return_value=httpx.Response(500)
    )

    warnings: list[str] = []
    with httpx.Client(follow_redirects=True) as client:
        cams = _fetch_roundshot_webcams(client, warnings, now_zurich=now)

    assert len(cams) == 1
    assert cams[0].name == "Titlis 3020m"
    assert any("stale" in w.lower() for w in warnings)


def test_format_aspects_compact_handles_7_and_8_aspects():
    assert _format_aspects_compact(["N", "NE", "E", "SE", "S", "SW", "W", "NW"]) == "All aspects"
    assert _format_aspects_compact(["N", "NE", "E", "SE", "SW", "W", "NW"]) == "All exc. S"
    assert _format_aspects_compact(["N", "NE"]) == "N/NE"


def test_aspect_matrix_activates_wind_transport_on_slf_wind_slab():
    times = [f"2026-12-19T{h:02d}:00" for h in range(24)]
    gti = {"time": times, "N": [50.0] * 24, "E": [100.0] * 24, "S": [400.0] * 24, "W": [200.0] * 24}
    stand_fc = OpenMeteoPointForecast(
        point_key="stand",
        name="Stand",
        elevation_m=2428,
        model="icon",
        hourly=HourlyForecast(time=times, temperature_2m=[-3.0] * 24, wind_speed_10m=[50.0] * 24),
    )
    conditions, wind_sum = compute_aspect_matrix(
        aspect_gti_hourly=gti,
        stand_fc=stand_fc,
        titlis_fc=None,
        dom_dir=200.0,
        max_gust=75.0,
        stand_snow_72h=10.0,
        seven_day_memory=None,
        fz_range=(1400.0, 1800.0),
        stand_snow_24h=0.5,
        slf_bulletin=SLFAvalancheBulletin(danger_rating=2, problems=["wind_slab"]),
    )
    assert wind_sum is not None
    assert wind_sum.transport_active is True
    by_asp = {c.aspect: c for c in conditions}
    assert by_asp["N"].wind_effect == "Lee-Loaded"
    assert by_asp["S"].wind_effect == "Scoured"


def test_strategic_chart_renders_with_ensemble_overlay_and_negative_fzlvl():
    snap = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 19, 10, 0, tzinfo=ZURICH),
        analytics=AnalyticsSummary(
            daily_outlook=[
                DailyOutlookRow(
                    date=f"2026-12-{19 + i:02d}",
                    snow_icon_cm=2.0 if i < 5 else None,
                    snow_ecmwf_cm=5.0,
                    snow_gfs_cm=10.0,
                    freezing_level_m=-200.0 if i == 3 else 1500.0,
                    sunshine_hours=4.0,
                    max_gust_kmh=30.0,
                )
                for i in range(5)
            ],
            storm_confidence=StormConfidence(
                days=[
                    EnsembleDay(date=f"2026-12-{19 + i:02d}", p25_cm=1.0, p50_cm=4.0, p75_cm=8.0, member_count=50)
                    for i in range(5)
                ]
            ),
        ),
    )
    png = render_strategic_chart(snap)
    assert png is not None and png.startswith(b"\x89PNG")


def test_ops_renders_clean_link_only_titlis_line():
    snap = FreerideSnapshot(
        mode="tactical",
        generated_at=datetime(2026, 12, 19, 10, 0, tzinfo=ZURICH),
        titlis_live=TitlisLiveStatus(
            live_ticker="Next decision at 10:00.",
            lifts=[
                LiftStatus(name="Jochpass", status="Open", is_critical=True),
                LiftStatus(name="Laubersgrat", status="Preparation", is_critical=True),
                LiftStatus(name="Rotair", status="Closed", is_critical=True),
            ],
        ),
    )
    ops = _format_titlis_and_brunni_ops(snap)
    assert ops is None
