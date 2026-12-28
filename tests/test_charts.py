from __future__ import annotations

from datetime import datetime

from freeride_brief.charts import render_strategic_chart
from freeride_brief.models import (
    AnalyticsSummary,
    DailyOutlookRow,
    FreerideSnapshot,
)


def _make_strategic_snapshot(rows: list[DailyOutlookRow]) -> FreerideSnapshot:
    return FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 16, 7, 0),
        analytics=AnalyticsSummary(daily_outlook=rows),
    )


def test_render_strategic_chart_returns_png_bytes():
    rows = [
        DailyOutlookRow(
            date="2026-12-16",
            snow_icon_cm=0,
            snow_ecmwf_cm=0,
            snow_gfs_cm=0,
            freezing_level_m=1569,
            max_gust_kmh=26,
        ),
        DailyOutlookRow(
            date="2026-12-20",
            snow_icon_cm=0,
            snow_ecmwf_cm=4,
            snow_gfs_cm=28,
            freezing_level_m=None,
            max_gust_kmh=74,
        ),
    ]
    png = render_strategic_chart(_make_strategic_snapshot(rows))
    assert png is not None
    assert png.startswith(b"\x89PNG\r\n\x1a\n")


def test_render_strategic_chart_empty_returns_none():
    assert render_strategic_chart(_make_strategic_snapshot([])) is None


def test_render_strategic_chart_caps_outlier_and_labels_ensemble_horizon(monkeypatch):
    import matplotlib.pyplot as plt
    from freeride_brief.models import EnsembleDay, StormConfidence

    captured_axes = []
    orig_savefig = plt.Figure.savefig

    def _capture_savefig(self, *args, **kwargs):
        captured_axes.append(self.axes[0])
        return orig_savefig(self, *args, **kwargs)

    monkeypatch.setattr(plt.Figure, "savefig", _capture_savefig)

    rows = [
        DailyOutlookRow(
            date=f"2026-12-{16 + i:02d}",
            snow_icon_cm=10.0 if i < 7 else 2.0,
            snow_ecmwf_cm=18.0 if i == 3 else (59.0 if i == 10 else 4.0),
            snow_gfs_cm=12.0 if i < 7 else 3.0,
            freezing_level_m=1500.0,
            max_gust_kmh=30.0,
        )
        for i in range(14)
    ]
    snap = FreerideSnapshot(
        mode="strategic",
        generated_at=datetime(2026, 12, 16, 7, 0),
        analytics=AnalyticsSummary(
            daily_outlook=rows,
            storm_confidence=StormConfidence(
                days=[
                    EnsembleDay(
                        date=f"2026-12-{16 + i:02d}",
                        p25_cm=4.0,
                        p50_cm=8.0,
                        p75_cm=14.0,
                        member_count=50,
                    )
                    for i in range(10)
                ]
            ),
        ),
    )

    png = render_strategic_chart(snap)
    assert png is not None
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(captured_axes) == 1
    ax1 = captured_axes[0]
    _, y_top = ax1.get_ylim()
    assert y_top < 59.0
    texts = [t.get_text() for t in ax1.texts]
    assert "59cm↑" in texts
    legend_labels = [t.get_text() for t in ax1.get_legend().get_texts()]
    assert "Ens P50 (D1–10)" in legend_labels
