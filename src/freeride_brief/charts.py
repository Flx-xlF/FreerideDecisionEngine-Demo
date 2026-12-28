from __future__ import annotations

from datetime import datetime
import io
import logging

from freeride_brief.models import FreerideSnapshot

logger = logging.getLogger(__name__)

_BG_COLOR = "#2B2D31"
_GRID_COLOR = "#3F4147"
_TEXT_COLOR = "#E5E7EB"
_ICON_COLOR = "#38BDF8"
_ECMWF_COLOR = "#3B82F6"
_GFS_COLOR = "#A855F7"
_FZ_COLOR = "#F59E0B"


def render_strategic_chart(snapshot: FreerideSnapshot) -> bytes | None:
    """Render a dark-mode 14-day snowfall + freezing-level PNG chart for Discord."""
    rows = snapshot.analytics.daily_outlook[:14]
    if not rows:
        return None

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        dates = [datetime.strptime(r.date, "%Y-%m-%d").strftime("%a %m-%d") for r in rows]
        x = list(range(len(dates)))
        icon = [r.snow_icon_cm or 0.0 for r in rows]
        ecmwf = [r.snow_ecmwf_cm or 0.0 for r in rows]
        gfs = [r.snow_gfs_cm or 0.0 for r in rows]

        fig, ax1 = plt.subplots(figsize=(8.0, 4.6), dpi=150)
        fig.patch.set_facecolor(_BG_COLOR)
        ax1.set_facecolor(_BG_COLOR)

        width = 0.26
        b1 = ax1.bar([i - width for i in x], icon, width=width, color=_ICON_COLOR, label="ICON", zorder=3)
        b2 = ax1.bar(x, ecmwf, width=width, color=_ECMWF_COLOR, label="ECMWF", zorder=3)
        b3 = ax1.bar([i + width for i in x], gfs, width=width, color=_GFS_COLOR, label="GFS", zorder=3)

        ens_p50_line = None
        ens_band = None
        ens_x: list[int] = []
        p75_vals: list[float] = []
        sc = getattr(snapshot.analytics, "storm_confidence", None)
        if sc and getattr(sc, "days", None):
            ens_by_date = {d.date: d for d in sc.days}
            ens_x = [i for i, r in enumerate(rows) if r.date in ens_by_date]
            if ens_x:
                p25 = [ens_by_date[rows[i].date].p25_cm for i in ens_x]
                p50 = [ens_by_date[rows[i].date].p50_cm for i in ens_x]
                p75 = [ens_by_date[rows[i].date].p75_cm for i in ens_x]
                p75_vals = p75
                ens_label = f"Ens P50 (D1–{len(ens_x)})" if len(ens_x) < len(rows) else "Ens P50"
                ens_band = ax1.fill_between(
                    ens_x, p25, p75, color="#94A3B8", alpha=0.22, zorder=2, label="Ens P25–P75"
                )
                (ens_p50_line,) = ax1.plot(
                    ens_x, p50, color="#E2E8F0", linestyle="--", linewidth=1.3, label=ens_label, zorder=3
                )

        ax1.set_ylabel("Snowfall (cm)", color=_TEXT_COLOR, fontsize=9)
        ax1.tick_params(axis="y", colors=_TEXT_COLOR, labelsize=8)
        ax1.tick_params(axis="x", colors=_TEXT_COLOR, labelsize=8)
        ax1.set_xticks(x)
        ax1.set_xticklabels(dates, rotation=35, ha="right")
        ax1.grid(axis="y", color=_GRID_COLOR, linestyle="-", linewidth=0.6, zorder=0)

        d1_7_p75 = [val for idx_i, val in zip(ens_x, p75_vals) if idx_i < 7] if ens_p50_line is not None else []
        d1_7_peak = max(icon[:7] + ecmwf[:7] + gfs[:7] + d1_7_p75, default=0.0)
        all_peak = max(icon + ecmwf + gfs + p75_vals, default=0.0)
        if len(rows) > 7 and all_peak > 40.0 and all_peak > max(d1_7_peak, 10.0) * 1.8:
            y_top = max(d1_7_peak * 1.45, 35.0)
        else:
            y_top = max(all_peak * 1.25, 10.0)
        ax1.set_ylim(bottom=0, top=y_top)

        for i in x:
            for bar_x, val in ((i - width, icon[i]), (i, ecmwf[i]), (i + width, gfs[i])):
                if val > y_top:
                    ax1.text(
                        bar_x,
                        y_top * 0.97,
                        f"{val:.0f}cm↑",
                        color=_TEXT_COLOR,
                        fontsize=7,
                        fontweight="bold",
                        ha="center",
                        va="top",
                        zorder=5,
                        bbox={"facecolor": _BG_COLOR, "edgecolor": "none", "alpha": 0.78, "pad": 1.0},
                    )

        for spine in ax1.spines.values():
            spine.set_color(_GRID_COLOR)

        ax2 = ax1.twinx()
        fz_x = [i for i, r in enumerate(rows) if r.freezing_level_m is not None]
        fz_y = [max(0.0, r.freezing_level_m) for r in rows if r.freezing_level_m is not None]
        fz_line = None
        if fz_x:
            (fz_line,) = ax2.plot(
                fz_x,
                fz_y,
                color=_FZ_COLOR,
                marker="o",
                markersize=3.5,
                linewidth=1.8,
                label="FzLvl (m)",
                zorder=4,
            )

        ax2.axhline(1800, color="#9CA3AF", linestyle="--", linewidth=0.8, alpha=0.65, zorder=1)
        ax2.axhline(2428, color="#D1D5DB", linestyle="--", linewidth=0.8, alpha=0.65, zorder=1)
        ax2.text(len(dates) - 0.5, 1825, "Trübsee 1800m", color="#9CA3AF", fontsize=7, ha="right")
        ax2.text(len(dates) - 0.5, 2453, "Stand 2428m", color="#D1D5DB", fontsize=7, ha="right")

        ax2.set_ylabel("Freezing Level (m)", color=_FZ_COLOR, fontsize=9)
        ax2.tick_params(axis="y", colors=_FZ_COLOR, labelsize=8)
        max_fz = max(fz_y) if fz_y else 2800
        ax2.set_ylim(0, max(max_fz * 1.15, 2800))
        for spine in ax2.spines.values():
            spine.set_color(_GRID_COLOR)

        fig.suptitle(
            "Engelberg (Stand 2428m) — 14-Day Snow & Freezing Level",
            color=_TEXT_COLOR,
            fontsize=10.5,
            fontweight="bold",
            y=0.97,
        )

        handles = [b1, b2, b3]
        if ens_band is not None:
            handles.append(ens_band)
        if ens_p50_line is not None:
            handles.append(ens_p50_line)
        if fz_line is not None:
            handles.append(fz_line)
        labels = [h.get_label() for h in handles]
        ax1.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=3,
            frameon=True,
            facecolor=_BG_COLOR,
            edgecolor=_GRID_COLOR,
            labelcolor=_TEXT_COLOR,
            fontsize=8,
        )

        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, facecolor=_BG_COLOR)
        plt.close(fig)
        return buf.getvalue()
    except Exception as exc:
        logger.warning("Failed to render strategic chart: %s", exc)
        return None
