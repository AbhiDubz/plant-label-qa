"""Shared Matplotlib style and figure helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots (validated as a set of three for colour-blind safety).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
# One-hue ramp for ordered values (light -> dark).
BLUE_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e4e4e4"

RULE_STYLE = {"nearest": {"color": BLUE, "marker": "o", "label": "nearest tag"},
              "prototype": {"color": ORANGE, "marker": "s", "label": "class average"}}
# Colour = how the next plant is chosen; line style = whether every other tag is a crop.
_DASH = (0, (2, 1.5))
ARM_STYLE = {
    "hybrid": {"color": BLUE, "marker": "o", "linestyle": "-",
               "label": "a crop, then the least-sure plant"},
    "random_balanced": {"color": ORANGE, "marker": "s", "linestyle": "-",
                        "label": "a crop, then a random weed"},
    "suggested": {"color": BLUE, "marker": "o", "linestyle": _DASH,
                  "label": "least-sure plant every time"},
    "random": {"color": ORANGE, "marker": "s", "linestyle": _DASH,
               "label": "random plant every time"},
}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 10,
        "text.color": TEXT, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "lines.linewidth": 2.0, "lines.markersize": 6,
        "legend.frameon": False, "legend.fontsize": 9, "figure.dpi": 110, "savefig.dpi": 200,
    })


def band_line(ax, x, mean, lo, hi, color, marker, label, linestyle="-"):
    """A line with its 95% interval as a light band."""
    ax.fill_between(x, lo, hi, color=color, alpha=0.16, linewidth=0)
    hollow = linestyle != "-"
    ax.plot(x, mean, color=color, marker=marker, label=label, linestyle=linestyle,
            markerfacecolor="white" if hollow else color,
            markeredgecolor=color if hollow else "white", markeredgewidth=1.2 if hollow else 1.0)


def percent_axis(ax, axis: str = "y") -> None:
    from matplotlib.ticker import PercentFormatter
    getattr(ax, f"{axis}axis").set_major_formatter(PercentFormatter(1.0, decimals=0))


def header(fig, title: str, subtitle: str, legend_from=None) -> None:
    """Title, a grey subtitle line, and (optionally) one legend for the whole figure."""
    fig.text(0.01, 0.995, title, ha="left", va="top", fontsize=12.5, fontweight="bold", color=TEXT)
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.36 / h, subtitle, ha="left", va="top", fontsize=9.5, color=TEXT_2)
    used = 0.62
    if legend_from is not None:
        handles, labels = legend_from.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 1 - 0.56 / h),
                   ncols=len(labels), columnspacing=1.6, handlelength=2.4)
        used = 0.95
    fig.tight_layout(rect=(0, 0, 1, 1 - used / h))


def zero_based(axes_row, pad: float = 1.06) -> None:
    """Start a shared y axis at zero and fit the tallest series in the row."""
    top = max(ax.dataLim.y1 for ax in axes_row)
    axes_row[0].set_ylim(0, top * pad)


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
