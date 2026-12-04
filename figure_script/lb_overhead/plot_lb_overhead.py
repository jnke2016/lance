#!/usr/bin/env python3
"""
Load-balancer / work-list overhead for PageRank (10% batch, 50 iters), in the
LANCE paper's figure style (DejaVu Sans bold, in-ticks, fonttype 42).

Two SEPARATE single-column figures, merged as subfigures in Overleaf:

  lb_ratio.pdf    : recurring load-balancing cost over a full PageRank run,
                    Hornet (BinarySearch re-run every iteration) relative to
                    LANCE (work list built once, reused). bar = lb_ms / index_ms.
  lance_overhead.pdf : LANCE's own work-list build as a share of its entire
                       PageRank run, index_ms / total_ms * 100%.

  python3 plot_lb_overhead.py   -> _tmp_plots/{lb_ratio,lance_overhead}.{pdf,png}
"""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = Path(__file__).resolve().parent
OUT  = HERE / "_tmp_plots"; OUT.mkdir(exist_ok=True)

FS_LABEL, FS_XTICK, FS_YTICK = 16, 12, 14
LANCE_RED = "#c1121f"
HORNET_C  = "#0077b6"

# label -> (Hornet lb_ms over 50 iters, LANCE index_ms, LANCE index_ms/total*100)
# pct=10, pr_max_iter=50. Hornet lb_ms = LBPROBE mean over windows; LANCE from
# figure6_MOLT_*_p10 logs (mean over windows). Canonical dataset labels.
DATA = [
    ("24-16", 103.63,  1.418, 0.288),
    ("25-16", 204.34,  2.973, 0.286),
    ("26-16", 382.65,  5.193, 0.260),
    ("27-16", 715.92, 10.016, 0.235),
    ("WG",      4.94,  0.153, 0.644),
    ("EO",     88.47,  3.674, 0.460),
    ("ST",    157.17,  2.387, 0.200),
    ("IT",    516.28,  7.305, 0.093),
]


def apply_style():
    plt.rc("font", family="DejaVu Sans", weight="bold")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["axes.labelweight"] = "bold"
    matplotlib.rcParams["axes.titleweight"] = "bold"
    matplotlib.rcParams["mathtext.default"] = "bf"
    plt.rcParams["axes.unicode_minus"] = False


def style_axes(ax, labels):
    ax.tick_params(which="both", direction="in")
    ax.tick_params(which="major", direction="in", length=10, width=1.2)
    ax.tick_params(which="minor", direction="in", length=6, width=1.0)
    ax.tick_params(axis="y", labelsize=FS_YTICK)
    for s in ax.spines.values():
        s.set_linewidth(1.2)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=FS_XTICK, fontweight="bold")
    ax.set_xlim(-0.6, len(labels) - 0.4)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", format=ext, dpi=150, bbox_inches="tight")
    plt.close(fig); print(f"wrote {OUT/stem}.{{pdf,png}}")


def plot_ratio():
    labels = [d[0] for d in DATA]
    ratio  = [d[1] / d[2] for d in DATA]
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    ax.bar(range(len(DATA)), ratio, color=HORNET_C, edgecolor="black",
           linewidth=1.0, width=0.7, zorder=3)
    ax.set_ylabel("Speedup", fontsize=FS_LABEL, fontweight="bold")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6, integer=True))
    ax.set_ylim(0, max(ratio) * 1.08)
    style_axes(ax, labels)
    fig.tight_layout()
    save(fig, "lb_ratio")


def plot_overhead():
    labels = [d[0] for d in DATA]
    pct    = [d[3] for d in DATA]
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    ax.bar(range(len(DATA)), pct, color=LANCE_RED, edgecolor="black",
           linewidth=1.0, width=0.7, zorder=3)
    ax.set_ylabel("Overhead Cost", fontsize=FS_LABEL, fontweight="bold")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6))
    ax.set_ylim(0, max(pct) * 1.08)
    style_axes(ax, labels)
    fig.tight_layout()
    save(fig, "lance_overhead")


if __name__ == "__main__":
    apply_style()
    plot_ratio()
    plot_overhead()
