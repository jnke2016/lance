#!/usr/bin/env python3
"""
Level-distribution heatmap for the routing-table ablation.

Reads the final-window PROFILE line of the default (32 B) scan logs and draws a
dataset x level-count heatmap, cell color on a log scale with the vertex count
annotated in each cell. A divider after level three marks the capacity of one
32 B routing table: everything to its right pointer-chases to a second table.

    python plot_level_heatmap.py   -> level_heatmap.{pdf,png}
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

HERE = Path(__file__).resolve().parent
SCAN = HERE.parent / "scan" / "scan_after_insertion" / "logs" / "row_slots_ablation" / "slots4"

DATASETS = [
    ("scale-25 R-MAT", SCAN / "slots4_scan_s25.log"),
    ("soc-twitter", SCAN / "slots4_scan_soc-twitter.log"),
]
TABLE_LEVELS = 3  # one 32 B routing table names three levels


def final_profile(path: Path) -> str:
    prof = [ln for ln in path.read_text(errors="replace").splitlines()
            if ln.startswith("PROFILE")]
    return prof[-1]


def level_counts(line: str) -> dict[int, int]:
    out: dict[int, int] = {}
    for lv, n in re.findall(r"lv(\d+)=(\d+)", line):
        lv, n = int(lv), int(n)
        if lv >= 1 and n > 0:
            out[lv] = n
    return out


def human(n: int) -> str:
    if n == 0:
        return ""
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.0f}K"
    return str(n)


def apply_style():
    plt.rc("font", family="DejaVu Sans", weight="bold")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.unicode_minus"] = False


def main():
    apply_style()
    data = {name: level_counts(final_profile(p)) for name, p in DATASETS}
    names = list(data)
    max_lv = max(lv for d in data.values() for lv in d)
    levels = list(range(1, max_lv + 1))

    M = np.array([[data[n].get(lv, 0) for lv in levels] for n in names],
                 dtype=float)
    masked = np.ma.masked_equal(M, 0)

    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad("#f2f2f2")
    im = ax.imshow(masked, aspect="auto", cmap=cmap,
                   norm=LogNorm(vmin=max(1, masked.min()), vmax=masked.max()))

    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels(levels, fontsize=12, fontweight="bold")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=12, fontweight="bold")
    ax.set_xlabel("Levels per vertex", fontsize=13, fontweight="bold")

    # annotate every cell with its count, text color by background luminance
    thresh = masked.max() ** 0.5
    for i in range(len(names)):
        for j in range(len(levels)):
            v = M[i, j]
            if v == 0:
                continue
            ax.text(j, i, human(int(v)), ha="center", va="center",
                    fontsize=10, fontweight="bold",
                    color="white" if v > thresh else "black")

    # divider: right of level 3 is the pointer-chase region
    ax.axvline(TABLE_LEVELS - 0.5, color="black", lw=2.0)
    ax.text(TABLE_LEVELS - 0.5, -0.62, "one table  |  pointer chase",
            ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(np.arange(-0.5, len(levels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)

    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label("Vertices (log)", fontsize=11, fontweight="bold")
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"level_heatmap.{ext}", dpi=150, bbox_inches="tight")
    print("wrote level_heatmap.{pdf,png}")


if __name__ == "__main__":
    main()
