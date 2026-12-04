#!/usr/bin/env python3
"""
Level-distribution histogram for the routing-table ablation.

Reads the final-window PROFILE line of the default (32 B) scan logs and plots,
per dataset, how many vertices span each number of levels. Levels beyond three
(the capacity of one 32 B routing table) are the only vertices that pointer-chase
to a second table; they are shaded to make that fraction visible.

    python3 plot_level_distribution.py
      -> level_distribution.{pdf,png}
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SCAN = HERE.parent / "scan" / "scan_after_insertion" / "logs" / "row_slots_ablation" / "slots4"

DATASETS = [
    ("scale-25 R-MAT", SCAN / "slots4_scan_s25.log"),
    ("soc-twitter", SCAN / "slots4_scan_soc-twitter.log"),
]
COLOR = {"scale-25 R-MAT": "#c1121f", "soc-twitter": "#0077b6"}
TABLE_LEVELS = 3  # one 32 B routing table names three levels


def final_profile(path: Path) -> str:
    prof = [ln for ln in path.read_text(errors="replace").splitlines()
            if ln.startswith("PROFILE")]
    return prof[-1]


def level_counts(line: str) -> dict[int, int]:
    """level -> vertex count, for levels >= 1 (drop lv0 empties)."""
    out: dict[int, int] = {}
    for lv, n in re.findall(r"lv(\d+)=(\d+)", line):
        lv, n = int(lv), int(n)
        if lv >= 1 and n > 0:
            out[lv] = n
    return out


def apply_style():
    plt.rc("font", family="DejaVu Sans", weight="bold")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["axes.labelweight"] = "bold"
    matplotlib.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.unicode_minus"] = False


def main():
    apply_style()
    data = {name: level_counts(final_profile(p)) for name, p in DATASETS}
    max_lv = max(lv for d in data.values() for lv in d)
    levels = np.arange(1, max_lv + 1)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    w = 0.4
    for i, (name, d) in enumerate(data.items()):
        counts = [d.get(lv, 0) for lv in levels]
        pos = levels + (i - 0.5) * w
        bars = ax.bar(pos, counts, width=w, color=COLOR[name], label=name,
                      edgecolor="black", linewidth=0.4)
        # hatch the levels that overflow one routing table (pointer chasing)
        for lv, b in zip(levels, bars):
            if lv > TABLE_LEVELS:
                b.set_hatch("///")

    ax.axvline(TABLE_LEVELS + 0.5, color="black", ls="--", lw=1.0)
    ax.text(TABLE_LEVELS + 0.6, ax.get_ylim()[1], " pointer chase",
            va="top", ha="left", fontsize=10, fontweight="bold")

    ax.set_yscale("log")
    ax.set_xticks(levels)
    ax.set_xlabel("Levels per vertex", fontsize=13, fontweight="bold")
    ax.set_ylabel("Vertices", fontsize=13, fontweight="bold")
    ax.tick_params(axis="both", labelsize=12)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")
    ax.legend(prop={"size": 11, "weight": "bold"}, frameon=False)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"level_distribution.{ext}", dpi=150,
                    bbox_inches="tight")
    print("wrote level_distribution.{pdf,png}")

    # summary: vertices with more than three levels
    for name, d in data.items():
        total_grown = sum(n for lv, n in d.items() if lv >= 2)
        beyond = sum(n for lv, n in d.items() if lv > TABLE_LEVELS)
        print(f"{name}: >3 levels = {beyond:,}  "
              f"({100 * beyond / sum(d.values()):.3f}% of non-empty, "
              f"{100 * beyond / total_grown:.2f}% of grown)")


if __name__ == "__main__":
    main()
