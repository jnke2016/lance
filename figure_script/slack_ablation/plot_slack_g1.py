#!/usr/bin/env python3
"""
Slack (load-factor) ablation Pareto figure at g=1 (matching Figure 16's adopted default).

Reads:
  delta=1/4  -> slack_ablation/div4_g1/
  delta=1/8  -> growth_ablation/g1/
  delta=1/16 -> slack_ablation/div16_g1/

Writes preview into _tmp_plots/slack_pareto_grid_g1.{pdf,png}.
"""
from __future__ import annotations
import re, statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = Path(__file__).resolve().parent
FIG  = HERE.parent
ROOT = {
    "insert": FIG / "Insertion/insertion_memory_and_runtime/logs",
    "scan":   FIG / "scan/scan_after_insertion/logs",
    "lookup": FIG / "lookup/lookup_after_insertion/logs",
}
OUT  = HERE / "_tmp_plots"; OUT.mkdir(exist_ok=True)

DIVS = [4, 8, 16]
DS = [("s25", "25-16"), ("soc-twitter", "ST")]

FS_LABEL, FS_TICK, FS_LEGEND, FS_TITLE = 15, 15, 14, 14
AXLAB = {
    "mem": "Bytes per Edge",
    "scan": "Scan Time (ms)",
    "insert": "Insertion Time (ms)",
    "lookup": "Lookup Time (ns/query)",
}
AXSCALE = {"mem": "linear", "scan": "linear", "insert": "linear", "lookup": "log"}
DELTAC = {4: "#fb8500", 8: "#c1121f", 16: "#0077b6"}
DSLS = {"s25": "-", "soc-twitter": (0, (5, 2))}
LINEC = "#6b6b6b"
PAIRS = [("mem", "insert"), ("mem", "lookup"), ("scan", "insert"), ("scan", "lookup")]


def apply_style():
    plt.rc("font", family="DejaVu Sans", weight="bold")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["axes.labelweight"] = "bold"
    matplotlib.rcParams["axes.titleweight"] = "bold"
    matplotlib.rcParams["mathtext.default"] = "bf"
    plt.rcParams["axes.unicode_minus"] = False


def _loc(div, op):
    if div == 8:
        return ROOT[op] / "growth_ablation" / "g1", "g1"
    tag = f"div{div}_g1"
    return ROOT[op] / "slack_ablation" / tag, tag


def kv(line):
    return dict(re.findall(r'(\w+)=(-?[\d.]+)', line))


def median(xs):
    xs = sorted(xs); n = len(xs)
    return None if n == 0 else (xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2]))


def insert_ms_and_mem(div, ds):
    d, stem = _loc(div, "insert")
    p = d / f"{stem}_insert_{ds}.log"
    reps, cur, warm, started = [], 0.0, True, False
    bpe = None
    for ln in p.read_text().splitlines():
        m = re.match(r'----- rep=(\d+)', ln)
        if m:
            if started and not warm: reps.append(cur)
            warm = (int(m.group(1)) == 0); cur = 0.0; started = True; continue
        if ln.startswith("STREAM") and not warm:
            e = kv(ln)
            cur += float(e.get("insert_ms", 0))
            bpe = float(e.get("total_B_per_edge", 0))
    if started and not warm: reps.append(cur)
    return min(reps), bpe


def scan_mem(div, ds):
    d, stem = _loc(div, "scan")
    p = d / f"{stem}_scan_{ds}.log"
    scans, bpe, fill = [], None, None
    for ln in p.read_text().splitlines():
        if ln.startswith("SCAN"): scans.append(float(kv(ln).get("scan_ms", 0)))
        if ln.startswith("PROFILE"):
            e = kv(ln); bpe = float(e.get("B_per_edge", 0)); fill = float(e.get("fill", 0))
    return min(scans), bpe, fill


def lookup_ns(div, ds):
    d, stem = _loc(div, "lookup")
    vals = []
    for dr in ("edge", "vertex"):
        p = d / f"{stem}_lookup_{ds}_{dr}_p50.log"
        if not p.exists(): continue
        perwin = {}
        for ln in p.read_text().splitlines():
            if not ln.startswith("LOOKUP"): continue
            e = kv(ln); w = int(float(e.get("w", -1))); ns = float(e.get("ns_per_query", 1e9))
            perwin[w] = min(perwin.get(w, 1e18), ns)
        m = median(list(perwin.values()))
        if m is not None: vals.append(m)
    return statistics.mean(vals) if vals else None


D = {}
for ds, _ in DS:
    D[ds] = {}
    for div in DIVS:
        sc, _prof_bpe, fill = scan_mem(div, ds)
        ins_ms, stream_bpe = insert_ms_and_mem(div, ds)
        D[ds][div] = dict(mem=stream_bpe, fill=fill, insert=ins_ms,
                          scan=sc, lookup=lookup_ns(div, ds))


def _pad(lo, hi, frac, log):
    if log:
        f = (hi / lo) ** frac
        return lo / f, hi * f
    d = (hi - lo) * frac
    return lo - d, hi + d


def pareto_ticks(ax, xkey, ykey):
    if AXSCALE[xkey] == "log":
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=20))
    if AXSCALE[ykey] == "log":
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(
            matplotlib.ticker.FixedLocator([0.1, 0.2, 0.3, 0.5, 1.0, 2.0]))
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FixedFormatter(["0.1", "0.2", "0.3", "0.5", "1", "2"]))
    else:
        ax.yaxis.set_major_locator(
            matplotlib.ticker.MaxNLocator(nbins=5, integer=True))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(which="both", direction="in", length=6)
    ax.tick_params(which="major", direction="in", length=10)
    ax.tick_params(axis="both", which="major", labelsize=FS_TICK)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")


def draw_pareto(ax, xkey, ykey):
    allx = [D[ds][d][xkey] for ds, _ in DS for d in DIVS]
    ally = [D[ds][d][ykey] for ds, _ in DS for d in DIVS]
    for ds, _ in DS:
        xs = [D[ds][d][xkey] for d in DIVS]
        ys = [D[ds][d][ykey] for d in DIVS]
        ax.plot(xs, ys, ls=DSLS[ds], lw=1.8, color=LINEC, zorder=2)
        for d in DIVS:
            ax.plot(D[ds][d][xkey], D[ds][d][ykey], ls="none", marker="o",
                    ms=9, color=DELTAC[d], mec="black", mew=0.9, zorder=4)
    ax.set_xlabel(AXLAB[xkey], fontsize=FS_LABEL, fontweight="bold")
    ax.set_ylabel(AXLAB[ykey], fontsize=FS_LABEL, fontweight="bold")
    pareto_ticks(ax, xkey, ykey)
    ax.set_xlim(*_pad(min(allx), max(allx), 0.12, AXSCALE[xkey] == "log"))
    ax.set_ylim(*_pad(min(ally), max(ally), 0.16, AXSCALE[ykey] == "log"))


def plot_grid():
    fig, axs = plt.subplots(1, 4, figsize=(20.0, 3.6))
    dh = [plt.Line2D([], [], ls=DSLS[ds], lw=2.2, color=LINEC, label=lab)
          for ds, lab in DS]
    for ax, (xk, yk) in zip(axs.flat, PAIRS):
        draw_pareto(ax, xk, yk)
        if xk == "mem":
            ax.set_xlim(5.72, 7.48)
            ax.xaxis.set_major_locator(
                matplotlib.ticker.FixedLocator([5.8, 6.2, 6.6, 7.0, 7.4]))
        else:
            ax.set_xlim(7.9, 13.9)
            ax.xaxis.set_major_locator(
                matplotlib.ticker.FixedLocator([8, 9, 10, 11, 12, 13]))
        ax.legend(handles=dh, loc="upper right", ncol=1, frameon=False,
                  prop={"size": FS_LEGEND, "weight": "bold"},
                  handlelength=2.2)
    sh = [plt.Line2D([], [], ls="none", marker="o", ms=9, mfc=DELTAC[d],
                     mec="black", mew=0.9, label=f"\u03b4=1/{d}") for d in DIVS]
    fig.legend(handles=sh, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=3, frameon=False,
               prop={"size": FS_LEGEND, "weight": "bold"},
               handlelength=1.0, columnspacing=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=2.2)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"slack_pareto_grid_g1.{ext}", format=ext, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}/slack_pareto_grid_g1.{{pdf,png}}")


if __name__ == "__main__":
    apply_style()
    for ds, _ in DS:
        for div in DIVS:
            r = D[ds][div]
            print(f"{ds:12s} 1/{div:<2d}  mem={r['mem']:.2f} insert={r['insert']:.2f} "
                  f"lookup={r['lookup']:.3f} scan={r['scan']:.2f} fill={r['fill']:.3f}")
    plot_grid()
