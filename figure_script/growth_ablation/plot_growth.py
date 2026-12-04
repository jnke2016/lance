#!/usr/bin/env python3
"""
New-level growth-factor ablation Pareto figure, in the LANCE paper's figure
style (DejaVu Sans bold, in-ticks, fonttype 42), matching the slack figure.

g = 2 is the all-defaults point and is read from the slack study's div8 logs
(identical config); g in {1.5, 3, 4} come from growth_ablation/g<tag>/.

  python3 plot_growth.py        -> _tmp_plots/growth_pareto_grid.{pdf,png}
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
OUT  = HERE / "_tmp_plots"; OUT.mkdir(exist_ok=True)

ROOT = {"insert": FIG / "Insertion/insertion_memory_and_runtime/logs",
        "scan":   FIG / "scan/scan_after_insertion/logs",
        "lookup": FIG / "lookup/lookup_after_insertion/logs"}

# NOTE 2026-11-18: g=1 (constant-size levels, the final LANCE version) added.
# ORIGINAL: FACTORS = ["1.5", "2", "3", "4"]
FACTORS = ["1", "1.5", "2", "3", "4"]   # tight growth -> loose growth
FLBL = {"1": "g=1", "1.5": "g=1.5", "2": "g=2", "3": "g=3", "4": "g=4"}
DS = [("s25", "25-16"), ("soc-twitter", "ST")]

# growth factor -> colour (g=2 the default is LANCE red); dataset -> line style
# NOTE 2026-11-18: g=1 added in purple.
GC = {"1": "#8338ec", "1.5": "#fb8500", "2": "#c1121f", "3": "#0077b6", "4": "#2a9d8f"}
DSLS = {"s25": "-", "soc-twitter": (0, (5, 2))}
LINEC = "#6b6b6b"

FS_LABEL, FS_TICK, FS_LEGEND, FS_TITLE = 15, 15, 14, 14


def apply_style():
    plt.rc("font", family="DejaVu Sans", weight="bold")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["axes.labelweight"] = "bold"
    matplotlib.rcParams["axes.titleweight"] = "bold"
    matplotlib.rcParams["mathtext.default"] = "bf"
    plt.rcParams["axes.unicode_minus"] = False


def _loc(factor, op):
    # (directory, file-stem) for an op/factor; g=2 lives in the slack div8 run.
    if factor == "2":
        return ROOT[op] / "slack_ablation" / "div8", "div8"
    tag = "g" + factor.replace(".", "p")
    return ROOT[op] / "growth_ablation" / tag, tag


def kv(line):
    return dict(re.findall(r'(\w+)=(-?[\d.]+)', line))

def median(xs):
    xs = sorted(xs); n = len(xs)
    return None if n == 0 else (xs[n//2] if n % 2 else 0.5*(xs[n//2-1]+xs[n//2]))


# NOTE 2026-11-30: read physical device memory (STREAM total_B_per_edge at final
# window, matching Figs. 1-2) instead of buggy PROFILE B_per_edge (molt_profile.h:105
# multiplied 16 B units by class_bytes instead of unit_bytes).
# ORIGINAL:
# def insert_ms(factor, ds):
#     d, stem = _loc(factor, "insert"); p = d / f"{stem}_insert_{ds}.log"
#     reps, cur, warm, started = [], 0.0, True, False
#     for ln in p.read_text().splitlines():
#         m = re.match(r'----- rep=(\d+)', ln)
#         if m:
#             if started and not warm: reps.append(cur)
#             warm = (int(m.group(1)) == 0); cur = 0.0; started = True; continue
#         if ln.startswith("STREAM") and not warm:
#             cur += float(kv(ln).get("insert_ms", 0))
#     if started and not warm: reps.append(cur)
#     return min(reps)
def insert_ms_and_mem(factor, ds):
    d, stem = _loc(factor, "insert"); p = d / f"{stem}_insert_{ds}.log"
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

def scan_mem(factor, ds):
    d, stem = _loc(factor, "scan"); p = d / f"{stem}_scan_{ds}.log"
    scans, bpe, fill = [], None, None
    for ln in p.read_text().splitlines():
        if ln.startswith("SCAN"): scans.append(float(kv(ln).get("scan_ms", 0)))
        if ln.startswith("PROFILE"):
            e = kv(ln); bpe = float(e.get("B_per_edge",0)); fill = float(e.get("fill",0))
    return min(scans), bpe, fill

def lookup_ns(factor, ds):
    d, stem = _loc(factor, "lookup")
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


# ---- gather -------------------------------------------------------------
D = {}
for ds, _ in DS:
    D[ds] = {}
    for g in FACTORS:
        sc, _prof_bpe, fill = scan_mem(g, ds)
        ins_ms, stream_bpe = insert_ms_and_mem(g, ds)
        # NOTE 2026-11-30: use STREAM total_B_per_edge.
        # ORIGINAL: D[ds][g] = dict(mem=bpe, fill=fill, insert=insert_ms(g, ds), scan=sc, lookup=lookup_ns(g, ds))
        D[ds][g] = dict(mem=stream_bpe, fill=fill, insert=ins_ms,
                        scan=sc, lookup=lookup_ns(g, ds))

AXLAB = {"mem": "Bytes per Edge", "scan": "Scan Time (ms)",
         "insert": "Insertion Time (ms)", "lookup": "Lookup Time (ns/query)"}
AXSCALE = {"mem": "linear", "scan": "linear", "insert": "linear", "lookup": "log"}
PAIRS = [("mem", "insert"), ("mem", "lookup"), ("scan", "insert"), ("scan", "lookup")]


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", format=ext, dpi=150, bbox_inches="tight")
    plt.close(fig); print(f"wrote {OUT/stem}.{{pdf,png}}")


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
            matplotlib.ticker.FixedLocator([0.1, 0.2, 0.5, 1.0, 2.0]))
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FixedFormatter(["0.1", "0.2", "0.5", "1", "2"]))
    else:
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, integer=True))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(which="both", direction="in", length=6)
    ax.tick_params(which="major", direction="in", length=10)
    ax.tick_params(axis="both", which="major", labelsize=FS_TICK)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")


def draw_pareto(ax, xkey, ykey):
    allx = [D[ds][g][xkey] for ds, _ in DS for g in FACTORS]
    ally = [D[ds][g][ykey] for ds, _ in DS for g in FACTORS]
    for ds, _ in DS:
        xs = [D[ds][g][xkey] for g in FACTORS]
        ys = [D[ds][g][ykey] for g in FACTORS]
        ax.plot(xs, ys, ls=DSLS[ds], lw=1.8, color=LINEC, zorder=2)
        for g in FACTORS:
            ax.plot(D[ds][g][xkey], D[ds][g][ykey], ls="none", marker="o",
                    ms=9, color=GC[g], mec="black", mew=0.9, zorder=4)
    ax.set_xlabel(AXLAB[xkey], fontsize=FS_LABEL, fontweight="bold")
    ax.set_ylabel(AXLAB[ykey], fontsize=FS_LABEL, fontweight="bold")
    pareto_ticks(ax, xkey, ykey)
    ax.set_xlim(*_pad(min(allx), max(allx), 0.12, AXSCALE[xkey] == "log"))
    ax.set_ylim(*_pad(min(ally), max(ally), 0.16, AXSCALE[ykey] == "log"))


def _two_legends(fig, y1, y2):
    dh = [plt.Line2D([], [], ls=DSLS[ds], lw=2.2, color=LINEC, label=lab)
          for ds, lab in DS]
    la = fig.legend(handles=dh, loc="upper center", bbox_to_anchor=(0.5, y1),
                    ncol=2, frameon=False,
                    prop={"size": FS_LEGEND, "weight": "bold"},
                    handlelength=2.6, columnspacing=2.0)
    fig.add_artist(la)
    sh = [plt.Line2D([], [], ls="none", marker="o", ms=9, mfc=GC[g],
                     mec="black", mew=0.9, label=FLBL[g]) for g in FACTORS]
    # NOTE 2026-11-18: all growth factors on one row. ORIGINAL: ncol=4
    fig.legend(handles=sh, loc="upper center", bbox_to_anchor=(0.5, y2),
               ncol=len(FACTORS), frameon=False,
               prop={"size": FS_LEGEND, "weight": "bold"},
               handlelength=1.0, columnspacing=1.8)


def plot_grid():
    fig, axs = plt.subplots(1, 4, figsize=(20.0, 3.9))
    for ax, (xk, yk) in zip(axs.flat, PAIRS):
        draw_pareto(ax, xk, yk)
    _two_legends(fig, 1.09, 1.00)
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=2.2)
    save(fig, "growth_pareto_grid")

# NOTE 2026-11-30: move 25-16 / ST line-style legend inside both panels at
# upper left (vertical stack), keeping only the growth-factor color legend on top.
# ORIGINAL:
# def plot_half():
#     # memory->insert and memory->lookup only (scan is flat, tabulated instead).
#     # Exactly half the 1x4 geometry so it fits one \columnwidth when the full
#     # grid fit \textwidth: same per-panel size, same fonts, same two legends.
#     fig, axs = plt.subplots(1, 2, figsize=(10.0, 3.9))
#     for ax, (xk, yk) in zip(axs.flat, PAIRS[:2]):
#         draw_pareto(ax, xk, yk)
#     _two_legends(fig, 1.09, 1.00)
#     fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=2.2)
#     save(fig, "growth_pareto_half")
def plot_half():
    # memory->insert and memory->lookup only (scan is flat, tabulated instead).
    # Exactly half the 1x4 geometry so it fits one \columnwidth when the full
    # grid fit \textwidth: same per-panel size, same fonts.
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 3.6))
    dh = [plt.Line2D([], [], ls=DSLS[ds], lw=2.2, color=LINEC, label=lab)
          for ds, lab in DS]
    for ax, (xk, yk) in zip(axs.flat, PAIRS[:2]):
        draw_pareto(ax, xk, yk)
        ax.set_xlim(5.96, 6.86)
        ax.xaxis.set_major_locator(
            matplotlib.ticker.FixedLocator([6.0, 6.2, 6.4, 6.6, 6.8]))
        ax.legend(handles=dh, loc="upper left", ncol=1, frameon=False,
                  prop={"size": FS_LEGEND, "weight": "bold"},
                  handlelength=2.2)
    sh = [plt.Line2D([], [], ls="none", marker="o", ms=9, mfc=GC[g],
                     mec="black", mew=0.9, label=FLBL[g]) for g in FACTORS]
    fig.legend(handles=sh, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=len(FACTORS), frameon=False,
               prop={"size": FS_LEGEND, "weight": "bold"},
               handlelength=1.0, columnspacing=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=2.2)
    save(fig, "growth_pareto_half")


def plot_pairwise_paretos():
    for i, (xk, yk) in enumerate(PAIRS, 1):
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        draw_pareto(ax, xk, yk)
        _two_legends(fig, 1.03, 0.95)
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        save(fig, f"growth_p{i}_{xk}_{yk}")


if __name__ == "__main__":
    apply_style()
    for ds, _ in DS:
        for g in FACTORS:
            r = D[ds][g]
            print(f"{ds:12s} g={g:<3s} mem={r['mem']:.2f} insert={r['insert']:.2f} "
                  f"lookup={r['lookup']:.3f} scan={r['scan']:.2f} fill={r['fill']:.3f}")
    plot_half()
