#!/usr/bin/env python3
"""
Slack (load-factor) ablation plots, three candidate presentations, in the
LANCE paper's figure style (DejaVu Sans bold, in-ticks, #c1121f, fonttype 42).

Parses the slack_ablation/div{4,8,16} logs and writes, into _tmp_plots/:
  slack_1_small_multiples.{pdf,png}  - 1x4 line panels, delta on log-x
  slack_2_pareto.{pdf,png}           - bytes/edge vs insert time, delta knee
  slack_3_grouped_bars.{pdf,png}     - per-metric bars, normalized to 1/8

    python3 plot_slack.py
"""
from __future__ import annotations
import re, os, statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = Path(__file__).resolve().parent
FIG  = HERE.parent
INS  = FIG / "Insertion/insertion_memory_and_runtime/logs/slack_ablation"
SCN  = FIG / "scan/scan_after_insertion/logs/slack_ablation"
LOK  = FIG / "lookup/lookup_after_insertion/logs/slack_ablation"
# NOTE 2026-12-01: read g=1 slack logs (div4_g1, growth_ablation/g1, div16_g1)
# so delta=1/8 matches Figure 16's adopted default g=1.
ROOT = {
    "insert": FIG / "Insertion/insertion_memory_and_runtime/logs",
    "scan":   FIG / "scan/scan_after_insertion/logs",
    "lookup": FIG / "lookup/lookup_after_insertion/logs",
}
OUT  = HERE / "_tmp_plots"; OUT.mkdir(exist_ok=True)


def _loc(div, op):
    if div == 8:
        return ROOT[op] / "growth_ablation" / "g1", "g1"
    tag = f"div{div}_g1"
    return ROOT[op] / "slack_ablation" / tag, tag

DIVS = [4, 8, 16]                       # loose -> default -> tight
DELTA_X = {4: 0.25, 8: 0.125, 16: 0.0625}
DELTA_LBL = {4: "1/4", 8: "1/8", 16: "1/16"}
DS = [("s25", "25-16"), ("soc-twitter", "ST")]

# dataset colours/markers from the paper palette
DSC = {"s25": "#c1121f", "soc-twitter": "#0077b6"}
DSM = {"s25": "o", "soc-twitter": "s"}
# delta colours for the bar chart: tight(blue) default(red) loose(orange)
DIVC = {16: "#0077b6", 8: "#c1121f", 4: "#fb8500"}

FS_LABEL, FS_TICK, FS_LEGEND, FS_TITLE = 15, 15, 14, 14


def apply_style():
    plt.rc("font", family="DejaVu Sans", weight="bold")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["axes.labelweight"] = "bold"
    matplotlib.rcParams["axes.titleweight"] = "bold"
    matplotlib.rcParams["mathtext.default"] = "bf"
    plt.rcParams["axes.unicode_minus"] = False


def style_ticks(ax, logx=False, logy=False):
    ax.tick_params(which="both", direction="in", length=6)
    ax.tick_params(which="major", direction="in", length=10, labelsize=FS_TICK)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")


def kv(line):
    return dict(re.findall(r'(\w+)=(-?[\d.]+)', line))

def median(xs):
    xs = sorted(xs); n = len(xs)
    return None if n == 0 else (xs[n//2] if n % 2 else 0.5*(xs[n//2-1]+xs[n//2]))


# NOTE 2026-11-30: read physical device memory (STREAM total_B_per_edge at final
# window, matching Figs. 1-2) instead of buggy PROFILE B_per_edge (molt_profile.h:105
# multiplied 16 B units by class_bytes instead of unit_bytes).
# ORIGINAL:
# def insert_ms(div, ds):
#     p = INS / f"div{div}" / f"div{div}_insert_{ds}.log"
#     reps, cur, warm = [], 0.0, True; started = False
#     for ln in p.read_text().splitlines():
#         m = re.match(r'----- rep=(\d+)', ln)
#         if m:
#             if started and not warm: reps.append(cur)
#             warm = (int(m.group(1)) == 0); cur = 0.0; started = True; continue
#         if ln.startswith("STREAM") and not warm:
#             cur += float(kv(ln).get("insert_ms", 0))
#     if started and not warm: reps.append(cur)
#     return min(reps)
def insert_ms_and_mem(div, ds):
    # NOTE 2026-12-01: read g=1 logs via _loc().
    # ORIGINAL: p = INS / f"div{div}" / f"div{div}_insert_{ds}.log"
    d, stem = _loc(div, "insert")
    p = d / f"{stem}_insert_{ds}.log"
    reps, cur, warm = [], 0.0, True; started = False
    bpe = None
    for ln in p.read_text().splitlines():
        m = re.match(r'----- rep=(\d+)', ln)
        if m:
            if started and not warm: reps.append(cur)
            warm = (int(m.group(1)) == 0); cur = 0.0; started = True; continue
        if ln.startswith("STREAM") and not warm:
            d = kv(ln)
            cur += float(d.get("insert_ms", 0))
            bpe = float(d.get("total_B_per_edge", 0))
    if started and not warm: reps.append(cur)
    return min(reps), bpe

def scan_mem(div, ds):
    # NOTE 2026-12-01: read g=1 logs via _loc().
    # ORIGINAL: p = SCN / f"div{div}" / f"div{div}_scan_{ds}.log"
    d, stem = _loc(div, "scan")
    p = d / f"{stem}_scan_{ds}.log"
    scans, bpe, fill = [], None, None
    for ln in p.read_text().splitlines():
        if ln.startswith("SCAN"): scans.append(float(kv(ln).get("scan_ms", 0)))
        if ln.startswith("PROFILE"):
            d = kv(ln); bpe = float(d.get("B_per_edge",0)); fill = float(d.get("fill",0))
    # NOTE 2026-12-01: use mean scan latency across the 10 windows (matching Table 2 and text).
    # ORIGINAL: return min(scans), bpe, fill
    return statistics.mean(scans), bpe, fill

def lookup_ns(div, ds):
    # paper convention: fastest probe per slide; here min over modes+repeats
    # per window, then median over windows. Average the two query draws.
    # NOTE 2026-12-01: read g=1 logs via _loc().
    # ORIGINAL: p = LOK / f"div{div}" / f"div{div}_lookup_{ds}_{dr}_p50.log"
    d_dir, stem = _loc(div, "lookup")
    vals = []
    for dr in ("edge", "vertex"):
        p = d_dir / f"{stem}_lookup_{ds}_{dr}_p50.log"
        if not p.exists(): continue
        perwin = {}
        for ln in p.read_text().splitlines():
            if not ln.startswith("LOOKUP"): continue
            d = kv(ln); w = int(float(d.get("w", -1))); ns = float(d.get("ns_per_query", 1e9))
            perwin[w] = min(perwin.get(w, 1e18), ns)
        m = median(list(perwin.values()))
        if m is not None: vals.append(m)
    return statistics.mean(vals) if vals else None


# ---- gather -------------------------------------------------------------
D = {}   # D[ds][div] = dict(mem, fill, insert, scan, lookup)
for ds, _ in DS:
    D[ds] = {}
    for div in DIVS:
        sc, _prof_bpe, fill = scan_mem(div, ds)
        ins_ms, stream_bpe = insert_ms_and_mem(div, ds)
        # NOTE 2026-11-30: use STREAM total_B_per_edge.
        # ORIGINAL: D[ds][div] = dict(mem=bpe, fill=fill, insert=insert_ms(div, ds), scan=sc, lookup=lookup_ns(div, ds))
        D[ds][div] = dict(mem=stream_bpe, fill=fill, insert=ins_ms,
                          scan=sc, lookup=lookup_ns(div, ds))

METRICS = [("mem", "Bytes / Edge"), ("insert", "Insert (ms)"),
           ("lookup", "Lookup (ns/query)"), ("scan", "Scan (ms)")]


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", format=ext, dpi=150, bbox_inches="tight")
    plt.close(fig); print(f"wrote {OUT/stem}.{{pdf,png}}")


# ---- 1: small multiples, normalized to default 1/8 ----------------------
def plot_small_multiples():
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    xs = [DELTA_X[d] for d in DIVS]
    for ax, (key, lab) in zip(axes, METRICS):
        for ds, dslab in DS:
            base = D[ds][8][key]
            ys = [D[ds][d][key] / base for d in DIVS]
            ax.plot(xs, ys, marker=DSM[ds], ms=7, lw=2.2, color=DSC[ds],
                    mec=DSC[ds], mfc=DSC[ds], label=dslab, zorder=3)
        ax.axhline(1.0, color="#888888", lw=1.0, ls=(0, (3, 2)), zorder=1)
        ax.axvline(DELTA_X[8], color="#888888", lw=1.0, ls=(0, (1, 2)), zorder=1)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(xs))
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FixedFormatter([DELTA_LBL[d] for d in DIVS]))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(max(xs) * 1.35, min(xs) / 1.35)   # loose(left) -> tight(right)
        ax.set_title(lab, fontsize=FS_TITLE, fontweight="bold")
        style_ticks(ax)
        ax.grid(axis="y", color="#E6E6E6", lw=0.8, zorder=0)
    axes[0].set_ylabel("relative to \u03b4=1/8", fontsize=FS_LABEL, fontweight="bold")
    for ax in axes:
        ax.set_xlabel("slack \u03b4", fontsize=FS_LABEL, fontweight="bold")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2,
               frameon=False, prop={"size": FS_LEGEND, "weight": "bold"},
               handlelength=1.6, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "slack_1_small_multiples")


# ---- 2: space-time pareto (bytes/edge vs insert), delta knee ------------
def plot_pareto():
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for ds, dslab in DS:
        xs = [D[ds][d]["mem"] for d in DIVS]
        ys = [D[ds][d]["insert"] for d in DIVS]
        ax.plot(xs, ys, "-", lw=2.0, color=DSC[ds], zorder=2, alpha=0.85)
        for d in DIVS:
            x, y = D[ds][d]["mem"], D[ds][d]["insert"]
            default = (d == 8)
            ax.plot(x, y, marker=DSM[ds], ms=13 if default else 8,
                    color=DSC[ds], mec="black" if default else DSC[ds],
                    mew=1.6 if default else 1.0,
                    mfc=DSC[ds], zorder=4, label=dslab if d == 8 else None)
            ax.annotate(DELTA_LBL[d], (x, y), textcoords="offset points",
                        xytext=(7, 6), fontsize=FS_TICK, fontweight="bold",
                        color=DSC[ds])
    ax.set_xlabel("Bytes / Edge  (memory \u2192)", fontsize=FS_LABEL, fontweight="bold")
    ax.set_ylabel("Insert Time (ms)", fontsize=FS_LABEL, fontweight="bold")
    style_ticks(ax)
    ax.grid(color="#E9E9E9", lw=0.8, zorder=0)
    ax.legend(loc="upper right", frameon=False,
              prop={"size": FS_LEGEND, "weight": "bold"}, handlelength=1.4)
    ax.text(0.015, 0.03, "ringed = default \u03b4=1/8 (knee)",
            transform=ax.transAxes, fontsize=FS_LEGEND, fontweight="bold",
            color="#444444")
    fig.tight_layout()
    save(fig, "slack_2_pareto")


# ---- 3: grouped bars per metric, normalized to default 1/8 --------------
def plot_grouped_bars():
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    mkeys = [m[0] for m in METRICS]
    mlabs = [m[1].split(" (")[0] for m in METRICS]
    x = np.arange(len(mkeys)); w = 0.26
    YBOT, YTOP = 25, 480            # log axis fits the full lookup range (33%..349%)
    for ax, (ds, dslab) in zip(axes, DS):
        for i, d in enumerate(DIVS):
            vals = [100.0 * D[ds][d][k] / D[ds][8][k] for k in mkeys]
            bars = ax.bar(x + (i - 1) * w, vals, w,
                          color=DIVC[d], edgecolor="black", lw=0.6, zorder=3,
                          label=f"\u03b4=1/{d}" + (" (default)" if d == 8 else ""))
            for b, v in zip(bars, vals):          # label every bar with its %
                ax.annotate(f"{v:.0f}", (b.get_x() + b.get_width()/2, v),
                            textcoords="offset points", xytext=(0, 2),
                            ha="center", fontsize=FS_LEGEND - 2,
                            fontweight="bold", color=DIVC[d])
        ax.axhline(100, color="#333333", lw=1.1, ls=(0, (3, 2)), zorder=4)
        ax.set_xticks(x); ax.set_xticklabels(mlabs, rotation=0)
        ax.set_title(dslab, fontsize=FS_TITLE, fontweight="bold")
        ax.set_yscale("log")
        ax.set_ylim(YBOT, YTOP)
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([50, 100, 200, 400]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["50", "100", "200", "400"]))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        style_ticks(ax)
        ax.grid(axis="y", color="#E6E6E6", lw=0.8, zorder=0)
    axes[0].set_ylabel("% of default \u03b4=1/8", fontsize=FS_LABEL, fontweight="bold")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=3,
               frameon=False, prop={"size": FS_LEGEND, "weight": "bold"})
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "slack_3_grouped_bars")


# Axis titles phrased like the paper's paretos ("Bytes per Edge",
# "Insertion Time ...", "Lookup Time (ns/query)", "Scan Time ...").
AXLAB = {"mem": "Bytes per Edge", "scan": "Scan Time (ms)",
         "insert": "Insertion Time (ms)", "lookup": "Lookup Time (ns/query)"}
# lookup spans ~a decade -> log like the paper; the others sit under a decade.
AXSCALE = {"mem": "linear", "scan": "linear", "insert": "linear", "lookup": "log"}
# delta encoded by colour (paper palette), dataset by line style, exactly the
# two-legend pattern of figure1 (systems + arrival).
DELTAC = {4: "#fb8500", 8: "#c1121f", 16: "#0077b6"}
DSLS = {"s25": "-", "soc-twitter": (0, (5, 2))}


def pareto_ticks(ax, xkey, ykey):
    if AXSCALE[xkey] == "log":
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=20))
    if AXSCALE[ykey] == "log":
        ax.set_yscale("log")
        # NOTE 2026-12-01: include 0.3 tick for the tighter g=1 lookup range (0.16..0.45 ns).
        # ORIGINAL: FixedLocator([0.1, 0.2, 0.5, 1.0, 2.0]) / ["0.1", "0.2", "0.5", "1", "2"]
        ax.yaxis.set_major_locator(
            matplotlib.ticker.FixedLocator([0.1, 0.2, 0.3, 0.5, 1.0, 2.0]))
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FixedFormatter(["0.1", "0.2", "0.3", "0.5", "1", "2"]))
    else:
        # integer ticks only (no 42.5 / 37.5 style labels)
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


# dataset -> colour (legend), slack delta -> marker shape (legend). No inline
# labels. This is the paper's figure1 double-legend pattern (system + arrival).
DSHAPE = {4: "o", 8: "s", 16: "^"}
PAIRS = [("mem", "insert"), ("mem", "lookup"),
         ("scan", "insert"), ("scan", "lookup")]

def _pad(lo, hi, frac, log):
    if log:
        f = (hi / lo) ** frac
        return lo / f, hi * f
    d = (hi - lo) * frac
    return lo - d, hi + d

LINEC = "#6b6b6b"            # neutral connecting-line colour (datasets differ by style)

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

def _two_legends(fig, y1, y2):
    # datasets -> lines
    dh = [plt.Line2D([], [], ls=DSLS[ds], lw=2.2, color=LINEC, label=lab)
          for ds, lab in DS]
    la = fig.legend(handles=dh, loc="upper center", bbox_to_anchor=(0.5, y1),
                    ncol=2, frameon=False,
                    prop={"size": FS_LEGEND, "weight": "bold"},
                    handlelength=2.6, columnspacing=2.0)
    fig.add_artist(la)
    # slack -> circles
    sh = [plt.Line2D([], [], ls="none", marker="o", ms=9, mfc=DELTAC[d],
                     mec="black", mew=0.9, label=f"\u03b4=1/{d}") for d in DIVS]
    fig.legend(handles=sh, loc="upper center", bbox_to_anchor=(0.5, y2),
               ncol=3, frameon=False,
               prop={"size": FS_LEGEND, "weight": "bold"},
               handlelength=1.0, columnspacing=1.8)

# NOTE 2026-11-30: move 25-16 / ST line-style legend inside all 4 panels
# (vertical stack), keeping only the delta color legend centered on top.
# ORIGINAL:
# def plot_grid():
#     fig, axs = plt.subplots(1, 4, figsize=(20.0, 3.9))
#     for ax, (xk, yk) in zip(axs.flat, PAIRS):
#         draw_pareto(ax, xk, yk)
#     _two_legends(fig, 1.09, 1.00)
#     fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=2.2)
#     save(fig, "slack_pareto_grid")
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
            # NOTE 2026-12-01: widen right margin slightly for mean scan (8.71..13.09 ms)
            # so the upper-right legend clears the ST delta=1/16 marker.
            # ORIGINAL: ax.set_xlim(7.9, 13.9) / FixedLocator([8, 9, 10, 11, 12, 13])
            ax.set_xlim(8.3, 14.5)
            ax.xaxis.set_major_locator(
                matplotlib.ticker.FixedLocator([9, 10, 11, 12, 13, 14]))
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
    save(fig, "slack_pareto_grid")

def plot_pairwise_paretos():   # individual panels too, same scheme
    for i, (xk, yk) in enumerate(PAIRS, 1):
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        draw_pareto(ax, xk, yk)
        _two_legends(fig, 1.03, 0.95)
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        save(fig, f"slack_p{i}_{xk}_{yk}")


if __name__ == "__main__":
    apply_style()
    for ds, _ in DS:
        for div in DIVS:
            r = D[ds][div]
            print(f"{ds:12s} 1/{div:<2d}  mem={r['mem']:.2f} insert={r['insert']:.2f} "
                  f"lookup={r['lookup']:.3f} scan={r['scan']:.2f} fill={r['fill']:.3f}")
    plot_grid()
    plot_pairwise_paretos()
