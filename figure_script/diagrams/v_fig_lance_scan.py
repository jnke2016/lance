#!/usr/bin/env python3
"""Scan for vertices v and w. One level vs two independent levels.

Writes lance_scan.pdf and lance_scan.png.

  docker exec lucid_burnell bash -lc '
    source /opt/conda/etc/profile.d/conda.sh &&
    conda activate dynamic-graph &&
    python /raid/jnke/time-series/dynamic_graphs/IPDPS/figure_script/diagrams/fig_lance_scan.py
  '
"""

from math import hypot, pi
from pathlib import Path as FsPath
import sys

sys.path.insert(0, str(FsPath(__file__).resolve().parent))

import numpy as np
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path

import fig_b_lance_insert as B
import lance_fig_common as C

C.FS = 15
B.FS = 15

OUT = FsPath(__file__).resolve().parent


def txt(ax, x, y, s, fs=17, fw="bold", ha="center", c=None, va="center"):
    ax.text(
        x, y, s,
        ha=ha, va="center",
        fontsize=fs, fontweight=fw,
        color=c or B.INK, zorder=9, clip_on=False,
    )


def box(ax, x, y, w, h, s, outline=None, fs=17, ec=None):
    B.rect(ax, x, y, w, h, "white", ec=ec or B.INK, lw=1.1)
    if s:
        txt(ax, x + w / 2, y + h / 2, s, fs=fs)
    if outline:
        B.rect(ax, x, y, w, h, "none", ec=outline, lw=1.8, z=8)


def line(ax, pts, lw=1.1, ls="-", c=None):
    ax.plot(
        [p[0] for p in pts], [p[1] for p in pts],
        color=c or B.INK, lw=lw, ls=ls, zorder=5,
        solid_capstyle="butt", clip_on=False,
    )


def curl(ax, p0, p1, amp=0.075, waves=3, lw=1.4, c=None, arrow=True):
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    span = hypot(dx, dy)
    t = np.linspace(0.0, 1.0, 300)
    nx, ny = -dy / span, dx / span
    off = amp * np.sin(2 * pi * waves * t)
    xs = x0 + dx * t + nx * off
    ys = y0 + dy * t + ny * off
    ax.add_patch(
        FancyArrowPatch(
            path=Path(np.column_stack([xs, ys])),
            arrowstyle="-|>" if arrow else "-", mutation_scale=14,
            linewidth=lw, color=c or B.INK, zorder=7, clip_on=False,
        )
    )


def thread(ax, x, label, c, ys, fs=16):
    """Screenshot thread: short squiggle on top, label centered, arrow below."""
    sq_top, sq_bot, t_y, arr_top, arr_bot = ys
    curl(ax, (x, sq_top), (x, sq_bot), waves=1, c=c, arrow=False)
    txt(ax, x, t_y, label, fs=fs, ha="center", c=c)
    curl(ax, (x, arr_top), (x, arr_bot), amp=0.05, waves=1, c=c)


def leaf_row(ax, cx, y, names, w=0.74, h=0.54, gap=0.16, ec=None):
    n = len(names)
    tot = n * w + (n - 1) * gap
    x0 = cx - tot / 2
    for i, nm in enumerate(names):
        box(ax, x0 + i * (w + gap), y, w, h, nm, fs=16, ec=ec)
    return x0, tot


def fig_lance_scan():
    v_c, w_c = "#2F5D8A", "#A8410E"
    fw, fh = 8.15, 4.55
    fig, ax = B.new_axes(fw, fh)

    x_v, x_w = 1.35, 5.35
    x_center = 0.5 * (x_v + x_w)
    h_box, w_loc = 0.58, 2.10
    y_loc = 3.72
    y_branch = 3.36

    box(ax, x_center - w_loc / 2, y_loc, w_loc, h_box, "descriptor", outline=B.INK)
    line(ax, [(x_center, y_loc), (x_center, y_branch)])
    line(ax, [(x_v, y_branch), (x_center, y_branch)], c=v_c)
    line(ax, [(x_center, y_branch), (x_w, y_branch)], c=w_c)
    txt(ax, x_v + 0.72, y_branch + 0.16, "1 level", fs=16, c=v_c)
    txt(ax, 0.5 * (x_center + x_w) - 0.10, y_branch + 0.16, "2 levels", fs=16, c=w_c)

    box_y, bar_y, lab_y = 0.38, 0.98, 0.20
    curl_bot, curl_top = 1.02, 1.58

    line(ax, [(x_v, y_branch), (x_v, 1.88)], c=v_c)
    txt(ax, x_v - 0.09, 1.74, "idx 5", fs=16, ha="right", c=v_c)
    txt(ax, x_v, 1.74, "|", fs=16, ha="center", c=v_c)
    txt(ax, x_v + 0.09, 1.74, "1 bkt", fs=16, ha="left", c=v_c)
    th_ys = (1.58, 1.34, 1.20, 1.08, 1.00)
    thread(ax, x_v, "T0", v_c, th_ys)
    x0, tot = leaf_row(ax, x_v, box_y, ("b0",), ec=v_c)
    line(ax, [(x0, bar_y), (x0 + tot, bar_y)], lw=3.0, c=v_c)
    txt(ax, x_v, lab_y, "L0", fs=16, c=v_c)

    y_grow, h_grow, w_grow = 2.02, 0.88, 3.10
    x_grow = x_w - w_grow / 2
    grow_top = y_grow + h_grow
    addr_y = grow_top + 0.18
    line(ax, [(x_w, y_branch), (x_w, grow_top)], c=w_c)
    B.rect(ax, x_grow, y_grow, w_grow, h_grow, "white", ec=w_c, lw=1.4)
    txt(ax, x_w - 0.09, y_grow + 0.66, "table", fs=17, ha="right", c=w_c)
    txt(ax, x_w, y_grow + 0.66, "|", fs=17, ha="center", c=w_c)
    txt(ax, x_w + 0.09, y_grow + 0.66, "3 bkts", fs=17, ha="left", c=w_c)
    line(
        ax, [(x_grow, y_grow + 0.44), (x_grow + w_grow, y_grow + 0.44)],
        c=w_c,
    )
    cw = w_grow / 2
    c0 = x_grow + cw / 2
    c1 = x_grow + cw + cw / 2
    line(ax, [(x_w, y_grow), (x_w, y_grow + 0.44)], c=w_c)
    txt(ax, c0 - 0.10, y_grow + 0.22, "idx 1", fs=13, ha="right", c=w_c)
    txt(ax, c0, y_grow + 0.22, "|", fs=13, ha="center", c=w_c)
    txt(ax, c0 + 0.10, y_grow + 0.22, "2 bkts", fs=13, ha="left", c=w_c)
    txt(ax, c1 - 0.10, y_grow + 0.22, "idx 4", fs=13, ha="right", c=w_c)
    txt(ax, c1, y_grow + 0.22, "|", fs=13, ha="center", c=w_c)
    txt(ax, c1 + 0.10, y_grow + 0.22, "1 bkt", fs=13, ha="left", c=w_c)

    # one thread per bucket: L0 forks into its two buckets, L1 has one
    x0a, tot_a = leaf_row(ax, c0, box_y, ("b0", "b1"), ec=w_c)
    x0b, tot_b = leaf_row(ax, c1, box_y, ("b0",), ec=w_c)
    b0c, b1c = x0a + 0.37, x0a + 1.27
    fork_y = 1.76
    line(ax, [(c0, y_grow), (c0, fork_y)], c=w_c)
    line(ax, [(c0, fork_y), (b0c, th_ys[0])], c=w_c)
    line(ax, [(c0, fork_y), (b1c, th_ys[0])], c=w_c)
    line(ax, [(c1, y_grow), (c1, th_ys[0])], c=w_c)
    txt(ax, 0.5 * (c0 + c1), 1.88, "fork, independent", fs=16, c=w_c)
    thread(ax, b0c, "T1", w_c, th_ys)
    thread(ax, b1c, "T2", w_c, th_ys)
    thread(ax, c1, "T3", w_c, th_ys)
    line(ax, [(x0a, bar_y), (x0a + tot_a, bar_y)], lw=3.0, c=w_c)
    line(ax, [(x0b, bar_y), (x0b + tot_b, bar_y)], lw=3.0, c=w_c)
    txt(ax, c0, lab_y, "L0", fs=16, c=w_c)
    txt(ax, c1, lab_y, "L1", fs=16, c=w_c)

    leg_w, leg_right = 1.52, x_grow + w_grow
    leg_x, leg_y = leg_right - leg_w, 4.22
    for i, (col, name) in enumerate(((v_c, "vertex v"), (w_c, "vertex w"))):
        ly = leg_y - i * 0.28
        line(ax, [(leg_x, ly), (leg_x + 0.42, ly)], lw=2.6, c=col)
        txt(ax, leg_x + 0.54, ly, name, fs=16, ha="left", c=col)
    B.save(fig, ax, fw, fh, OUT / "v_lance_scan")


if __name__ == "__main__":
    fig_lance_scan()
