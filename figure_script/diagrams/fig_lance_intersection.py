#!/usr/bin/env python3
"""Neighbor intersection. Walk the smaller side, hash each key into the other.

Writes lance_intersection.pdf and lance_intersection.png.

  docker exec lucid_burnell bash -lc '
    source /opt/conda/etc/profile.d/conda.sh &&
    conda activate dynamic-graph &&
    python /raid/jnke/time-series/dynamic_graphs/IPDPS/figure_script/diagrams/fig_lance_intersection.py
  '
"""

from math import hypot, pi
from pathlib import Path as FsPath
import sys

sys.path.insert(0, str(FsPath(__file__).resolve().parent))

import numpy as np
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path as MatPath

import fig_b_lance_insert as B
import fig_lance_scan as S
import lance_fig_common as C

C.FS = 15
B.FS = 15

OUT = FsPath(__file__).resolve().parent
C_U, C_V, C_W = "#2E7D4F", "#2F5D8A", "#A8410E"

COL0, COL_W, COL_GAP = 0.08, 1.85, 0.14
SORT0, SORT_W, SORT_STEP = 5.05, 0.88, 0.98
LAB_X, LAB_GAP = 0.08, 0.16

KU = (r"$k^{\mathrm{u}}_{0}$", r"$k^{\mathrm{u}}_{1}$", r"$k^{\mathrm{u}}_{2}$")
KV0 = (r"$k^{\mathrm{v}}_{0}$", r"$k^{\mathrm{v}}_{1}$", r"$k^{\mathrm{v}}_{16}$")
KV1 = (r"$k^{\mathrm{v}}_{0}$", r"$k^{\mathrm{v}}_{1}$", r"$k^{\mathrm{v}}_{15}$")
KW = (r"$k^{\mathrm{w}}_{0}$", r"$k^{\mathrm{w}}_{1}$", r"$k^{\mathrm{w}}_{27}$")

COLS = (
    (0, "leaf", C_U, r"for each $k^{\mathrm{u}}_{i}$", KU,
     r"hash($k^{\mathrm{u}}_{i}$)", C_V, KV0, "hit / stop"),
    (1, "leaf", C_U, r"for each $k^{\mathrm{u}}_{i}$", KU,
     r"hash($k^{\mathrm{u}}_{i}$)", C_W, KW, "L0 full → L1"),
    (2, "L0 b0", C_V, r"for each $k^{\mathrm{v}}_{i}$", KV0,
     r"hash($k^{\mathrm{v}}_{i}$)", C_W, KW, "L0 full → L1"),
    (3, "L0 b1", C_V, r"for each $k^{\mathrm{v}}_{i}$", KV1,
     r"hash($k^{\mathrm{v}}_{i}$)", C_W, KW, "L0 full → L1"),
)


def col_x(i):
    return COL0 + i * (COL_W + COL_GAP)


def curl(ax, p0, p1, amp=0.06, waves=2, lw=1.4, c=None):
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    span = hypot(dx, dy)
    t = np.linspace(0.0, 1.0, 300)
    nx, ny = -dy / span, dx / span
    window = np.sin(pi * np.clip(t / 0.86, 0.0, 1.0))
    window[t > 0.86] = 0.0
    off = amp * np.sin(2 * pi * waves * t) * window
    xs = x0 + dx * t + nx * off
    ys = y0 + dy * t + ny * off
    ax.add_patch(
        FancyArrowPatch(
            path=MatPath(np.column_stack([xs, ys])),
            arrowstyle="-|>", mutation_scale=14,
            linewidth=lw, color=c or B.INK, zorder=7, clip_on=False,
            shrinkA=0, shrinkB=0,
        )
    )


def arrow(ax, p0, p1, lw=1.2, c=None):
    ax.add_patch(
        FancyArrowPatch(
            p0, p1,
            arrowstyle="-|>", mutation_scale=12, linewidth=lw,
            color=c or B.INK, zorder=6, shrinkA=0, shrinkB=0, clip_on=False,
        )
    )


def slot_cell(ax, x, y, w, h, slot, ec):
    B.rect(ax, x, y, w, h, "white", ec=ec, lw=1.1)
    if slot == "leaf":
        S.txt(ax, x + w / 2, y + h / 2, "leaf", fs=12)
        return
    lv, bkt = slot.split()
    S.txt(ax, x + w * 0.31, y + h / 2, lv, fs=12)
    S.txt(ax, x + w * 0.69, y + h / 2, bkt, fs=12)
    mx = x + w / 2
    S.line(ax, [(mx, y + 0.07), (mx, y + h - 0.07)], c=ec, lw=1.15)


def stack_item(ax, x, y, w, h, wid, slot, ec):
    slot_cell(ax, x, y, w, h, slot, ec)
    S.box(ax, x, y + h, w, h, str(wid), fs=12, ec=ec)


def key_chips(ax, x, w, cy, keys, ec):
    cw, chh, gap, dots_w = 0.44, 0.34, 0.06, 0.20
    tot = 3 * cw + dots_w + 3 * gap
    x0 = x + (w - tot) / 2

    def chip(cx, s):
        B.rect(ax, cx, cy, cw, chh, "white", ec=ec, lw=1.0)
        S.txt(ax, cx + cw / 2, cy + chh / 2, s, fs=10)

    chip(x0, keys[0])
    chip(x0 + cw + gap, keys[1])
    S.txt(ax, x0 + 2 * (cw + gap) + dots_w / 2, cy + chh / 2, "…", fs=14)
    chip(x0 + 2 * (cw + gap) + dots_w + gap, keys[2])


def headed_box(ax, x, y, w, h, head, ec, hh=0.34):
    B.rect(ax, x, y, w, h, "white", ec=ec, lw=1.1)
    y_rule = y + h - hh
    S.line(ax, [(x, y_rule), (x + w, y_rule)], c=ec, lw=1.1)
    S.txt(ax, x + w / 2, y_rule + hh / 2, head, fs=11)
    return y_rule


def walk_box(ax, x, y, w, h, head, keys, ec):
    y_rule = headed_box(ax, x, y, w, h, head, ec)
    key_chips(ax, x, w, y + (y_rule - y - 0.34) / 2, keys, ec)


def probe_box(ax, x, y, w, h, head, keys, outcome, ec):
    y_rule = headed_box(ax, x, y, w, h, head, ec)
    key_chips(ax, x, w, y_rule - 0.46, keys, ec)
    S.txt(ax, x + w / 2, y + 0.14, outcome, fs=11)


def draw_count(ax, y):
    ch = 0.88
    for x, col, s, ww in (
        (0.08, C_U, "u\nleaf\n1 bkt", 1.02),
        (1.22, C_V, "v\nL0\n2 bkts", 1.08),
    ):
        S.box(ax, x, y, ww, ch, s, fs=11, ec=col)
    xw, ww = 2.42, 1.78
    S.box(ax, xw, y, ww, ch, "", fs=11, ec=C_W)
    S.txt(ax, xw + ww / 2, y + 0.72 * ch, "w", fs=11)
    xl, xn = xw + 0.20, xw + 0.62
    S.txt(ax, xl, y + 0.44 * ch, "L0", fs=11, ha="left")
    S.txt(ax, xn, y + 0.44 * ch, "2 bkts", fs=11, ha="left")
    S.txt(ax, xl, y + 0.16 * ch, "L1", fs=11, ha="left")
    S.txt(ax, xn, y + 0.16 * ch, "1 bkt", fs=11, ha="left")
    S.txt(ax, LAB_X, y + ch + LAB_GAP, "count #buckets", fs=12, ha="left")
    arrow(ax, (4.425, y + ch / 2), (4.825, y + ch / 2))
    S.txt(ax, SORT0, y + ch + LAB_GAP, "vertex pair", fs=12, ha="left")
    for i, (lab, col, walk, n) in enumerate((
        ("u ∩ v", C_U, "walk u", "1 bkt"),
        ("u ∩ w", C_U, "walk u", "1 bkt"),
        ("v ∩ w", C_V, "walk v", "2 bkts"),
    )):
        x = SORT0 + i * SORT_STEP
        S.box(ax, x, y, SORT_W, ch, "", fs=11, ec=col)
        S.txt(ax, x + SORT_W / 2, y + 0.72 * ch, lab, fs=11)
        S.txt(ax, x + SORT_W / 2, y + 0.44 * ch, walk, fs=10)
        S.txt(ax, x + SORT_W / 2, y + 0.16 * ch, n, fs=11)


def fig_intersection():
    fw, fh = 8.15, 7.15
    fig, ax = B.new_axes(fw, fh)

    draw_count(ax, 5.80)

    y_wid, hid = 4.30, 0.38
    S.txt(ax, LAB_X, y_wid + 2 * hid + LAB_GAP, "work ID", fs=12, ha="left")
    y_walk, h_walk = 2.34, 0.86
    y_probe, h_probe = 1.00, 1.06
    y_res, h_res = 0.16, 0.48
    y_bar = 0.5 * (y_probe + y_res + h_res)

    for i, (wid, slot, wcol, whead, wkeys, phead, pcol, pkeys, out) in \
            enumerate(COLS):
        x = col_x(i)
        xm = x + COL_W / 2
        stack_item(ax, x, y_wid, COL_W, hid, wid, slot, wcol)
        S.txt(ax, xm, y_wid - 0.28, f"T{wid}", fs=14, c=wcol)
        curl(
            ax, (xm, y_wid - 0.44), (xm, y_walk + h_walk),
            amp=0.06, waves=3, c=wcol,
        )
        walk_box(ax, x, y_walk, COL_W, h_walk, whead, wkeys, wcol)
        S.line(ax, [(xm, y_walk), (xm, y_probe + h_probe)], c=wcol, lw=1.2)
        probe_box(ax, x, y_probe, COL_W, h_probe, phead, pkeys, out, pcol)

    for lab, first, last, col in (
        ("u ∩ v", 0, 0, C_U),
        ("u ∩ w", 1, 1, C_U),
        ("v ∩ w", 2, 3, C_V),
    ):
        x = col_x(first)
        w = col_x(last) + COL_W - x
        xm = x + w / 2
        S.box(ax, x, y_res, w, h_res, lab, fs=12, ec=col)
        if first == last:
            S.line(ax, [(xm, y_probe), (xm, y_res + h_res)], c=col, lw=1.2)
        else:
            for i in (first, last):
                ci = col_x(i) + COL_W / 2
                S.line(ax, [(ci, y_probe), (ci, y_bar)], c=col, lw=1.2)
            S.line(ax, [(col_x(first) + COL_W / 2, y_bar),
                        (col_x(last) + COL_W / 2, y_bar)], c=col, lw=1.6)
            curl(
                ax, (xm, y_bar), (xm, y_res + h_res),
                amp=0.04, waves=1, c=col,
            )

    B.save(fig, ax, fw, fh, OUT / "lance_intersection")


if __name__ == "__main__":
    fig_intersection()
