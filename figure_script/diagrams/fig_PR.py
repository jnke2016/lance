#!/usr/bin/env python3
"""PageRank push and pull. One work ID per bucket.

Writes lance_pagerank.pdf and lance_pagerank.png.

  docker exec lucid_burnell bash -lc '
    source /opt/conda/etc/profile.d/conda.sh &&
    conda activate dynamic-graph &&
    python /raid/jnke/time-series/dynamic_graphs/IPDPS/figure_script/diagrams/fig_lance_pagerank.py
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

SORT0, SORT_W, SORT_STEP = 5.05, 0.88, 0.98
WID_W, SIB_GAP = 1.08, 0.14
U_X, U_W = 0.08, 2.04
V_X, V_W = 2.20, 2.08
LAB_X, LAB_GAP = 0.08, 0.16


def w_sort_right():
    return SORT0 + 2 * SORT_STEP + SORT_W


def split_span(x, w, n):
    iw = (w - (n - 1) * SIB_GAP) / n
    return [x + i * (iw + SIB_GAP) for i in range(n)], iw

ITEMS = (
    (0, "u", "leaf", C_U),
    (1, "v", "L0 b0", C_V),
    (2, "v", "L0 b1", C_V),
    (3, "w", "L0 b0", C_W),
    (4, "w", "L0 b1", C_W),
    (5, "w", "L1 b0", C_W),
)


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
    S.txt(ax, x + w * 0.27, y + h / 2, lv, fs=12)
    S.txt(ax, x + w * 0.73, y + h / 2, bkt, fs=12)
    mx = x + w / 2
    S.line(ax, [(mx, y + 0.07), (mx, y + h - 0.07)], c=ec, lw=1.15)


def stack_item(ax, x, y, w, h, wid, slot, ec):
    slot_cell(ax, x, y, w, h, slot, ec)
    S.box(ax, x, y + h, w, h, str(wid), fs=12, ec=ec)


def sum_box(ax, x, y, w, h, lhs, sub, rhs, ec, atomic=False):
    B.rect(ax, x, y, w, h, "white", ec=ec, lw=1.1)
    y_sig = y + 0.58 * h
    y_sub = y_sig - 0.17
    dest = "out(" in lhs
    if dest:
        lhs_w, fs_lhs = 1.10, 9
    elif "[" in lhs:
        lhs_w, fs_lhs = 0.88, 10
    else:
        lhs_w, fs_lhs = 0.74, 11
    sig_w = 0.22
    rhs_w = 0.38 if "[" in rhs else 0.24
    gap = 0.02
    total = lhs_w + gap + sig_w + gap + rhs_w
    x0 = x + (w - total) / 2
    S.txt(ax, x0, y_sig, lhs, fs=fs_lhs, ha="left")
    sx = x0 + lhs_w + gap + sig_w / 2
    ax.text(
        sx, y_sig, "Σ",
        ha="center", va="center",
        fontsize=22, fontweight="bold",
        color=B.INK, zorder=9, clip_on=False,
    )
    if atomic:
        S.txt(ax, sx + 0.09, y_sig + 0.17, "atomic", fs=6, ha="left")
    S.txt(ax, sx, y_sub, sub, fs=8)
    S.txt(ax, sx + sig_w / 2 + gap, y_sig, rhs, fs=10, ha="left")


def draw_preprocess(ax, y):
    ch = 0.88
    chips = (
        (0.08, C_U, "u\nleaf\n1 bkt", 1.02),
        (1.22, C_V, "v\nL0\n2 bkts", 1.08),
    )
    for x, col, s, ww in chips:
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
    for i, (lab, col, n) in enumerate(
        (("u", C_U, "1 bkt"), ("v", C_V, "2 bkts"), ("w", C_W, "3 bkts"))
    ):
        x = SORT0 + i * SORT_STEP
        S.box(ax, x, y, SORT_W, ch, f"{lab}\n{n}", fs=11, ec=col)


def draw_worklist(ax, y, w_x, w_w):
    h = 0.38
    packed = []
    for x0, ww, n in ((U_X, U_W, 1), (V_X, V_W, 2), (w_x, w_w, 3)):
        xs, iw = split_span(x0, ww, n)
        packed.extend((xi, iw) for xi in xs)
    S.txt(ax, LAB_X, y + 2 * h + LAB_GAP, "work ID", fs=12, ha="left")
    xs = []
    for (wid, _, slot, col), (x, iw) in zip(ITEMS, packed):
        xs.append(x + iw / 2)
        stack_item(ax, x, y, iw, h, wid, slot, col)
    return xs, y


def draw_threads(ax, y_stack, boxes, y_join, y_box_top):
    ty = y_stack - 0.28
    for pts, x_box, nw, col, wids in boxes:
        x_mid = x_box + nw / 2
        multi = len(pts) > 1
        y_end = (y_join + 0.10) if multi else y_box_top
        x_land = x_mid
        for x, wid in zip(pts, wids):
            tx = x_land if not multi else x
            S.txt(ax, tx, ty, f"T{wid}", fs=14, c=col)
            curl(
                ax, (tx, ty - 0.16),
                (tx if multi else x_land, y_end),
                amp=0.06, waves=3 if not multi else 2, c=col,
            )
        if multi:
            S.line(ax, [(pts[0], y_join), (pts[-1], y_join)], c=col, lw=1.6)
            curl(
                ax, (x_land, y_join), (x_land, y_box_top),
                amp=0.05, waves=1, c=col,
            )


def draw_formula_row(ax, y, nh, boxes, specs, label, atomic=False):
    S.txt(ax, LAB_X, y + nh + LAB_GAP, label, fs=12, ha="left")
    for (pts, x_box, nw, col, wids), (lhs, sub, rhs) in zip(boxes, specs):
        sum_box(ax, x_box, y, nw, nh, lhs, sub, rhs, col, atomic=atomic)


def fig_pagerank():
    fw, fh = 8.15, 6.55
    fig, ax = B.new_axes(fw, fh)
    draw_preprocess(ax, 5.28)
    w_x = V_X + V_W + 0.09
    w_w = w_sort_right() - w_x
    xs, yb = draw_worklist(ax, 3.78, w_x, w_w)
    nh = 0.80
    y_push, y_pull = 1.52, 0.22
    boxes = (
        (xs[0:1], U_X, U_W, C_U, (0,)),
        (xs[1:3], V_X, V_W, C_V, (1, 2)),
        (xs[3:6], w_x, w_w, C_W, (3, 4, 5)),
    )
    y_join = y_push + nh + 0.32
    draw_threads(ax, yb, boxes, y_join, y_push + nh)
    draw_formula_row(ax, y_push, nh, boxes, (
        ("PRₜ₊₁[out(u)] =", "out(u)", "PRₜ[u]"),
        ("PRₜ₊₁[out(v)] =", "out(v)", "PRₜ[v]"),
        ("PRₜ₊₁[out(w)] =", "out(w)", "PRₜ[w]"),
    ), "push", atomic=True)
    draw_formula_row(ax, y_pull, nh, boxes, (
        ("PRₜ₊₁[u] =", "in(u)", "PRₜ"),
        ("PRₜ₊₁[v] =", "in(v)", "PRₜ"),
        ("PRₜ₊₁[w] =", "in(w)", "PRₜ"),
    ), "pull")
    for pts, x_box, nw, col, wids in boxes:
        x_mid = x_box + nw / 2
        S.line(ax, [(x_mid, y_push), (x_mid, y_pull + nh)], c=col, lw=1.2)
    B.save(fig, ax, fw, fh, OUT / "lance_pagerank")


if __name__ == "__main__":
    fig_pagerank()
