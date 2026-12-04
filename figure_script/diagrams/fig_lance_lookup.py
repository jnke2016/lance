#!/usr/bin/env python3
"""Lookup for vertices v and w. Hit or stop; FULL walks to the next bucket.

Writes lance_lookup.pdf and lance_lookup.png.

  docker exec lucid_burnell bash -lc '
    source /opt/conda/etc/profile.d/conda.sh &&
    conda activate dynamic-graph &&
    python /raid/jnke/time-series/dynamic_graphs/IPDPS/figure_script/diagrams/fig_lance_lookup.py
  '
"""

from pathlib import Path as FsPath
import sys

sys.path.insert(0, str(FsPath(__file__).resolve().parent))

from matplotlib.patches import FancyArrowPatch

import fig_b_lance_insert as B
import fig_lance_scan as S
import lance_fig_common as C

C.FS = 15
B.FS = 15

OUT = FsPath(__file__).resolve().parent
FULL = C.FULL


def arrow(ax, p0, p1, lw=1.2, c=None):
    ax.add_patch(
        FancyArrowPatch(
            p0, p1,
            arrowstyle="-|>", mutation_scale=13, linewidth=lw,
            color=c or B.INK, zorder=6, shrinkA=0, shrinkB=0, clip_on=False,
        )
    )


def leaf_row(ax, cx, y, names, w=0.80, h=0.64, gap=0.14, ecs=None, fs=12):
    n = len(names)
    tot = n * w + (n - 1) * gap
    x0 = cx - tot / 2
    for i, nm in enumerate(names):
        ec = None if ecs is None else ecs[i]
        S.box(ax, x0 + i * (w + gap), y, w, h, nm, fs=fs, ec=ec)
    return x0, tot


def fig_lance_lookup():
    v_c, w_c = "#2F5D8A", "#A8410E"
    fw, fh = 8.15, 4.55
    fig, ax = B.new_axes(fw, fh)

    x_v, x_w = 1.35, 5.35
    x_center = 0.5 * (x_v + x_w)
    h_box, w_loc = 0.58, 2.10
    y_loc = 3.72
    y_branch = 3.36

    S.box(
        ax, x_center - w_loc / 2, y_loc, w_loc, h_box,
        "descriptor", outline=B.INK,
    )
    S.line(ax, [(x_center, y_loc), (x_center, y_branch)])
    S.line(ax, [(x_v, y_branch), (x_center, y_branch)], c=v_c)
    S.line(ax, [(x_center, y_branch), (x_w, y_branch)], c=w_c)
    S.txt(ax, x_v + 0.72, y_branch + 0.16, "1 level", fs=14, c=v_c)
    S.txt(
        ax, 0.5 * (x_center + x_w) - 0.10, y_branch + 0.16,
        "2 levels", fs=14, c=w_c,
    )

    box_y, bar_y, lab_y, opt_y = 0.48, 1.20, 0.28, 0.08
    curl_bot, curl_top = 1.24, 1.70
    t_y = 0.5 * (curl_top + curl_bot)

    S.line(ax, [(x_v, y_branch), (x_v, 1.98)], c=v_c)
    S.txt(ax, x_v - 0.09, 1.84, "idx 1", fs=14, ha="right", c=v_c)
    S.txt(ax, x_v, 1.84, "|", fs=14, ha="center", c=v_c)
    S.txt(ax, x_v + 0.09, 1.84, "2 bkts", fs=14, ha="left", c=v_c)
    S.txt(ax, x_v + 0.42, t_y + 0.22, "hash(key)", fs=12, ha="left", c=v_c)
    S.curl(ax, (x_v, curl_top), (x_v, curl_bot), waves=2, c=v_c)
    S.txt(ax, x_v - 0.28, t_y, "T0", fs=14, ha="right", c=v_c)
    x0, tot = leaf_row(
        ax, x_v, box_y, ("b0\n17/32", "b1\n16/32"), ecs=(v_c, v_c),
    )
    S.line(ax, [(x0, bar_y), (x0 + tot, bar_y)], lw=3.0, c=v_c)
    S.txt(ax, x_v, lab_y, "L0", fs=14, c=v_c)
    S.txt(ax, x_v, opt_y, "hit / stop", fs=12, c=v_c)

    y_grow, h_grow, w_grow = 2.00, 0.88, 3.10
    x_grow = x_w - w_grow / 2
    grow_top = y_grow + h_grow
    addr_y = grow_top + 0.18
    S.line(ax, [(x_w, y_branch), (x_w, grow_top)], c=w_c)
    B.rect(ax, x_grow, y_grow, w_grow, h_grow, "white", ec=w_c, lw=1.4)
    S.txt(ax, x_w - 0.09, y_grow + 0.66, "table", fs=15, ha="right", c=w_c)
    S.txt(ax, x_w, y_grow + 0.66, "|", fs=15, ha="center", c=w_c)
    S.txt(ax, x_w + 0.09, y_grow + 0.66, "3 bkts", fs=15, ha="left", c=w_c)
    S.line(
        ax, [(x_grow, y_grow + 0.44), (x_grow + w_grow, y_grow + 0.44)],
        c=w_c,
    )
    cw = w_grow / 2
    c0 = x_grow + cw / 2
    c1 = x_grow + cw + cw / 2
    S.line(ax, [(x_w, y_grow), (x_w, y_grow + 0.44)], c=w_c)
    S.txt(ax, c0 - 0.10, y_grow + 0.22, "idx 3", fs=13, ha="right", c=w_c)
    S.txt(ax, c0, y_grow + 0.22, "|", fs=13, ha="center", c=w_c)
    S.txt(ax, c0 + 0.10, y_grow + 0.22, "2 bkts", fs=13, ha="left", c=w_c)
    S.txt(ax, c1 - 0.10, y_grow + 0.22, "idx 5", fs=13, ha="right", c=w_c)
    S.txt(ax, c1, y_grow + 0.22, "|", fs=13, ha="center", c=w_c)
    S.txt(ax, c1 + 0.10, y_grow + 0.22, "1 bkt", fs=13, ha="left", c=w_c)

    S.line(ax, [(c0, y_grow), (c0, 1.96)], c=w_c)
    S.line(ax, [(c1, y_grow), (c1, 1.96)], c=w_c)
    S.txt(ax, 0.5 * (c0 + c1), 1.88, "fork, independent", fs=14, c=w_c)
    S.curl(ax, (c0, curl_top), (c0, curl_bot), waves=2, c=w_c)
    S.curl(ax, (c1, curl_top), (c1, curl_bot), waves=2, c=w_c)
    S.txt(ax, c0 - 0.28, t_y, "T0", fs=14, ha="right", c=w_c)
    S.txt(ax, c1 + 0.28, t_y, "T1", fs=14, ha="left", c=w_c)
    S.txt(ax, c0 - 0.28, t_y + 0.22, "hash(key)", fs=12, ha="right", c=w_c)
    S.txt(ax, c1 + 0.28, t_y + 0.22, "hash(key)", fs=12, ha="left", c=w_c)

    bw, gap = 0.80, 0.32
    x0a, tot_a = leaf_row(
        ax, c0, box_y, ("b0\n32/32", "b1\n24/32"),
        w=bw, gap=gap, ecs=(FULL, w_c),
    )
    x0b, tot_b = leaf_row(
        ax, c1, box_y, ("b0\n14/32",), ecs=(w_c,),
    )
    S.line(ax, [(x0a, bar_y), (x0a + tot_a, bar_y)], lw=3.0, c=w_c)
    S.line(ax, [(x0b, bar_y), (x0b + tot_b, bar_y)], lw=3.0, c=w_c)
    arrow(
        ax,
        (x0a + bw, box_y + 0.32),
        (x0a + bw + gap, box_y + 0.32),
        lw=1.3, c=FULL,
    )
    S.txt(ax, c0, lab_y, "L0", fs=14, c=w_c)
    S.txt(ax, c1, lab_y, "L1", fs=14, c=w_c)
    S.txt(ax, x0a + bw / 2, opt_y, "hit / next", fs=12, c=w_c)
    S.txt(ax, x0a + bw + gap + bw / 2, opt_y, "hit / stop", fs=12, c=w_c)
    S.txt(ax, c1, opt_y, "hit / stop", fs=12, c=w_c)

    leg_w, leg_right = 1.52, x_grow + w_grow
    leg_x, leg_y = leg_right - leg_w, 4.22
    for i, (col, name) in enumerate(((v_c, "vertex v"), (w_c, "vertex w"))):
        ly = leg_y - i * 0.28
        S.line(ax, [(leg_x, ly), (leg_x + 0.42, ly)], lw=2.6, c=col)
        S.txt(ax, leg_x + 0.54, ly, name, fs=14, ha="left", c=col)
    B.save(fig, ax, fw, fh, OUT / "lance_lookup")


if __name__ == "__main__":
    fig_lance_lookup()
