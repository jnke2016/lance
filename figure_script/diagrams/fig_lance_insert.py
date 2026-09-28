#!/usr/bin/env python3
"""LANCE insert figure. Trimmed: u, v, and w through +20.

Drops w's second row (the L2 geometric doubling). Labels use bkt.
Writes lance_insert.pdf and lance_insert.png.

  docker exec lucid_burnell bash -lc '
    source /opt/conda/etc/profile.d/conda.sh &&
    conda activate dynamic-graph &&
    python /raid/jnke/time-series/dynamic_graphs/IPDPS/figure_script/diagrams/fig_lance_insert.py
  '
"""

from math import log2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fig_b_lance_insert as B
import lance_fig_common as C

C.FS = 19
B.FS = 19
B.nb_lab = lambda n: f"{n} bkt" if int(n) <= 1 else f"{n} bkts"

OUT = Path(__file__).resolve().parent


def pack_root(ax, x, y, w, h, addr, nb, fc):
    B.rect(ax, x, y, w, h, fc)
    B.txt(
        ax, x + 0.07, y + h / 2,
        f"{addr} | {B.nb_lab(nb)}",
        fs=B.FS, fw="bold", ha="left",
    )


def draw_fields(
    ax, x, y, deg, cls=None, levels=None, keys=None, hl=(),
    addr=None, nb0=0,
):
    names = ("deg", "class", "levels", "root")
    widths = (B.DEG_W, B.CLS_W, B.LV_W, B.ADDR_W)
    cx = x
    for lab, w in zip(names, widths):
        B.cell(ax, cx, y + B.VAL_H, w, B.HDR_H, lab, fc=B.HEAD, fw="bold")
        cx += w
    B.cell(ax, x, y, B.DEG_W, B.VAL_H, deg, fc=B.fill("deg", hl))
    if keys is not None:
        B.rect(ax, x + B.DEG_W, y, B.DESC_W - B.DEG_W, B.VAL_H, "white")
        ksize, kgap = 0.52, 0.10
        kt = len(keys) * ksize + (len(keys) - 1) * kgap
        loc_x = x + B.DEG_W
        loc_w = B.DESC_W - B.DEG_W
        B.dst_keys(ax, loc_x + (loc_w - kt) / 2, y, B.VAL_H, keys)
    else:
        B.cell(
            ax, x + B.DEG_W, y, B.CLS_W, B.VAL_H, cls,
            fw="bold", fc=B.fill("class", hl),
        )
        B.cell(
            ax, x + B.DEG_W + B.CLS_W, y, B.LV_W, B.VAL_H, levels,
            fc=B.fill("levels", hl),
        )
        ax_x = x + B.DEG_W + B.CLS_W + B.LV_W
        pack_root(
            ax, ax_x, y, B.ADDR_W, B.VAL_H, addr, nb0,
            B.fill("root", hl),
        )
    B.mark_desc(ax, x, y, B.VAL_H + B.HDR_H)


def draw_header(ax, y_banner, hx):
    loc_w = B.DESC_W - B.DEG_W
    B.cell(
        ax, hx, y_banner, B.DESC_W, B.HDR_H,
        "descriptor (16 B)", fc=B.HEAD, fw="bold", c=B.DESC_HL,
    )
    B.rect(ax, hx, y_banner - B.HDR_H, B.DEG_W, B.HDR_H, B.HEAD)
    B.txt(
        ax, hx + B.DEG_W / 2, y_banner - B.HDR_H / 2,
        "lane 0 (8 B)", fs=14, fw="bold",
    )
    B.rect(ax, hx + B.DEG_W, y_banner - B.HDR_H, loc_w, B.HDR_H, B.HEAD)
    B.txt(
        ax, hx + B.DEG_W + loc_w / 2, y_banner - B.HDR_H / 2,
        "lane 1 (8 B)", fs=14, fw="bold",
    )
    B.rect(
        ax, hx, y_banner - B.HDR_H, B.DESC_W, 2 * B.HDR_H,
        "none", ec=B.DESC_HL, lw=2.0, z=8,
    )
    ax.plot(
        [hx + B.DEG_W, hx + B.DEG_W],
        [y_banner - B.HDR_H, y_banner],
        color=B.INK, lw=2.6, zorder=9,
        solid_capstyle="butt", clip_on=False,
    )


def growth_stack(ax, x, y, nbs, addrs, hl=()):
    """Header plus four equal rows, flush. y is the bottom.
    """
    gw = B.ADDR_W
    sh = B.VAL_H
    body_h = 4 * sh
    tot = B.GROW_HDR + body_h
    B.cell(
        ax, x, y + body_h, gw, B.GROW_HDR,
        "growth (32 B)", fc=B.HEAD, fw="bold",
    )
    l0_y, l1_y, l2_y, cont_y = y + 3 * sh, y + 2 * sh, y + sh, y
    pack_root(
        ax, x, l0_y, gw, sh, addrs[0], nbs[0],
        B.HL if 0 in hl else "white",
    )
    pack_root(
        ax, x, l1_y, gw, sh, addrs[1], nbs[1],
        B.HL if 1 in hl else "white",
    )
    B.rect(ax, x, l2_y, gw, sh, "white")
    B.rect(ax, x, cont_y, gw, sh, "white")
    B.rect(ax, x, y, gw, tot, "none", lw=0.9, z=8)
    centers = (l0_y + sh / 2, l1_y + sh / 2)
    unused = (l2_y + sh / 2, cont_y + sh / 2)
    return gw, tot, centers, unused


def dest_hashed(ax, x, cy, occ, labs, names, fulls):
    h = B.VAL_H - 0.08
    y = cy - h / 2
    n = len(occ)
    gw = n * B.BW + max(n - 1, 0) * B.B_GAP
    pad = 0.03
    B.dashed_box(ax, x - pad, y - pad, gw + 2 * pad, h + 2 * pad)
    for i, n_live in enumerate(occ):
        B.bucket(
            ax, x + i * (B.BW + B.B_GAP), y, B.BW, h,
            n_live, names[i], labs[i],
            full=fulls[i], fs=B.FS, show_slack=False,
        )


def fig_lance_insert():
    B.VAL_H = B.HDR_H
    B.DEG_W = 1.30
    B.LV_W = 0.95
    B.ADDR_W = 2.22
    B.DESC_W = B.DEG_W + B.CLS_W + B.LV_W + B.ADDR_W
    plus_w, dst_gap, lvl_gap = 1.40, 0.34, 0.22
    row_h = B.VAL_H + B.HDR_H
    w32 = 1.70
    v_dw = (w32, w32 * log2(64) / log2(32), w32 * log2(128) / log2(32))
    B.BW = v_dw[2]
    pair_w = B.TAG_W + 2 * B.BW + B.B_GAP
    one_w = B.TAG_W + B.BW
    hash_w = 2 * B.BW + B.B_GAP
    stage_gap = 0.72
    vtx_gap = 0.44
    grow_pad = 0.18
    B.GROW_HDR = B.HDR_H
    n_body = 4
    slot_h = B.VAL_H
    grow_tot = B.GROW_HDR + n_body * slot_h
    w1_grow_y = grow_pad
    w1_y = w1_grow_y + grow_tot - row_h
    v2_y = w1_y + row_h + vtx_gap
    v0_y = v2_y + row_h + stage_gap
    u_y = v0_y + row_h + vtx_gap
    y_banner = u_y + row_h + 0.14 + B.HDR_H
    FH = y_banner + B.HDR_H + 0.12
    tag_gap = 0.58
    x0 = B.SRC_X + B.SRC_W + tag_gap
    ux1 = x0 + B.DESC_W + plus_w
    u_leaf = ux1 + B.DESC_W + dst_gap
    x1_v = x0 + B.DESC_W + dst_gap + v_dw[0] + plus_w
    x2_v = x1_v + B.DESC_W + dst_gap + v_dw[1] + plus_w
    w_plus = plus_w + 0.22
    x1_w1 = x0 + B.DESC_W + dst_gap + pair_w + w_plus
    v_left_dst = x0 + B.DESC_W + dst_gap
    x1_v2 = v_left_dst + v_dw[2] + plus_w
    x_grow = x1_w1 + B.DESC_W + dst_gap
    grow_w = B.ADDR_W
    fw = B.PAD + max(
        u_leaf + v_dw[0],
        x2_v + B.DESC_W + dst_gap + v_dw[2],
        x1_v2 + B.DESC_W + dst_gap + hash_w,
        x_grow + grow_w + dst_gap + 0.16 + pair_w + 0.30,
    )
    fig, ax = B.new_axes(fw, FH)
    draw_header(ax, y_banner, hx=x0)
    ay_u = u_y + B.VAL_H / 2
    ay_v0 = v0_y + B.VAL_H / 2
    ay_v2 = v2_y + B.VAL_H / 2
    ay_w1 = w1_y + B.VAL_H / 2
    bfs = B.FS

    B.draw_src(ax, u_y, row_h, "u")
    draw_fields(ax, x0, u_y, "2", keys=(7, 9))
    B.plus_right(ax, x0 + B.DESC_W, ux1, ay_u, "+1")
    draw_fields(
        ax, ux1, u_y, "3",
        cls="32 B", levels="1", addr="0x1A0",
        hl=("deg", "class", "levels", "root"),
    )
    B.h_arrow(ax, ux1 + B.DESC_W, u_leaf - 0.02, ay_u)
    B.bucket(
        ax, u_leaf, u_y, v_dw[0], B.VAL_H, 3, "32 B", "3/8",
        full=False, fs=bfs, nslot=8, show_slack=False,
    )

    B.draw_src(ax, v2_y, (v0_y + row_h) - v2_y, "v")
    tx = B.SRC_X + B.SRC_W + tag_gap / 2
    B.txt(ax, tx, v0_y + row_h / 2, "(1)", fs=B.FS, fw="bold")
    B.txt(ax, tx, v2_y + row_h / 2, "(2)", fs=B.FS, fw="bold")
    draw_fields(
        ax, x0, v0_y, "5",
        cls="32 B", levels="1", addr="0x180",
    )
    dx = x0 + B.DESC_W + dst_gap
    B.h_arrow(ax, x0 + B.DESC_W, dx - 0.02, ay_v0)
    B.bucket(
        ax, dx, v0_y, v_dw[0], B.VAL_H, 5, "32 B", "5/8",
        full=False, fs=bfs, nslot=8, show_slack=False,
    )
    B.plus_right(ax, dx + v_dw[0], x1_v, ay_v0, "+4")
    draw_fields(
        ax, x1_v, v0_y, "9",
        cls="64 B", levels="1", addr="0x2C0",
        hl=("deg", "class", "root"),
    )
    dx = x1_v + B.DESC_W + dst_gap
    B.h_arrow(ax, x1_v + B.DESC_W, dx - 0.02, ay_v0)
    B.bucket(
        ax, dx, v0_y, v_dw[1], B.VAL_H, 9, "64 B", "9/16",
        full=False, fs=bfs, nslot=16, show_slack=False,
    )
    B.plus_right(ax, dx + v_dw[1], x2_v, ay_v0, "+8")
    draw_fields(
        ax, x2_v, v0_y, "17",
        cls="128 B", levels="1", addr="0x3E0",
        hl=("deg", "class", "root"),
    )
    dx = x2_v + B.DESC_W + dst_gap
    B.h_arrow(ax, x2_v + B.DESC_W, dx - 0.02, ay_v0)
    B.bucket(
        ax, dx, v0_y, v_dw[2], B.VAL_H, 17, "128 B", "17/32",
        full=False, fs=bfs, nslot=32, show_slack=False,
    )

    draw_fields(
        ax, x0, v2_y, "17",
        cls="128 B", levels="1", addr="0x3E0",
    )
    dx = x0 + B.DESC_W + dst_gap
    B.h_arrow(ax, x0 + B.DESC_W, dx - 0.02, ay_v2)
    B.bucket(
        ax, dx, v2_y, v_dw[2], B.VAL_H, 17, "128 B", "17/32",
        full=False, fs=bfs, nslot=32, show_slack=False,
    )
    B.plus_right(ax, dx + v_dw[2], x1_v2, ay_v2, "+16")
    draw_fields(
        ax, x1_v2, v2_y, "33",
        cls="128 B", levels="1", addr="0x4F0",
        nb0=2, hl=("deg", "root"),
    )
    dx = x1_v2 + B.DESC_W + dst_gap
    B.h_arrow(ax, x1_v2 + B.DESC_W, dx - 0.02, ay_v2)
    B.hashed_group(
        ax, dx, v2_y, B.VAL_H,
        (17, 16), ("17/32", "16/32"), ("b0", "b1"),
        (False, False),
    )

    B.draw_src(ax, w1_y, row_h, "w")
    draw_fields(
        ax, x0, w1_y, "50",
        cls="128 B", levels="1", addr="0x800",
        nb0=2,
    )
    dx = x0 + B.DESC_W + dst_gap
    B.h_arrow(ax, x0 + B.DESC_W, dx - 0.02, ay_w1)
    B.hashed_group(
        ax, dx, w1_y, B.VAL_H,
        (32, 18), ("32/32", "18/32"), ("b0", "b1"),
        (True, False), "L0",
    )
    B.plus_right(ax, dx + pair_w + 0.16, x1_w1, ay_w1, "+20")
    draw_fields(
        ax, x1_w1, w1_y, "70",
        cls="128 B", levels="2", addr="0xC00",
        nb0=3, hl=("deg", "levels", "root"),
    )
    grow_w, _, cy, unused = growth_stack(
        ax, x_grow, w1_grow_y,
        (2, 1), ("0x800", "0x910"), hl=(0, 1),
    )
    B.h_arrow(ax, x1_w1 + B.DESC_W, x_grow - 0.02, ay_w1)
    bx = x_grow + grow_w + dst_gap + 0.16
    B.h_arrow(ax, x_grow + grow_w, bx - 0.02, cy[0])
    dest_hashed(
        ax, bx, cy[0],
        (32, 24), ("32/32", "24/32"), ("b0", "b1"),
        (True, False),
    )
    B.txt(
        ax, bx + 2 * B.BW + B.B_GAP + 0.34, cy[0],
        "L0", fs=B.FS, fw="bold", ha="left",
    )
    B.h_arrow(ax, x_grow + grow_w, bx - 0.02, cy[1])
    dest_hashed(
        ax, bx, cy[1],
        (14,), ("14/32",), ("b0",), (False,),
    )
    B.txt(
        ax, bx + B.BW + 0.34, cy[1],
        "L1", fs=B.FS, fw="bold", ha="left",
    )
    lx = x_grow + grow_w + 0.16
    B.txt(ax, lx, unused[0], "L2", fs=B.FS, fw="bold", ha="left")
    B.txt(ax, lx, unused[1], "cont  0", fs=B.FS, fw="bold", ha="left")
    B.save(fig, ax, fw, FH, OUT / "lance_insert")


if __name__ == "__main__":
    fig_lance_insert()
