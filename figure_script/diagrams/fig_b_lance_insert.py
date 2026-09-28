#!/usr/bin/env python3
"""Insert figures.

lance_insert_a     u then v, dest under v (current)
lance_insert_a_v0  u, v, w with dest on the descriptor line
lance_insert_c     w only, dest stacked (current)

  docker exec lucid_burnell bash -lc '
    source /opt/conda/etc/profile.d/conda.sh &&
    conda activate dynamic-graph &&
    python /raid/jnke/time-series/dynamic_graphs/IPDPS/figure_script/diagrams/fig_b_lance_insert.py
  '
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 20,
    }
)

from lance_fig_common import (
    FS,
    HEAD,
    INK,
    LIVE,
    arrow,
    bucket,
    cell,
    dashed_box,
    h_arrow,
    new_axes,
    rect,
    save,
    txt,
)

OUT = Path(__file__).resolve().parent
DESC_HL = "#6B3FA0"
HL = "#F8D7D0"

SRC_X, SRC_W = 0.14, 0.95
DEG_W, CLS_W, LV_W, ADDR_W = 2.05, 1.22, 1.28, 1.45
DESC_W = DEG_W + CLS_W + LV_W + ADDR_W
HDR_H, VAL_H, BH = 0.56, 1.28, 1.28
GAP = 0.14
PAD = 0.14
BW = 1.95
B_GAP = 0.14
LAB_H = 0.28
TAG_W = 0.70
GROW_HDR, GROW_H = 0.52, 1.32
GROW_TOT = GROW_HDR + GROW_H


def nb_lab(n):
    return "1 bucket" if int(n) == 1 else f"{n} buckets"


def dst_keys(ax, x, y, h, keys):
    size = min(0.52, max(0.28, h - 0.08))
    kgap = 0.10
    cy = y + (h - size) / 2
    for i, k in enumerate(keys):
        cx = x + i * (size + kgap)
        rect(ax, cx, cy, size, size, LIVE, lw=0.7, z=4)
        txt(
            ax, cx + size / 2, cy + size / 2, str(k),
            fs=FS, fw="bold", c="white",
        )


def addr_chip(ax, x, y, w, h, label="addr"):
    pw, ph = min(1.20, w - 0.10), min(0.52, h - 0.08)
    px = x + (w - pw) / 2
    py = y + (h - ph) / 2
    rect(ax, px, py, pw, ph, HEAD, lw=0.9, z=4)
    txt(ax, px + pw / 2, py + ph / 2, label, fs=FS, fw="bold")


def plus_right(ax, x_from, x_to, y, label):
    ax.annotate(
        "",
        xy=(x_to, y),
        xytext=(x_from, y),
        arrowprops=dict(
            arrowstyle="-|>", color=INK, lw=2.0, mutation_scale=20,
        ),
        clip_on=False,
        zorder=6,
    )
    tw = 1.05 if len(label) > 2 else 0.82
    th = 0.54
    mid = 0.5 * (x_from + x_to)
    rect(ax, mid - tw / 2, y - th / 2, tw, th, LIVE, lw=0.85, z=8)
    ax.text(
        mid, y, label,
        ha="center", va="center", fontsize=FS, fontweight="bold",
        color="white", zorder=9, clip_on=False,
    )


def plus_down(ax, x, y_from, y_to, label):
    ax.annotate(
        "",
        xy=(x, y_to),
        xytext=(x, y_from),
        arrowprops=dict(
            arrowstyle="-|>", color=INK, lw=2.0, mutation_scale=20,
        ),
        clip_on=False,
        zorder=6,
    )
    tw = 1.05 if len(label) > 2 else 0.82
    th = 0.54
    mid = 0.5 * (y_from + y_to)
    rect(ax, x - tw / 2, mid - th / 2, tw, th, LIVE, lw=0.85, z=8)
    ax.text(
        x, mid, label,
        ha="center", va="center", fontsize=FS, fontweight="bold",
        color="white", zorder=9, clip_on=False,
    )


def fill(name, hl):
    return HL if name in hl else "white"


def mark_desc(ax, x, y, h):
    rect(ax, x, y, DESC_W, h, "none", ec=DESC_HL, lw=2.0, z=8)
    split = x + DEG_W
    ax.plot(
        [split, split], [y, y + h],
        color=INK, lw=2.6, zorder=9,
        solid_capstyle="butt", clip_on=False,
    )


def card_x(i, card_w, plus_w):
    return SRC_X + SRC_W + 0.06 + i * (card_w + plus_w)


def draw_header(ax, y_banner, hx=None):
    if hx is None:
        hx = SRC_X + SRC_W + 0.08
    loc_w = DESC_W - DEG_W
    cell(
        ax, hx, y_banner, DESC_W, HDR_H,
        "descriptor (16 B)", fc=HEAD, fw="bold", c=DESC_HL,
    )
    cell(
        ax, hx, y_banner - HDR_H, DEG_W, HDR_H,
        "lane 0 (8 B)", fc=HEAD, fw="bold",
    )
    cell(
        ax, hx + DEG_W, y_banner - HDR_H, loc_w, HDR_H,
        "lane 1 (8 B)", fc=HEAD, fw="bold",
    )
    rect(
        ax, hx, y_banner - HDR_H, DESC_W, 2 * HDR_H,
        "none", ec=DESC_HL, lw=2.0, z=8,
    )
    ax.plot(
        [hx + DEG_W, hx + DEG_W], [y_banner - HDR_H, y_banner],
        color=INK, lw=2.6, zorder=9,
        solid_capstyle="butt", clip_on=False,
    )


def draw_fields(
    ax, x, y, deg, cls=None, levels=None, keys=None, hl=(), addr=None,
):
    names = ("deg", "class", "levels", "addr")
    widths = (DEG_W, CLS_W, LV_W, ADDR_W)
    cx = x
    for lab, w in zip(names, widths):
        cell(ax, cx, y + VAL_H, w, HDR_H, lab, fc=HEAD, fw="bold")
        cx += w
    cell(ax, x, y, DEG_W, VAL_H, deg, fc=fill("deg", hl))
    if keys is not None:
        rect(ax, x + DEG_W, y, DESC_W - DEG_W, VAL_H, "white")
        ksize, kgap = 0.52, 0.10
        kt = len(keys) * ksize + (len(keys) - 1) * kgap
        loc_x = x + DEG_W
        loc_w = DESC_W - DEG_W
        dst_keys(ax, loc_x + (loc_w - kt) / 2, y, VAL_H, keys)
    else:
        cell(
            ax, x + DEG_W, y, CLS_W, VAL_H, cls,
            fw="bold", fc=fill("class", hl),
        )
        cell(
            ax, x + DEG_W + CLS_W, y, LV_W, VAL_H, levels,
            fc=fill("levels", hl),
        )
        ax_x = x + DEG_W + CLS_W + LV_W
        cell(
            ax, ax_x, y, ADDR_W, VAL_H, addr,
            fw="bold", fc=fill("addr", hl),
        )
    mark_desc(ax, x, y, VAL_H + HDR_H)


def draw_src(ax, y, h, name):
    cell(ax, SRC_X, y, SRC_W, h, name, fw="bold")


def center_bucket(ax, x, card_w, y, w, n_live, title, occ, nslot, slack):
    bx = x + (card_w - w) / 2
    bucket(
        ax, bx, y, w, BH, n_live, title, occ,
        full=False, fs=7.5, nslot=nslot, show_slack=slack,
    )


def n_buckets(ax, x, card_w, y, occ, labs, names, fulls, label):
    n = len(occ)
    group_w = n * BW + (n - 1) * B_GAP
    bx = x + (card_w - group_w) / 2
    dashed_box(
        ax, bx - PAD, y - PAD,
        group_w + 2 * PAD, BH + PAD + LAB_H,
    )
    txt(ax, bx, y + BH + 0.02, label, fw="bold", ha="left")
    for i, n_live in enumerate(occ):
        bucket(
            ax, bx + i * (BW + B_GAP), y, BW, BH,
            n_live, names[i], labs[i],
            full=fulls[i], fs=7.5,
        )


def growth_row(ax, x, card_w, y, nbs, addrs, hl_slot=None):
    """Four 8 B slots. Last slot is continuation, not a level."""
    labs = ("L0", "L1", "L2", "cont")
    cell(
        ax, x, y + GROW_H, card_w, GROW_HDR,
        "growth row (32 B)", fc=HEAD, fw="bold",
    )
    hl = hl_slot if isinstance(hl_slot, (tuple, list, set)) else (
        () if hl_slot is None else (hl_slot,)
    )
    sw = card_w / 4
    lab_y = y + GROW_H - 0.20
    nb_y = y + 0.18
    addr_mid = 0.5 * (lab_y + nb_y)
    ah = 0.50
    for i, lab in enumerate(labs):
        sx = x + i * sw
        fc = HL if i in hl else "white"
        rect(ax, sx, y, sw, GROW_H, fc)
        txt(ax, sx + sw / 2, lab_y, lab, fs=FS, fw="bold")
        if i == 3:
            txt(ax, sx + sw / 2, addr_mid, "0", fw="bold")
            continue
        nb = nbs[i] if i < len(nbs) else None
        if nb is None:
            continue
        addr_chip(ax, sx, addr_mid - ah / 2, sw, ah, addrs[i])
        txt(ax, sx + sw / 2, nb_y, nb_lab(nb), fs=FS, fw="bold")
    rect(ax, x, y, card_w, GROW_TOT, "none", lw=0.9, z=8)


def no_row(ax, x, card_w, y):
    dashed_box(ax, x, y, card_w, GROW_TOT)
    txt(
        ax, x + card_w / 2, y + GROW_TOT / 2, "no row",
        fw="bold",
    )


def hashed_group(ax, x, y, h, occ, labs, names, fulls, tag="", fs=FS):
    tag_w = TAG_W if tag else 0.0
    if tag:
        txt(ax, x, y + h / 2, tag, fs=FS, fw="bold", ha="left")
    bx = x + tag_w
    n = len(occ)
    gw = n * BW + max(n - 1, 0) * B_GAP
    dashed_box(
        ax, bx - PAD, y - PAD,
        gw + 2 * PAD, h + 2 * PAD,
    )
    for i, n_live in enumerate(occ):
        bucket(
            ax, bx + i * (BW + B_GAP), y, BW, h,
            n_live, names[i], labs[i],
            full=fulls[i], fs=fs, show_slack=False,
        )
    return tag_w + gw


def growth_line(ax, x, y, w, h, nbs, addrs, hl_slot=None):
    labs = ("L0", "L1", "L2", "cont")
    sw = w / 4
    for i, lab in enumerate(labs):
        sx = x + i * sw
        fc = HL if i == hl_slot else "white"
        rect(ax, sx, y, sw, h, fc)
        txt(ax, sx + sw / 2, y + h - 0.09, lab, fs=7.5, fw="bold")
        if i == 3:
            txt(ax, sx + sw / 2, y + 0.14, "0", fs=8, fw="bold")
            continue
        if i >= len(nbs):
            continue
        txt(ax, sx + sw / 2, y + h / 2 - 0.02, addrs[i], fs=8, fw="bold")
        txt(ax, sx + sw / 2, y + 0.10, str(nbs[i]), fs=8, fw="bold")
    rect(ax, x, y, w, h, "none", lw=0.9, z=8)


def fig_uv():
    card_w, plus_w = DESC_W, 0.50
    v_dst_y = 0.12
    v_val_y = v_dst_y + BH + GAP
    u_val_y = v_val_y + VAL_H + HDR_H + 0.18
    y_banner = u_val_y + VAL_H + HDR_H + 0.10 + 0.26
    FH = y_banner + 0.28 + 0.08
    xs = [card_x(i, card_w, plus_w) for i in range(4)]
    dst_w = 0.70
    u_dst_x = xs[1] + card_w + 0.16
    fw = xs[3] + card_w + 0.12
    fig, ax = new_axes(fw, FH)
    draw_header(ax, y_banner)

    draw_src(ax, u_val_y, VAL_H + HDR_H, "u")
    draw_fields(ax, xs[0], u_val_y, "2", keys=(7, 9))
    plus_right(ax, xs[0] + card_w, xs[1], u_val_y + VAL_H / 2, "+1")
    draw_fields(
        ax, xs[1], u_val_y, "3",
        cls="32 B", levels="1", addr="0x1A0",
        hl=("deg", "class", "levels", "addr"),
    )
    h_arrow(ax, xs[1] + card_w, u_dst_x - 0.02, u_val_y + VAL_H / 2)
    bucket(
        ax, u_dst_x, u_val_y, dst_w, VAL_H, 3, "32 B", "3/8",
        full=False, fs=7.5, nslot=8, show_slack=False,
    )

    v_h = (v_val_y + VAL_H + HDR_H) - v_dst_y
    draw_src(ax, v_dst_y, v_h, "v")
    draw_fields(
        ax, xs[0], v_val_y, "5",
        cls="32 B", levels="1", addr="0x180",
    )
    center_bucket(
        ax, xs[0], card_w, v_dst_y, 0.70, 5, "32 B", "5/8", 8, False,
    )
    plus_right(ax, xs[0] + card_w, xs[1], v_val_y + VAL_H / 2, "+4")
    draw_fields(
        ax, xs[1], v_val_y, "9",
        cls="64 B", levels="1", addr="0x2C0",
        hl=("deg", "class", "addr"),
    )
    center_bucket(
        ax, xs[1], card_w, v_dst_y, 1.12, 9, "64 B", "9/16", 16, False,
    )
    plus_right(ax, xs[1] + card_w, xs[2], v_val_y + VAL_H / 2, "+8")
    draw_fields(
        ax, xs[2], v_val_y, "17",
        cls="128 B", levels="1", addr="0x3E0",
        hl=("deg", "class", "addr"),
    )
    center_bucket(
        ax, xs[2], card_w, v_dst_y, 1.48, 17, "128 B", "17/32", 32, False,
    )
    plus_right(ax, xs[2] + card_w, xs[3], v_val_y + VAL_H / 2, "+16")
    draw_fields(
        ax, xs[3], v_val_y, "33",
        cls="128 B", levels="1", addr="0x4F0",
        hl=("deg", "addr"),
    )
    n_buckets(
        ax, xs[3], card_w, v_dst_y,
        (17, 16), ("17/32", "16/32"), ("b0", "b1"),
        (False, False), "",
    )
    save(fig, ax, fw, FH, OUT / "lance_insert_a")


def fig_uv_v0():
    """One update at a time. v: +4 and +8 on one line, hashed
    +16 on the line below. w: +20, then +16 right to deg 86.
    """
    plus_w, dst_gap, lvl_gap = 1.40, 0.34, 0.22
    row_h = VAL_H + HDR_H
    pair_w = TAG_W + 2 * BW + B_GAP
    one_w = TAG_W + BW
    hash_w = 2 * BW + B_GAP
    w_dst = (
        pair_w,
        pair_w + lvl_gap + one_w,
        pair_w + lvl_gap + one_w + lvl_gap + pair_w,
    )
    v_dw = (1.70, 2.45, 3.20)
    stage_gap = 0.72
    vtx_gap = 0.44
    grow_pad = 0.18
    w2_grow_y = grow_pad
    w2_y = w2_grow_y + GROW_TOT + GAP
    w1_grow_y = w2_y + row_h + stage_gap
    w1_y = w1_grow_y + GROW_TOT + GAP
    v2_y = w1_y + row_h + vtx_gap
    v0_y = v2_y + row_h + stage_gap
    u_y = v0_y + row_h + vtx_gap
    y_banner = u_y + row_h + 0.14 + HDR_H
    FH = y_banner + HDR_H + 0.12
    x0 = SRC_X + SRC_W + 0.10
    ux1 = x0 + DESC_W + plus_w
    u_leaf = ux1 + DESC_W + dst_gap
    x1_v = x0 + DESC_W + dst_gap + v_dw[0] + plus_w
    x2_v = x1_v + DESC_W + dst_gap + v_dw[1] + plus_w
    x1_w1 = x0 + DESC_W + dst_gap + pair_w + plus_w
    v_left_dst = x0 + DESC_W + dst_gap
    x1_v2 = v_left_dst + v_dw[2] + plus_w
    x1_w2 = v_left_dst + w_dst[1] + plus_w
    fw = PAD + max(
        u_leaf + v_dw[0],
        x2_v + DESC_W + dst_gap + v_dw[2],
        x1_v2 + DESC_W + dst_gap + hash_w,
        x1_w1 + DESC_W + dst_gap + w_dst[1],
        x1_w2 + DESC_W + dst_gap + w_dst[2],
    )
    fig, ax = new_axes(fw, FH)
    draw_header(ax, y_banner)
    ay_u = u_y + VAL_H / 2
    ay_v0 = v0_y + VAL_H / 2
    ay_v2 = v2_y + VAL_H / 2
    ay_w1 = w1_y + VAL_H / 2
    ay_w2 = w2_y + VAL_H / 2
    bfs = FS

    draw_src(ax, u_y, row_h, "u")
    draw_fields(ax, x0, u_y, "2", keys=(7, 9))
    plus_right(ax, x0 + DESC_W, ux1, ay_u, "+1")
    draw_fields(
        ax, ux1, u_y, "3",
        cls="32 B", levels="1", addr="0x1A0",
        hl=("deg", "class", "levels", "addr"),
    )
    h_arrow(ax, ux1 + DESC_W, u_leaf - 0.02, ay_u)
    bucket(
        ax, u_leaf, u_y, v_dw[0], VAL_H, 3, "32 B", "3/8",
        full=False, fs=bfs, nslot=8, show_slack=False,
    )

    draw_src(ax, v2_y, (v0_y + row_h) - v2_y, "v")
    draw_fields(
        ax, x0, v0_y, "5",
        cls="32 B", levels="1", addr="0x180",
    )
    dx = x0 + DESC_W + dst_gap
    h_arrow(ax, x0 + DESC_W, dx - 0.02, ay_v0)
    bucket(
        ax, dx, v0_y, v_dw[0], VAL_H, 5, "32 B", "5/8",
        full=False, fs=bfs, nslot=8, show_slack=False,
    )
    plus_right(ax, dx + v_dw[0], x1_v, ay_v0, "+4")
    draw_fields(
        ax, x1_v, v0_y, "9",
        cls="64 B", levels="1", addr="0x2C0",
        hl=("deg", "class", "addr"),
    )
    dx = x1_v + DESC_W + dst_gap
    h_arrow(ax, x1_v + DESC_W, dx - 0.02, ay_v0)
    bucket(
        ax, dx, v0_y, v_dw[1], VAL_H, 9, "64 B", "9/16",
        full=False, fs=bfs, nslot=16, show_slack=False,
    )
    plus_right(ax, dx + v_dw[1], x2_v, ay_v0, "+8")
    draw_fields(
        ax, x2_v, v0_y, "17",
        cls="128 B", levels="1", addr="0x3E0",
        hl=("deg", "class", "addr"),
    )
    dx = x2_v + DESC_W + dst_gap
    h_arrow(ax, x2_v + DESC_W, dx - 0.02, ay_v0)
    bucket(
        ax, dx, v0_y, v_dw[2], VAL_H, 17, "128 B", "17/32",
        full=False, fs=bfs, nslot=32, show_slack=False,
    )

    draw_fields(
        ax, x0, v2_y, "17",
        cls="128 B", levels="1", addr="0x3E0",
    )
    dx = x0 + DESC_W + dst_gap
    h_arrow(ax, x0 + DESC_W, dx - 0.02, ay_v2)
    bucket(
        ax, dx, v2_y, v_dw[2], VAL_H, 17, "128 B", "17/32",
        full=False, fs=bfs, nslot=32, show_slack=False,
    )
    plus_right(ax, dx + v_dw[2], x1_v2, ay_v2, "+16")
    draw_fields(
        ax, x1_v2, v2_y, "33",
        cls="128 B", levels="1", addr="0x4F0",
        hl=("deg", "addr"),
    )
    dx = x1_v2 + DESC_W + dst_gap
    h_arrow(ax, x1_v2 + DESC_W, dx - 0.02, ay_v2)
    hashed_group(
        ax, dx, v2_y, VAL_H,
        (17, 16), ("17/32", "16/32"), ("b0", "b1"),
        (False, False),
    )

    draw_src(ax, w2_y, (w1_y + row_h) - w2_y, "w")
    draw_fields(
        ax, x0, w1_y, "50",
        cls="128 B", levels="1", addr="0x800",
    )
    dx = x0 + DESC_W + dst_gap
    h_arrow(ax, x0 + DESC_W, dx - 0.02, ay_w1)
    hashed_group(
        ax, dx, w1_y, VAL_H,
        (22, 28), ("22/32", "28/32"), ("b0", "b1"),
        (False, True), "L0",
    )
    plus_right(ax, dx + pair_w, x1_w1, ay_w1, "+20")
    draw_fields(
        ax, x1_w1, w1_y, "70",
        cls="128 B", levels="2", addr="0x800",
        hl=("deg", "levels"),
    )
    growth_row(
        ax, x1_w1, DESC_W, w1_grow_y,
        (2, 1), ("0x800", "0x910"), hl_slot=1,
    )
    dx = x1_w1 + DESC_W + dst_gap
    h_arrow(ax, x1_w1 + DESC_W, dx - 0.02, ay_w1)
    hashed_group(
        ax, dx, w1_y, VAL_H,
        (28, 28), ("28/32", "28/32"), ("b0", "b1"),
        (True, True), "L0",
    )
    dx += pair_w + lvl_gap
    hashed_group(
        ax, dx, w1_y, VAL_H,
        (14,), ("14/32",), ("b0",), (False,), "L1",
    )

    draw_fields(
        ax, x0, w2_y, "70",
        cls="128 B", levels="2", addr="0x800",
    )
    growth_row(
        ax, x0, DESC_W, w2_grow_y,
        (2, 1), ("0x800", "0x910"), hl_slot=1,
    )
    dx = x0 + DESC_W + dst_gap
    h_arrow(ax, x0 + DESC_W, dx - 0.02, ay_w2)
    hashed_group(
        ax, dx, w2_y, VAL_H,
        (28, 28), ("28/32", "28/32"), ("b0", "b1"),
        (True, True), "L0",
    )
    dx += pair_w + lvl_gap
    hashed_group(
        ax, dx, w2_y, VAL_H,
        (14,), ("14/32",), ("b0",), (False,), "L1",
    )
    plus_right(ax, dx + one_w, x1_w2, ay_w2, "+16")
    draw_fields(
        ax, x1_w2, w2_y, "86",
        cls="128 B", levels="3", addr="0x800",
        hl=("deg", "levels"),
    )
    growth_row(
        ax, x1_w2, DESC_W, w2_grow_y,
        (2, 1, 2), ("0x800", "0x910", "0xA20"), hl_slot=2,
    )
    dx = x1_w2 + DESC_W + dst_gap
    h_arrow(ax, x1_w2 + DESC_W, dx - 0.02, ay_w2)
    hashed_group(
        ax, dx, w2_y, VAL_H,
        (28, 28), ("28/32", "28/32"), ("b0", "b1"),
        (True, True), "L0",
    )
    dx += pair_w + lvl_gap
    hashed_group(
        ax, dx, w2_y, VAL_H,
        (28,), ("28/32",), ("b0",), (True,), "L1",
    )
    dx += one_w + lvl_gap
    hashed_group(
        ax, dx, w2_y, VAL_H,
        (1, 1), ("1/32", "1/32"), ("b0", "b1"),
        (False, False), "L2",
    )
    save(fig, ax, fw, FH, OUT / "lance_insert_a_v0")


def fig_w():
    card_w, plus_w = DESC_W, 0.50
    l2_y = 0.12
    l1_y = l2_y + BH + LAB_H + 0.10
    l0_y = l1_y + BH + LAB_H + 0.10
    grow_y = l0_y + BH + LAB_H + GAP
    val_y = grow_y + GROW_TOT + GAP
    y_banner = val_y + VAL_H + HDR_H + 0.10 + 0.26
    FH = y_banner + 0.28 + 0.08
    xs = [card_x(i, card_w, plus_w) for i in range(3)]
    fw = xs[2] + card_w + 0.12
    fig, ax = new_axes(fw, FH)
    draw_header(ax, y_banner)

    src_h = (val_y + VAL_H + HDR_H) - l2_y
    draw_src(ax, l2_y, src_h, "w")

    draw_fields(
        ax, xs[0], val_y, "50",
        cls="128 B", levels="1", addr="0x800",
    )
    no_row(ax, xs[0], card_w, grow_y)
    n_buckets(
        ax, xs[0], card_w, l0_y,
        (22, 28),
        ("22/32", "28/32"),
        ("b0", "b1"),
        (False, True),
        "L0",
    )
    plus_right(ax, xs[0] + card_w, xs[1], val_y + VAL_H / 2, "+20")

    draw_fields(
        ax, xs[1], val_y, "70",
        cls="128 B", levels="2", addr="0x800",
        hl=("deg", "levels"),
    )
    growth_row(
        ax, xs[1], card_w, grow_y,
        (2, 1), ("0x800", "0x910"), hl_slot=1,
    )
    n_buckets(
        ax, xs[1], card_w, l0_y,
        (28, 28),
        ("28/32", "28/32"),
        ("b0", "b1"),
        (True, True),
        "L0",
    )
    n_buckets(
        ax, xs[1], card_w, l1_y,
        (14,), ("14/32",), ("b0",), (False,), "L1",
    )
    plus_right(ax, xs[1] + card_w, xs[2], val_y + VAL_H / 2, "+16")

    draw_fields(
        ax, xs[2], val_y, "86",
        cls="128 B", levels="3", addr="0x800",
        hl=("deg", "levels"),
    )
    growth_row(
        ax, xs[2], card_w, grow_y,
        (2, 1, 2), ("0x800", "0x910", "0xA20"), hl_slot=2,
    )
    n_buckets(
        ax, xs[2], card_w, l0_y,
        (28, 28),
        ("28/32", "28/32"),
        ("b0", "b1"),
        (True, True),
        "L0",
    )
    n_buckets(
        ax, xs[2], card_w, l1_y,
        (28,), ("28/32",), ("b0",), (True,), "L1",
    )
    n_buckets(
        ax, xs[2], card_w, l2_y,
        (1, 1), ("1/32", "1/32"), ("b0", "b1"),
        (False, False), "L2",
    )
    save(fig, ax, fw, FH, OUT / "lance_insert_c")


def main():
    fig_uv()
    fig_uv_v0()
    fig_w()


if __name__ == "__main__":
    main()
