#!/usr/bin/env python3
"""Figure A (v1): LANCE per-vertex layout, degree shown as 4 B.

16 B descriptor, two lanes. Lane 0 is degree. Lane 1 is the
locator: class, levels, then addr. Addr points at the dst leaf.
Inline vertices keep the keys in lane 1 instead.

  docker exec lucid_burnell bash -lc '
    source /opt/conda/etc/profile.d/conda.sh &&
    conda activate dynamic-graph &&
    python /raid/jnke/time-series/dynamic_graphs/IPDPS/figure_script/diagrams/fig_a_lance_layout.py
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
        "font.size": 12,
    }
)

from lance_fig_common import (
    FS,
    FULL,
    HEAD,
    INK,
    LIVE,
    SLACK,
    bucket,
    cell,
    h_arrow,
    new_axes,
    rect,
    save,
    txt,
)

import lance_fig_common as C

OUT = Path(__file__).resolve().parent
DESC_HL = "#6B3FA0"

FS = 14
C.FS = FS


def dst_keys(ax, x, y, h, keys):
    size = 0.28
    gap = 0.06
    cy = y + (h - size) / 2
    for i, k in enumerate(keys):
        cx = x + i * (size + gap)
        rect(ax, cx, cy, size, size, LIVE, lw=0.7, z=4)
        txt(
            ax, cx + size / 2, cy + size / 2, str(k),
            fs=8, fw="bold", c="white",
        )


def dst_legend(ax, fig, dash_right, y_top, swatch=0.22):
    fig.canvas.draw()
    inv = ax.transData.inverted()
    probe = ax.text(0, 0, "slack", fontsize=FS, fontweight="bold", alpha=0)
    slack_w = probe.get_window_extent(
        fig.canvas.get_renderer()
    ).transformed(inv).width
    probe.remove()
    label_x = dash_right - slack_w
    lx = label_x - 0.08 - swatch
    items = (
        (LIVE, INK, "key", INK),
        ("white", FULL, "Full", FULL),
    )
    for i, (fc, ec, lab, tc) in enumerate(items):
        ly = y_top - i * 0.36
        rect(ax, lx, ly, swatch, swatch, fc, ec=ec, lw=1.15 if i == 2 else 0.6)
        txt(
            ax, label_x, ly + swatch / 2, lab,
            fs=FS, fw="bold", ha="left", c=tc,
        )


def addr_cell(ax, x, y, w, h, label):
    rect(ax, x, y, w, h, "white")
    pw, ph = w - 0.18, 0.32
    px = x + (w - pw) / 2
    py = y + (h - ph) / 2
    rect(ax, px, py, pw, ph, HEAD, lw=0.9, z=4)
    txt(ax, px + pw / 2, py + ph / 2, label, fs=10, fw="bold")


def main():
    FW, FH = 6.80, 3.36
    fig, ax = new_axes(FW, FH)

    src_x, src_w = 0.10, 0.46
    deg_w, cls_w, lv_w, addr_w = 1.10, 0.70, 0.82, 1.34
    deg_x = src_x + src_w
    cls_x = deg_x + deg_w
    lv_x = cls_x + cls_w
    addr_x = lv_x + lv_w
    loc_w = cls_w + lv_w + addr_w
    desc_w = deg_w + loc_w
    store_x, gap, pad = 4.72, 0.08, 0.07
    bw = 0.82
    arr_x1 = store_x - 0.08
    banner_h, lane_h, hdr_h, bh = 0.28, 0.28, 0.30, 0.56
    row_gap = 0.14

    banner_y = FH - 0.10 - banner_h
    lane_y = banner_y - lane_h
    hdr_y = lane_y - hdr_h
    y_u = hdr_y - 0.08 - bh
    y_v = y_u - row_gap - bh
    y_w = y_v - row_gap - bh

    cell(
        ax, deg_x, banner_y, desc_w, banner_h,
        "descriptor (16 B)", fc=HEAD, fw="bold", c=DESC_HL,
    )
    cell(ax, deg_x, lane_y, deg_w, lane_h, "", fc=HEAD)
    txt(
        ax, deg_x + deg_w / 2, lane_y + lane_h / 2,
        "lane 0 (8 B)", fs=12, fw="bold",
    )
    cell(ax, cls_x, lane_y, loc_w, lane_h, "", fc=HEAD)
    txt(
        ax, cls_x + loc_w / 2, lane_y + lane_h / 2,
        "lane 1 (8 B)", fs=12, fw="bold",
    )
    rect(
        ax, deg_x, y_w, desc_w, banner_y + banner_h - y_w,
        "none", ec=DESC_HL, lw=2.0, z=8,
    )
    ax.plot(
        [cls_x, cls_x], [y_w, lane_y + lane_h],
        color=INK, lw=2.6, zorder=9,
        solid_capstyle="butt", clip_on=False,
    )

    deg_l = deg_w / 2
    deg_r = deg_w - deg_l

    cell(ax, src_x, hdr_y, src_w, hdr_h, "src", fc=HEAD, fw="bold")
    cell(ax, deg_x, hdr_y, deg_l, hdr_h, "deg", fc=HEAD, fw="bold")
    rect(ax, deg_x + deg_l, hdr_y, deg_r, hdr_h, HEAD)
    txt(
        ax, deg_x + deg_l + deg_r / 2, hdr_y + hdr_h / 2,
        "reserved", fs=8, c="#666666",
    )
    cell(ax, cls_x, hdr_y, cls_w, hdr_h, "class", fc=HEAD, fw="bold")
    cell(ax, lv_x, hdr_y, lv_w, hdr_h, "levels", fc=HEAD, fw="bold")
    cell(ax, addr_x, hdr_y, addr_w, hdr_h, "root", fc=HEAD, fw="bold")
    cell(ax, store_x, hdr_y, 0.50, hdr_h, "dst", fc=HEAD, fw="bold")

    for name, deg, y in (("u", "2", y_u), ("v", "5", y_v), ("w", "50", y_w)):
        cell(ax, src_x, y, src_w, bh, name, fw="bold")
        cell(ax, deg_x, y, deg_l, bh, deg)
        rect(ax, deg_x + deg_l, y, deg_r, bh, "#F7F7F7")

    rect(ax, cls_x, y_u, loc_w, bh, "white")
    ksize, kgap = 0.28, 0.06
    kt = 2 * ksize + kgap
    dst_keys(ax, cls_x + (loc_w - kt) / 2, y_u, bh, (7, 9))

    cell(ax, cls_x, y_v, cls_w, bh, "32 B", fw="bold")
    cell(ax, lv_x, y_v, lv_w, bh, "1")
    addr_cell(ax, addr_x, y_v, addr_w, bh, "0x180 | 0 bkt")
    h_arrow(ax, addr_x + addr_w, arr_x1, y_v + bh / 2)
    bucket(
        ax, store_x, y_v, bw, bh, 5, "32 B", "5/8",
        full=False, fs=7.5, nslot=8, show_slack=False,
    )

    cell(ax, cls_x, y_w, cls_w, bh, "128 B", fw="bold")
    cell(ax, lv_x, y_w, lv_w, bh, "1")
    addr_cell(ax, addr_x, y_w, addr_w, bh, "0x800 | 2 bkts")
    h_arrow(ax, addr_x + addr_w, arr_x1, y_w + bh / 2)
    occ = (32, 18)
    labs = ("32/32", "18/32")
    names = ("b0", "b1")
    rect(
        ax, store_x - pad, y_w - pad,
        2 * bw + gap + 2 * pad, bh + 2 * pad,
        "none", lw=0.7, ls=(0, (2.4, 1.6)), z=1,
    )
    for i, n_live in enumerate(occ):
        bucket(
            ax, store_x + i * (bw + gap), y_w, bw, bh,
            n_live, names[i], labs[i], full=(i == 0), fs=7.5,
            show_slack=False,
        )

    dash_right = store_x + 2 * bw + gap + pad
    dst_legend(
        ax, fig, dash_right,
        banner_y + (banner_h - 0.22) / 2,
    )
    save(fig, ax, FW, FH, OUT / "lance_layout_v1")


if __name__ == "__main__":
    main()
