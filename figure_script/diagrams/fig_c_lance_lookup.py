#!/usr/bin/env python3
"""Figure C: lookup cascade. Home FULL continues; slack stops. Then L1.

  docker exec lucid_burnell bash -lc '
    source /opt/conda/etc/profile.d/conda.sh &&
    conda activate dynamic-graph &&
    python /raid/jnke/time-series/dynamic_graphs/IPDPS/figure_script/diagrams/fig_c_lance_lookup.py
  '
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lance_fig_common import (
    FULL,
    INK,
    LIVE,
    bucket,
    dashed_box,
    h_arrow,
    header_cells,
    legend,
    new_axes,
    numbered,
    save,
    src_deg,
    txt,
    arrow,
    rect,
)

OUT = Path(__file__).resolve().parent


def four_buckets(ax, x, y, bw, gap, bh, occ, labs, names, fulls):
    xs = []
    for i, n_live in enumerate(occ):
        bx = x + i * (bw + gap)
        xs.append(bx)
        bucket(ax, bx, y, bw, bh, n_live, names[i], labs[i], full=fulls[i])
    return xs


def main():
    FW, FH = 7.16, 4.55
    fig, ax = new_axes(FW, FH)

    desc_x, vtx_w, deg_w = 0.38, 0.50, 0.64
    desc_w = vtx_w + deg_w
    hdr_h, bh = 0.24, 0.56
    store_x, right, gap, pad = 1.80, 7.00, 0.10, 0.07
    bw = (right - store_x - 3 * gap) / 4
    dash_w = 4 * bw + 3 * gap + 2 * pad
    k_w, k_h = 0.28, 0.28

    # --- (a) cascade inside L0: 50 home is b1 FULL, then b2 slack stop ---
    a_hdr = FH - 0.16 - hdr_h
    a_y = a_hdr - 0.42 - bh
    txt(ax, 0.18, a_y + bh / 2, "(a)", fs=11, fw="bold")
    header_cells(ax, [
        (desc_x, a_hdr, vtx_w, hdr_h, "src"),
        (desc_x + vtx_w, a_hdr, deg_w, hdr_h, "deg"),
        (store_x, a_hdr, 0.50, hdr_h, "dst"),
    ])
    src_deg(ax, desc_x, a_y, vtx_w, deg_w, bh, "w", "100")
    h_arrow(ax, desc_x + desc_w, store_x - 0.08, a_y + bh / 2)
    dashed_box(ax, store_x - pad, a_y - pad, dash_w, bh + 2 * pad)
    xs = four_buckets(
        ax, store_x, a_y, bw, gap, bh,
        (22, 28, 24, 22),
        ("22/32", "FULL", "24/32", "22/32"),
        ("b0", "b1", "b2", "b3"),
        (False, True, False, False),
    )
    b1_cx = xs[1] + bw / 2
    b2_cx = xs[2] + bw / 2
    ky = a_y + bh + 0.06
    rect(ax, b1_cx - k_w / 2, ky, k_w, k_h, LIVE, lw=0.7, z=4)
    txt(ax, b1_cx, ky + k_h / 2, "50", fs=8, fw="bold", c="white")
    numbered(ax, b1_cx - 0.24, ky + k_h / 2, 1)
    numbered(ax, (xs[1] + bw + xs[2]) / 2, a_y - 0.20, 2)
    arrow(ax, (b1_cx, ky), (b1_cx, a_y + bh), lw=0.9)
    arrow(ax, (xs[1] + bw, a_y + bh / 2), (xs[2], a_y + bh / 2), lw=1.0)
    txt(ax, b2_cx + 0.28, a_y - 0.20, "stop", fs=8, fw="bold", c=FULL)

    # --- (b) L0 all FULL, cascade to L1, hit 77 ---
    b_hdr = a_y - 0.52
    b_l0 = b_hdr - 0.10 - bh
    bh1 = 0.46
    b_l1 = b_l0 - 0.40 - bh1
    txt(ax, 0.18, b_l0 + bh / 2, "(b)", fs=11, fw="bold")
    header_cells(ax, [
        (desc_x, b_hdr, vtx_w, hdr_h, "src"),
        (desc_x + vtx_w, b_hdr, deg_w, hdr_h, "deg"),
        (store_x, b_hdr, 0.50, hdr_h, "dst"),
    ])
    src_deg(ax, desc_x, b_l0, vtx_w, deg_w, bh, "w", "113")
    h_arrow(ax, desc_x + desc_w, store_x - 0.08, b_l0 + bh / 2)
    txt(ax, store_x - 0.28, b_l0 + bh / 2, "L0", fs=8, fw="bold")
    dashed_box(ax, store_x - pad, b_l0 - pad, dash_w, bh + 2 * pad)
    four_buckets(
        ax, store_x, b_l0, bw, gap, bh,
        (28, 28, 28, 28),
        ("FULL", "FULL", "FULL", "FULL"),
        ("b0", "b1", "b2", "b3"),
        (True, True, True, True),
    )
    txt(ax, store_x - 0.28, b_l1 + bh1 / 2, "L1", fs=8, fw="bold")
    gap1 = 0.06
    bw1 = (right - store_x - 7 * gap1) / 8
    dashed_box(
        ax, store_x - pad, b_l1 - pad,
        8 * bw1 + 7 * gap1 + 2 * pad, bh1 + 2 * pad,
    )
    for i in range(8):
        n_live = 1 if i == 0 else 0
        occ = "1/32" if i == 0 else ""
        name = "b0" if i == 0 else ("b7" if i == 7 else "")
        bucket(
            ax, store_x + i * (bw1 + gap1), b_l1, bw1, bh1,
            n_live, name, occ, full=False,
        )
    l1_cx = store_x + bw1 / 2
    numbered(ax, store_x + 2 * bw + 1.5 * gap, b_l0 - 0.20, 1)
    numbered(ax, l1_cx + 0.38, b_l1 + bh1 + 0.14, 2)
    arrow(
        ax,
        (store_x + 2 * bw + 1.5 * gap, b_l0 - pad),
        (l1_cx, b_l1 + bh1),
        lw=1.0,
    )
    txt(ax, l1_cx + 0.62, b_l1 + bh1 + 0.14, "hit", fs=8, fw="bold")

    legend(ax, fig, store_x + 4 * bw + 3 * gap + pad, a_hdr + hdr_h - 0.02)
    save(fig, ax, FW, FH, OUT / "lance_lookup")


if __name__ == "__main__":
    main()
