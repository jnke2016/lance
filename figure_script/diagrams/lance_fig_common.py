#!/usr/bin/env python3
"""Shared drawing for LANCE paper figures. Matches fig_a_lance_layout.py."""

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

INK = "#111111"
RULE = "#B0B0B0"
LIVE = "#3D5A80"
PAD = "#FFFFFF"
SLACK = "#E8C96A"
HEAD = "#F0F0F0"
FULL = "#B71C1C"
NSLOT = 32
LOAD = 28
FS = 20


def rect(ax, x, y, w, h, fc, ec=INK, lw=0.8, z=2, ls="-"):
    p = Rectangle(
        (x, y),
        w,
        h,
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=z,
        joinstyle="miter",
        clip_on=False,
    )
    ax.add_patch(p)
    return p


def txt(ax, x, y, s, fs=FS, fw="normal", c=INK, ha="center", va="center"):
    ax.text(
        x, y, s,
        fontsize=fs, fontweight=fw, color=c,
        ha=ha, va=va, zorder=7, clip_on=False,
    )


def h_arrow(ax, x0, x1, y, lw=0.9):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y), (x1, y),
            arrowstyle="-|>", mutation_scale=8,
            linewidth=lw, color=INK, zorder=6,
            shrinkA=0, shrinkB=0, clip_on=False,
        )
    )


def arrow(ax, p0, p1, lw=0.9, rad=0.0):
    kw = dict(
        arrowstyle="-|>",
        mutation_scale=8,
        linewidth=lw,
        color=INK,
        zorder=6,
        shrinkA=0,
        shrinkB=0,
        clip_on=False,
    )
    if rad:
        kw["connectionstyle"] = f"arc3,rad={rad}"
    ax.add_patch(FancyArrowPatch(p0, p1, **kw))


def slot_fill(i, n_live, load, show_slack):
    if i < n_live:
        return LIVE
    if show_slack and i >= load:
        return SLACK
    return PAD


def bucket(
    ax, x, y, w, h, n_live, name="", occ="", full=False, fs=7.5,
    nslot=32, show_slack=True,
):
    hh = 0.20 if fs < 10 else min(0.44, max(0.22, h - 0.22))
    sh = h - hh
    sw = w / nslot
    load = (nslot - nslot // 8) if show_slack else nslot
    outer = FULL if full else INK
    for i in range(nslot):
        rect(
            ax, x + i * sw, y, sw, sh,
            slot_fill(i, n_live, load, show_slack),
            ec="none", lw=0, z=3,
        )
    for i in range(1, nslot):
        xx = x + i * sw
        ax.plot(
            [xx, xx], [y, y + sh],
            color=INK if (show_slack and i == load) else RULE,
            lw=0.9 if (show_slack and i == load) else 0.35,
            zorder=4,
            solid_capstyle="butt", clip_on=False,
        )
    rect(ax, x, y + sh, w, hh, HEAD, ec="none", lw=0, z=3)
    ax.plot(
        [x, x + w], [y + sh, y + sh],
        color=outer, lw=0.6, zorder=5, clip_on=False,
    )
    rect(ax, x, y, w, h, "none", ec=outer, lw=1.15 if full else 0.9, z=5)
    if name:
        txt(ax, x + 0.07, y + sh + hh / 2, name, fs=fs, fw="bold", ha="left")
    if occ:
        txt(
            ax, x + w - 0.07, y + sh + hh / 2, occ,
            fs=fs, fw="bold" if full else "normal",
            c=FULL if full else INK, ha="right",
        )
    return sw, sh, hh


def dashed_box(ax, x, y, w, h):
    rect(ax, x, y, w, h, "none", lw=0.7, z=1, ls=(0, (2.4, 1.6)))


def src_deg(ax, x, y, vtx_w, deg_w, h, src, deg):
    rect(ax, x, y, vtx_w, h, "white")
    rect(ax, x + vtx_w, y, deg_w, h, "white")
    txt(ax, x + vtx_w / 2, y + h / 2, src, fs=FS, fw="bold")
    txt(ax, x + vtx_w + deg_w / 2, y + h / 2, deg, fs=FS)


def cell(ax, x, y, w, h, s, fc="white", fw="normal", c=INK, hl=False):
    fill = "#D6E4F0" if hl else fc
    rect(ax, x, y, w, h, fill)
    if s:
        txt(ax, x + w / 2, y + h / 2, s, fs=FS, fw=fw, c=c)


def chips(ax, x, y, w, h, keys, size=0.30):
    n = len(keys)
    gap = 0.08
    total = n * size + (n - 1) * gap
    x0 = x + max((w - total) / 2, 0.06)
    cy = y + (h - size) / 2
    for i, k in enumerate(keys):
        cx = x0 + i * (size + gap)
        rect(ax, cx, cy, size, size, LIVE, lw=0.8, z=4)
        txt(
            ax, cx + size / 2, cy + size / 2, str(k),
            fw="bold", c="white",
        )


def header_cells(ax, items):
    for x, y, w, h, lab in items:
        rect(ax, x, y, w, h, HEAD)
        txt(ax, x + w / 2, y + h / 2, lab, fs=FS, fw="bold")


def legend(ax, fig, dash_right, y_top, swatch=0.22):
    fig.canvas.draw()
    inv = ax.transData.inverted()
    probe = ax.text(0, 0, "slack", fontsize=FS, fontweight="bold", alpha=0)
    slack_w = probe.get_window_extent(fig.canvas.get_renderer()).transformed(inv).width
    probe.remove()
    label_x = dash_right - slack_w
    lx = label_x - 0.08 - swatch
    for i, (fc, lab, tc) in enumerate(
        ((LIVE, "key", INK), (SLACK, "slack", "#7A5A00"))
    ):
        ly = y_top - i * 0.36
        rect(ax, lx, ly, swatch, swatch, fc, lw=0.6)
        txt(ax, label_x, ly + swatch / 2, lab, fs=FS, fw="bold", ha="left", c=tc)


def numbered(ax, x, y, n, r=0.11):
    ax.add_patch(
        Circle(
            (x, y), r,
            facecolor="white", edgecolor=INK, linewidth=0.85,
            zorder=8, clip_on=False,
        )
    )
    ax.text(
        x, y, str(n),
        ha="center", va="center", fontsize=8, fontweight="bold",
        color=INK, zorder=9, clip_on=False,
    )


def new_axes(fw, fh):
    fig, ax = plt.subplots(figsize=(fw, fh), dpi=300)
    ax.set_xlim(0, fw)
    ax.set_ylim(0, fh)
    ax.set_aspect("equal", adjustable="box")
    ax.set_clip_on(False)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def save(fig, ax, fw, fh, path):
    ax.set_xlim(0, fw)
    ax.set_ylim(0, fh)
    for ext in ("pdf", "png"):
        fig.savefig(
            path.with_suffix(f".{ext}"),
            dpi=300,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.12,
        )
    plt.close(fig)
    print(f"wrote {path.with_suffix('.pdf')}")
    print(f"wrote {path.with_suffix('.png')}")
