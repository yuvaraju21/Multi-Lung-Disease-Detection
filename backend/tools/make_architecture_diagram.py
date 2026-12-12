"""Draws the EfficientNet-B0 architecture diagram used on the About page and in the PDF report.

Run:  python backend/tools/make_architecture_diagram.py
Writes backend/static/images/efficientnet_b0_architecture.png and .svg (original vector drawing, no stock art).

Every number in the diagram comes from the real checkpoint models/best_model.pth (tensor shapes read from
its state dict): stem 3->32, 7 stages with 1/2/2/3/3/4/1 blocks and 16/24/40/80/112/192/320 output channels,
head conv 320->1280, classifier Linear(1280 -> 5).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "static" / "images"
NAVY, TEAL, BLUE, INK, MUTED = "#0b2a4a", "#0e9aa7", "#2563eb", "#102a43", "#52667a"

STAGES = [  # stage, block, kernel, repeats, out channels, stride, expansion
    (1, "MBConv1", 3, 1, 16, 1, 1),
    (2, "MBConv6", 3, 2, 24, 2, 6),
    (3, "MBConv6", 5, 2, 40, 2, 6),
    (4, "MBConv6", 3, 3, 80, 2, 6),
    (5, "MBConv6", 5, 3, 112, 1, 6),
    (6, "MBConv6", 5, 4, 192, 2, 6),
    (7, "MBConv6", 3, 1, 320, 1, 6),
]
STAGE_COLORS = ["#f59e0b", "#ef6c3c", "#e0457b", "#a855f7", "#6366f1", "#2563eb", "#0e9aa7"]
CLASS_COLORS = {"Pneumonia": "#2563eb", "Lung Cancer": "#e11d48", "COVID-19": "#f59e0b",
                "Tuberculosis": "#16a34a", "Normal": "#7c3aed"}


def box(ax, x, y, w, h, fc, ec=None, text="", fs=9, tc="white", lw=1.2, ls="-", r=0.06, weight="bold", z=3):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec or fc, lw=lw,
                       ls=ls, zorder=z)
    ax.add_patch(p)
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, weight=weight,
                zorder=z + 1, linespacing=1.25)
    return p


def arrow(ax, p1, p2, color=MUTED, lw=1.6, style="-|>", rad=0.0, ls="-", z=2):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=11, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", ls=ls, zorder=z))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(20, 12.4), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 12.4)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # ---- title
    ax.text(0.5, 11.85, "EfficientNet-B0 — five-class lung CT classifier", fontsize=24, weight="bold", color=NAVY, va="center")
    ax.text(0.5, 11.35, "Architecture exactly as stored in models/best_model.pth (timm implementation, ImageNet-pretrained "
            "initialisation, new 5-class head)", fontsize=11.5, color=MUTED, va="center")

    # ---- main data-flow row
    y0, h = 8.25, 2.45
    ax.text(0.5, y0 + h + 0.28, "Feature extractor", fontsize=14, weight="bold", color=NAVY)
    box(ax, 0.5, y0, 1.7, h, "#e0f2fe", "#7dd3fc", "", lw=1.5)
    ax.text(1.35, y0 + h - 0.35, "Input", ha="center", fontsize=11, weight="bold", color=NAVY)
    for k, c in enumerate(["#bae6fd", "#7dd3fc", "#38bdf8"]):   # stacked image sheets
        ax.add_patch(Rectangle((0.8 + k * 0.12, y0 + 0.6 + k * 0.12), 1.0, 1.0, fc=c, ec="#0369a1", lw=1, zorder=3 + k))
    ax.text(1.35, y0 + 0.3, "224 × 224 × 3\nCLAHE-enhanced CT slice", ha="center", va="center", fontsize=8.2, color=INK)

    mid_y = y0 + 1.2
    box(ax, 2.6, y0 + 0.4, 1.5, 1.6, "#fde68a", "#f59e0b", "Stem\nConv 3×3\nstride 2\n32 ch\nBN + SiLU", 9, INK)
    ax.text(3.35, y0 + 0.18, "112 × 112", ha="center", fontsize=8, color=MUTED)
    arrow(ax, (2.2, mid_y), (2.6, mid_y))

    box_w, pitch, off_step = 1.2, 1.62, 0.07
    x = 4.5
    arrow(ax, (4.1, mid_y), (x - 0.02, mid_y))
    for (s, blk, k, rep, ch, stride, exp), col in zip(STAGES, STAGE_COLORS):
        for r in range(rep - 1, -1, -1):          # stacked cards = number of repeated blocks
            o = off_step * r
            ax.add_patch(FancyBboxPatch((x + o, y0 + 0.4 + o), box_w, 1.6, boxstyle="round,pad=0,rounding_size=0.06",
                                        fc=col, ec="white", lw=1.2, zorder=3 + (rep - r)))
        ax.text(x + box_w / 2, y0 + 1.2, f"Stage {s}\n{blk}\n{k}×{k}\n× {rep}", ha="center", va="center", fontsize=8.6,
                color="white", weight="bold", zorder=12, linespacing=1.3)
        ax.text(x + box_w / 2, y0 + 0.18, f"{ch} ch", ha="center", fontsize=9.5, weight="bold", color=col)
        ax.text(x + box_w / 2, y0 + 2.25, f"stride {stride}", ha="center", fontsize=7.8, color=MUTED)
        right = x + box_w + off_step * (rep - 1)
        arrow(ax, (right + 0.01, mid_y), (x + pitch - 0.02, mid_y), lw=1.4)
        x += pitch
    xh = x + 0.02
    box(ax, xh, y0 + 0.4, 1.3, 1.6, "#14b8a6", None, "Head\nConv 1×1\n320 → 1280\nBN + SiLU", 8.8, "white")
    gx = xh + 1.5
    box(ax, gx, y0 + 0.4, 1.15, 1.6, "#0ea5e9", None, "Global\nAverage\nPooling\n1280-d", 8.8, "white")
    arrow(ax, (xh + 1.3, mid_y), (gx, mid_y))

    # ---- second row: classifier + output
    y1 = 5.3
    ax.text(0.5, 7.5, "Classification head", fontsize=14, weight="bold", color=NAVY)
    box(ax, 0.5, y1, 2.6, 1.55, "#f1f5f9", "#94a3b8", "", lw=1.4, ls="--")
    ax.text(1.8, y1 + 1.25, "Dropout", ha="center", fontsize=11.5, weight="bold", color=MUTED)
    ax.text(1.8, y1 + 0.85, "inactive in this project", ha="center", fontsize=8.8, color=MUTED)
    ax.text(1.8, y1 + 0.38, "train_five_class.py passes no\ndrop_rate → timm default 0.0", ha="center", fontsize=7.8,
            color=MUTED, linespacing=1.3)
    box(ax, 3.55, y1, 2.6, 1.55, "#6d28d9", None, "Fully connected\nLinear\n1280 → 5", 11, "white")
    box(ax, 6.6, y1, 2.2, 1.55, "#be185d", None, "Softmax\n5 probabilities\n(sum = 1)", 11, "white")
    arrow(ax, (3.1, y1 + 0.78), (3.55, y1 + 0.78), ls="--")
    arrow(ax, (6.15, y1 + 0.78), (6.6, y1 + 0.78))
    # elbow connector: global-average-pooling -> dropout
    gcx = gx + 0.575
    ax.plot([gcx, gcx, 1.8], [y0 + 0.4, 7.95, 7.95], color=MUTED, lw=1.6, zorder=2, solid_capstyle="round")
    arrow(ax, (1.8, 7.95), (1.8, y1 + 1.56), lw=1.6)

    ox = 9.55
    ax.text(ox, 7.5, "Output classes (checkpoint order)", fontsize=14, weight="bold", color=NAVY)
    order = ["COVID-19", "Normal", "Pneumonia", "Tuberculosis", "Lung Cancer"]
    bus_y, bx0 = y1 + 1.95, ox + 0.0
    arrow(ax, (8.8, y1 + 0.78), (9.2, y1 + 0.78), lw=1.6, style="-")
    ax.plot([9.2, 9.2, ox + 4 * 2.0 + 0.9], [y1 + 0.78, bus_y, bus_y], color=MUTED, lw=1.6, zorder=2)
    for i, name in enumerate(order):
        bx = ox + i * 2.0
        box(ax, bx, y1 + 0.1, 1.85, 1.25, CLASS_COLORS[name], None, f"{i}\n{name}", 10.5, "white")
        arrow(ax, (bx + 0.925, bus_y), (bx + 0.925, y1 + 1.36), lw=1.4)
    ax.text(ox, y1 - 0.25, "The class with the highest probability is the prediction; all five probabilities are shown in the app.",
            fontsize=9.5, color=MUTED)

    # ---- bottom-left: MBConv block detail
    yb, ttl = 0.4, 4.55
    ax.text(0.5, ttl, "Inside one MBConv6 block", fontsize=14, weight="bold", color=NAVY)
    steps = [("1×1 Conv\nexpand ×6\nBN + SiLU", "#fb923c"), ("Depthwise Conv\n3×3 or 5×5\nBN + SiLU", "#ef4444"),
             ("Squeeze-and-\nExcitation\n(ratio 0.25)", "#a855f7"), ("1×1 Conv\nproject\nBN (no act.)", "#2563eb")]
    w, p0, bpitch = 1.75, 0.95, 2.1
    by, bh = yb + 1.4, 1.5
    midb = by + bh / 2
    for i, (t, c) in enumerate(steps):
        box(ax, p0 + i * bpitch, by, w, bh, c, None, t, 9.2, "white")
        if i < 3:
            arrow(ax, (p0 + i * bpitch + w, midb), (p0 + (i + 1) * bpitch, midb))
    addx = p0 + 4 * bpitch
    box(ax, addx, by, 1.2, bh, "#16a34a", None, "Add\n(residual)", 9.5, "white")
    arrow(ax, (p0 + 3 * bpitch + w, midb), (addx, midb))
    arrow(ax, (0.3, midb), (p0, midb))
    ax.text(0.28, midb + 0.18, "x", fontsize=10, color=MUTED, weight="bold")
    sk = by + bh + 0.45                               # skip connection route
    ax.plot([0.6, 0.6, addx + 0.6], [midb, sk, sk], color="#16a34a", lw=2.2, zorder=1)
    arrow(ax, (addx + 0.6, sk), (addx + 0.6, by + bh + 0.01), color="#16a34a", lw=2.2)
    ax.text(0.95, sk + 0.14, "skip connection — only when stride = 1 and input channels = output channels",
            fontsize=9, color="#15803d", weight="bold")
    ax.text(0.5, yb + 0.7,
            "MBConv1 (stage 1) has no expansion step: depthwise 3×3 → SE → 1×1 project.\n"
            "SE = global-average-pool → FC → SiLU → FC → sigmoid, which re-weights the feature channels.",
            fontsize=9.5, color=INK, va="center", linespacing=1.45)

    # ---- bottom-right: stage table
    tx, ty, rowh = 11.2, 0.55, 0.4
    ax.text(tx, ttl, "Standard EfficientNet-B0 stage configuration", fontsize=14, weight="bold", color=NAVY)
    cols = [("Stage", 0.0, 0.8), ("Block", 0.8, 1.5), ("Kernel", 2.3, 1.0), ("Repeats", 3.3, 1.2), ("Out ch", 4.5, 1.2),
            ("Stride", 5.7, 1.0), ("Blocks in checkpoint", 6.7, 2.0)]
    ax.add_patch(Rectangle((tx, ty + rowh * 7), 8.7, rowh, fc=NAVY, ec="none"))
    for name, off, wd in cols:
        ax.text(tx + off + wd / 2, ty + rowh * 7 + rowh / 2, name, ha="center", va="center", color="white", fontsize=9, weight="bold")
    for r, (s, blk, k, rep, ch, stride, exp) in enumerate(STAGES):
        yy = ty + rowh * (6 - r)
        ax.add_patch(Rectangle((tx, yy), 8.7, rowh, fc=("#f8fafc" if r % 2 else "white"), ec="#e2e8f0", lw=0.8))
        ax.add_patch(Rectangle((tx, yy), 0.12, rowh, fc=STAGE_COLORS[r], ec="none"))
        vals = [str(s), blk, f"{k}×{k}", str(rep), str(ch), str(stride), f"blocks.{s - 1}.0–{rep - 1}"]
        for (name, off, wd), v in zip(cols, vals):
            ax.text(tx + off + wd / 2, yy + rowh / 2, v, ha="center", va="center", fontsize=9, color=INK)
    ax.text(tx, ty - 0.2, "16 MBConv blocks · stem 32 ch · head 1280 ch · classifier Linear(1280→5) · input 224×224×3",
            fontsize=9.2, color=MUTED)

    fig.savefig(OUT / "efficientnet_b0_architecture.png", dpi=150, facecolor="white")
    fig.savefig(OUT / "efficientnet_b0_architecture.svg", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "efficientnet_b0_architecture.png")


if __name__ == "__main__":
    main()
