#!/usr/bin/env python3
"""Generate vector method diagrams for the thesis S3L reproduction chapter."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path("/home/ubuntu/zhixingyuan/develop/sjx/Graduate/thesis/paper-Thesis/img")
COLORS = {
    "stereo": "#0072B2",
    "temporal": "#D55E00",
    "state": "#009E73",
    "mono": "#CC79A7",
    "neutral": "#4D4D4D",
    "light": "#F4F6F7",
}


def box(ax, xy, width, height, text, color, fontsize=9, linewidth=1.4):
    patch = FancyBboxPatch(
        xy, width, height, boxstyle="round,pad=0.018,rounding_size=0.025",
        facecolor="white", edgecolor=color, linewidth=linewidth,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center", fontsize=fontsize)
    return patch


def arrow(ax, start, end, color, linewidth=1.6, style="-"):
    patch = FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=11, linewidth=linewidth,
        linestyle=style, color=color, shrinkA=2, shrinkB=2,
    )
    ax.add_patch(patch)


def overall():
    fig, ax = plt.subplots(figsize=(11.4, 4.9))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")

    box(ax, (0.2, 3.55), 1.25, 0.72, "$I_t^L, I_t^R$", COLORS["stereo"], 11)
    box(ax, (0.2, 2.25), 1.25, 0.72, "$I_{t-1}^L$", COLORS["temporal"], 11)
    box(ax, (1.9, 2.75), 1.45, 1.05, "Shared FIT\nencoder", COLORS["neutral"], 10)
    arrow(ax, (1.45, 3.9), (1.9, 3.45), COLORS["stereo"])
    arrow(ax, (1.45, 2.6), (1.9, 3.05), COLORS["temporal"])

    ax.text(3.62, 4.36, "current stereo features", color=COLORS["stereo"], fontsize=8.5, ha="center")
    ax.text(3.62, 2.10, "pose-warped history", color=COLORS["temporal"], fontsize=8.5, ha="center")
    arrow(ax, (3.35, 3.45), (4.05, 3.45), COLORS["stereo"])
    arrow(ax, (3.35, 2.97), (4.05, 2.52), COLORS["temporal"])

    x_positions = [4.05, 5.52, 7.00, 8.47, 9.94]
    labels = ["DSCF\n1/8", "MSSA\n1/8", "DSCF\n1/4", "MSSA\n1/4", "DSCF\nfinal"]
    colors = [COLORS["stereo"], COLORS["state"], COLORS["stereo"], COLORS["state"], COLORS["stereo"]]
    for x, label, color in zip(x_positions, labels, colors):
        box(ax, (x, 2.8), 1.05, 0.9, label, color, 9.5)
    for first, second in zip(x_positions[:-1], x_positions[1:]):
        arrow(ax, (first + 1.05, 3.25), (second, 3.25), COLORS["neutral"])
    for x in (4.05, 7.00, 9.94):
        arrow(ax, (3.55, 2.48), (x + 0.15, 2.8), COLORS["temporal"], 1.1)
    arrow(ax, (6.05, 3.82), (8.90, 3.82), COLORS["state"], 1.2, "--")
    ax.text(7.48, 4.02, "cross-frame / cross-scale hidden state", color=COLORS["state"], fontsize=8.2, ha="center")

    box(ax, (11.15, 2.8), 0.65, 0.9, "$P_t$\n$\to d_t,D_t$", COLORS["neutral"], 9)
    arrow(ax, (10.99, 3.25), (11.15, 3.25), COLORS["neutral"])

    box(ax, (4.1, 0.65), 1.55, 0.72, "Stage 1\nstereo geometry", COLORS["stereo"], 8.6)
    box(ax, (6.25, 0.65), 1.55, 0.72, "Stage 2\ntemporal fusion", COLORS["temporal"], 8.6)
    box(ax, (8.40, 0.65), 1.55, 0.72, "Stage 3\nno-stereo distill", COLORS["mono"], 8.6)
    arrow(ax, (5.65, 1.01), (6.25, 1.01), COLORS["neutral"])
    arrow(ax, (7.80, 1.01), (8.40, 1.01), COLORS["neutral"])
    ax.text(5.95, 1.16, "freeze e19", fontsize=6.9, ha="center", color=COLORS["stereo"])
    ax.text(8.10, 1.16, "$P_a$", fontsize=7.8, ha="center", color=COLORS["temporal"])
    arrow(ax, (4.88, 1.39), (8.88, 1.39), COLORS["stereo"], 1.0, "--")
    ax.text(6.88, 1.55, "$P_s$: frozen stereo teacher", fontsize=7.4, ha="center", color=COLORS["stereo"])
    ax.text(6.98, 0.25, r"geometry first  $\rightarrow$  motion second  $\rightarrow$  deployment branch last",
            ha="center", fontsize=9.3, color=COLORS["neutral"])

    fig.savefig(OUT / "fig_s3l_overall.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def mechanisms():
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), gridspec_kw={"wspace": 0.12})
    for ax in axes:
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 5)
        ax.axis("off")

    ax = axes[0]
    ax.text(0.15, 4.72, "(a) DSCF: couple evidence before\ndisparity regression", fontsize=9.5, weight="bold", va="top")
    entries = [
        (0.15, 3.52, "$F_t^L$", COLORS["stereo"]),
        (0.15, 2.72, "$F_t^R$", COLORS["stereo"]),
        (0.15, 1.92, "$\\hat C_{t-1}^{1/4}$", COLORS["temporal"]),
        (0.15, 1.12, "$\\hat C_{t-1}^{1/8}$", COLORS["temporal"]),
    ]
    for x, y, label, color in entries:
        box(ax, (x, y), 1.08, 0.55, label, color, 9)
        arrow(ax, (1.23, y + 0.275), (1.58, 2.78), color, 1.0)
    box(ax, (1.58, 2.36), 1.10, 0.84, "CA + SA\nDeform align", COLORS["neutral"], 8.7)
    box(ax, (3.10, 3.16), 1.20, 0.70, "Groupwise\nstereo cost", COLORS["stereo"], 8.5)
    box(ax, (3.10, 1.72), 1.20, 0.70, "Normalized\ntemporal cost", COLORS["temporal"], 8.5)
    arrow(ax, (2.68, 2.85), (3.10, 3.50), COLORS["stereo"])
    arrow(ax, (2.68, 2.60), (3.10, 2.08), COLORS["temporal"])
    box(ax, (4.72, 2.38), 1.05, 0.90, "3D coupled\nresidual", COLORS["neutral"], 8.7)
    arrow(ax, (4.30, 3.50), (4.72, 3.02), COLORS["stereo"])
    arrow(ax, (4.30, 2.08), (4.72, 2.64), COLORS["temporal"])
    ax.text(3.72, 0.70, "$G_{fused}=f_1(f_2(G_s+G_t))+G_s$", ha="center", fontsize=10.2)
    ax.text(3.72, 0.30, "stereo remains the metric backbone; time supplies a geometric residual",
            ha="center", fontsize=8.2, color=COLORS["neutral"])

    ax = axes[1]
    ax.text(0.15, 4.72, "(b) MSSA: assign memory by\nspatial frequency", fontsize=9.5, weight="bold", va="top")
    box(ax, (0.15, 2.75), 1.48, 0.85, "DSCF feature\n+ history + state", COLORS["neutral"], 8.4)
    box(ax, (2.00, 3.28), 1.35, 0.78, "Small ConvGRU\nfine detail", COLORS["state"], 8.5)
    box(ax, (2.00, 1.62), 1.35, 0.78, "Large ConvGRU\nglobal shape", COLORS["state"], 8.5)
    arrow(ax, (1.63, 3.18), (2.00, 3.67), COLORS["state"])
    arrow(ax, (1.63, 3.04), (2.00, 2.01), COLORS["state"])
    box(ax, (3.82, 3.28), 0.88, 0.78, "$A_s$\nedge", COLORS["stereo"], 9)
    box(ax, (3.82, 1.62), 0.88, 0.78, "$1-A_s$\nsmooth", COLORS["temporal"], 9)
    arrow(ax, (3.35, 3.67), (3.82, 3.67), COLORS["stereo"])
    arrow(ax, (3.35, 2.01), (3.82, 2.01), COLORS["temporal"])
    box(ax, (5.08, 2.44), 0.78, 0.88, "$h_t$\nstate", COLORS["state"], 9.2)
    arrow(ax, (4.70, 3.67), (5.08, 3.05), COLORS["state"])
    arrow(ax, (4.70, 2.01), (5.08, 2.70), COLORS["state"])
    ax.text(3.20, 0.86, "$h_t=A_s\\odot h_t^{small}+(1-A_s)\\odot h_t^{large}$", ha="center", fontsize=10.2)
    ax.text(3.20, 0.38, "edges keep local detail; low-texture tissue keeps broad structural context",
            ha="center", fontsize=8.2, color=COLORS["neutral"])

    fig.savefig(OUT / "fig_s3l_mechanisms.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
    })
    overall()
    mechanisms()
