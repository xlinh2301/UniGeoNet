"""Generate clean 3-panel horizontal Waterfall Ablation Chart (Fig. 5, compact & high-readability)."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 10.6,
    "axes.titlesize": 11.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.4,
    "xtick.labelsize": 9.6,
    "ytick.labelsize": 10.0,
    "legend.fontsize": 9.8,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)


def _plot_waterfall_panel(ax, values, labels, title, ylim, highlight_step=3):
    x = np.arange(len(values))
    deltas = [values[0]] + [values[i] - values[i - 1] for i in range(1, len(values))]

    bottoms = [0.0]
    for i in range(1, len(values)):
        d = deltas[i]
        bottoms.append(values[i - 1] if d >= 0 else values[i])

    heights = [values[0]] + [abs(d) for d in deltas[1:]]
    colors = []
    for i in range(len(values)):
        if i == 0:
            colors.append("#999999")
        elif deltas[i] < 0:
            colors.append("#D55E00")
        elif i == highlight_step:
            colors.append("#009E73")
        elif i == 4:
            colors.append("#0072B2")
        else:
            colors.append("#56B4E9")

    ax.bar(x, heights, bottom=bottoms, width=0.56, color=colors, edgecolor="#222222", linewidth=0.8, zorder=3)

    for i in range(len(values) - 1):
        ax.plot([x[i] + 0.28, x[i + 1] - 0.28], [values[i], values[i]], color="#555555", linestyle="--", linewidth=0.9, zorder=2)

    for i, val in enumerate(values):
        top = max(val, bottoms[i] + heights[i])
        if i == 0:
            txt = f"{val:.1f}%"
            col = "#333333"
        else:
            sign = "+" if deltas[i] >= 0 else ""
            txt = f"{sign}{deltas[i]:.1f}\n{val:.1f}%"
            col = "#006B4E" if (i == highlight_step and deltas[i] > 0) else ("#A63A00" if deltas[i] < 0 else "#111111")
        ax.text(x[i], top + (ylim[1] - ylim[0]) * 0.025, txt, ha="center", va="bottom",
                fontsize=9.8, fontweight="bold" if i == highlight_step else "normal", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax.set_axisbelow(True)


def main() -> None:
    labels = ["S0\n8px", "S1\n+2px", "S2\nPixel", "S3\nGeo-3e", "S4\nGeo-8e"]
    iou2 = [21.87, 25.83, 29.07, 28.88, 31.04]
    iou8 = [47.43, 44.44, 46.35, 56.37, 59.09]
    chamfer = [36.36, 47.58, 55.66, 58.22, 63.93]

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.35))
    _plot_waterfall_panel(axes[0], iou2, labels, "(a) Calibrated IoU@2px (%)", (14, 38.5), highlight_step=3)
    axes[0].set_ylabel("BDD100K Locked Test (%)")
    _plot_waterfall_panel(axes[1], iou8, labels, "(b) Calibrated IoU@8px (%)", (36, 69.5), highlight_step=3)
    _plot_waterfall_panel(axes[2], chamfer, labels, "(c) Calibrated Chamfer-F (%)", (28, 76.5), highlight_step=3)

    handles = [
        Patch(facecolor="#999999", edgecolor="#222222", label="S0: Public 8px"),
        Patch(facecolor="#56B4E9", edgecolor="#222222", label="S1–S2: +2px Labels & Skips"),
        Patch(facecolor="#009E73", edgecolor="#222222", label="S3: +{C, O, T} Field (3ep)"),
        Patch(facecolor="#0072B2", edgecolor="#222222", label="S4: 8-ep Schedule"),
        Patch(facecolor="#D55E00", edgecolor="#222222", label="Drop"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=5, frameon=False, fontsize=9.6)
    plt.tight_layout(rect=[0, 0.08, 1, 1], w_pad=1.0)
    fig.savefig(OUT / "fig_waterfall_ablation.pdf")
    fig.savefig(OUT / "fig_waterfall_ablation.png", dpi=280)
    plt.close(fig)
    print("Saved 1x3 compact fig_waterfall_ablation.pdf/.png successfully!")


if __name__ == "__main__":
    main()
