"""Generate standalone Figure 2 (WHY): Continuous Width Sweep vs. Fixed-Width Baselines.

No overlapping legend box: uses direct curve labels alongside each line/baseline,
Okabe-Ito colorblind-safe palette, and >=7pt print-equivalent typography.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 10.4,
    "axes.titlesize": 11.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.6,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    wi = json.loads((ROOT / "runs/unigeonet/q1_width_invariance.json").read_text())["results"][0]
    ws = [float(k) for k in wi["iou_2px"].keys()]
    s2 = [wi["iou_2px"][str(w)] * 100.0 for w in ws]
    s8 = [wi["iou_8px"][str(w)] * 100.0 for w in ws]

    fig, ax = plt.subplots(figsize=(7.6, 3.45))
    ax.plot(ws, s8, "-s", color="#009E73", lw=2.3, markersize=5.8, zorder=4)
    ax.plot(ws, s2, "-o", color="#0072B2", lw=2.3, markersize=5.8, zorder=4)

    # Fixed-width public/retrained baselines (best achievable on target protocol)
    ax.axhline(43.09, color="#D55E00", ls=":", lw=1.7, zorder=2)
    ax.axhline(22.17, color="#7F7F7F", ls="--", lw=1.6, zorder=2)

    # Peak markers
    ax.scatter([6.0], [58.23], color="#009E73", s=110, zorder=6, edgecolors="black", lw=0.9)
    ax.scatter([2.5], [31.24], color="#0072B2", s=110, zorder=6, edgecolors="black", lw=0.9)

    # Direct labels placed neatly in open whitespace without touching any curves
    ax.text(6.0, 61.2, "UniGeoNet vs. GT-8px\nPeak: 58.2% (w = 6.0 px)",
            ha="center", va="bottom", fontsize=10.0, fontweight="bold", color="#006B4E")
    ax.annotate(
        "UniGeoNet vs. GT-2px\nPeak: 31.2% (w = 2.5 px)",
        xy=(2.5, 31.24), xytext=(4.85, 35.8),
        arrowprops=dict(arrowstyle="->", color="#005587", lw=1.1, shrinkB=5, connectionstyle="arc3,rad=0.14"),
        ha="left", va="center", fontsize=10.0, fontweight="bold", color="#005587",
    )

    ax.text(8.15, 44.3, "Fixed 2 px Pixel Model on GT-8px (best dil: 43.1%)",
            ha="right", va="bottom", fontsize=9.8, color="#A63A00")
    ax.text(3.35, 20.4, "Fixed 8 px Public Model on GT-2px (22.2%)",
            ha="center", va="top", fontsize=9.8, color="#4D4D4D")

    ax.set_xlim(1.3, 8.25)
    ax.set_ylim(14.0, 71.0)
    ax.set_xlabel("Decoding Width Parameter w (px) from One Trained Checkpoint")
    ax.set_ylabel("BDD100K Validation IoU (%) [n = 1,008]")
    ax.set_title("Why Continuous Width Matters: Single-Checkpoint Sweep vs. Fixed-Width Baselines")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(OUT / "fig_width_why.pdf")
    fig.savefig(OUT / "fig_width_why.png", dpi=300)
    plt.close(fig)
    print("Saved docs/figures/fig_width_why.{pdf,png}")


if __name__ == "__main__":
    main()
