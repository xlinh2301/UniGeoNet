"""Generate Pareto Frontier chart (Fig. 3) and Appendix Error Distance Profile (Fig. App)."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 10.2,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.4,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "legend.fontsize": 9.6,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)


def style_ax(ax, grid_axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_fig3_public_comparison():
    """Clean Pareto Frontier (Locked-Test Chamfer-F@2px vs. GFLOPs) with Okabe-Ito #009E73 highlight."""
    fig, ax = plt.subplots(figsize=(7.8, 3.95))

    # (label, gflops, params_M, chamfer_f_2px_locked_test_cal, color, marker, text_offset)
    pts = [
        ("TriLiteNet-Base (2.35M)", 15.37, 2.350, 36.36, "#7F7F7F", "D", (10, -11)),
        ("TwinMixing-Large (1.50M)", 26.41, 1.502, 37.87, "#E69F00", "^", (-25, -18)),
        ("LaneAF-MTL (2.37M, reimpl.)", 16.41, 2.372, 39.25, "#CC79A7", "P", (10, 5)),
        ("TwinLiteNet+-Large (1.94M)", 34.42, 1.944, 40.33, "#D55E00", "v", (-125, 11)),
        ("TriLiteNet-2px-8ep (2.35M)", 15.37, 2.350, 49.50, "#56B4E9", "o", (-32, -19)),
        ("PixelHead-8ep (2.37M, cal)", 16.41, 2.372, 57.26, "#882255", "X", (-135, -3)),
        ("UniGeoNet-S1 (0.75M)", 12.82, 0.745, 62.12, "#0072B2", "s", (10, -10)),
        ("UniGeoNet (2.37M, 16.4 GFLOPs, 63.9%)", 16.42, 2.372, 63.93, "#009E73", "*", (12, -4)),
    ]

    for label, gf, pm, ch, col, mk, off in pts:
        is_main = col == "#009E73"
        ms = (280 if is_main else 90 + pm * 35)
        ax.scatter(gf, ch, c=col, marker=mk, s=ms, edgecolors="black", linewidths=0.85, zorder=5 if is_main else 4)
        ax.annotate(
            label, (gf, ch), xytext=off, textcoords="offset points",
            fontsize=10.0 if is_main else 9.3, fontweight="bold" if is_main else "normal",
            color="#006B4E" if is_main else col,
        )

    ax.set_xlim(9.5, 38.2)
    ax.set_ylim(31.5, 69.5)
    ax.annotate(
        "Heavy Ref. (off-scale):\nRoadGraphFormer (30.91M, 189.3 GFLOPs) -> 44.14% Ch-F",
        xy=(37.9, 44.14),
        xytext=(19.8, 50.8),
        fontsize=8.2,
        color="#444444",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F7F7F7", edgecolor="#BBBBBB", linewidth=0.7),
        arrowprops=dict(arrowstyle="->", color="#666666", lw=1.0, shrinkA=2, shrinkB=2, connectionstyle="arc3,rad=-0.08"),
    )
    ax.set_xlabel("Compute at 384 x 640 (GFLOPs)")
    ax.set_ylabel("Calibrated Chamfer-F@2px (%) — Locked Test")
    ax.set_title("Centerline Accuracy vs. Compute on BDD100K Locked Test (19,997 Frames)")
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT / "fig_e0_chamfer_bar.pdf")
    fig.savefig(OUT / "fig_e0_chamfer_bar.png", dpi=300)
    plt.close(fig)


def plot_error_profile_appendix():
    """Standalone Error Distance Profile (Appendix C) replacing dense dual-bar figure."""
    fig, ax = plt.subplots(figsize=(7.6, 3.2))

    runs = [
        "UniGeoNet (tau = 0.55)",
        "UniGeoNet-Mixer (tau = 0.55)",
        "UniGeoNet-Dual (tau = 0.55)",
        "UniGeoNet-Dual (tau = 0.50)",
        "UniGeoNet-Dual (tau = 0.45)",
    ]
    fn_le2 = np.array([45.5, 43.0, 36.2, 42.9, 49.2])
    fn_mid = np.array([29.0, 29.6, 30.5, 30.4, 30.2])
    fn_gt16 = np.array([25.5, 27.4, 33.3, 26.7, 20.6])
    fp_le2 = [84.0, 83.8, 86.4, 83.2, 79.5]

    yb = np.arange(len(runs))[::-1]
    ax.barh(yb, fn_le2, height=0.52, color="#009E73", alpha=0.75, edgecolor="#00523C", lw=0.6, label="FN <= 2 px (thin shift)")
    ax.barh(yb, fn_mid, left=fn_le2, height=0.52, color="#E69F00", alpha=0.80, edgecolor="#8A5E00", lw=0.6, label="FN (2, 16] px")
    ax.barh(yb, fn_gt16, left=fn_le2 + fn_mid, height=0.52, color="#D55E00", alpha=0.85, edgecolor="#7F3500", lw=0.6, label="FN > 16 px (missed)")

    for i in range(len(runs)):
        ax.text(fn_le2[i] / 2, yb[i], f"{fn_le2[i]:.1f}%", va="center", ha="center", fontsize=9.4, fontweight="bold", color="white")
        ax.text(fn_le2[i] + fn_mid[i] + fn_gt16[i] / 2, yb[i], f"{fn_gt16[i]:.1f}%", va="center", ha="center", fontsize=9.4, fontweight="bold", color="white")
        ax.text(101.8, yb[i], f"FP <= 2 px: {fp_le2[i]:.0f}%", va="center", ha="left", fontsize=9.6, color="#222222")

    ax.axhline(2.5, color="#555555", linestyle="--", linewidth=0.9)
    ax.set_yticks(yb)
    ax.set_yticklabels(runs)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlim(0, 128)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Share of False Negative Pixels (%) on 500 BDD100K Validation Images")
    ax.set_title("Spatial Distance Distribution of False Negative and False Positive Errors")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3, frameon=False, fontsize=9.6)
    style_ax(ax, "x")

    plt.tight_layout()
    fig.savefig(OUT / "fig_error_profile.pdf")
    fig.savefig(OUT / "fig_error_profile.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot_fig3_public_comparison()
    plot_error_profile_appendix()
    print("Generated Pareto fig_e0_chamfer_bar and Appendix fig_error_profile!")
