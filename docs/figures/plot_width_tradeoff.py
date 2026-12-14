"""Generate width vs. topology trade-off figure directly from verified locked-test JSON outputs."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 10.0,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.fontsize": 8.6,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/figures"


def _by_name(rows, name):
    return [r for r in rows if r["model"] == name][0]


def main() -> None:
    t1 = json.loads((ROOT / "runs/rev_eval/topology_test_2k.json").read_text())["results"]
    t2 = json.loads((ROOT / "runs/rev_eval/topology_test_2k_part2.json").read_text())["results"]
    tw6 = json.loads((ROOT / "runs/rev_eval/topology_test_2k_w6.json").read_text())["results"][0]

    tl_base = _by_name(t1, "TriLiteNet-Base")
    px_3ep = _by_name(t2, "PixelHead")
    ug_seeds = [_by_name(t1, f"UniGeoNet-s{s}") for s in (42, 43, 44)]

    metrics = [
        ("Double-Line\nSep. (↑)", "double_line_sep_pct"),
        ("Connectivity\n(↑)", "conn_cov_pct"),
        ("Frag. Rate\n(↓)", "frag_rate_pct"),
        ("Dup. Rate\n(↓)", "duplicate_rate_pct"),
    ]

    ug_w25 = [float(np.mean([u[k] for u in ug_seeds])) for _, k in metrics]
    ug_w60 = [float(tw6[k]) for _, k in metrics]
    px_vals = [float(px_3ep[k]) for _, k in metrics]
    tl_vals = [float(tl_base[k]) for _, k in metrics]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.65), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Topological Operating Trade-Off
    x = np.arange(len(metrics))
    bw = 0.19
    series = [
        ("TriLiteNet-Base (8 px)", tl_vals, "#7F7F7F"),
        ("PixelHead (3 ep, 2 px)", px_vals, "#56B4E9"),
        ("UniGeoNet (w = 2.5 px)", ug_w25, "#D55E00"),
        ("UniGeoNet (w = 6.0 px)", ug_w60, "#009E73"),
    ]
    for idx, (label, vals, col) in enumerate(series):
        offs = (idx - 1.5) * bw
        bars = ax1.bar(x + offs, vals, bw, label=label, color=col, edgecolor="#222222", linewidth=0.55)
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.2,
                f"{v + 1e-6:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#1A1A1A",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics])
    ax1.set_ylabel("Locked-Test Score (%, n=2,000)")
    ax1.set_ylim(0, 104)
    ax1.set_title("(a) Width-Selected Topology Trade-Off")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.94, loc="upper right", ncol=2)

    # Panel (b): Chamfer-F@2px sensitivity vs. rendered width w on 400 test frames
    cw = tw6["chamfer_f_vs_width_400"]
    ws = sorted(float(k) for k in cw.keys())
    vals_cw = [float(cw[f"{w:.1f}"]) for w in ws]

    ax2.plot(ws, vals_cw, "-o", color="#0072B2", linewidth=2.0, markersize=6.5, label="UniGeoNet Chamfer-F@2px")
    offsets = {2.0: (-8, -14), 2.5: (14, 7), 4.0: (0, 8), 6.0: (-16, 6), 8.0: (-4, 8)}
    for w_val, y_val in zip(ws, vals_cw):
        ax2.annotate(f"{y_val + 1e-6:.1f}%", (w_val, y_val), textcoords="offset points",
                     xytext=offsets.get(w_val, (0, 7)), ha="center", fontsize=8.3, color="#1A1A1A")

    # Mark w=2.5 (high-res separation) and w=6.0 (connectivity/low-dup operating point)
    ax2.axvline(2.5, color="#D55E00", linestyle=":", linewidth=1.3, label="w=2.5 px (45.6% Sep.)")
    ax2.axvline(6.0, color="#009E73", linestyle="--", linewidth=1.3, label="w=6.0 px (77.1% Conn.)")
    ax2.set_xlabel("Rendered Decoding Width w (px)")
    ax2.set_ylabel("Centerline Chamfer-F@2px (%, n=400)")
    ax2.set_title("(b) Centerline Fidelity vs. Render Width")
    ax2.set_xlim(1.5, 8.5)
    ax2.set_ylim(46, 76)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left")

    fig.savefig(OUT / "fig_width_tradeoff.pdf")
    fig.savefig(OUT / "fig_width_tradeoff.png")
    plt.close(fig)
    print("Saved fig_width_tradeoff.{pdf,png}")


if __name__ == "__main__":
    main()
