"""Render publication figure for Game #2 (MinAtar Asterix): Sparse vs Dense & Zero-Probe Stress Test."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "asterix-theta-surgery"
ASSETS = ROOT / "assets"

plt.rcParams.update(
    {
        "figure.facecolor": "#0b1120",
        "axes.facecolor": "#111c2e",
        "axes.edgecolor": "#2a3b55",
        "axes.labelcolor": "#dbe7f7",
        "axes.titlecolor": "#f8fafc",
        "text.color": "#e2e8f0",
        "xtick.color": "#9fb2cc",
        "ytick.color": "#9fb2cc",
        "grid.color": "#1e2e47",
        "grid.linewidth": 0.8,
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.titlesize": 12.0,
        "axes.titleweight": "bold",
        "legend.facecolor": "#0f172a",
        "legend.edgecolor": "#334155",
    }
)


def main() -> None:
    sparse_rep = json.loads((RES / "asterix_theta_report.json").read_text())
    gentle_rep = json.loads((RES / "asterix_gentle_report.json").read_text())
    dense_rep = json.loads((RES / "asterix_dense_report.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4))
    fig.suptitle(
        "Game #2 Generalization (MinAtar Asterix): Sparse Boolean Circuit vs. Dense NN under Zero Probes",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )

    # Panel 1: Sparse Astra circuit (2.4% nonzero, +-24/-80 weights)
    sp_labels = [
        "Astra Base\n(2.4% sparse)",
        "Theta W1 Gentle\n(Full Probe-KL)",
        "Raw Adam 0-Probe\n(kl=0)",
        "Theta 0-Probe\n(kl=0)",
    ]
    sp_aud = [
        sparse_rep["evaluations"]["asterix_base"]["audit_128"]["cand_mean"],
        gentle_rep["evaluations"]["theta_w1_gentle"]["audit_128"]["cand_mean"],
        sparse_rep["evaluations"]["raw_adam_0probe"]["audit_128"]["cand_mean"],
        sparse_rep["evaluations"]["theta_0probe"]["audit_128"]["cand_mean"],
    ]
    sp_frs = [
        sparse_rep["evaluations"]["asterix_base"]["fresh_256"]["cand_mean"],
        gentle_rep["evaluations"]["theta_w1_gentle"]["fresh_256"]["cand_mean"],
        sparse_rep["evaluations"]["raw_adam_0probe"]["fresh_256"]["cand_mean"],
        sparse_rep["evaluations"]["theta_0probe"]["fresh_256"]["cand_mean"],
    ]
    x = np.arange(len(sp_labels))
    w = 0.34
    ax1.bar(x - w / 2, sp_aud, width=w, color="#3b82f6", label="audit_128 (50000–50127)")
    ax1.bar(x + w / 2, sp_frs, width=w, color="#f59e0b", label="fresh_256 (70000–70255)")
    for i, (a, f) in enumerate(zip(sp_aud, sp_frs)):
        ax1.text(i - w / 2, a + 1.1, f"{a:.1f}", ha="center", fontsize=8.8, fontweight="bold")
        ax1.text(i + w / 2, f + 1.1, f"{f:.1f}", ha="center", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sp_labels, fontsize=8.8)
    ax1.set_ylim(0, 68)
    ax1.set_ylabel("Mean Greedy Return (1,000-step horizon)")
    ax1.set_title("A. Sparse Astra Circuit (Out-of-Distribution for Theta)")
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel 2: Dense Asterix NN (100% dense, std=0.17) — Zero-Probe Stress Test!
    dn_labels = [
        "Dense Base\n(100% dense)",
        "Theta W1 0-Probe\n(1.8% flips, kl=0)",
        "Raw Adam 0-Probe\n(19.2% flips, kl=0)",
    ]
    dn_aud = [
        dense_rep["evaluations"]["dense_base"]["audit_128"]["cand_mean"],
        dense_rep["evaluations"]["theta_w1_0probe"]["audit_128"]["cand_mean"],
        dense_rep["evaluations"]["raw_adam_0probe"]["audit_128"]["cand_mean"],
    ]
    dn_frs = [
        dense_rep["evaluations"]["dense_base"]["fresh_256"]["cand_mean"],
        dense_rep["evaluations"]["theta_w1_0probe"]["fresh_256"]["cand_mean"],
        dense_rep["evaluations"]["raw_adam_0probe"]["fresh_256"]["cand_mean"],
    ]
    x2 = np.arange(len(dn_labels))
    ax2.bar(x2 - w / 2, dn_aud, width=w, color="#14b8a6", label="audit_128 (50000–50127)")
    ax2.bar(x2 + w / 2, dn_frs, width=w, color="#a78bfa", label="fresh_256 (70000–70255)")
    for i, (a, f) in enumerate(zip(dn_aud, dn_frs)):
        ax2.text(i - w / 2, a + 0.14, f"{a:.2f}", ha="center", fontsize=9.2, fontweight="bold")
        ax2.text(i + w / 2, f + 0.14, f"{f:.2f}", ha="center", fontsize=9.2, fontweight="bold")
    ax2.annotate(
        "Theta's 50k prior prevents\nforgetting with ZERO probes:\n+0.27 / +0.17 vs Raw Adam −2.14 / −1.66\n(Raw Adam p < 4e−5 collapse)",
        xy=(1, 5.65),
        xytext=(1.05, 6.45),
        ha="center",
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f172a", edgecolor="#2dd4bf"),
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(dn_labels, fontsize=9.0)
    ax2.set_ylim(0, 8.2)
    ax2.set_ylabel("Mean Greedy Return (1,000-step horizon)")
    ax2.set_title("B. Dense Learned Asterix NN (Zero-Probe Regime: Theta Wins!)")
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(ASSETS / "asterix-theta-generalization.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(ASSETS / "asterix-theta-generalization.svg", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Saved asterix-theta-generalization.png and .svg")


if __name__ == "__main__":
    main()
