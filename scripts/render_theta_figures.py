"""Render publication figures for the Theta x KimiBrainSurgery failure-repair experiments.

Reads ONLY saved JSON records and local checkpoints; runs no model calls or simulations.
Outputs crisp PNG + SVG figures into FailureIsAllYouNeed/assets/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "theta-kimi-surgery"
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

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
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "legend.facecolor": "#0f172a",
        "legend.edgecolor": "#334155",
    }
)


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(ASSETS / f"{stem}.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(ASSETS / f"{stem}.svg", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.svg")


def fig1_progression(theta_rep: dict, abl: dict) -> None:
    base_val = theta_rep["dense_ppo_val256"]
    v4_val = theta_rep["runs"][2]["history"][0]["val256_after"]  # start of v4 was 12.3164
    v4_start = 12.3164

    def series(hist):
        xs = [0] + [h["round"] for h in hist]
        ys = [base_val] + [h["val256_after"] for h in hist]
        fails = [h["n_fail_states"] for h in hist]
        flips = [h["best_info"]["probe_flip_pct"] if h["best_info"] else np.nan for h in hist]
        return xs, ys, fails, flips

    t_all_x, t_all_y, t_all_f, t_all_fl = series(theta_rep["runs"][0]["history"])
    t_w1_x, t_w1_y, t_w1_f, t_w1_fl = series(abl["runs"]["theta_w1_direct"]["history"])
    raw_x, raw_y, raw_f, raw_fl = series(abl["runs"]["raw_adam_lr002"]["history"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.suptitle(
        "Failure-Driven Monotonic Surgery Progression (256-Seed Validation Gate)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    ax1.axhline(base_val, color="#64748b", ls=":", lw=1.4, label=f"PPO Baseline ({base_val:.2f})")
    ax1.axhline(v4_start, color="#f59e0b", ls="--", lw=1.4, label=f"Kimi v4 Closed-Form W2/W3 ({v4_start:.2f})")
    ax1.plot([0, 1], [base_val, base_val], "x--", color="#94a3b8", lw=1.8, ms=8, label="RandomInit-Theta (0/1 accepted)")
    ax1.plot(t_all_x, t_all_y, "o-", color="#38bdf8", lw=2.4, ms=7, label=f"Pretrained Theta All-Layers ({t_all_y[-1]:.2f})")
    ax1.plot(t_w1_x, t_w1_y, "s-", color="#2dd4bf", lw=2.8, ms=7.5, label=f"Pretrained Theta W1-Scoped ({t_w1_y[-1]:.2f})")
    ax1.plot(raw_x, raw_y, "D-", color="#a78bfa", lw=2.8, ms=7.5, label=f"Raw Adam lr=0.002 ({raw_y[-1]:.2f})")

    for xs, ys, col, dy in [
        (t_all_x, t_all_y, "#38bdf8", -0.55),
        (t_w1_x, t_w1_y, "#2dd4bf", 0.35),
        (raw_x, raw_y, "#a78bfa", 0.35),
    ]:
        ax1.annotate(
            f"{ys[-1]:.2f}",
            (xs[-1], ys[-1]),
            xytext=(xs[-1] - 0.15, ys[-1] + dy),
            color=col,
            fontweight="bold",
            fontsize=10,
        )

    ax1.set_title("Validation Gate Mean Return (Seeds 1000–1255)")
    ax1.set_xlabel("Failure-Mining & Repair Round")
    ax1.set_ylabel("Mean Greedy Return (max 24)")
    ax1.set_xticks(range(0, 6))
    ax1.set_ylim(8.0, 17.8)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.8)

    rounds = np.arange(1, 6)
    w = 0.25
    ax2.bar(rounds - w, t_all_f, width=w, color="#38bdf8", label="Theta All-Layers")
    ax2.bar(rounds, t_w1_f, width=w, color="#2dd4bf", label="Theta W1-Scoped")
    ax2.bar(rounds + w, raw_f, width=w, color="#a78bfa", label="Raw Adam (lr=0.002)")
    for r, v in zip(rounds, t_w1_f):
        ax2.text(r, v + 0.8, str(v), ha="center", va="bottom", fontsize=8.5, color="#2dd4bf")
    for r, v in zip(rounds, raw_f):
        ax2.text(r + w, v + 0.8, str(v), ha="center", va="bottom", fontsize=8.5, color="#a78bfa")

    ax2.set_title("Remaining Mined Failure States (Dev Seeds 0–199)")
    ax2.set_xlabel("Surgery Round")
    ax2.set_ylabel("Avoidable Flight Failure + Follow-Through States")
    ax2.set_xticks(rounds)
    ax2.set_ylim(0, 46)
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.8)

    fig.tight_layout()
    save_both(fig, "theta-progression")


def fig2_3000_comparison(abl: dict) -> None:
    comp = abl["comparison_3000_games"]
    rand = abl["random_init_theta_summary"]

    order = [
        ("ppo_baseline", "PPO Baseline", comp["ppo_baseline"], "#64748b"),
        ("rand_init_theta", "RandomInit Theta\n(Untrained Control)", rand, "#475569"),
        ("kimi_v1", "Kimi v1\n(Closed-Form W2)", comp["kimi_v1"], "#fbbf24"),
        ("kimi_v4", "Kimi v4\n(Flight W2/W3)", comp["kimi_v4"], "#f59e0b"),
        ("theta_all_layers", "Theta All-Layers\n(W1+W2+W3)", comp["theta_all_layers"], "#38bdf8"),
        ("theta_w1_transplant", "Theta W1-Swap\n(Ablation)", comp["theta_w1_transplant"], "#06b6d4"),
        ("theta_w1_direct", "Theta W1-Scoped\n(Direct Surgery)", comp["theta_w1_direct"], "#2dd4bf"),
        ("raw_adam_lr002", "Raw Adam lr=0.002\n(Same Failure Loop)", comp["raw_adam_lr002"], "#a78bfa"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.0), gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.suptitle(
        "3,000-Game Paired Evaluation: Historical (20k, 30k) + Untouched Fresh (60k)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )

    y = np.arange(len(order))
    h = 0.25
    m20 = [row[2]["mean_20k"] for row in order]
    m30 = [row[2]["mean_30k"] for row in order]
    m60 = [row[2]["mean_fresh_60k"] for row in order]
    m3k = [row[2]["mean_3000"] for row in order]
    labels = [row[1] for row in order]

    ax1.barh(y - h, m20, height=h, color="#3b82f6", alpha=0.85, label="20000–20999 (1,000)")
    ax1.barh(y, m30, height=h, color="#14b8a6", alpha=0.9, label="30000–30999 (1,000)")
    ax1.barh(y + h, m60, height=h, color="#f59e0b", alpha=0.95, label="60000–60999 (1,000 UNTOUCHED)")

    for i, avg in enumerate(m3k):
        top_x = max(m20[i], m30[i], m60[i])
        ax1.text(top_x + 0.22, i, f"avg {avg:.2f}", va="center", fontsize=9.2, fontweight="bold", color="#f8fafc")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 20.2)
    ax1.set_xlabel("Mean Greedy Return")
    ax1.set_title("Mean Return by 1,000-Game Split", pad=28)
    ax1.grid(True, axis="x", alpha=0.6)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8.0, frameon=True)

    wins = [row[2]["vs_ppo_3000"]["wins"] for row in order]
    ties = [row[2]["vs_ppo_3000"]["ties"] for row in order]
    losses = [row[2]["vs_ppo_3000"]["losses"] for row in order]

    ax2.barh(y, wins, color="#10b981", label="Wins vs PPO")
    ax2.barh(y, ties, left=wins, color="#334155", label="Ties")
    ax2.barh(y, losses, left=np.array(wins) + np.array(ties), color="#f43f5e", label="Losses")

    for i, (w_n, l_n) in enumerate(zip(wins, losses)):
        ax2.text(
            3060,
            i,
            f"{w_n:,}W / {l_n:,}L",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color="#34d399" if l_n == 0 else ("#fbbf24" if l_n <= 55 else "#fb7185"),
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(order))
    ax2.invert_yaxis()
    ax2.set_xlim(0, 3950)
    ax2.set_xticks([0, 1000, 2000, 3000])
    ax2.set_xlabel("Games Out of 3,000 Paired Seeds")
    ax2.set_title("Per-Game Outcomes vs PPO Baseline", pad=28)
    ax2.grid(True, axis="x", alpha=0.6)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8.2, frameon=True)

    fig.tight_layout()
    save_both(fig, "theta-3000-comparison")


def fig3_layer_ablation(abl: dict) -> None:
    rows = abl["layer_ablation_fresh_60k_1000games"]
    base_d = dict(np.load(ROOT / "spaces/kimi-theta-offline-breakout/weights/ppo_baseline.npz"))
    v4_d = dict(np.load(ROOT / "spaces/kimi-theta-offline-breakout/weights/kimi_v4.npz"))
    th_all_d = dict(np.load(RESULTS / "kimi_theta_from_ppo.npz"))
    th_w1_d = dict(np.load(RESULTS / "kimi_theta_w1_direct.npz"))
    raw_d = dict(np.load(RESULTS / "kimi_raw_adam_lr002.npz"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.suptitle(
        "Causal Layer-Swap Dissection: Why Unlocking W1 (Perception) Changes Everything",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    labels = [r["label"] for r in rows]
    diffs = [r["mean_diff"] for r in rows]
    colors = [
        "#64748b" if d == 0 else ("#2dd4bf" if d > 4.0 else ("#38bdf8" if d > 0 else "#f43f5e"))
        for d in diffs
    ]
    y = np.arange(len(rows))
    ax1.barh(y, diffs, color=colors)
    ax1.axvline(0, color="#94a3b8", lw=1.2)
    for i, r in enumerate(rows):
        d = r["mean_diff"]
        x_pos = d + 0.14 if d >= 0 else d - 0.14
        ha = "left" if d >= 0 else "right"
        ax1.text(
            x_pos,
            i,
            f"{d:+.3f} ({r['wins']}W/{r['losses']}L)",
            va="center",
            ha=ha,
            fontsize=8.8,
            fontweight="bold",
        )
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlim(-3.9, 7.4)
    ax1.set_xlabel("Paired Mean Return Delta vs PPO (1,000 Untouched fresh_60k Games)")
    ax1.set_title("Transplanting Layers from Theta-All-Layers into PPO")
    ax1.grid(True, axis="x", alpha=0.6)

    # Panel 2: Relative % L2 weight change per layer across methods
    tensors = ["W1", "b1", "W2", "b2", "W3", "b3"]
    def rel_pct(d):
        return [
            float(np.linalg.norm(d[k].astype(np.float32) - base_d[k].astype(np.float32)))
            / (float(np.linalg.norm(base_d[k].astype(np.float32))) + 1e-12)
            * 100.0
            for k in tensors
        ]

    x = np.arange(len(tensors))
    w = 0.2
    ax2.bar(x - 1.5 * w, rel_pct(v4_d), width=w, color="#f59e0b", label="Kimi v4 (W1 = 0%)")
    ax2.bar(x - 0.5 * w, rel_pct(th_all_d), width=w, color="#38bdf8", label="Theta All-Layers")
    ax2.bar(x + 0.5 * w, rel_pct(th_w1_d), width=w, color="#2dd4bf", label="Theta W1-Scoped")
    ax2.bar(x + 1.5 * w, rel_pct(raw_d), width=w, color="#a78bfa", label="Raw Adam (lr=0.002)")

    ax2.set_xticks(x)
    ax2.set_xticklabels(tensors, fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 21.5)
    ax2.set_ylabel("Relative Weight Change ||ΔW||₂ / ||W₀||₂ (%)")
    ax2.set_title("Where Each Method Actually Edited Weights")
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    save_both(fig, "theta-layer-ablation")


def fig4_handwritten_latent(hw: dict) -> None:
    interp = hw["exp2_interpolation"]
    alphas = [r["alpha"] for r in interp]
    samp = [r["practice_sample"] for r in interp]
    gred = [r["practice_greedy"] for r in interp]

    th_trace = hw["exp3_editing"]["theta_trace"]
    raw_trace = hw["exp3_editing"]["raw_adam_trace"]
    steps = [r["step"] for r in th_trace]
    th_ce = [r["ce_loss"] for r in th_trace]
    raw_ce = [r["ce_loss"] for r in raw_trace]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9))
    fig.suptitle(
        "Theta Latent Geometry on FailureIsAllYouNeed's Handwritten Sparse Baseline (78 Nonzeros)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )

    ax1.plot(alphas, samp, "o-", color="#38bdf8", lw=2.4, ms=7, label="Practice Sample Return (32 seeds)")
    ax1.plot(alphas, gred, "s-", color="#2dd4bf", lw=2.4, ms=7, label="Practice Greedy Return (32 seeds)")
    ax1.axvline(0.75, color="#f59e0b", ls="--", lw=1.4, label="α = 0.75 dual-mode sweet spot")
    ax1.annotate(
        "cos(z_qwen − z_base,\n     z_track − z_base) = 0.928",
        xy=(0.75, 14.28),
        xytext=(1.12, 8.2),
        arrowprops=dict(arrowstyle="->", color="#f59e0b"),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#f59e0b"),
    )
    ax1.set_title("Latent Interpolation: z(α) = z_base + α(z_track − z_base)")
    ax1.set_xlabel("Interpolation Factor α")
    ax1.set_ylabel("Mean Practice Return")
    ax1.set_ylim(0, 16.0)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.4)

    ax2.plot(steps, th_ce, "o-", color="#2dd4bf", lw=2.6, ms=6.5, label="Theta Latent Adam (12 steps)")
    ax2.plot(steps, raw_ce, "D--", color="#f43f5e", lw=2.4, ms=6.5, label="Raw Weight Adam (12 steps, same lr=0.15)")
    ax2.annotate(
        "Readout-scoped Theta:\n512-seed greedy gate\n9.61 → 15.85 (+6.24)",
        xy=(12, th_ce[-1]),
        xytext=(6.2, 3.2),
        arrowprops=dict(arrowstyle="->", color="#2dd4bf"),
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#2dd4bf"),
    )
    ax2.set_title("12-Step Sign-Flip Speed on ±8 Reversed Readout Fault")
    ax2.set_xlabel("Optimization Step")
    ax2.set_ylabel("Failure Cross-Entropy Loss ↓")
    ax2.set_xticks(steps)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    save_both(fig, "theta-handwritten-latent")


def main() -> None:
    theta_rep = json.loads((RESULTS / "kimi_theta_report.json").read_text())
    abl = json.loads((RESULTS / "ablation_complete.json").read_text())
    hw = json.loads((RESULTS / "handwritten_results.json").read_text())

    fig1_progression(theta_rep, abl)
    fig2_3000_comparison(abl)
    fig3_layer_ablation(abl)
    fig4_handwritten_latent(hw)


if __name__ == "__main__":
    main()
