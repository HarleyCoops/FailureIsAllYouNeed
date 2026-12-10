"""Cross-game generalization test (Game #2: MinAtar Asterix).

Bridges the 20,486-parameter (600 -> 32 -> 32 -> 6, tanh) Asterix policy into Theta-200M
(137 active tokens, single window, Qwen3-Embedding-8B LAPE + description conditioning) and
runs a fair, zero-leakage comparison of:
  1. Pretrained Theta All-Layers (W1+W2+W3) with Probe-KL
  2. Pretrained Theta W1-Scoped (W1+b1) with Probe-KL
  3. Pretrained Theta W2+W3-Scoped with Probe-KL
  4. LR-swept Raw Adam (All-Layers) with Probe-KL
  5. Zero-Probe Stress Test (kl_weight=0): Pretrained Theta vs Raw Adam

Strict seed splits:
  - Dev / failure mining:   0 .. 31     (32 episodes)
  - Validation gate:     1000 .. 1063   (64 episodes)
  - Reserved audit:     50000 .. 50127  (128 episodes; matches ASTERIX_RESULTS_2026-11-04.md)
  - Untouched fresh:    70000 .. 70255  (256 episodes; brand-new never-seen split)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "theta_surgery"))

import asterix_env as ax  # noqa: E402
from bridge import ThetaLatentEditor, get_or_create_signals  # noqa: E402
from theta import WeightSpacePipeline  # noqa: E402

ASTERIX_DESCRIPTION = (
    "A 3-layer tanh multilayer perceptron policy for 10x10 MinAtar Asterix. "
    "It takes a 600-dimensional flattened grid observation (player, enemies, trail, treasure) "
    "and outputs 6 action logits (no-op, left, up, right, down, unused) to dodge enemies and collect treasure."
)

HORIZON = 1000
DEV_SEEDS = list(range(0, 32))
VAL_SEEDS = list(range(1000, 1064))
AUDIT_SEEDS = list(range(50000, 50128))
FRESH_SEEDS = list(range(70000, 70256))


class AsterixPolicyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(600, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = torch.tanh(self.fc1(x))
        h2 = torch.tanh(self.fc2(h1))
        return self.fc3(h2)


def ax_policy_to_torch(policy: ax.Policy) -> AsterixPolicyNet:
    net = AsterixPolicyNet()
    w = policy.weights
    with torch.no_grad():
        net.fc1.weight.copy_(torch.from_numpy(w["W1"].T.copy()))
        net.fc1.bias.copy_(torch.from_numpy(w["b1"].copy()))
        net.fc2.weight.copy_(torch.from_numpy(w["W2"].T.copy()))
        net.fc2.bias.copy_(torch.from_numpy(w["b2"].copy()))
        net.fc3.weight.copy_(torch.from_numpy(w["W3"].T.copy()))
        net.fc3.bias.copy_(torch.from_numpy(w["b3"].copy()))
    return net.eval()


def torch_sd_to_ax_policy(sd: dict[str, torch.Tensor]) -> ax.Policy:
    b3 = sd["fc3.bias"].detach().cpu().float().numpy().copy()
    b3[5] = -1000.0  # preserve dead unused action 5 mask
    return ax.Policy(
        {
            "W1": sd["fc1.weight"].detach().cpu().float().numpy().T.copy(),
            "b1": sd["fc1.bias"].detach().cpu().float().numpy().copy(),
            "W2": sd["fc2.weight"].detach().cpu().float().numpy().T.copy(),
            "b2": sd["fc2.bias"].detach().cpu().float().numpy().copy(),
            "W3": sd["fc3.weight"].detach().cpu().float().numpy().T.copy(),
            "b3": b3,
        }
    )


def eval_scores(policy: ax.Policy, seeds: list[int]) -> tuple[np.ndarray, int]:
    eps = ax.evaluate(policy, seeds, HORIZON)
    totals = np.array([e["total"] for e in eps], dtype=np.float64)
    survivors = sum(1 for e in eps if e["reason"] == "time_limit")
    return totals, survivors


def paired_stats(base_s: np.ndarray, cand_s: np.ndarray, seed: int = 42) -> dict:
    diffs = cand_s - base_s
    n = len(diffs)
    wins = int((diffs > 0).sum())
    losses = int((diffs < 0).sum())
    ties = int((diffs == 0).sum())
    rng = np.random.default_rng(seed)
    boots = rng.choice(diffs, size=(20000, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    m = wins + losses
    k = max(wins, losses)
    sign_p = float(2 * sum(comb(m, i) for i in range(k, m + 1)) / (2 ** m)) if m else 1.0
    return {
        "n_games": n,
        "base_mean": round(float(base_s.mean()), 4),
        "cand_mean": round(float(cand_s.mean()), 4),
        "mean_diff": round(float(diffs.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sign_test_p": round(sign_p, 6),
    }


def mine_asterix_failures(
    policy: ax.Policy,
    seeds: list[int],
    max_episodes_to_diagnose: int = 10,
    max_probes: int = 3000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Run dev seeds, pick worst collision episodes, and mine counterfactual rescue paths."""
    episodes = [ax.play(policy, s, HORIZON, trace=True) for s in seeds]
    collisions = [e for e in episodes if e["reason"] == "collision"]
    collisions.sort(key=lambda e: (e["total"], e["steps"]))

    all_probes = np.concatenate([e["observations"] for e in episodes], axis=0)
    rng = np.random.default_rng(12345)
    if len(all_probes) > max_probes:
        idx = rng.choice(len(all_probes), size=max_probes, replace=False)
        all_probes = all_probes[idx]

    x_list, y_list = [], []
    diagnosed_ok = 0
    for ep in collisions[:max_episodes_to_diagnose]:
        targets, _ = ax.diagnose(
            policy, ep, max_anchors=16, depth=3, width=5, rollout_budget=48
        )
        if targets:
            diagnosed_ok += 1
            for t in targets[:2]:
                x_list.append(t["observations"])
                y_list.append(np.asarray(t["actions"], dtype=np.int64))

    if not x_list:
        return (
            np.zeros((0, 600), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            all_probes.astype(np.float32),
            {"collisions": len(collisions), "diagnosed_ok": 0, "rescue_states": 0},
        )

    x_fail = np.concatenate(x_list, axis=0).astype(np.float32)
    y_fail = np.concatenate(y_list, axis=0).astype(np.int64)

    # Deduplicate while preserving order
    seen = set()
    keep_x, keep_y = [], []
    for obs, act in zip(x_fail, y_fail):
        key = obs.tobytes()
        if key not in seen:
            seen.add(key)
            keep_x.append(obs)
            keep_y.append(act)
    x_fail = np.stack(keep_x)
    y_fail = np.asarray(keep_y, dtype=np.int64)
    # Remove target states from probes
    probes = np.asarray([o for o in all_probes if o.tobytes() not in seen], dtype=np.float32)

    return (
        x_fail,
        y_fail,
        probes,
        {
            "collisions": len(collisions),
            "diagnosed_ok": diagnosed_ok,
            "rescue_states": int(len(x_fail)),
            "probe_states": int(len(probes)),
        },
    )


def margin_hinge_valid5(
    logits: torch.Tensor, target_actions: torch.Tensor, margin: float = 2.0
) -> torch.Tensor:
    """Margin hinge over valid actions 0..4 (ignoring dead action 5)."""
    l5 = logits[:, :5]
    idx = torch.arange(len(target_actions), device=logits.device)
    target_l = l5[idx, target_actions]
    mask = torch.ones_like(l5, dtype=torch.bool)
    mask[idx, target_actions] = False
    other_max = l5.masked_fill(~mask, -1e9).max(dim=-1).values
    return F.relu(margin + other_max - target_l).mean()


def run_asterix_surgery(
    name: str,
    start_policy: ax.Policy,
    editor: ThetaLatentEditor,
    rounds: int = 3,
    steps_per_round: int = 20,
    lr: float = 0.015,
    residual_scale: float = 0.25,
    kl_weight: float = 40.0,
    logit_l2_weight: float = 0.05,
    temp: float = 5.0,
    margin: float = 2.0,
    editable_keys: set[str] | None = None,
    use_raw_adam: bool = False,
    accept_without_gate: bool = False,
) -> tuple[ax.Policy, dict]:
    current = ax.Policy(start_policy.weights)
    val_scores_cur, val_surv_cur = eval_scores(current, VAL_SEEDS)
    val_mean_cur = float(val_scores_cur.mean())
    history = []
    print(f"\n[{name}] Start val64 mean={val_mean_cur:.3f} (survivors={val_surv_cur}/64)", flush=True)

    for rnd in range(1, rounds + 1):
        t0 = time.time()
        x_fail_np, y_fail_np, probes_np, m_info = mine_asterix_failures(current, DEV_SEEDS)
        if len(x_fail_np) == 0:
            print(f"  Round {rnd}: no rescue trajectories found.", flush=True)
            break

        fail_obs = torch.from_numpy(x_fail_np)
        fail_act = torch.from_numpy(y_fail_np)
        probe_obs = torch.from_numpy(probes_np)

        cur_pt = ax_policy_to_torch(current)
        with torch.no_grad():
            p0 = cur_pt(probe_obs)[:, :5]
            pp0 = F.softmax(p0 / temp, dim=-1)
            pa0 = p0.argmax(dim=-1)

        if not use_raw_adam:
            z0 = editor.encode(cur_pt)
            z_param, weights_fn, forward_fn, _ = editor.make_residual_forward(
                cur_pt,
                z0,
                use_shell=False,
                editable_keys=editable_keys,
                residual_scale=residual_scale,
            )
            opt = torch.optim.Adam([z_param], lr=lr)
        else:
            raw_net = ax_policy_to_torch(current)
            for k, p in raw_net.named_parameters():
                p.requires_grad_(editable_keys is None or k in editable_keys)
            opt = torch.optim.Adam([p for p in raw_net.parameters() if p.requires_grad], lr=lr)
            forward_fn = raw_net
            weights_fn = raw_net.state_dict

        best_pol = None
        best_val = val_mean_cur
        best_info = None
        last_pol = None
        last_info = None

        for step in range(1, steps_per_round + 1):
            fl = forward_fn(fail_obs)
            pl = forward_fn(probe_obs)[:, :5]
            loss_fail = margin_hinge_valid5(fl, fail_act, margin=margin)
            if kl_weight > 0 or logit_l2_weight > 0:
                loss_kl = F.kl_div(
                    F.log_softmax(pl / temp, dim=-1), pp0, reduction="batchmean"
                )
                loss_l2 = F.mse_loss(pl, p0)
                loss = loss_fail + kl_weight * loss_kl + logit_l2_weight * loss_l2
            else:
                loss_kl = torch.tensor(0.0)
                loss = loss_fail

            opt.zero_grad()
            loss.backward()
            opt.step()

            if step in (5, 10, 15, steps_per_round):
                with torch.no_grad():
                    cand_pol = torch_sd_to_ax_policy(weights_fn())
                    fixed = float((forward_fn(fail_obs)[:, :5].argmax(-1) == fail_act).float().mean().item())
                    flips = float((forward_fn(probe_obs)[:, :5].argmax(-1) != pa0).float().mean().item())
                    max_dw = max(
                        float(abs(cand_pol.weights[k] - current.weights[k]).max())
                        for k in ax.SHAPES
                    )
                cand_val_s, cand_surv = eval_scores(cand_pol, VAL_SEEDS)
                cand_val_m = float(cand_val_s.mean())
                info = {
                    "step": step,
                    "fixed_frac": round(fixed, 4),
                    "probe_flip_pct": round(flips * 100, 2),
                    "max_dw": round(max_dw, 4),
                    "val64_mean": round(cand_val_m, 4),
                    "val64_survivors": int(cand_surv),
                }
                last_pol, last_info = cand_pol, info
                if cand_val_m > best_val:
                    best_val = cand_val_m
                    best_pol = cand_pol
                    best_info = info

        elapsed = time.time() - t0
        if accept_without_gate and last_pol is not None:
            current = last_pol
            val_mean_cur = last_info["val64_mean"]
            accepted = True
            best_info = last_info
            print(
                f"  Round {rnd} APPLIED (0-probe stress, {elapsed:.1f}s): "
                f"fixed={best_info['fixed_frac']*100:.1f}% flips={best_info['probe_flip_pct']:.2f}% "
                f"max|dW|={best_info['max_dw']:.3f} val64={val_mean_cur:.3f}",
                flush=True,
            )
        elif best_pol is not None and best_val > val_mean_cur:
            current = best_pol
            val_mean_cur = best_val
            accepted = True
            print(
                f"  Round {rnd} ACCEPTED ({elapsed:.1f}s): {m_info['rescue_states']} rescue states | "
                f"step {best_info['step']} fixed={best_info['fixed_frac']*100:.1f}% "
                f"flips={best_info['probe_flip_pct']:.2f}% max|dW|={best_info['max_dw']:.3f} | "
                f"val64={val_mean_cur:.3f}",
                flush=True,
            )
        else:
            accepted = False
            print(
                f"  Round {rnd} REJECTED ({elapsed:.1f}s): {m_info['rescue_states']} rescue states; "
                f"last step flips={last_info['probe_flip_pct']:.2f}% val64={last_info['val64_mean']:.3f}",
                flush=True,
            )

        history.append(
            {
                "round": rnd,
                "mining": m_info,
                "accepted": accepted,
                "best_info": best_info,
                "val64_after": round(val_mean_cur, 4),
                "seconds": round(elapsed, 2),
            }
        )
        if not accepted:
            break

    return current, {"name": name, "final_val64": round(val_mean_cur, 4), "history": history}


def main() -> None:
    t_all = time.time()
    out_dir = REPO_ROOT / "results" / "asterix-theta-surgery"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_pol = ax.Policy.load(HERE / "assets" / "asterix-base.npz")
    base_pt = ax_policy_to_torch(base_pol)

    # Verify exact PyTorch <-> NumPy parity
    rng = np.random.default_rng(7)
    test_obs = rng.uniform(0, 1, size=(16, 600)).astype(np.float32)
    np_l = np.stack([base_pol.logits(o) for o in test_obs])
    with torch.no_grad():
        pt_l = base_pt(torch.from_numpy(test_obs)).numpy()
    max_err = float(np.abs(np_l - pt_l).max())
    print(f"Asterix PyTorch <-> NumPy bridge max logit error: {max_err:.2e}", flush=True)
    assert max_err < 1e-3  # float32 1-ULP rounding on +/-1000 logits

    # Load Theta-200M & generate/cache authentic Qwen3-Embedding-8B LAPE for 600->32->32->6
    pipeline = WeightSpacePipeline.from_pretrained("weightspacelabs/theta-200M", local_files_only=True)
    signals = get_or_create_signals(
        base_pt, HERE / "asterix_signals_cache.pt", description_text=ASTERIX_DESCRIPTION
    )
    editor = ThetaLatentEditor(
        pipeline=pipeline,
        reference_model=base_pt,
        lape=signals["lape"],
        description=signals["description"],
        device="cpu",
    )
    print(f"Tokenized Asterix MLP (20,486 params) -> {editor.n_tokens} active tokens", flush=True)

    # 1. Full-probe regime: Theta All-Layers, Theta W1-Scoped, Theta W2+W3-Scoped
    th_all, log_th_all = run_asterix_surgery(
        "Theta-AllLayers (Full Probe-KL)",
        base_pol,
        editor,
        rounds=3,
        steps_per_round=20,
        lr=0.012,
        residual_scale=0.4,
        kl_weight=40.0,
        logit_l2_weight=0.05,
    )
    th_w1, log_th_w1 = run_asterix_surgery(
        "Theta-W1-Scoped (Full Probe-KL)",
        base_pol,
        editor,
        rounds=3,
        steps_per_round=20,
        lr=0.015,
        residual_scale=0.5,
        kl_weight=40.0,
        logit_l2_weight=0.05,
        editable_keys={"fc1.weight", "fc1.bias"},
    )
    th_w23, log_th_w23 = run_asterix_surgery(
        "Theta-W2W3-Scoped (Full Probe-KL)",
        base_pol,
        editor,
        rounds=3,
        steps_per_round=20,
        lr=0.02,
        residual_scale=0.6,
        kl_weight=40.0,
        logit_l2_weight=0.05,
        editable_keys={"fc2.weight", "fc2.bias", "fc3.weight", "fc3.bias"},
    )

    # 2. Fair LR-swept Raw Adam with Full Probe-KL
    best_raw, best_raw_log, best_raw_lr = base_pol, None, None
    best_raw_val = float(eval_scores(base_pol, VAL_SEEDS)[0].mean())
    for lr_raw in [0.005, 0.02, 0.08]:
        pol_r, log_r = run_asterix_surgery(
            f"RawAdam lr={lr_raw} (Full Probe-KL)",
            base_pol,
            editor,
            rounds=3,
            steps_per_round=20,
            lr=lr_raw,
            kl_weight=40.0,
            logit_l2_weight=0.05,
            use_raw_adam=True,
        )
        if log_r["final_val64"] > best_raw_val:
            best_raw_val = log_r["final_val64"]
            best_raw, best_raw_log, best_raw_lr = pol_r, log_r, lr_raw

    # 3. ZERO-PROBE Stress Test (1 round, kl=0, l2=0, NO safety net!)
    th_0probe, log_th_0p = run_asterix_surgery(
        "Theta-AllLayers (ZERO PROBES)",
        base_pol,
        editor,
        rounds=1,
        steps_per_round=15,
        lr=0.012,
        residual_scale=0.4,
        kl_weight=0.0,
        logit_l2_weight=0.0,
        accept_without_gate=True,
    )
    raw_0probe, log_raw_0p = run_asterix_surgery(
        "RawAdam lr=0.02 (ZERO PROBES)",
        base_pol,
        editor,
        rounds=1,
        steps_per_round=15,
        lr=0.02,
        kl_weight=0.0,
        logit_l2_weight=0.0,
        use_raw_adam=True,
        accept_without_gate=True,
    )

    # Save checkpoints
    for name, pol in [
        ("asterix_theta_all.npz", th_all),
        ("asterix_theta_w1.npz", th_w1),
        ("asterix_theta_w23.npz", th_w23),
        ("asterix_raw_adam_best.npz", best_raw),
        ("asterix_theta_0probe.npz", th_0probe),
        ("asterix_raw_adam_0probe.npz", raw_0probe),
    ]:
        pol.save(out_dir / name)

    # Final evaluation on reserved audit_128 (50000-50127) AND untouched fresh_256 (70000-70255)
    print("\n" + "=" * 78)
    print("FINAL ASTERIX EVALUATION: audit_128 (50000-50127) + UNTOUCHED fresh_256 (70000-70255)")
    print("=" * 78, flush=True)
    candidates = {
        "asterix_base": base_pol,
        "theta_all_kl": th_all,
        "theta_w1_kl": th_w1,
        "theta_w23_kl": th_w23,
        "raw_adam_kl": best_raw,
        "theta_0probe": th_0probe,
        "raw_adam_0probe": raw_0probe,
    }
    audit_base, audit_surv_b = eval_scores(base_pol, AUDIT_SEEDS)
    fresh_base, fresh_surv_b = eval_scores(base_pol, FRESH_SEEDS)

    eval_table = {}
    for cname, pol in candidates.items():
        aud_s, aud_surv = eval_scores(pol, AUDIT_SEEDS)
        frs_s, frs_surv = eval_scores(pol, FRESH_SEEDS)
        pa = paired_stats(audit_base, aud_s)
        pf = paired_stats(fresh_base, frs_s)
        eval_table[cname] = {
            "audit_128": {**pa, "survivors": aud_surv},
            "fresh_256": {**pf, "survivors": frs_surv},
        }
        print(
            f"  {cname:18s} | audit128={pa['cand_mean']:6.2f} ({pa['mean_diff']:+6.2f}, W/L/T {pa['wins']:3d}/{pa['losses']:3d}/{pa['ties']:3d}) | "
            f"fresh256={pf['cand_mean']:6.2f} ({pf['mean_diff']:+6.2f}, W/L/T {pf['wins']:3d}/{pf['losses']:3d}/{pf['ties']:3d})",
            flush=True,
        )

    # Causal layer-swap ablation on best Theta checkpoint (if it beat base on val)
    best_th = max(
        [("theta_all_kl", th_all, log_th_all["final_val64"]),
         ("theta_w1_kl", th_w1, log_th_w1["final_val64"]),
         ("theta_w23_kl", th_w23, log_th_w23["final_val64"])],
        key=lambda x: x[2],
    )
    print(f"\nBest Theta on val64: {best_th[0]} ({best_th[2]:.3f}) | Best RawAdam lr={best_raw_lr} ({best_raw_val:.3f})", flush=True)

    report = {
        "n_tokens": editor.n_tokens,
        "best_raw_lr": best_raw_lr,
        "runs": {
            "theta_all_kl": log_th_all,
            "theta_w1_kl": log_th_w1,
            "theta_w23_kl": log_th_w23,
            "raw_adam_kl": best_raw_log,
            "theta_0probe": log_th_0p,
            "raw_adam_0probe": log_raw_0p,
        },
        "evaluations": eval_table,
        "total_runtime_seconds": round(time.time() - t_all, 2),
    }
    (out_dir / "asterix_theta_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved Asterix report to {out_dir / 'asterix_theta_report.json'} in {report['total_runtime_seconds']}s")


if __name__ == "__main__":
    main()
