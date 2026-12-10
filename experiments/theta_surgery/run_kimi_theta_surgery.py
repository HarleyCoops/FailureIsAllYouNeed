"""Combine KimiBrainSurgery's flight-failure miner with Theta all-layer latent editing.

Strict data hygiene:
  - Development / mining seeds:     0 .. 199   (200 seeds; same dev pool as KimiBrainSurgery)
  - Validation selection gate:   1000 .. 1255  (256 seeds; 4x larger than Kimi's 64-seed gate)
  - Historical comparison sets: 20000 .. 20999 (1,000 seeds) and 30000 .. 30999 (1,000 seeds)
  - Brand-new untouched fresh:  60000 .. 60999 (1,000 seeds; NEVER touched during selection)

At deployment time, the output is a standalone ~66 KB weight file (.npz / .safetensors)
with zero Theta or internet dependency.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "vendor"))

from bridge import (  # noqa: E402
    ThetaLatentEditor,
    get_or_create_signals,
    numpy_policy_to_torch,
    save_fiayn_checkpoint,
    torch_state_to_numpy_policy,
)
from theta import WeightSpacePipeline  # noqa: E402
from weight_space_breakout.game import Breakout  # noqa: E402
from weight_space_breakout.policy import Policy, SHAPES  # noqa: E402

PADDLE_MOVES = {0: 0, 1: 0, 2: 0, 3: -1, 4: +1}
DEV_SEEDS = list(range(0, 200))
VAL_GATE_SEEDS = list(range(1000, 1256))
HIST_20K_SEEDS = list(range(20000, 21000))
HIST_30K_SEEDS = list(range(30000, 31000))
FRESH_60K_SEEDS = list(range(60000, 61000))


def load_npz_policy(path: Path) -> Policy:
    d = np.load(path)
    return Policy({k: d[k].astype(np.float32) for k in SHAPES})


def save_npz_policy(policy: Policy, path: Path) -> None:
    np.savez_compressed(path, **{k: v.astype(np.float32) for k, v in policy.weights.items()})


def hidden_and_logits(weights: dict[str, np.ndarray], obs: np.ndarray):
    h1 = np.tanh(obs @ weights["W1"] + weights["b1"])
    h2 = np.tanh(h1 @ weights["W2"] + weights["b2"])
    return h2, h2 @ weights["W3"] + weights["b3"]


def flight_landing(game: Breakout, cap: int = 1000):
    """Exact ball-only forward physics simulation (ascent, brick bounces, wall bounces)."""
    r, c, dy, dx = game.row, game.col, game.dy, game.dx
    bricks = set(game.bricks)
    for t in range(1, cap + 1):
        if not 1 <= c + dx <= 8:
            dx *= -1
        if r + dy < 1:
            dy *= -1
        v = (r + dy, c)
        h = (r, c + dx)
        hits = set()
        hit_v, hit_h = v in bricks, h in bricks
        if hit_v:
            hits.add(v)
            dy *= -1
        if hit_h:
            hits.add(h)
            dx *= -1
        if not hit_v and not hit_h:
            diagonal = (r + dy, c + dx)
            if diagonal in bricks:
                hits.add(diagonal)
                dy *= -1
        bricks.difference_update(hits)
        if not 1 <= c + dx <= 8:
            dx *= -1
        if r + dy < 1:
            dy *= -1
        nr, nc = r + dy, c + dx
        if (nr, nc) in bricks:
            nr, nc = r, c
        if nr >= 8:
            return nc, t
        r, c = nr, nc
    return None


def salvageable_after(paddle_after: int, ticks_left: int, landing_col: int) -> bool:
    lo = max(2, paddle_after - ticks_left)
    hi = min(7, paddle_after + ticks_left)
    return lo <= landing_col + 1 and hi >= landing_col - 1


def eval_greedy(policy: Policy, seeds: list[int]) -> np.ndarray:
    scores = np.empty(len(seeds), dtype=np.float64)
    for i, s in enumerate(seeds):
        game = Breakout(200)
        game.reset(int(s))
        while not (game.terminated or game.truncated):
            game.step(policy.act(game.observation(), None, "greedy"))
        scores[i] = game.total
    return scores


def paired_stats(base_scores: np.ndarray, cand_scores: np.ndarray, seed: int = 42) -> dict:
    diffs = cand_scores - base_scores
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
        "base_mean": round(float(base_scores.mean()), 4),
        "cand_mean": round(float(cand_scores.mean()), 4),
        "mean_diff": round(float(diffs.mean()), 4),
        "sd_diff": round(float(diffs.std(ddof=1)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sign_test_p": round(sign_p, 6),
    }


def mine_flight_failures_with_followthrough(
    policy: Policy,
    seeds: list[int],
    max_probes: int = 3000,
) -> tuple[np.ndarray, list[list[int]], np.ndarray]:
    w64 = {k: v.astype(np.float64) for k, v in policy.weights.items()}
    fail_obs = []
    fail_saving = []
    seen_fail = set()
    probes = []

    for seed in seeds:
        game = Breakout(200)
        game.reset(int(seed))
        while not (game.terminated or game.truncated):
            obs = game.observation()
            _, logits = hidden_and_logits(w64, obs)
            action = int(logits.argmax())
            probes.append(obs.copy())

            land = flight_landing(game)
            if land is not None:
                landing_col, ticks = land
                paddle_after = int(np.clip(game.paddle + PADDLE_MOVES[action], 2, 7))
                if not salvageable_after(paddle_after, ticks - 1, landing_col):
                    saving = [
                        a
                        for a in (0, 3, 4)
                        if salvageable_after(
                            int(np.clip(game.paddle + PADDLE_MOVES[a], 2, 7)),
                            ticks - 1,
                            landing_col,
                        )
                    ]
                    if saving and action not in saving:
                        key = obs.tobytes()
                        if key not in seen_fail:
                            seen_fail.add(key)
                            fail_obs.append(obs.copy())
                            fail_saving.append(list(saving))

                            clone = Breakout(200)
                            clone.reset(int(seed))
                            clone.paddle = game.paddle
                            clone.row, clone.col = game.row, game.col
                            clone.dy, clone.dx = game.dy, game.dx
                            clone.bricks = set(game.bricks)
                            clone.previous = game.previous.copy()
                            clone.steps, clone.total = game.steps, game.total
                            clone.terminated, clone.truncated = game.terminated, game.truncated
                            clone.reason = game.reason

                            for _ in range(min(ticks, 12)):
                                if clone.terminated or clone.truncated:
                                    break
                                c_obs = clone.observation()
                                c_land = flight_landing(clone)
                                if c_land is None:
                                    break
                                c_col, c_ticks = c_land
                                c_saving = [
                                    a
                                    for a in (0, 3, 4)
                                    if salvageable_after(
                                        int(np.clip(clone.paddle + PADDLE_MOVES[a], 2, 7)),
                                        c_ticks - 1,
                                        c_col,
                                    )
                                ]
                                if not c_saving:
                                    break
                                if clone.paddle > c_col and 3 in c_saving:
                                    chosen = 3
                                elif clone.paddle < c_col and 4 in c_saving:
                                    chosen = 4
                                else:
                                    chosen = c_saving[0]
                                c_key = c_obs.tobytes()
                                if c_key not in seen_fail and len(c_saving) < 3:
                                    seen_fail.add(c_key)
                                    fail_obs.append(c_obs.copy())
                                    fail_saving.append(list(c_saving))
                                clone.step(chosen)
                                if clone.row == 8 and clone.dy == -1:
                                    break
            game.step(action)

    rng = np.random.default_rng(12345)
    probes_arr = np.stack(probes).astype(np.float32)
    if len(probes_arr) > max_probes:
        idx = rng.choice(len(probes_arr), size=max_probes, replace=False)
        probes_arr = probes_arr[idx]

    fail_arr = (
        np.stack(fail_obs).astype(np.float32)
        if fail_obs
        else np.zeros((0, 500), dtype=np.float32)
    )
    return fail_arr, fail_saving, probes_arr


def margin_hinge_loss(
    logits: torch.Tensor, saving_masks: torch.Tensor, margin: float = 0.6
) -> torch.Tensor:
    neg_inf = torch.tensor(-1e9, device=logits.device, dtype=logits.dtype)
    save_logits = torch.where(saving_masks, logits, neg_inf).max(dim=-1).values
    bad_logits = torch.where(~saving_masks, logits, neg_inf).max(dim=-1).values
    return F.relu(margin + bad_logits - save_logits).mean()


def run_theta_surgery(
    name: str,
    start_policy: Policy,
    editor: ThetaLatentEditor,
    rounds: int = 5,
    steps_per_round: int = 20,
    lr: float = 0.008,
    residual_scale: float = 0.05,
    kl_weight: float = 35.0,
    logit_l2_weight: float = 1.5,
    margin: float = 0.6,
    editable_keys: set[str] | None = None,
    use_raw_adam: bool = False,
) -> tuple[Policy, dict]:
    current = Policy(start_policy.weights)
    val_mean_cur = float(eval_greedy(current, VAL_GATE_SEEDS).mean())
    history = []
    print(f"\n[{name}] Start validation gate (256 seeds) mean = {val_mean_cur:.4f}")

    for rnd in range(1, rounds + 1):
        t0 = time.time()
        fail_obs_np, fail_saving, probe_obs_np = mine_flight_failures_with_followthrough(
            current, DEV_SEEDS, max_probes=3000
        )
        if len(fail_obs_np) == 0:
            break

        fail_obs = torch.from_numpy(fail_obs_np)
        probe_obs = torch.from_numpy(probe_obs_np)
        saving_masks = torch.zeros((len(fail_saving), 5), dtype=torch.bool)
        for i, acts in enumerate(fail_saving):
            for a in acts:
                saving_masks[i, a] = True

        cur_pt = numpy_policy_to_torch(current)
        with torch.no_grad():
            probe_logits_0 = cur_pt(probe_obs)
            probe_probs_0 = F.softmax(probe_logits_0, dim=-1)
            probe_acts_0 = probe_logits_0.argmax(dim=-1)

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
            raw_net = numpy_policy_to_torch(current)
            for k, p in raw_net.named_parameters():
                p.requires_grad_(editable_keys is None or k in editable_keys)
            opt = torch.optim.Adam(
                [p for p in raw_net.parameters() if p.requires_grad],
                lr=lr * residual_scale * 4.0,
            )
            forward_fn = raw_net
            weights_fn = raw_net.state_dict

        best_round_pol = None
        best_round_val = val_mean_cur
        best_round_info = None

        for step in range(1, steps_per_round + 1):
            fail_logits = forward_fn(fail_obs)
            probe_logits = forward_fn(probe_obs)
            loss_fail = margin_hinge_loss(fail_logits, saving_masks, margin=margin)
            loss_kl = F.kl_div(
                F.log_softmax(probe_logits, dim=-1),
                probe_probs_0,
                reduction="batchmean",
            )
            loss_l2 = F.mse_loss(probe_logits, probe_logits_0)
            loss = loss_fail + kl_weight * loss_kl + logit_l2_weight * loss_l2

            opt.zero_grad()
            loss.backward()
            opt.step()

            if step in (4, 8, 12, 16, steps_per_round):
                with torch.no_grad():
                    cand_pol = torch_state_to_numpy_policy(weights_fn())
                    f_acts = forward_fn(fail_obs).argmax(dim=-1)
                    fixed_frac = float(
                        saving_masks[torch.arange(len(f_acts)), f_acts].float().mean().item()
                    )
                    probe_flips = float(
                        (forward_fn(probe_obs).argmax(dim=-1) != probe_acts_0).float().mean().item()
                    )
                    max_dw = max(
                        float(abs(cand_pol.weights[k] - current.weights[k]).max())
                        for k in SHAPES
                    )
                cand_val_mean = float(eval_greedy(cand_pol, VAL_GATE_SEEDS).mean())
                if cand_val_mean > best_round_val:
                    best_round_val = cand_val_mean
                    best_round_pol = cand_pol
                    best_round_info = {
                        "step": step,
                        "fail_fixed_frac": round(fixed_frac, 4),
                        "probe_flip_pct": round(probe_flips * 100, 2),
                        "max_dw": round(max_dw, 4),
                        "val_mean": round(cand_val_mean, 4),
                        "loss_fail": round(float(loss_fail.item()), 4),
                        "loss_kl": round(float(loss_kl.item()), 4),
                    }

        elapsed = time.time() - t0
        accepted = best_round_pol is not None and best_round_val > val_mean_cur
        if accepted:
            current = best_round_pol
            val_mean_cur = best_round_val
            print(
                f"  Round {rnd} ACCEPTED ({elapsed:.1f}s): val256={val_mean_cur:.4f} "
                f"(fixed={best_round_info['fail_fixed_frac']*100:.1f}%, "
                f"flips={best_round_info['probe_flip_pct']:.2f}%)"
            )
        else:
            print(f"  Round {rnd} REJECTED ({elapsed:.1f}s)")
        history.append(
            {
                "round": rnd,
                "n_fail_states": int(len(fail_obs_np)),
                "accepted": accepted,
                "best_info": best_round_info,
                "val256_after": round(val_mean_cur, 4),
                "seconds": round(elapsed, 2),
            }
        )
        if not accepted:
            break

    return current, {"name": name, "final_val256": round(val_mean_cur, 4), "history": history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=REPO_ROOT / "spaces" / "kimi-theta-offline-breakout" / "weights",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "theta-kimi-surgery",
    )
    parser.add_argument(
        "--signals-cache",
        type=Path,
        default=HERE / "breakout_signals_cache.pt",
    )
    parser.add_argument("--backbone", default="weightspacelabs/theta-200M")
    args = parser.parse_args()

    ppo_base = load_npz_policy(args.weights_dir / "ppo_baseline.npz")
    kimi_v4 = load_npz_policy(args.weights_dir / "kimi_v4.npz")

    base_pt = numpy_policy_to_torch(ppo_base)
    pipeline = WeightSpacePipeline.from_pretrained(args.backbone)
    signals = get_or_create_signals(base_pt, args.signals_cache)
    editor = ThetaLatentEditor(
        pipeline=pipeline,
        reference_model=base_pt,
        lape=signals["lape"],
        description=signals["description"],
        device="cpu",
    )

    theta_from_ppo, log_t1 = run_theta_surgery(
        name="Theta-AllLayers from PPO baseline",
        start_policy=ppo_base,
        editor=editor,
        rounds=5,
        steps_per_round=20,
        lr=0.008,
        residual_scale=0.05,
        kl_weight=35.0,
        logit_l2_weight=1.5,
        margin=0.6,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_npz_policy(theta_from_ppo, args.out_dir / "kimi_theta_from_ppo.npz")
    save_fiayn_checkpoint(theta_from_ppo, args.out_dir / "kimi_theta_from_ppo.safetensors")

    for sname, seeds in [
        ("hist_20k", HIST_20K_SEEDS),
        ("hist_30k", HIST_30K_SEEDS),
        ("fresh_60k", FRESH_60K_SEEDS),
    ]:
        s_base = eval_greedy(ppo_base, seeds)
        s_v4 = eval_greedy(kimi_v4, seeds)
        s_th = eval_greedy(theta_from_ppo, seeds)
        print(
            f"{sname}: ppo={s_base.mean():.3f} | v4={s_v4.mean():.3f} | "
            f"theta={s_th.mean():.3f} (vs ppo {paired_stats(s_base, s_th)['mean_diff']:+.3f}, "
            f"vs v4 {paired_stats(s_v4, s_th)['mean_diff']:+.3f})"
        )


if __name__ == "__main__":
    main()
