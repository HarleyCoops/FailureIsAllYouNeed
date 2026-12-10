# Theta × KimiBrainSurgery: Latent-Space Failure Repair & Offline Deployment

This branch (`theta-kimi-surgery`) combines `FailureIsAllYouNeed` / `KimiBrainSurgery`'s failure-driven observe → diagnose → edit → verify loop with **Theta** (`weightspacelabs/theta-200M`), a weight-space autoencoder trained on 50,000 PyTorch models.

- **Live offline-capable Space**: [HarleyCooper/kimi-theta-offline-breakout](https://huggingface.co/spaces/HarleyCooper/kimi-theta-offline-breakout) ([direct app](https://harleycooper-kimi-theta-offline-breakout.hf.space), commit `3d6da8873db49f09a8305f889217702efdbc999e`, verified `RUNNING` on `cpu-basic`)
- **Winning checkpoint**: [`results/theta-kimi-surgery/kimi_theta_from_ppo.npz`](../results/theta-kimi-surgery/kimi_theta_from_ppo.npz) (`66,127` bytes, `sha256:368cbe07a3a0cc99`, 17,253 parameters)
- **Full paired report**: [`results/theta-kimi-surgery/kimi_theta_report.json`](../results/theta-kimi-surgery/kimi_theta_report.json)
- **Space deployment receipt**: [`results/theta-kimi-surgery/space-deployment.json`](../results/theta-kimi-surgery/space-deployment.json)

## Method

Instead of proposing sparse scalar patches (LLM editor) or linearized per-layer closed-form updates (Kimi's `W3`/`W2` solvers, which left `W1` untouched), we keep `weightspacelabs/theta-200M` **frozen** and optimize the policy's `(104, 128)` latent tokens $z$ via a trust-region residual parameterization:

$$W(z) = W_{\text{base}} + s \cdot \big(\text{Decode}_\Theta(z) - \text{Decode}_\Theta(z_{\text{base}})\big), \quad s = 0.05$$

1. **Exact PyTorch bridge** (`experiments/theta_surgery/bridge.py`): Mirrors `Policy` (`500 → 32 → 32 → 5`, `tanh`) with standard PyTorch `(out, in)` linear layout (`0.00e+00` max logit error vs NumPy) and authentic `Qwen/Qwen3-Embedding-8B` LAPE + description conditioning.
2. **Flight-failure mining + follow-through** (`experiments/theta_surgery/run_kimi_theta_surgery.py`): Mines avoidable flight-phase failures on development seeds `0–199` only, plus forced-rescue successor states until catch.
3. **Preservation objective**: Minimizes multi-saving-action margin hinge on mined failure states + KL divergence (`35×`) and logit MSE (`1.5×`) on 3,000 non-failing probe states.
4. **Validation selection gate**: Accepts a round only if it strictly improves a 256-seed greedy validation gate (`1000–1255`, 4× Kimi's 64-seed gate).

## Results on Dense PPO Policy (`policy_weights.npz`)

Starting from the original PPO policy (`policy_weights.npz`), all-layer Theta latent surgery accepted **5/5 rounds monotonically** on the 256-seed validation gate (`8.918 → 9.094 → 9.535 → 10.922 → 11.070 → 12.391`), editing all three layers (`||ΔW1||₂ = 1.246`, `||ΔW2||₂ = 0.288`, `||ΔW3||₂ = 0.172`). A matched `RawAdam-AllLayers` ablation on the exact same objective accepted **0/1 rounds**.

Paired greedy evaluation across three 1,000-game splits (including brand-new untouched seeds `60000–60999`):

| Split (1,000 games) | `ppo_baseline` | `kimi_v1` | `kimi_v4` | **`kimi_theta_from_ppo`** | vs PPO (diff, W/L/T) | vs `kimi_v4` (diff, W/L/T) |
|---|---:|---:|---:|---:|---|---|
| `20000–20999` (hist) | 8.694 | 9.769 | 12.182 | **12.549** | +3.855 (`392 / 68 / 540`) | +0.367 (`213 / 135 / 652`, *p* = 3.4e-5) |
| `30000–30999` (hist) | 8.886 | 9.722 | 12.185 | **12.872** | +3.986 (`399 / 70 / 531`) | +0.687 (`217 / 121 / 662`, *p* < 1e-6) |
| `60000–60999` (untouched fresh) | 9.149 | 10.130 | **12.667** | 12.608 | +3.459 (`386 / 85 / 529`) | −0.059 (`197 / 146 / 657`) |
| **Combined 3,000-game mean** | **8.910** | **9.874** | **12.345** | **12.676** | **+3.766 (`1,177 / 223 / 1,600`)** | **+0.332 (`627 / 402 / 1,971`)** |

### Honest caveats

- **Individual regressions remain**: Like `kimi_v4`, `kimi_theta_from_ppo` improves mean return strongly across all three 1,000-game splits, but introduces `68–85` per-seed regressions vs `ppo_baseline` per 1,000 games (vs `kimi_v1`'s `0` regressions at a smaller `+0.96` gain, and `kimi_v4`'s `7–20` regressions).
- **Starting from `kimi_v4`**: A secondary candidate (`kimi_theta_from_v4.npz`) passed Round 1 on `val256` (`12.316 → 12.402`) but scored `12.263` vs `v4`'s `12.667` on untouched `60000–60999` and is retained only as an unpromoted record.
- **Handwritten sparse baseline (`checkpoints/baseline.safetensors`)**: Recorded in [`results/theta-kimi-surgery/handwritten_results.json`](../results/theta-kimi-surgery/handwritten_results.json). Because that baseline has only 78 nonzeros with `±8` weights, unconstrained all-layer Theta edits pollute its 17,175 zero entries, while readout-scoped Theta editing (`fc3` only) lifted 512-seed greedy gate return from `9.61 → 15.85` (while lowering unscaled `sample` return to `0.86` due to Theta's `~[-1, 1]` weight-scale prior).

## Zero-Internet Runtime Deployment

Theta is only required during offline editing. At inference/deployment time, [`spaces/kimi-theta-offline-breakout/`](../spaces/kimi-theta-offline-breakout/) runs on **Python stdlib + NumPy only**, with zero outbound network calls, zero external CDNs, and zero PyTorch/Theta dependencies:

```bash
cd spaces/kimi-theta-offline-breakout
python verify_offline.py   # air-gapped verification (blocks non-loopback sockets)
python app.py              # serves side-by-side Breakout sandbox on http://127.0.0.1:7860
```

All previously published files on `codex/initial-results` remain unmodified (`python scripts/reproduce.py` verifies all 114 checksums).
