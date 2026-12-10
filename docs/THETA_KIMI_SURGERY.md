# Theta × KimiBrainSurgery: Latent-Space Failure Repair, Layer Ablations & Offline Deployment

This branch (`theta-kimi-surgery`) combines `FailureIsAllYouNeed` / `KimiBrainSurgery`'s failure-driven **observe → diagnose → edit → ablate → verify** loop with **Theta** (`weightspacelabs/theta-200M`), a 216M-parameter weight-space autoencoder pretrained on 50,000 PyTorch models.

- **Live offline-capable Space**: [HarleyCooper/kimi-theta-offline-breakout](https://huggingface.co/spaces/HarleyCooper/kimi-theta-offline-breakout) ([direct app](https://harleycooper-kimi-theta-offline-breakout.hf.space), commit `3d6da8873db49f09a8305f889217702efdbc999e`, verified `RUNNING` on `cpu-basic`)
- **Saved checkpoints**:
  - [`results/theta-kimi-surgery/kimi_theta_w1_direct.npz`](../results/theta-kimi-surgery/kimi_theta_w1_direct.npz) — **Best Theta checkpoint** (`15.747` 3k mean, `1,567 W / 29 L`)
  - [`results/theta-kimi-surgery/kimi_theta_w1_transplant.npz`](../results/theta-kimi-surgery/kimi_theta_w1_transplant.npz) — Causal `W1+b1` transplant from all-layer Theta (`13.684` 3k mean, `1,177 W / 55 L`)
  - [`results/theta-kimi-surgery/kimi_theta_from_ppo.npz`](../results/theta-kimi-surgery/kimi_theta_from_ppo.npz) — All-layer Theta (`12.676` 3k mean, `1,177 W / 223 L`)
  - [`results/theta-kimi-surgery/kimi_raw_adam_lr002.npz`](../results/theta-kimi-surgery/kimi_raw_adam_lr002.npz) — **Best overall ablation**: same failure + follow-through + probe-KL loop in raw `W`-space (`16.900` 3k mean, **`1,746 W / 0 L`**)
- **Complete JSON records**: [`ablation_complete.json`](../results/theta-kimi-surgery/ablation_complete.json), [`kimi_theta_report.json`](../results/theta-kimi-surgery/kimi_theta_report.json), [`handwritten_results.json`](../results/theta-kimi-surgery/handwritten_results.json), [`space-deployment.json`](../results/theta-kimi-surgery/space-deployment.json)

---

## 1. Why Kimi v4 never edited `W1` — and how Theta unlocks it

In `KimiBrainSurgery`, there is no explicit `ignore_w1` flag; rather, each closed-form solver only writes to `W2` or `W3`:
- `fullrank_gym.py:67` (`solve_fullrank`, called by `monotonic_gym.py:92` to build `v1` and `v4`) computes 32 block-diagonal `32×32` Gram solves and executes only `new["W2"] = new["W2"] + dW2`.
- `chase_unresolved.py:83` explicitly loops `for layer in ("W2", "W3"):`, modifying only `new["W2"]` or `new["W3"]`.
- `W1` (`500×32`, 16,000 weights) sits behind two `tanh` layers, making closed-form Gram inversion expensive and brittle.

With **Theta**, we convert the `500 → 32 → 32 → 5` NumPy `Policy` into a standard PyTorch `nn.Module` (`0.00e+00` max logit error), tokenize all 6 tensors into **104 tokens** (`z[0:64]=W1`, `z[64]=b1`, `z[65:97]=W2`, `z[97]=b2`, `z[98:103]=W3`, `z[103]=b3`) conditioned on `Qwen/Qwen3-Embedding-8B` LAPE vectors, and optimize `z` through frozen `theta-200M` using trust-region residual decoding:

$$W(z) = W_{\text{base}} + 0.05 \cdot \big(\text{Decode}_\Theta(z) - \text{Decode}_\Theta(z_{\text{base}})\big)$$

## 2. Failure-driven objective & 5-round progression

Zero RL reward training is used. Every round mines only `8–40` avoidable flight-phase misses + forced-rescue follow-through states on dev seeds `0–199`, pairs them with a 3,000-state probe-KL (`35×`) + logit-MSE (`1.5×`) preservation anchor, and promotes a candidate only if it strictly improves the 256-seed validation gate (`1000–1255`):

![Failure-driven monotonic progression on the 256-seed validation gate](../assets/theta-progression.png)

## 3. Complete 3,000-game paired evaluation & ablations

Evaluated deterministically (greedy) on `20000–20999` (1,000), `30000–30999` (1,000), and brand-new untouched `60000–60999` (1,000):

| Method (identical failure + follow-through + KL loop) | `20k` | `30k` | `fresh_60k` | **3,000-game mean** | vs PPO (3k **W / L / T**) | vs Kimi v4 (3k **W / L / T**) |
|---|---:|---:|---:|---:|---|---|
| `ppo_baseline` | 8.694 | 8.886 | 9.149 | **8.910** | — | `44 / 773 / 2,183` |
| `rand_init_theta` (untrained control) | 8.694 | 8.886 | 9.149 | **8.910** | `0 / 0 / 3,000` (0/1 accepted) | `44 / 773 / 2,183` |
| `kimi_v1` (closed-form `W2`) | 9.769 | 9.722 | 10.130 | **9.874** | `+0.964` (`386 / 0 / 2,614`) | `44 / 594 / 2,362` |
| `kimi_v4` (flight miner, `W2`/`W3`) | 12.182 | 12.185 | 12.667 | **12.345** | `+3.435` (`773 / 44 / 2,183`) | — |
| `theta_all_layers` (`W1+W2+W3`) | 12.549 | 12.872 | 12.608 | **12.676** | `+3.767` (`1,177 / 223 / 1,600`) | `+0.332` (`627 / 402 / 1,971`) |
| `theta_w1_transplant` (`W1+b1` swap) | 13.431 | 13.808 | 13.814 | **13.684** | `+4.775` (`1,177 / 55 / 1,768`) | `+1.340` (`640 / 270 / 2,090`) |
| **`theta_w1_direct` (Theta `W1+b1`)** | **15.584** | **15.892** | **15.765** | **15.747** | **`+6.837` (`1,567 / 29 / 1,404`)** | **`+3.402` (`1,021 / 252 / 1,727`)** |
| **`raw_adam_lr002` (raw `W` space)** | **16.823** | **16.931** | **16.947** | **16.900** | **`+7.991` (`1,746 / 0 / 1,254`)** | **`+4.556` (`1,226 / 239 / 1,535`)** |

![3,000-game paired evaluation and per-game Win/Tie/Loss breakdown](../assets/theta-3000-comparison.png)

## 4. Causal layer-swap ablation (1,000 untouched `fresh_60k` games)

Transplanting individual tensors from `theta_all_layers` into `ppo_baseline` isolates exactly what caused the improvement:

| Layers transplanted into `ppo_baseline` | `fresh_60k` mean | Delta vs PPO | W / L / T (1,000 games) |
|---|---:|---:|---|
| None (`ppo_baseline`) | 9.149 | +0.000 | `0 / 0 / 1,000` |
| **Only `W1+b1`** | **13.814** | **+4.665** | **`386 / 18 / 596`** |
| Only `W2+b2` | 9.149 | +0.000 | `0 / 0 / 1,000` |
| Only `W3+b3` | 7.943 | −1.206 | `0 / 67 / 933` |
| `W1+W2` (no `W3`) | 13.814 | +4.665 | `386 / 18 / 596` |
| `W2+W3` (no `W1`) | 7.943 | −1.206 | `0 / 67 / 933` |
| `W1+W3` (no `W2`) | 12.842 | +3.693 | `386 / 67 / 547` |
| All layers (`W1+W2+W3`) | 12.608 | +3.459 | `386 / 85 / 529` |

![Causal layer-swap ablation and relative per-layer weight deltas](../assets/theta-layer-ablation.png)

## 5. Handwritten sparse baseline (`checkpoints/baseline.safetensors`)

On the 78-nonzero handwritten teaching controller (`±8` weights), Theta's latent space aligns Qwen's 3-parameter patch with the reference tracker (`cos = 0.928`), interpolates smoothly to a dual-mode sweet spot at `α = 0.75` (`3.81` sample / `14.28` greedy), and flips the reversed readout within 12 steps (`512`-seed greedy gate `9.61 → 15.85`):

![Theta latent interpolation and 12-step editing speed on the handwritten baseline](../assets/theta-handwritten-latent.png)

## 6. Reproduce figures and offline sandbox

```bash
# Regenerate all 4 figures strictly from saved JSON records (zero model calls)
python scripts/render_theta_figures.py

# Verify air-gapped runtime sandbox (blocks all non-loopback sockets; NumPy only)
cd spaces/kimi-theta-offline-breakout
python verify_offline.py
python app.py
```
