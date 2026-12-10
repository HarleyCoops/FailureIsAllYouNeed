# Game #2 Generalization (MinAtar Asterix): When Does Theta Beat Raw Adam?

We ported our Theta (`weightspacelabs/theta-200M`) vs. Raw Adam failure-driven surgery pipeline from **Breakout** (`500 → 32 → 32 → 5`, 104 Theta tokens) to **MinAtar Asterix** (`600 → 32 → 32 → 6`, 20,486 parameters, **137 Theta tokens**, native `sticky_action_prob=0.1`, `difficulty_ramping=True`, `horizon=1000`).

![Asterix generalization: Sparse Astra Boolean circuit vs Dense NN under Zero Probes](../assets/asterix-theta-generalization.png)

## Two controlled experiments — and the sharp regime boundary they expose

### Experiment A: Sparse Astra-Authored Circuit (`asterix-base.npz`, 2.4% nonzero, `±24` to `−80` weights)

`asterix-base.npz` is not a dense PPO checkpoint—it is an LLM-authored sparse Boolean circuit (`468 / 19,200` nonzeros in `W1`, `b3[5] = −1000`). Running for 1,000 survival steps under 10% sticky actions makes it extremely brittle:

| Method | `val64` (`1000–1063`) | `audit_128` (`50000–50127`) | `fresh_256` (`70000–70255`) | Probe flips |
|---|---:|---:|---:|---:|
| `asterix_base` | 58.30 | 56.98 | 53.10 | 0.00% |
| `theta_w1_gentle` (full Probe-KL, `s=0.03`) | **58.55** (1/2 accepted) | 56.52 (`−0.46`, `15W/23L`) | 53.26 (`+0.16`, `36W/47L`) | 0.13% |
| `raw_adam` (full Probe-KL, `lr ∈ [5e-4..8e-2]`) | 58.30 (0 accepted) | 56.98 | 53.10 | — |
| `raw_adam_0probe` (`kl=0`, `lr=0.02`) | 34.23 | 30.87 (`−26.12`) | 32.47 (`−20.63`) | 10.41% |
| `theta_0probe` (`kl=0`, all layers) | 11.44 | 9.63 (`−47.35`) | 10.15 (`−42.95`) | 60.44% |

**Takeaway A:** Independently reproduces the exact plateau observed in `asterix-self-improved-04` (`+0.014` on held-out audit). A 2.4%-sparse `±24`/`−80` circuit has almost no continuous null space and sits far outside Theta's dense normal-scale prior.

---

### Experiment B: Dense Learned Asterix Policy (`asterix_dense_base.npz`, 100% dense, `W1 std = 0.174`)

To isolate **weight-manifold geometry** from sparse-circuit brittleness, we ran the identical counterfactual collision-rescue miner (`26` rescue states from dev seeds `0–31`) on a 100%-dense Asterix MLP (`600 → 32 → 32 → 6`), focusing specifically on the **Zero-Probe Stress Test (`kl_weight = 0`, `l2 = 0`)**:

| Method (`kl_weight = 0`, NO safety probes!) | Rescue fix rate | Unseen probe flips | `audit_128` (`50000–50127`) | `fresh_256` (`70000–70255`) |
|---|---:|---:|---|---|
| `dense_base` (100% dense) | — | 0.00% | **5.38** | **5.33** |
| **`theta_w1_0probe` (Theta `W1`-Scoped)** | 76.9% | **1.83%** | **5.65 (`+0.27`, `23W/16L`)** | **5.50 (`+0.17`, `31W/21L`)** |
| `raw_adam_0probe` (`lr = 0.005`) | 92.3% | **19.21%** | **3.24 (`−2.14`, `28W/69L`, *p* = 3.8e-5)** | **3.66 (`−1.66`, `59W/117L`, *p* = 1.5e-5)** |

**Takeaway B (the exact boundary between Raw Adam and Theta):**
- **When you HAVE a large 3,000-probe preservation bank** (Breakout PPO): Raw Adam uses its full 17,253 degrees of freedom to stay in the probe null space and beats Theta (`16.90`, `0L` vs `15.75`, `29L`).
- **When you have NO preservation bank (`kl = 0`, only 26 failure states on a dense NN)**: Raw Adam overfits the 26 failures, flips **19.2%** of unseen decisions, and collapses (`−2.14` / `−1.66`, `p < 4e-5`). **Theta's 50,000-model prior acts as an implicit regularizer**—fixing `76.9%` of failures with **10× fewer collateral flips (`1.83%`)** and **improving** both `audit_128` (`+0.27`) and `fresh_256` (`+0.17`)!

## Interactive Offline Console (KT-02 Asterix)
- **Live 4-wide Hugging Face Space**: [`HarleyCooper/kimi-theta-offline-asterix`](https://huggingface.co/spaces/HarleyCooper/kimi-theta-offline-asterix) ([direct app](https://harleycooper-kimi-theta-offline-asterix.hf.space)) — 100% air-gapped runtime (`numpy` + `minatar==1.0.15` only, zero PyTorch/Theta/CDNs) comparing `Theta W1 (0-Probe)` vs `Raw Adam (0-Probe)` vs `Dense Base` vs `Astra Sparse Reference` side-by-side on any seed (default fresh seed `70137`: `20` vs `4` vs `3` vs `61`, split at tick `32`).
- **Source & air-gapped verifier**: [`spaces/kimi-theta-offline-asterix/`](../spaces/kimi-theta-offline-asterix/) (`python verify_offline.py`)
- **Deployment receipt**: [`results/asterix-theta-surgery/space-deployment.json`](../results/asterix-theta-surgery/space-deployment.json)

## Saved Records
- [`results/asterix-theta-surgery/asterix_theta_report.json`](../results/asterix-theta-surgery/asterix_theta_report.json)
- [`results/asterix-theta-surgery/asterix_gentle_report.json`](../results/asterix-theta-surgery/asterix_gentle_report.json)
- [`results/asterix-theta-surgery/asterix_dense_report.json`](../results/asterix-theta-surgery/asterix_dense_report.json)
- [`results/asterix-theta-surgery/asterix_dense_theta_w1_0probe.npz`](../results/asterix-theta-surgery/asterix_dense_theta_w1_0probe.npz)
- [`results/asterix-theta-surgery/asterix_dense_raw_0probe.npz`](../results/asterix-theta-surgery/asterix_dense_raw_0probe.npz)
- [`experiments/asterix_surgery/run_asterix_theta.py`](../experiments/asterix_surgery/run_asterix_theta.py)
