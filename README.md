# FailureIsAllYouNeed

**From observed failures to tested parameter repairs.**

A failure trace gives us a place to look: the observations, decisions, and state
changes that led to an unwanted outcome. Our research question is:

> Given a failed trajectory, what small change to the model's parameters would
> change that outcome while preserving performance elsewhere?

We work backward from behavior, propose an explicit weight edit, replay and
evaluate it, and keep it only if it passes a predefined acceptance check.
The long-term aim is a repeatable **observe → diagnose → edit → verify** loop.

This repository publishes our first completed **tool-assisted, verifier-accepted
Breakout repair**. It establishes improved average performance after a sparse
LLM-proposed edit. Preventing the particular diagnostic failure remains an open
objective: that miss was **not** prevented in this run.

[Live repaired policy](https://huggingface.co/spaces/HarleyCooper/weight-space-breakout-qualified-repair-demo-01)
· [Published weights](https://huggingface.co/HarleyCooper/weight-space-breakout-qualified-repair-01/tree/44bef3f4fe96d48b9d67f308d7734f4693846b91)
· [Completed HF Job](https://huggingface.co/jobs/HarleyCooper/6aea9774c78863f9c6322027)
· [W&B run](https://wandb.ai/christian-cooper-us/weight-space-breakout/runs/7a31ec5872dd3f77)

**Parallel methods companion:** [Kimi's parameter-repair mathematics](docs/KIMI_METHODS.md)
· [Full LaTeX source](docs/kimi-parameter-repair.tex)
· [Typeset PDF](docs/kimi-parameter-repair.pdf)
· [W&B connection and evidence](docs/WANDB.md)

## Evaluation mode matters

The accepted improvement below is for **sampled actions**. A posthoc greedy check
on the same 1,024 audit seeds scored **10.2471 → 1.5674** (local NumPy 2.4.1,
float32). The patch is therefore not an across-mode improvement. The recorded
diagnostic miss remains unprevented. See [the reconciliation](docs/CROSS_REPO_RECONCILIATION.md).

Latest: [batch solver findings](docs/BATCH_REPAIR_FINDINGS.md) · [end-of-day status](docs/STATUS_2026-11-03.md) ·
[paired evaluation dataset](https://huggingface.co/datasets/HarleyCooper/failure-is-all-you-need-evaluations).

## The result

A Qwen editor inspected and proposed changes to a deliberately damaged,
handwritten game policy. The policy has **17,253 parameters** in a
`500 → 32 → 32 → 5` tanh network. Qwen's own weights were unchanged.

| Measurement | Games | Baseline mean return | Repaired mean return | Paired gain | Paired SE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Practice qualification, used during search | 32 | 1.8750 | 4.4688 | +2.5938 | 0.7788 |
| Independent acceptance gate | 512 | 1.2305 | 3.7813 | **+2.5508** | 0.1954 |
| Independent final audit | 1,024 | 1.2803 | 4.0479 | **+2.7676** | 0.1362 |

![Final independent audit: mean return and per-game outcomes](assets/final-audit.png)

The final audit contained **671 improvements, 243 regressions, and 110 ties**.
Acceptance concerned average return. It did not guarantee improvement on each
seed, and neither policy cleared the board in these 1,024 audit games.

The accepted patch changed **3 parameters (about 0.0174%)**:

| Parameter | Before | After |
| --- | ---: | ---: |
| `W3[0,3]` | +8 | −8 |
| `W3[0,4]` | −8 | +8 |
| `b3[0]` | −3 | 0 |

The first two changes reverse the sign of the hidden feature's contribution to
the left/right action logits. The bias change increases the no-op logit relative
to its previous value. These are direct consequences of the network equations;
the separate causal contribution of each change to the return gain has not been
established by an ablation study.

![The exact three-parameter intervention](assets/weight-edit.png)

The editor used **33 model turns**: four inspection calls and 29 proposal calls.
Twenty-eight proposals were valid; one was rejected for an overlong diagnosis.
The first proposal that met the practice rule ended editing automatically.
Its independent gate passed, and the accepted weights were published. The live
Space reproduced the verifier's saved episode exactly. Two additional fresh
inference checks scored 7 and 9; those examples are deployment checks, not another
performance estimate.

![All proposal calls, including unsuccessful and invalid edits](assets/proposal-search.png)

The proposal chart shows mean paired practice gain with ±2 paired standard
errors. These are exploratory proposals against the same baseline, not
successive deployed improvements. Call 25 was invalid and has no score.
The final point comes from the committed submission receipt and verifier;
all other scored points come from tool feedback in the full trace.

## How the experiment worked

```mermaid
flowchart LR
    A[Faulty policy and recorded failure] --> B[Qwen inspects and proposes weight edits]
    B --> C[32 practice games]
    C -->|Does not qualify| B
    C -->|First qualifying edit freezes| D[512 independent gate games]
    D -->|Pass| E[Select repaired weights]
    D -->|Fail| F[Retain baseline]
    E --> G[1024 final audit games]
    F --> G
    G --> H[Publish selected policy and evidence]
```

- Every proposal began from the same faulty baseline and contained at most 64
  scalar assignments. Edits did not accumulate during search.
- Qualification and acceptance each required an actual weight change, mean gain
  greater than 0.10, and gain greater than twice the paired standard error.
- Practice seeds were `4040000–4040031`; gate seeds were `4060000–4060511`;
  final audit seeds were `4090000–4091023`. Gate and audit results were not
  available through the editor's tools.
- The diagnostic replay used seed `314159`. Rescuing it was **not an acceptance
  requirement** in this frozen protocol. Both the controlled replay and the full
  deployed episode still ended in a miss.
- Prime Inference supplied `qwen/qwen3.6-35b-a3b`. HF Jobs CPU ran the existing
  environment, tools, verifier, and final audit. There was no editor-turn cap;
  the rollout had a 60-minute operational timeout.

The prior Prime-hosted launch failed before supplying a trace. That service
failure is preserved in the evidence, with no invented performance score.

## What “working backward” means

The target is an **inverse problem**: find a parameter change consistent with a
desired behavioral correction and preservation constraints. Usually many edits
could change a decision, so a failure does not identify a unique correct patch.

Gradient descent already uses errors to compute parameter updates through
backpropagation. Our distinction is the proposal mechanism: an LLM reads weights
and failure evidence, writes a bounded patch, and receives practice feedback.
This run used no gradient computation or training loop. We are not reconstructing
or reversing the model's training trajectory. This particular starting policy
was handwritten and has no gradient-descent history to reverse.

Tensor shapes describe the architecture; weight values, activations, and
trajectories provide evidence about behavior. A sparse successful intervention
does not by itself prove that a behavior is uniquely located in those parameters.

See [the research idea](docs/IDEA.md) and [the exact protocol](docs/PROTOCOL.md).

## Kimi's analytic repair work

The parallel [KimiBrainSurgery project](https://github.com/HarleyCoops/KimiBrainSurgery)
uses constrained numerical solvers to edit a PPO-trained game policy.
We have added a [full mathematical companion](docs/KIMI_METHODS.md), with
[LaTeX source](docs/kimi-parameter-repair.tex) and a
[compiled PDF](docs/kimi-parameter-repair.pdf), grounded in its pinned code
and [20 W&B runs](https://forge.coreweave.com/wandb/christian-cooper-us/kimi-brain-surgery).

It derives the exact W3 readout edit, its soft null-space penalty, the rank-one
and unrestricted W2 updates, the λ sweeps, and the keep/rollback rule.
W2 uses analytic tanh derivatives and local corrections. These methods solve
for a desired behavioral change under preservation constraints; they do not
reverse the original training trajectory.

![Kimi's 18 solver and lambda sweep runs](assets/kimi-sweeps.png)

The sweeps applied every candidate, including damaging edits. The separate
monotonic run retained only candidates whose mean on the reused gate did not
decrease. Its actual retained-policy curve is shown below; rejected candidate
scores remain visible.

![Kimi's kept policy and rollback timeline](assets/kimi-monotonic.png)

| Kimi checkpoint | Evaluation seeds | Baseline mean | Repaired mean | Paired gain | Wins / losses / ties |
| --- | --- | ---: | ---: | ---: | --- |
| v1 | 20000–20999 | 8.694 | 9.769 | +1.075 | 137 / 0 / 863 |
| v3 | 20000–20999, reused | 8.694 | 10.528 | +1.834 | 137 / 17 / 846 |
| v4 | 30000–30999, fresh | 8.886 | 12.185 | +3.299 | 253 / 20 / 727 |

![Kimi's per-game improvements, regressions, and ties](assets/kimi-paired.png)

These are saved Kimi results, recomputed from per-seed files; this documentation
update did not rerun those repairs. v1's zero observed losses does not establish
universal non-regression. Once earlier evaluation failures informed later
repairs, that old set became development data. v4's fresh set still shows
regressions alongside a higher mean.

The [methods document](docs/KIMI_METHODS.md) keeps source hashes, original
checkpoint hashes, and W&B run IDs together. It also describes a future
interface for combining the projects: editor-selected targets, solver-produced
edits, and independent counterfactual and preservation checks. That combined
loop has not yet been demonstrated. Kimi's greedy PPO policy and our sampled,
handwritten policy are different experiments; their absolute scores are not
a common leaderboard.

## Theta weight-space editing: failure-driven surgery across all layers

On branch `theta-kimi-surgery`, we bridge `FailureIsAllYouNeed` and
`KimiBrainSurgery` into **[Theta](https://github.com/HarleyCoops/theta)**
(`weightspacelabs/theta-200M`), a 216M-parameter conditional VAE Transformer
pretrained on 50,000 PyTorch models. Instead of editing raw weights one scalar
or one closed-form layer at a time, Theta tokenizes the `500 → 32 → 32 → 5`
Breakout policy into **104 latent tokens** (`(104, 128)` with authentic
`Qwen/Qwen3-Embedding-8B` LAPE conditioning) and decodes updates through a
frozen trust-region residual manifold:

$$W(z) = W_{\text{base}} + s \cdot \big(\text{Decode}_\Theta(z) - \text{Decode}_\Theta(z_{\text{base}})\big), \quad s = 0.05$$

**The training signal is purely observed failures—zero RL retraining.** Each
round mines only `8–40` avoidable flight-phase misses plus forced-rescue
follow-through states from dev seeds `0–199`, pairs them with a 3,000-state
probe-KL/L2 preservation anchor, and keeps an edit only if it strictly improves
a 256-seed validation gate (`1000–1255`, 4× larger than Kimi's 64-seed gate).

- [Full Theta × Kimi report](docs/THETA_KIMI_SURGERY.md)
  · [Game #2 Asterix study](docs/ASTERIX_THETA_SURGERY.md)
  · [Live 5-wide KT-01 offline Space](https://huggingface.co/spaces/HarleyCooper/kimi-theta-offline-breakout)
  · [Verified HF checkpoints](https://huggingface.co/HarleyCooper/grid-policy-mlp-theta-surgery)
  · [32,000-row HF traces dataset](https://huggingface.co/datasets/HarleyCooper/theta-kimi-surgery-traces)
  · [Appended evaluations subfolder](https://huggingface.co/datasets/HarleyCooper/failure-is-all-you-need-evaluations/tree/main/theta-kimi-surgery)
  · [Complete 3,000-game ablation JSON](results/theta-kimi-surgery/ablation_complete.json)
  · [HF sync receipt](results/theta-kimi-surgery/hf-sync-receipt.json)

![Failure-driven monotonic surgery progression across 5 rounds on the 256-seed validation gate](assets/theta-progression.png)

*Monotonic 5-round progression on the 256-seed validation gate (left) and remaining mined failure + follow-through states on dev seeds `0–199` (right). All methods optimize the exact same observed-failure + probe-KL objective from `policy_weights.npz`.*

### Complete 3,000-game paired showdown (including 1,000 untouched fresh seeds)

Every candidate below is evaluated deterministically (greedy play) on Kimi's
two historical 1,000-game splits (`20000–20999`, `30000–30999`) plus a
brand-new **1,000-game untouched fresh split (`60000–60999`)** never seen by
either Kimi or Theta:

| Method (identical failure + follow-through + KL loop) | `20000–20999` | `30000–30999` | `60000–60999` (fresh) | **3,000-game mean** | vs PPO (3,000-game **W / L / T**) |
|---|---:|---:|---:|---:|---|
| `ppo_baseline` (original) | 8.694 | 8.886 | 9.149 | **8.910** | — |
| `rand_init_theta` (untrained control) | 8.694 | 8.886 | 9.149 | **8.910** | `+0.000` (`0 / 0 / 3,000`, 0/1 accepted) |
| `kimi_v1` (closed-form `W2`) | 9.769 | 9.722 | 10.130 | **9.874** | `+0.964` (`386 / 0 / 2,614`) |
| `kimi_v4` (flight miner, closed-form `W2`/`W3`) | 12.182 | 12.185 | 12.667 | **12.345** | `+3.435` (`773 / 44 / 2,183`) |
| `theta_all_layers` (Theta `W1+W2+W3`) | 12.549 | 12.872 | 12.608 | **12.676** | `+3.767` (`1,177 / 223 / 1,600`) |
| `theta_w1_transplant` (keep only Theta `W1+b1`) | 13.431 | 13.808 | 13.814 | **13.684** | `+4.775` (`1,177 / 55 / 1,768`) |
| **`theta_w1_direct` (Theta scoped to `W1+b1`)** | **15.584** | **15.892** | **15.765** | **15.747** | **`+6.837` (`1,567 / 29 / 1,404`)** |
| **`raw_adam_lr002` (same loop in raw `W`)** | **16.823** | **16.931** | **16.947** | **16.900** | **`+7.991` (`1,746 / 0 / 1,254`)** |

![3,000-game paired evaluation comparing PPO, Kimi, Theta variants, and LR-tuned Raw Adam](assets/theta-3000-comparison.png)

### Why unlocking `W1` mattered — and what the causal ablation revealed

In `KimiBrainSurgery`, `fullrank_gym.py:67` only updates `new["W2"]` and
`chase_unresolved.py:83` only loops over `("W2", "W3")`; the 16,000-weight
visual perception layer `W1` was never edited. Transplanting individual layers
from `theta_all_layers` back into `ppo_baseline` on all 1,000 untouched
`fresh_60k` games proves two things:

1. **100% of Theta's gain lived in `W1`** (`Only W1+b1`: **`+4.665`**, `386 W / 18 L`),
   with the single largest weight move (`|ΔW1| = 0.1986`) landing on input index
   `316` = `(row 6, col 3, ball channel)`.
2. **Theta's cross-layer attention leaked collateral damage into `W3`**
   (`Only W3+b3`: **`−1.206`**, `0 W / 67 L`). Scoping Theta directly to
   `W1+b1` (`theta_w1_direct`) eliminated that leak and jumped 3,000-game return
   from `12.676 → 15.747` while slashing regressions from `223 → 29` (fewer
   losses than `kimi_v4`'s `44` while scoring `+3.40` bricks higher).

![Causal layer-swap ablation on 1,000 untouched fresh_60k games and per-layer relative weight deltas](assets/theta-layer-ablation.png)

### Honest scientific comparison: Theta vs. Raw Adam on the same failure loop

- **Theta's 50,000-model pretraining is genuinely active:** `rand_init_theta`
  (same 216M architecture, random weights) accepted `0/1` rounds (`8.910`),
  while pretrained `theta_w1_direct` accepted `5/5` rounds and hit **`15.747`**
  (`1,567 W / 29 L`).
- **On this 17k-parameter surgical fine-tuning task, LR-tuned `RawAdam` (`lr=0.002`)
  on the exact same observed-failure + follow-through + probe-KL loop goes even
  further:** **`16.900`** across 3,000 games with **1,746 wins and 0 losses**
  (`0 / 3,000` regressions). Full-rank Euclidean weight space avoids the small
  perturbation leakage introduced by Theta's 2× compression and global attention.
- **On the handwritten sparse baseline (`checkpoints/baseline.safetensors`):**
  Theta's latent space aligns Qwen's 3-parameter patch with the reference tracker
  (`cos = 0.928`), interpolates smoothly to a dual-mode sweet spot at `α = 0.75`
  (`3.81` sample / `14.28` greedy), and flips the `±8` reversed readout in 12
  steps (`512`-seed greedy gate `9.61 → 15.85`) where untuned raw Adam at the
  same `lr` barely moves.

![Theta latent interpolation and 12-step failure editing on FailureIsAllYouNeed's handwritten sparse baseline](assets/theta-handwritten-latent.png)

### Zero-internet runtime deployment (5-wide KT-01 console)

Theta is only needed offline during editing. The deployed 5-bay sandbox in
[`spaces/kimi-theta-offline-breakout/`](spaces/kimi-theta-offline-breakout/)
([live Space](https://huggingface.co/spaces/HarleyCooper/kimi-theta-offline-breakout))
runs solely on **Python stdlib + NumPy** with `49–66 KB` checkpoints (`Raw Adam 0L`,
`Theta W1-Scoped`, `Theta All-Layers`, `Kimi v4`, `PPO Baseline`), live 32-unit
`h2` oscilloscopes, zero external CDNs, and zero outbound network calls
(`python verify_offline.py` blocks non-loopback sockets and verifies exact
deterministic parity).

### Cross-game generalization (Game #2: MinAtar Asterix) — when Theta beats Raw Adam

To test whether the method generalizes beyond Breakout and pin down *when*
Theta's 50,000-model prior outperforms raw weight-space Adam, we ported the
exact pipeline to **MinAtar Asterix** (`600 → 32 → 32 → 6`, 20,486 parameters,
**137 Theta tokens**, native `0.1` sticky actions, 1,000-step horizon) across
two controlled baselines ([full Asterix report](docs/ASTERIX_THETA_SURGERY.md) ·
[live 4-wide KT-02 offline Space](https://huggingface.co/spaces/HarleyCooper/kimi-theta-offline-asterix)):

1. **Sparse Astra-authored Boolean circuit (`asterix-base.npz`, 2.4% nonzero, `±24` to `−80` weights):**
   Reproduced the plateau from `asterix-self-improved-04` (`+0.014` audit).
   Ultra-gentle `theta_w1_gentle` was the only method to accept a round on
   `val64` (`58.30 → 58.55`, `0.13%` flips) and stayed statistically flat on
   `audit_128` (`−0.46`) and untouched `fresh_256` (`+0.16`).
2. **Dense learned Asterix NN (`asterix_dense_base.npz`, 100% dense, `W1 std = 0.174`) under a Zero-Probe stress test (`kl_weight = 0`, 26 mined rescue states only):**

| Method (`kl = 0`, NO preservation probes) | Rescue fix rate | Unseen probe flips | `audit_128` (`50000–50127`) | `fresh_256` (`70000–70255`) |
|---|---:|---:|---|---|
| `dense_base` (100% dense) | — | 0.00% | **5.38** | **5.33** |
| **`theta_w1_0probe` (Theta `W1`-Scoped)** | 76.9% | **1.83%** | **5.65 (`+0.27`, `23W/16L`)** | **5.50 (`+0.17`, `31W/21L`)** |
| `raw_adam_0probe` (`lr = 0.005`) | 92.3% | **19.21%** | **3.24 (`−2.14`, `28W/69L`, *p* = 3.8e-5)** | **3.66 (`−1.66`, `59W/117L`, *p* = 1.5e-5)** |

![Game #2 MinAtar Asterix generalization: Sparse Astra circuit vs Dense NN under Zero Probes](assets/asterix-theta-generalization.png)

### The unified three-regime takeaway (Breakout + Asterix)

| Regime | Winner | Mechanism |
|---|---|---|
| **Dense NN + large probe-KL bank** (Breakout PPO) | **Raw Adam** (`16.90`, `0L`) > Theta `W1` (`15.75`, `29L`) | 3,000 probes supply the safety boundary; direct `W` edits avoid autoencoder blur |
| **Dense NN + NO preservation probes** (Asterix dense, `kl = 0`) | **Theta `W1`** (`+0.27 / +0.17`, `1.8%` flips) ≫ Raw Adam (`−2.14 / −1.66`, `19.2%` flips) | Theta's 50k-model prior acts as an implicit regularizer preventing catastrophic forgetting |
| **Sparse `±24`/`−80` hand-authored circuit** (`asterix-base.npz`) | Neither generalizes cleanly (`~0` net) | Out-of-distribution for Theta; too brittle over 1,000 sticky-action steps |

## Reproduce the published result

Python 3.11+ and a small CPU are sufficient. No API key, GPU, hosted job, or new
editor call is needed to verify the saved result.

```bash
git clone https://github.com/HarleyCoops/FailureIsAllYouNeed.git
cd FailureIsAllYouNeed
python -m pip install -r requirements.txt
python scripts/reproduce.py
```

The default command checks file hashes, both policy fingerprints, the exact
three-parameter patch, per-seed scores, reported statistics, and the acceptance
decision. To replay all 32 practice, 512 gate, and 1,024 audit games for both
policies with the pinned simulator:

```bash
python scripts/reproduce.py --replay
```

Replaying frozen weights is deterministic in the pinned environment. Generating a
new Qwen conversation is stochastic and is a new experiment, not a guarantee of
the same patch. The original hosted job script and full conversation are included
as provenance; the original launch script uses account-specific paths and is not
a portable one-click launcher.

To regenerate the six data figures and check the documented solver algebra:

```bash
python -m pip install -r requirements-figures.txt
python scripts/render_figures.py
python scripts/render_kimi_figures.py
python scripts/check_kimi_math.py
```

The figures use saved numerical records and checkpoint values. No new model
calls or rollouts are made. The [methods page](docs/KIMI_METHODS.md) includes
LaTeX build instructions. `CHECKSUMS.json` covers the published snapshot;
regenerating a plot or PDF may change its file bytes.

## Evidence map

| Artifact | What it records |
| --- | --- |
| [Summary](results/qualified-repair-01/summary.json) | Metrics, hashes, seeds, execution identity, and scope |
| [Paired scores](results/qualified-repair-01/paired_scores.csv) | Every baseline/repaired score for all three splits |
| [Exact patch](results/qualified-repair-01/patch.json) | Accepted scalar assignments |
| [Full trace](results/qualified-repair-01/trace-raw.json) | Qwen messages, tool calls, and scoring record |
| [Verifier report](results/qualified-repair-01/verifier-report.json) | Practice qualification, gate, audit, and failure replay |
| [Frozen plan](results/qualified-repair-01/plan.frozen.json) | Rules recorded before the HF execution |
| [Checkpoints](checkpoints/) | Original and accepted NumPy-compatible safetensors |
| [Deployment proof](results/qualified-repair-01/latest-deployment-check.json) | Pinned live checkpoint and exact replay match |
| [Source provenance](vendor/SOURCE.json) | Original environment commit and file hashes |
| [Proposal history](results/qualified-repair-01/proposal_history.csv) | Every proposal call and its practice result, with source labels |
| [W&B verification](results/qualified-repair-01/wandb-verification.json) | Live MCP query matched the accepted Qwen run |
| [Kimi provenance](results/kimi/provenance.json) | Separate source commit, 23 copied result files, checkpoint hashes, and 20 W&B run IDs |
| [Kimi mathematics](docs/kimi-parameter-repair.tex) | Code-grounded derivations, assumptions, and proposed combination interface |

## What remains to demonstrate

This is one completed repair of a planted fault. It does not establish sustained
recursive improvement, generalization to new game rules, or successful repair of
Cree or Dakota language models. The held-out games test fresh seeds in the same
simulator and distribution. Repeatedly using those seeds for future selection
would make them development data; future trials need new reserved evaluations.

The next scientific target is specific: **prevent a recorded failure under a
controlled replay, then pass a separate preservation test**. Any claim that an
edit isolated a causal mechanism also needs comparisons such as component
ablations and control edits. More checkpoints alone would not establish that.

## Credit and provenance

This is an independent conceptual replication attempt inspired by
[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
by **Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab**.
[Original experiment logs](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp1_which_game)
· [Original announcement](https://x.com/rikiyatakehi/status/2117313742891327994).

Our simulator, handwritten policy, planted fault, editor, and tool-assisted
evaluation differ from their experiment. These are our own results, not a rerun
of their original PPO checkpoint or a reproduction of their reported scores.
The name of this repository expresses a research direction; a failure still
needs context, an objective, and independent verification to become a useful
repair signal.

Environment source is preserved from
[`weight-space-breakout-pipeline@0f4697c`](https://github.com/HarleyCoops/weight-space-breakout-pipeline/tree/0f4697c6c8cbfa48e96220c4e59881f5edfbd0b5).
Published November 3, 2026 (America/Winnipeg); raw execution records retain UTC.
Code and project artifacts are provided under the [MIT license](LICENSE), with
the upstream attribution retained. Original third-party reference weights are
not bundled.
