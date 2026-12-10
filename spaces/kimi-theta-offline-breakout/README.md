---
title: Kimi x Theta Offline Breakout Sandbox
emoji: 🧱
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Kimi × Theta — Offline Breakout Sandbox

Standalone, zero-internet deployment of the **Theta-repaired KimiBrainSurgery PPO policy** (`kimi_theta_from_ppo.npz`, 66 KB, 17,253 parameters).

- **Offline editing step (done once before deployment):** `weightspacelabs/theta-200M` edited all three layers (`W1 + W2 + W3`) of `policy_weights.npz` through its differentiable latent space using KimiBrainSurgery's flight-failure miner and probe-KL preservation.
- **Runtime (this deployment):** Pure Python stdlib + NumPy ONLY. Zero PyTorch, zero Theta, zero Hugging Face Hub calls, zero external CDNs.

## Run locally (air-gapped)

```bash
pip install numpy
python app.py
# Open http://127.0.0.1:7860
```

## Verify offline sandbox integrity

```bash
python verify_offline.py
```

## Deploy to Hugging Face Spaces (Docker)

Push this `offline-deploy/` folder directly to a Hugging Face Docker Space; it listens on port `7860` with zero outbound network calls at runtime.
