---
title: KT-02 Asterix Offline Weight-Space Console
emoji: 🕹️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# KT-02 · MinAtar Asterix Offline Weight-Space Console

100% air-gapped, 4-wide interactive MinAtar Asterix sandbox comparing **Theta `W1`-Scoped (0-Probe)** vs **Raw Adam (0-Probe)** vs **Dense Base** vs **Astra Sparse Reference**—demonstrating live how Theta's 50,000-model prior prevents catastrophic forgetting when preservation probes are removed (`kl = 0`).

- **Zero internet at runtime**: Python stdlib + `numpy` + `minatar==1.0.15` only. No PyTorch, no Theta, no external CDNs.
- **Companion Breakout Space**: [`HarleyCooper/kimi-theta-offline-breakout`](https://huggingface.co/spaces/HarleyCooper/kimi-theta-offline-breakout)
- **Full study & code**: [`HarleyCoops/FailureIsAllYouNeed@theta-kimi-surgery`](https://github.com/HarleyCoops/FailureIsAllYouNeed/tree/theta-kimi-surgery)
