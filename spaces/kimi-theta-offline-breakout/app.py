"""100% offline standalone Breakout sandbox server for Kimi + Theta repaired policy.

Industrial design: Matte off-bone chassis, brushed anodized aluminum deck,
blue-steel machined accents, recessed OLED courts, live 32-unit h2 oscilloscope,
rotary seed encoder, and exact action-divergence detector.

Dependencies: Python 3.10+ standard library + NumPy ONLY.
No PyTorch, no Theta, no Hugging Face Hub calls, no external CDNs, no internet required.
"""

from __future__ import annotations

import hashlib
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from game import ACTIONS, Breakout
from policy import Policy, SHAPES

ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / "weights"

MODEL_SPECS = [
    (
        "raw_adam_lr002",
        "RAW ADAM (0L)",
        "SAME FAILURE LOOP · W1+W2+W3 · 16.90",
        "kimi_raw_adam_lr002.npz",
    ),
    (
        "theta_w1_direct",
        "THETA W1-SCOPED",
        "LATENT REPAIR · W1+b1 ONLY · 15.75",
        "kimi_theta_w1_direct.npz",
    ),
    (
        "kimi_theta",
        "THETA ALL-LAYERS",
        "ALL-LAYER LATENT REPAIR · 12.68",
        "kimi_theta_from_ppo.npz",
    ),
    (
        "kimi_v4",
        "KIMI v4",
        "CLOSED-FORM SOLVER · W2/W3 · 12.35",
        "kimi_v4.npz",
    ),
    (
        "ppo_baseline",
        "PPO BASELINE",
        "UNEDITED POLICY · 17,253 PARAMS · 8.91",
        "ppo_baseline.npz",
    ),
]


def load_models() -> tuple[dict[str, Policy], list[dict]]:
    policies: dict[str, Policy] = {}
    meta: list[dict] = []
    for key, label, subtitle, fname in MODEL_SPECS:
        path = WEIGHTS_DIR / fname
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        data = np.load(path)
        policies[key] = Policy({k: data[k].astype(np.float32) for k in SHAPES})
        meta.append(
            {
                "id": key,
                "label": label,
                "subtitle": subtitle,
                "file": fname,
                "bytes": len(raw),
                "sha256": sha[:16],
                "params": int(sum(int(np.prod(s)) for s in SHAPES.values())),
            }
        )
    return policies, meta


POLICIES, MODEL_META = load_models()


def forward_telemetry(policy: Policy, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(obs, dtype=np.float32)
    w = policy.weights
    h1 = np.tanh(x @ w["W1"] + w["b1"])
    h2 = np.tanh(h1 @ w["W2"] + w["b2"])
    logits = h2 @ w["W3"] + w["b3"]
    probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()
    return h2, logits, probs


def run_episode(policy: Policy, seed: int, max_steps: int = 200) -> dict:
    game = Breakout(max_steps)
    obs, info = game.reset(seed)
    h2_0, logits_0, probs_0 = forward_telemetry(policy, obs)
    frames = [
        {
            "step": 0,
            "ball": [int(game.row), int(game.col)],
            "paddle": int(game.paddle),
            "bricks": sorted([int(r), int(c)] for r, c in game.bricks),
            "action": None,
            "action_name": "READY",
            "probs": [round(float(p), 3) for p in probs_0],
            "logits": [round(float(v), 2) for v in logits_0],
            "h2": [round(float(v), 2) for v in h2_0],
            "reward": 0.0,
            "return": 0.0,
            "reason": info["reason"],
        }
    ]
    while not (game.terminated or game.truncated):
        h2, logits, probs = forward_telemetry(policy, obs)
        action = int(probs.argmax())
        obs, reward, _, _, info = game.step(action)
        frames.append(
            {
                "step": int(info["step"]),
                "ball": [int(game.row), int(game.col)],
                "paddle": int(game.paddle),
                "bricks": sorted([int(r), int(c)] for r, c in game.bricks),
                "action": action,
                "action_name": ACTIONS[action].upper(),
                "probs": [round(float(p), 3) for p in probs],
                "logits": [round(float(v), 2) for v in logits],
                "h2": [round(float(v), 2) for v in h2],
                "reward": float(reward),
                "return": float(info["return"]),
                "reason": info["reason"],
            }
        )
    return {
        "seed": seed,
        "return": float(game.total),
        "steps": int(game.steps),
        "bricks_remaining": int(len(game.bricks)),
        "reason": game.reason,
        "frames": frames,
    }


def first_divergence_tick(ep_a: dict, ep_b: dict) -> int | None:
    n = min(len(ep_a["frames"]), len(ep_b["frames"]))
    for i in range(1, n):
        if ep_a["frames"][i]["action"] != ep_b["frames"][i]["action"]:
            return i
    return None


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>KT-01 · Kimi × Theta Weight-Space Field Unit</title>
<style>
:root{
  --bone:#e7e1d4;
  --bone-deep:#dcd5c6;
  --bone-hi:#f2ede2;
  --bone-edge:#c9c0ae;
  --alu-top:#d9dde2;
  --alu-mid:#cbd0d7;
  --alu-bot:#bfc5ce;
  --alu-hi:#eef1f4;
  --alu-sh:#9ca4af;
  --steel-dark:#1c3a54;
  --steel:#2d5d86;
  --steel-mid:#3f79ab;
  --steel-glow:#67a8e0;
  --ink:#1f252c;
  --ink-muted:#57606b;
  --oled:#131920;
  --oled-grid:#202b37;
  --brick:#d89c4e;
  --miss:#d95b52;
  --mono:ui-monospace,"SFMono-Regular","Cascadia Mono",Consolas,Menlo,monospace;
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Helvetica,Arial,sans-serif;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:var(--bone);color:var(--ink);font-family:var(--sans);-webkit-font-smoothing:antialiased}
body{
  min-height:100vh;
  padding:22px 16px 34px;
  background:
    radial-gradient(circle at 20% 0%, rgba(255,252,245,0.55), transparent 55%),
    radial-gradient(circle at 85% 100%, rgba(45,93,134,0.08), transparent 48%),
    var(--bone);
}

/* Outer matte off-bone chassis */
.unit{
  max-width:1660px;
  margin:0 auto;
  background:var(--bone);
  border:1px solid var(--bone-edge);
  border-radius:22px;
  padding:16px;
  box-shadow:
    0 22px 46px rgba(31,37,44,0.12),
    0 3px 8px rgba(31,37,44,0.08),
    inset 0 1px 0 var(--bone-hi),
    inset 0 -2px 0 rgba(145,137,121,0.28);
  position:relative;
}

/* Corner Torx fasteners */
.screw{
  position:absolute;
  width:11px;height:11px;border-radius:50%;
  background:radial-gradient(circle at 35% 35%, #eef1f4, #aeb6c0 70%, #86909c);
  box-shadow:inset 0 1px 2px rgba(0,0,0,0.35), 0 1px 0 var(--bone-hi);
}
.screw::after{
  content:"";position:absolute;inset:3px;border-radius:50%;
  background:conic-gradient(#535c66 0 45deg,#8d96a1 45deg 90deg,#535c66 90deg 135deg,#8d96a1 135deg 180deg,#535c66 180deg 225deg,#8d96a1 225deg 270deg,#535c66 270deg 315deg,#8d96a1 315deg);
  opacity:0.75;
}
.s-tl{top:10px;left:10px}.s-tr{top:10px;right:10px}.s-bl{bottom:10px;left:10px}.s-br{bottom:10px;right:10px}

/* Top silkscreened header strip */
.header{
  display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:12px;
  padding:4px 12px 14px;
  border-bottom:1px solid rgba(31,37,44,0.12);
}
.brand-block{display:flex;align-items:center;gap:14px}
.model-tag{
  font-family:var(--mono);font-size:11px;font-weight:700;letter-spacing:0.14em;
  background:var(--steel-dark);color:#e9eff5;
  padding:5px 9px;border-radius:6px;
  box-shadow:inset 0 1px 0 rgba(255,255,255,0.18), 0 1px 2px rgba(0,0,0,0.2);
}
h1{margin:0;font-size:18px;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:var(--ink)}
.sub{font-family:var(--mono);font-size:11px;color:var(--ink-muted);letter-spacing:0.04em;margin-top:3px}
.badges{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.spec-pill{
  font-family:var(--mono);font-size:10px;letter-spacing:0.08em;text-transform:uppercase;
  padding:4px 8px;border-radius:4px;
  background:var(--bone-deep);border:1px solid var(--bone-edge);color:var(--ink-muted);
}
.spec-pill.steel{
  background:rgba(45,93,134,0.12);border-color:rgba(45,93,134,0.38);color:var(--steel-dark);font-weight:700;
}

/* Brushed Anodized Aluminum Control Deck */
.deck{
  margin-top:14px;
  background:linear-gradient(180deg, var(--alu-top) 0%, var(--alu-mid) 52%, var(--alu-bot) 100%);
  border:1px solid var(--alu-sh);
  border-radius:14px;
  padding:14px 16px;
  box-shadow:
    inset 0 1px 0 var(--alu-hi),
    inset 0 -1px 0 rgba(120,128,139,0.45),
    0 2px 5px rgba(31,37,44,0.08);
  display:grid;
  grid-template-columns:auto 1fr auto;
  gap:16px;
  align-items:center;
}
@media(max-width:920px){.deck{grid-template-columns:1fr;gap:12px}}

/* Machined Rotary Seed Encoder */
.encoder-group{display:flex;align-items:center;gap:12px}
.knob-wrap{display:flex;flex-direction:column;align-items:center;gap:4px}
.knob{
  width:54px;height:54px;border-radius:50%;
  background:
    radial-gradient(circle at 30% 25%, #f5f7f9 0%, #cdd3da 45%, #9ea7b2 100%);
  border:1px solid #86909c;
  box-shadow:
    0 4px 10px rgba(24,31,39,0.28),
    0 1px 2px rgba(24,31,39,0.22),
    inset 0 2px 2px rgba(255,255,255,0.75);
  position:relative;cursor:ns-resize;user-select:none;
}
.knob-cap{
  position:absolute;inset:7px;border-radius:50%;
  background:linear-gradient(145deg, #e5e8ec, #b9c0c9);
  border:1px solid rgba(255,255,255,0.65);
}
.knob-notch{
  position:absolute;top:5px;left:50%;width:3px;height:12px;margin-left:-1.5px;
  background:var(--steel);border-radius:2px;
  box-shadow:0 0 4px rgba(63,121,171,0.55);
  transform-origin:50% 20px;
}
.micro-lbl{
  font-family:var(--mono);font-size:9px;letter-spacing:0.14em;text-transform:uppercase;color:#414a54;font-weight:700;
}
.seed-box{display:flex;flex-direction:column;gap:4px}
.seed-readout{
  display:flex;align-items:center;gap:6px;
  background:var(--oled);border-radius:7px;padding:4px 6px;
  border:1px solid #59636e;
  box-shadow:inset 0 2px 5px rgba(0,0,0,0.65), 0 1px 0 var(--alu-hi);
}
.seed-readout input{
  background:transparent;border:none;color:var(--steel-glow);
  font-family:var(--mono);font-size:15px;font-weight:700;width:72px;outline:none;
  text-align:right;letter-spacing:0.06em;
}
.seed-readout span{font-family:var(--mono);font-size:9px;color:#738496;letter-spacing:0.12em}

/* Tactile Keycaps */
.keys{display:flex;flex-wrap:wrap;gap:7px;align-items:center}
.key{
  font-family:var(--mono);font-size:11px;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;
  padding:9px 13px;border-radius:7px;cursor:pointer;border:1px solid #969fa9;
  background:linear-gradient(180deg, #f3efe6 0%, #e5dfd2 100%);
  color:var(--ink);
  box-shadow:0 2px 0 #9aa1ab, 0 3px 5px rgba(24,31,39,0.14), inset 0 1px 0 #fff;
  transition:transform 0.05s ease, box-shadow 0.05s ease;
}
.key:hover{background:linear-gradient(180deg, #f8f5ee 0%, #ebe5d8 100%)}
.key:active{transform:translateY(1.5px);box-shadow:0 0.5px 0 #9aa1ab, inset 0 1px 2px rgba(0,0,0,0.12)}
.key.steel{
  background:linear-gradient(180deg, #3c74a4 0%, #2a557b 100%);
  border-color:#1c3a54;color:#f1f6fb;
  box-shadow:0 2px 0 #183249, 0 3px 6px rgba(28,58,84,0.28), inset 0 1px 0 rgba(255,255,255,0.28);
}
.key.steel:hover{background:linear-gradient(180deg, #4783b6 0%, #30608a 100%)}
.key.steel:active{box-shadow:0 0.5px 0 #183249, inset 0 1px 2px rgba(0,0,0,0.25)}
.key.alu{
  background:linear-gradient(180deg, #e1e5ea 0%, #cfd5dc 100%);
  border-color:#8d96a1;
}
.key.active-preset{
  border-color:var(--steel);color:var(--steel-dark);
  box-shadow:0 2px 0 var(--steel), inset 0 1px 0 #fff, 0 0 0 1px rgba(45,93,134,0.25);
}

/* Scrubber & Divergence Strip */
.timeline-bar{
  margin-top:12px;
  display:flex;flex-wrap:wrap;align-items:center;gap:12px;
  padding:8px 14px;
  background:var(--bone-deep);
  border:1px solid var(--bone-edge);
  border-radius:10px;
  box-shadow:inset 0 1px 2px rgba(31,37,44,0.06);
}
.led{
  width:8px;height:8px;border-radius:50%;display:inline-block;
  background:var(--steel-glow);
  box-shadow:0 0 6px var(--steel-glow), inset 0 1px 1px rgba(255,255,255,0.65);
}
.led.off{background:#8c95a0;box-shadow:none}
.tick-display{font-family:var(--mono);font-size:12px;font-weight:700;min-width:96px;color:var(--ink)}
.split-badge{
  font-family:var(--mono);font-size:10px;font-weight:700;letter-spacing:0.08em;
  padding:4px 8px;border-radius:5px;
  background:rgba(45,93,134,0.13);border:1px solid rgba(45,93,134,0.4);color:var(--steel-dark);
  cursor:pointer;
}
.split-badge:hover{background:rgba(45,93,134,0.22)}
input[type=range]{
  flex:1;min-width:160px;height:6px;-webkit-appearance:none;appearance:none;
  background:linear-gradient(90deg, var(--steel) 0%, #b8b1a3 100%);
  border-radius:999px;outline:none;border:1px solid #aba394;
}
input[type=range]::-webkit-slider-thumb{
  -webkit-appearance:none;appearance:none;width:16px;height:22px;border-radius:4px;
  background:linear-gradient(180deg, #f2f4f7, #bcc3cc);
  border:1px solid #6b7480;cursor:pointer;
  box-shadow:0 2px 4px rgba(0,0,0,0.25), inset 0 1px 0 #fff;
}

/* Five Anodized Module Bays — 5-wide on desktop */
.grid{
  margin-top:14px;
  display:grid;
  grid-template-columns:repeat(5,minmax(0,1fr));
  gap:10px;
}
@media(max-width:1200px){.grid{grid-template-columns:repeat(auto-fit,minmax(240px,1fr))}}

.module{
  background:linear-gradient(180deg, #ece6da 0%, #e2dbcc 100%);
  border:1px solid var(--bone-edge);
  border-radius:14px;
  padding:10px;
  box-shadow:inset 0 1px 0 var(--bone-hi), 0 2px 6px rgba(31,37,44,0.06);
  position:relative;
  min-width:0;
}
.module.primary{
  background:linear-gradient(180deg, #dcdfe4 0%, #cfd4db 100%);
  border:1.5px solid var(--steel);
  box-shadow:
    inset 0 1px 0 #f3f5f7,
    0 4px 14px rgba(45,93,134,0.16);
}
.mod-head{display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:8px}
.mod-title{font-family:var(--mono);font-size:11.5px;font-weight:800;letter-spacing:0.05em;color:var(--ink)}
.module.primary .mod-title{color:var(--steel-dark)}
.mod-sub{font-family:var(--mono);font-size:8.5px;letter-spacing:0.05em;color:var(--ink-muted);margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mod-chip{
  font-family:var(--mono);font-size:8.5px;font-weight:700;letter-spacing:0.06em;white-space:nowrap;
  padding:2px 5px;border-radius:4px;background:var(--bone-deep);border:1px solid var(--bone-edge);color:var(--ink-muted);
}
.module.primary .mod-chip{background:var(--steel-dark);border-color:var(--steel-dark);color:#e9f1f8}

/* Recessed OLED Court Well */
.well{
  background:var(--oled);
  border-radius:10px;
  padding:7px;
  border:1px solid #6b7480;
  box-shadow:inset 0 3px 8px rgba(0,0,0,0.75), 0 1px 0 rgba(255,255,255,0.65);
}
canvas.board{width:100%;aspect-ratio:1/1;display:block;border-radius:6px}

/* Live h2 Oscilloscope Strip */
.scope-wrap{
  margin-top:8px;
  background:#10161d;
  border:1px solid #5a6470;
  border-radius:7px;
  padding:5px 7px;
  box-shadow:inset 0 2px 4px rgba(0,0,0,0.65);
}
.scope-head{
  display:flex;justify-content:space-between;align-items:center;
  font-family:var(--mono);font-size:9px;letter-spacing:0.1em;color:#7e93a8;margin-bottom:3px;
}
canvas.scope{width:100%;height:34px;display:block}

/* Telemetry Readouts */
.telemetry{
  margin-top:9px;
  display:grid;grid-template-columns:repeat(3,1fr);gap:6px;
}
.cell{
  background:var(--bone-hi);
  border:1px solid var(--bone-edge);
  border-radius:7px;padding:6px 5px;text-align:center;
  box-shadow:inset 0 1px 0 #fff;
}
.module.primary .cell{background:#e8ecf0;border-color:#aeb7c2}
.cell strong{display:block;font-family:var(--mono);font-size:15px;color:var(--ink)}
.module.primary .cell strong{color:var(--steel-dark)}
.cell span{font-family:var(--mono);font-size:8.5px;letter-spacing:0.12em;color:var(--ink-muted);text-transform:uppercase}

/* 5-Channel Micro-LED Action Meter */
.actions-row{
  margin-top:8px;
  display:grid;grid-template-columns:repeat(5,1fr);gap:4px;
}
.act-led{
  background:var(--bone-deep);border:1px solid var(--bone-edge);border-radius:5px;
  padding:4px 2px;text-align:center;font-family:var(--mono);font-size:9px;font-weight:700;color:var(--ink-muted);
}
.act-led.on{
  background:var(--steel);border-color:var(--steel-dark);color:#f3f8fc;
  box-shadow:0 0 8px rgba(63,121,171,0.45), inset 0 1px 0 rgba(255,255,255,0.3);
}
.act-bar{height:3px;background:rgba(31,37,44,0.14);border-radius:2px;margin-top:3px;overflow:hidden}
.act-bar > i{display:block;height:100%;background:var(--steel-mid)}
.act-led.on .act-bar > i{background:#bfe0ff}

.mod-foot{
  margin-top:7px;font-family:var(--mono);font-size:9.5px;color:var(--ink-muted);
  display:flex;justify-content:space-between;gap:6px;
}

/* Footer engraving */
.footer{
  margin-top:14px;padding:10px 8px 0;
  border-top:1px solid rgba(31,37,44,0.12);
  display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;
  font-family:var(--mono);font-size:10px;color:var(--ink-muted);letter-spacing:0.04em;
}
</style>
</head>
<body>
<main class="unit">
  <span class="screw s-tl"></span><span class="screw s-tr"></span>
  <span class="screw s-bl"></span><span class="screw s-br"></span>

  <header class="header">
    <div class="brand-block">
      <span class="model-tag">KT-01 FIELD</span>
      <div>
        <h1>Kimi × Theta Weight-Space Console</h1>
        <div class="sub">OFFLINE 17,253-PARAM BREAKOUT POLICY · LIVE H2 OSCILLOSCOPE · PURE NUMPY RUNTIME</div>
      </div>
    </div>
    <div class="badges">
      <span class="spec-pill">ZERO INTERNET</span>
      <span class="spec-pill">66 KB CHECKPOINT</span>
      <span class="spec-pill steel">3K AVG: 8.91 → 15.75 (THETA W1) · 16.90 (ADAM 0L)</span>
    </div>
  </header>

  <section class="deck" aria-label="Instrument Controls">
    <div class="encoder-group">
      <div class="knob-wrap">
        <div class="knob" id="knob" title="Drag up/down or scroll to dial seed">
          <div class="knob-cap"></div>
          <div class="knob-notch" id="knobNotch"></div>
        </div>
        <span class="micro-lbl">SEED DIAL</span>
      </div>
      <div class="seed-box">
        <span class="micro-lbl">ACTIVE SEED</span>
        <div class="seed-readout">
          <span>#</span>
          <input id="seed" type="number" value="60272" min="0" max="999999">
        </div>
      </div>
    </div>

    <div class="keys">
      <button class="key steel" id="play">PLAY</button>
      <button class="key" id="step">STEP +1</button>
      <button class="key" id="reset">RESET</button>
      <button class="key alu" id="load">LOAD SEED</button>
      <button class="key alu" id="jumpSplit" title="Jump 2 ticks before Theta diverges from PPO">JUMP SPLIT</button>
    </div>

    <div class="keys">
      <span class="micro-lbl" style="margin-right:2px">FRESH 60K</span>
      <button class="key preset" data-seed="60272">60272</button>
      <button class="key preset" data-seed="60265">60265</button>
      <button class="key preset" data-seed="60195">60195</button>
      <button class="key preset" data-seed="60000">60000</button>
    </div>
  </section>

  <section class="timeline-bar">
    <span class="led" id="runLed"></span>
    <span class="tick-display" id="tickLabel">T 000 / 000</span>
    <input id="seek" type="range" min="0" max="0" value="0" aria-label="Episode tick">
    <button class="split-badge" id="splitBadge">SPLIT: —</button>
  </section>

  <section class="grid" id="cards"></section>

  <footer class="footer">
    <span>HARLEYCOOPS / FAILUREISALLYOUNEED · BRANCH: THETA-KIMI-SURGERY</span>
    <span>ENDPOINTS: /api/health · /api/models · /api/compare?seed=60272</span>
  </footer>
</main>

<script>
const ORDER = ['raw_adam_lr002', 'theta_w1_direct', 'kimi_theta', 'kimi_v4', 'ppo_baseline'];
const ACT_SHORT = ['NOP', 'UP', 'DN', 'L', 'R'];
let MODELS = [];
let COMPARE = null;
let tick = 0;
let maxTick = 0;
let timer = null;
let knobAngle = 0;

function stop() {
  if (timer) { clearInterval(timer); timer = null; }
  document.getElementById('play').textContent = 'PLAY';
  document.getElementById('runLed').classList.add('off');
}

function setKnobAngle(seed) {
  knobAngle = ((seed % 360) * 7) % 360;
  document.getElementById('knobNotch').style.transform = `rotate(${knobAngle}deg)`;
}

function drawBoard(canvas, frame, isPrimary) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height, S = W / 10;
  ctx.fillStyle = '#131920';
  ctx.fillRect(0, 0, W, H);

  for (let r = 0; r < 10; r++) {
    for (let c = 0; c < 10; c++) {
      ctx.strokeStyle = '#1d2733';
      ctx.lineWidth = 1;
      ctx.strokeRect(c * S + 0.5, r * S + 0.5, S - 1, S - 1);
      if (r === 0 || r === 9 || c === 0 || c === 9) {
        ctx.fillStyle = '#1e2833';
        ctx.fillRect(c * S + 2, r * S + 2, S - 4, S - 4);
      }
    }
  }

  // Bricks
  for (const [r, c] of frame.bricks) {
    ctx.fillStyle = '#d89c4e';
    ctx.fillRect(c * S + 4, r * S + 7, S - 8, S - 14);
    ctx.fillStyle = 'rgba(255,244,225,0.28)';
    ctx.fillRect(c * S + 4, r * S + 7, S - 8, 3);
  }

  // Paddle
  ctx.fillStyle = isPrimary ? '#67a8e0' : '#8fa1b3';
  for (let dc = -1; dc <= 1; dc++) {
    const pc = frame.paddle + dc;
    ctx.fillRect(pc * S + 2, 8 * S + S * 0.54, S - 4, S * 0.28);
  }

  // Ball
  const [br, bc] = frame.ball;
  ctx.beginPath();
  ctx.arc(bc * S + S / 2, br * S + S / 2, S * 0.23, 0, Math.PI * 2);
  ctx.fillStyle = frame.reason === 'miss' ? '#d95b52' : '#f4efe6';
  ctx.fill();
}

function drawScope(canvas, h2, isPrimary) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = '#10161d';
  ctx.fillRect(0, 0, W, H);

  // Zero centerline
  ctx.strokeStyle = 'rgba(130,154,178,0.25)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, H / 2);
  ctx.lineTo(W, H / 2);
  ctx.stroke();

  if (!h2 || !h2.length) return;
  const step = W / (h2.length - 1);

  // Filled bars + crisp trace
  ctx.fillStyle = isPrimary ? 'rgba(103,168,224,0.25)' : 'rgba(154,170,186,0.20)';
  for (let i = 0; i < h2.length; i++) {
    const x = i * step;
    const y = H / 2 - h2[i] * (H * 0.42);
    ctx.fillRect(x - 1.5, Math.min(y, H / 2), 3, Math.abs(y - H / 2));
  }

  ctx.strokeStyle = isPrimary ? '#67a8e0' : '#9eb0c2';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let i = 0; i < h2.length; i++) {
    const x = i * step;
    const y = H / 2 - h2[i] * (H * 0.42);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

function render() {
  if (!COMPARE) return;
  const pad = n => String(n).padStart(3, '0');
  document.getElementById('tickLabel').textContent = `T ${pad(tick)} / ${pad(maxTick)}`;
  document.getElementById('seek').value = tick;

  for (const id of ORDER) {
    const ep = COMPARE.results[id];
    const f = ep.frames[Math.min(tick, ep.frames.length - 1)];
    const isPrimary = (id === 'theta_w1_direct' || id === 'raw_adam_lr002');
    drawBoard(document.getElementById('cv_' + id), f, isPrimary);
    drawScope(document.getElementById('sc_' + id), f.h2, isPrimary);
    document.getElementById('ret_' + id).textContent = f.return;
    document.getElementById('fin_' + id).textContent = ep.return;
    document.getElementById('brk_' + id).textContent = f.bricks.length;
    document.getElementById('st_' + id).textContent = `${f.reason.toUpperCase()} · STEP ${f.step}/${ep.steps}`;

    const actRow = document.getElementById('ac_' + id);
    actRow.innerHTML = ACT_SHORT.map((lbl, idx) => {
      const p = f.probs ? f.probs[idx] : 0;
      const on = f.action === idx ? ' on' : '';
      return `<div class="act-led${on}">${lbl}<div class="act-bar"><i style="width:${Math.round(p*100)}%"></i></div></div>`;
    }).join('');
  }
}

async function loadSeed(seed) {
  stop();
  const s = Math.max(0, Math.min(999999, Math.round(seed)));
  document.getElementById('seed').value = s;
  setKnobAngle(s);
  document.querySelectorAll('.preset').forEach(b => {
    b.classList.toggle('active-preset', +b.dataset.seed === s);
  });
  const res = await fetch(`/api/compare?seed=${encodeURIComponent(s)}`);
  COMPARE = await res.json();
  tick = 0;
  maxTick = Math.max(...ORDER.map(id => COMPARE.results[id].frames.length - 1));
  document.getElementById('seek').max = maxTick;
  const div = COMPARE.divergence_theta_vs_ppo;
  const badge = document.getElementById('splitBadge');
  badge.textContent = div !== null ? `SPLIT @ T=${div}` : 'NO SPLIT';
  badge.dataset.tick = div !== null ? div : '';
  render();
}

function jumpToSplit() {
  if (!COMPARE || COMPARE.divergence_theta_vs_ppo === null) return;
  stop();
  tick = Math.max(0, COMPARE.divergence_theta_vs_ppo - 2);
  render();
}

async function init() {
  const mres = await fetch('/api/models');
  MODELS = (await mres.json()).models;
  const byId = Object.fromEntries(MODELS.map(m => [m.id, m]));
  const grid = document.getElementById('cards');
  grid.innerHTML = ORDER.map((id, idx) => {
    const m = byId[id];
    const primary = (id === 'theta_w1_direct' || id === 'raw_adam_lr002') ? ' primary' : '';
    return `<article class="module${primary}">
      <div class="mod-head">
        <div>
          <div class="mod-title">0${idx+1} · ${m.label}</div>
          <div class="mod-sub">${m.subtitle}</div>
        </div>
        <span class="mod-chip">${(m.bytes/1024).toFixed(1)} KB</span>
      </div>
      <div class="well">
        <canvas class="board" id="cv_${id}" width="320" height="320"></canvas>
      </div>
      <div class="scope-wrap">
        <div class="scope-head"><span>H2 NEURONS [32 TANH]</span><span id="st_${id}">READY</span></div>
        <canvas class="scope" id="sc_${id}" width="288" height="34"></canvas>
      </div>
      <div class="telemetry">
        <div class="cell"><strong id="ret_${id}">0</strong><span>LIVE</span></div>
        <div class="cell"><strong id="fin_${id}">0</strong><span>FINAL</span></div>
        <div class="cell"><strong id="brk_${id}">24</strong><span>BRICKS</span></div>
      </div>
      <div class="actions-row" id="ac_${id}"></div>
      <div class="mod-foot"><span>${m.file}</span><span>SHA ${m.sha256}</span></div>
    </article>`;
  }).join('');

  document.getElementById('load').onclick = () => loadSeed(+document.getElementById('seed').value);
  document.getElementById('seed').addEventListener('keydown', e => { if (e.key === 'Enter') loadSeed(+e.target.value); });
  document.getElementById('reset').onclick = () => { stop(); tick = 0; render(); };
  document.getElementById('step').onclick = () => { stop(); tick = Math.min(tick + 1, maxTick); render(); };
  document.getElementById('seek').oninput = e => { stop(); tick = +e.target.value; render(); };
  document.getElementById('jumpSplit').onclick = jumpToSplit;
  document.getElementById('splitBadge').onclick = jumpToSplit;
  document.getElementById('play').onclick = () => {
    if (timer) { stop(); return; }
    if (tick >= maxTick) tick = 0;
    document.getElementById('play').textContent = 'PAUSE';
    document.getElementById('runLed').classList.remove('off');
    timer = setInterval(() => {
      if (tick >= maxTick) { stop(); return; }
      tick++;
      render();
    }, 105);
  };
  document.querySelectorAll('.preset').forEach(btn => {
    btn.onclick = () => loadSeed(+btn.dataset.seed);
  });

  // Rotary knob drag + wheel control
  const knob = document.getElementById('knob');
  let dragging = false, startY = 0, startSeed = 60272;
  knob.addEventListener('mousedown', e => {
    dragging = true; startY = e.clientY; startSeed = +document.getElementById('seed').value;
    e.preventDefault();
  });
  window.addEventListener('mousemove', e => {
    if (!dragging) return;
    const delta = Math.round((startY - e.clientY) / 4);
    const next = Math.max(0, Math.min(999999, startSeed + delta));
    document.getElementById('seed').value = next;
    setKnobAngle(next);
  });
  window.addEventListener('mouseup', () => {
    if (!dragging) return;
    dragging = false;
    loadSeed(+document.getElementById('seed').value);
  });
  knob.addEventListener('wheel', e => {
    e.preventDefault();
    const cur = +document.getElementById('seed').value;
    loadSeed(cur + (e.deltaY < 0 ? 1 : -1));
  }, {passive: false});

  document.getElementById('runLed').classList.add('off');
  await loadSeed(60272);
}
init();
</script>
</body>
</html>
"""


class SandboxHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str, status: int = 200) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)

        if parsed.path in ("/", "/index.html"):
            self._send_html(HTML_PAGE)
            return
        if parsed.path == "/api/health":
            self._send_json({"status": "ok", "offline": True, "models": len(POLICIES)})
            return
        if parsed.path == "/api/models":
            self._send_json({"models": MODEL_META})
            return
        if parsed.path == "/api/rollout":
            model_id = qs.get("model", ["kimi_theta"])[0]
            if model_id not in POLICIES:
                self._send_json({"error": f"Unknown model {model_id!r}"}, status=400)
                return
            seed = int(qs.get("seed", ["60272"])[0])
            self._send_json(run_episode(POLICIES[model_id], seed))
            return
        if parsed.path == "/api/compare":
            seed = int(qs.get("seed", ["60272"])[0])
            results = {mid: run_episode(pol, seed) for mid, pol in POLICIES.items()}
            div = first_divergence_tick(results["theta_w1_direct"], results["ppo_baseline"])
            self._send_json(
                {
                    "seed": seed,
                    "divergence_theta_vs_ppo": div,
                    "results": results,
                }
            )
            return

        self._send_json({"error": "Not found"}, status=404)

    def log_message(self, fmt: str, *args) -> None:
        if os.environ.get("QUIET_LOGS") != "1":
            super().log_message(fmt, *args)


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "7860"))
    server = ThreadingHTTPServer((host, port), SandboxHandler)
    print(f"KT-01 Offline Kimi x Theta Console listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
