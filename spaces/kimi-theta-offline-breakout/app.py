"""100% offline standalone Breakout sandbox server for Kimi + Theta repaired policy.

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
        "kimi_theta",
        "Kimi + Theta (All-Layer Latent Repair)",
        "kimi_theta_from_ppo.npz",
    ),
    (
        "kimi_v4",
        "Kimi v4 (Closed-Form W2/W3)",
        "kimi_v4.npz",
    ),
    (
        "ppo_baseline",
        "Original PPO Baseline",
        "ppo_baseline.npz",
    ),
]


def load_models() -> tuple[dict[str, Policy], list[dict]]:
    policies: dict[str, Policy] = {}
    meta: list[dict] = []
    for key, label, fname in MODEL_SPECS:
        path = WEIGHTS_DIR / fname
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        data = np.load(path)
        policies[key] = Policy({k: data[k].astype(np.float32) for k in SHAPES})
        meta.append(
            {
                "id": key,
                "label": label,
                "file": fname,
                "bytes": len(raw),
                "sha256": sha[:16],
                "params": int(sum(int(np.prod(s)) for s in SHAPES.values())),
            }
        )
    return policies, meta


POLICIES, MODEL_META = load_models()


def run_episode(policy: Policy, seed: int, max_steps: int = 200) -> dict:
    game = Breakout(max_steps)
    obs, info = game.reset(seed)
    frames = [
        {
            "step": 0,
            "ball": [int(game.row), int(game.col)],
            "paddle": int(game.paddle),
            "bricks": sorted([int(r), int(c)] for r, c in game.bricks),
            "action": None,
            "action_name": "Initial",
            "probs": None,
            "reward": 0.0,
            "return": 0.0,
            "reason": info["reason"],
        }
    ]
    while not (game.terminated or game.truncated):
        probs = policy.probabilities(obs)
        action = int(probs.argmax())
        obs, reward, _, _, info = game.step(action)
        frames.append(
            {
                "step": int(info["step"]),
                "ball": [int(game.row), int(game.col)],
                "paddle": int(game.paddle),
                "bricks": sorted([int(r), int(c)] for r, c in game.bricks),
                "action": action,
                "action_name": ACTIONS[action],
                "probs": [round(float(p), 4) for p in probs],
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


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kimi × Theta · Offline Breakout Sandbox</title>
<style>
:root{color-scheme:dark;font-family:system-ui,-apple-system,Segoe UI,sans-serif;background:#09111f;color:#e7eefb}
*{box-sizing:border-box}
body{margin:0 auto;max-width:1180px;padding:24px}
.eyebrow{color:#5eead4;letter-spacing:2.5px;font-size:11px;font-weight:700;text-transform:uppercase}
h1{font-size:28px;margin:6px 0 8px}
.sub{color:#9eb0ca;margin:0 0 18px;font-size:14px;line-height:1.5}
.pill{display:inline-block;padding:3px 9px;border-radius:999px;font-size:11px;background:#11263d;border:1px solid #23496d;color:#7dd3fc;margin-right:6px}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;background:#111c2e;border:1px solid #24344c;border-radius:14px;padding:14px 16px;margin-bottom:18px}
input[type=number]{background:#0b1322;color:#fff;border:1px solid #334864;border-radius:8px;padding:8px 10px;width:110px;font-size:14px}
button{background:#1e3450;color:#fff;border:1px solid #375375;border-radius:8px;padding:8px 13px;cursor:pointer;font-size:13px}
button:hover{background:#29466a}
button.primary{background:#0f766e;border-color:#14b8a6}
button.primary:hover{background:#115e59}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
@media(max-width:940px){.grid{grid-template-columns:1fr}}
.card{background:#111c2e;border:1px solid #24344c;border-radius:16px;padding:16px}
.card.highlight{border-color:#14b8a6;box-shadow:0 0 0 1px rgba(20,184,166,0.25)}
.card h2{font-size:15px;margin:0 0 4px}
.meta{font-size:11px;color:#8ea1bc;margin-bottom:10px;font-family:ui-monospace,Consolas,monospace}
canvas{width:100%;aspect-ratio:1/1;display:block;border-radius:10px;background:#070d19}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:10px;text-align:center}
.stat{background:#0b1322;border:1px solid #1e2d43;border-radius:8px;padding:6px}
.stat strong{display:block;font-size:18px;color:#5eead4}
.stat span{font-size:10px;color:#8ea1bc;text-transform:uppercase}
.act{margin-top:8px;font-size:12px;color:#cbd5e1;min-height:18px}
.scrubber{display:flex;align-items:center;gap:12px;margin-bottom:16px}
input[type=range]{flex:1;accent-color:#14b8a6}
.note{margin-top:16px;font-size:12px;color:#8ea1bc;line-height:1.5}
</style>
</head>
<body>
<div class="eyebrow">Offline Standalone Sandbox · Zero Internet · Pure NumPy</div>
<h1>KimiBrainSurgery × Theta — Live Side-by-Side Breakout</h1>
<p class="sub">
  All three 17,253-parameter policies run locally in NumPy with deterministic greedy actions.
  Theta was used offline to edit the weights; at runtime only the 66 KB weight file runs.
</p>
<div style="margin-bottom:14px">
  <span class="pill">No PyTorch / No Theta at runtime</span>
  <span class="pill">100% Air-Gapped</span>
  <span class="pill">3,000-game avg: PPO 8.91 → Kimi v4 12.35 → Kimi+Theta 12.68</span>
</div>

<div class="controls">
  <label style="font-size:13px">Seed: <input id="seed" type="number" value="60272" min="0" max="999999"></label>
  <button class="primary" id="load">Run Seed</button>
  <button id="play">Play</button>
  <button id="step">Step</button>
  <button id="reset">Reset</button>
  <span style="font-size:12px;color:#8ea1bc;margin-left:auto">Untouched fresh_60k showcases:</span>
  <button class="preset" data-seed="60272">60272 (19 vs 3)</button>
  <button class="preset" data-seed="60265">60265 (19 vs 3)</button>
  <button class="preset" data-seed="60195">60195 (19 vs 3)</button>
  <button class="preset" data-seed="60000">60000</button>
</div>

<div class="scrubber">
  <span style="font-size:12px;color:#8ea1bc">Tick: <strong id="tickLabel">0</strong></span>
  <input id="seek" type="range" min="0" max="0" value="0">
</div>

<div class="grid" id="cards"></div>

<p class="note">
  API endpoints on this local server: <code>GET /api/health</code>, <code>GET /api/models</code>,
  <code>GET /api/compare?seed=60272</code>, <code>GET /api/rollout?model=kimi_theta&amp;seed=60272</code>.
</p>

<script>
const ORDER = ['kimi_theta', 'kimi_v4', 'ppo_baseline'];
let MODELS = [];
let COMPARE = null;
let tick = 0;
let maxTick = 0;
let timer = null;

function stop() {
  if (timer) { clearInterval(timer); timer = null; }
  document.getElementById('play').textContent = 'Play';
}

function drawBoard(canvas, frame) {
  const ctx = canvas.getContext('2d');
  const S = canvas.width / 10;
  ctx.fillStyle = '#070d19';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  for (let r = 0; r < 10; r++) {
    for (let c = 0; c < 10; c++) {
      ctx.strokeStyle = '#142034';
      ctx.strokeRect(c * S, r * S, S, S);
      if (r === 0 || r === 9 || c === 0 || c === 9) {
        ctx.fillStyle = '#1e2e45';
        ctx.fillRect(c * S + 2, r * S + 2, S - 4, S - 4);
      }
    }
  }
  ctx.fillStyle = '#f59e0b';
  for (const [r, c] of frame.bricks) {
    ctx.fillRect(c * S + 4, r * S + 7, S - 8, S - 14);
  }
  ctx.fillStyle = '#38bdf8';
  for (let dc = -1; dc <= 1; dc++) {
    const pc = frame.paddle + dc;
    ctx.fillRect(pc * S + 2, 8 * S + S * 0.55, S - 4, S * 0.28);
  }
  const [br, bc] = frame.ball;
  ctx.beginPath();
  ctx.arc(bc * S + S / 2, br * S + S / 2, S * 0.24, 0, Math.PI * 2);
  ctx.fillStyle = frame.reason === 'miss' ? '#fb7185' : '#ffffff';
  ctx.fill();
}

function render() {
  if (!COMPARE) return;
  document.getElementById('tickLabel').textContent = `${tick} / ${maxTick}`;
  document.getElementById('seek').value = tick;
  for (const id of ORDER) {
    const ep = COMPARE.results[id];
    const f = ep.frames[Math.min(tick, ep.frames.length - 1)];
    drawBoard(document.getElementById('cv_' + id), f);
    document.getElementById('ret_' + id).textContent = f.return;
    document.getElementById('fin_' + id).textContent = ep.return;
    document.getElementById('brk_' + id).textContent = f.bricks.length;
    document.getElementById('act_' + id).textContent =
      `Action: ${f.action_name} · Status: ${f.reason} (step ${f.step}/${ep.steps})`;
  }
}

async function loadSeed(seed) {
  stop();
  document.getElementById('seed').value = seed;
  const res = await fetch(`/api/compare?seed=${encodeURIComponent(seed)}`);
  COMPARE = await res.json();
  tick = 0;
  maxTick = Math.max(...ORDER.map(id => COMPARE.results[id].frames.length - 1));
  document.getElementById('seek').max = maxTick;
  render();
}

async function init() {
  const mres = await fetch('/api/models');
  MODELS = (await mres.json()).models;
  const byId = Object.fromEntries(MODELS.map(m => [m.id, m]));
  const grid = document.getElementById('cards');
  grid.innerHTML = ORDER.map(id => {
    const m = byId[id];
    const hl = id === 'kimi_theta' ? ' highlight' : '';
    return `<section class="card${hl}">
      <h2>${m.label}</h2>
      <div class="meta">${m.file} · ${(m.bytes/1024).toFixed(1)} KB · sha256:${m.sha256}</div>
      <canvas id="cv_${id}" width="320" height="320"></canvas>
      <div class="stats">
        <div class="stat"><strong id="ret_${id}">0</strong><span>Current</span></div>
        <div class="stat"><strong id="fin_${id}">0</strong><span>Final Return</span></div>
        <div class="stat"><strong id="brk_${id}">24</strong><span>Bricks Left</span></div>
      </div>
      <div class="act" id="act_${id}"></div>
    </section>`;
  }).join('');

  document.getElementById('load').onclick = () => loadSeed(+document.getElementById('seed').value);
  document.getElementById('reset').onclick = () => { stop(); tick = 0; render(); };
  document.getElementById('step').onclick = () => { stop(); tick = Math.min(tick + 1, maxTick); render(); };
  document.getElementById('seek').oninput = e => { stop(); tick = +e.target.value; render(); };
  document.getElementById('play').onclick = () => {
    if (timer) { stop(); return; }
    if (tick >= maxTick) tick = 0;
    document.getElementById('play').textContent = 'Pause';
    timer = setInterval(() => {
      if (tick >= maxTick) { stop(); return; }
      tick++;
      render();
    }, 110);
  };
  document.querySelectorAll('.preset').forEach(btn => {
    btn.onclick = () => loadSeed(+btn.dataset.seed);
  });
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
            self._send_json({"seed": seed, "results": results})
            return

        self._send_json({"error": "Not found"}, status=404)

    def log_message(self, fmt: str, *args) -> None:
        if os.environ.get("QUIET_LOGS") != "1":
            super().log_message(fmt, *args)


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "7860"))
    server = ThreadingHTTPServer((host, port), SandboxHandler)
    print(f"Offline Kimi x Theta Sandbox listening on http://{host}:{port} (zero internet required)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
