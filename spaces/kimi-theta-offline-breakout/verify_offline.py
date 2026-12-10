"""Verify offline-deploy runs with zero outbound network access and exact deterministic parity."""

from __future__ import annotations

import json
import os
import socket
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import app

# Guard: block every non-loopback socket connection to prove 100% air-gapped execution.
_real_create_connection = socket.create_connection


def _loopback_only_connection(address, *args, **kwargs):
    host = address[0]
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise RuntimeError(f"Blocked non-local outbound connection attempt to {address!r}")
    return _real_create_connection(address, *args, **kwargs)


socket.create_connection = _loopback_only_connection


def main() -> None:
    os.environ["QUIET_LOGS"] = "1"
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.SandboxHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        health = json.loads(opener.open(f"{base}/api/health").read())
        assert health == {"status": "ok", "offline": True, "models": 5}, health

        models = json.loads(opener.open(f"{base}/api/models").read())
        assert len(models["models"]) == 5

        html = opener.open(f"{base}/").read().decode("utf-8")
        assert "http://" not in html and "https://" not in html, "HTML must contain zero external URLs!"

        cmp_60272 = json.loads(opener.open(f"{base}/api/compare?seed=60272").read())
        scores = {k: v["return"] for k, v in cmp_60272["results"].items()}
        assert scores["kimi_theta"] == 19.0 and scores["kimi_v4"] == 3.0 and scores["ppo_baseline"] == 3.0, scores
        assert "theta_w1_direct" in scores and "raw_adam_lr002" in scores, scores

        print("OFFLINE SANDBOX VERIFICATION PASSED!")
        print("  Health:", health)
        print("  Models:", [(m["id"], f"{m['bytes']}B", m["sha256"]) for m in models["models"]])
        print("  Fresh seed 60272 scores (air-gapped):", scores)
        print("  HTML external URLs: 0 (100% self-contained)")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
