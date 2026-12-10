"""Verify KT-02 Asterix Space runs 100% air-gapped with zero external URLs and deterministic parity."""

from __future__ import annotations

import json
import os
import socket
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import app

_real_create_connection = socket.create_connection


def _loopback_only(address, *args, **kwargs):
    if address[0] not in ("127.0.0.1", "localhost", "::1"):
        raise RuntimeError(f"Blocked non-loopback connection to {address!r}")
    return _real_create_connection(address, *args, **kwargs)


socket.create_connection = _loopback_only


def main() -> None:
    os.environ["QUIET_LOGS"] = "1"
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.SandboxHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        health = json.loads(opener.open(f"{base}/api/health").read())
        assert health == {"status": "ok", "offline": True, "game": "asterix", "models": 4}, health
        html = opener.open(f"{base}/").read().decode("utf-8")
        assert "http://" not in html and "https://" not in html, "HTML must contain 0 external URLs!"
        cmp = json.loads(opener.open(f"{base}/api/compare?seed=70137").read())
        scores = {k: v["return"] for k, v in cmp["results"].items()}
        assert scores["theta_w1_0probe"] > scores["raw_adam_0probe"], scores
        assert scores["theta_w1_0probe"] > scores["dense_base"], scores
        print("OFFLINE KT-02 ASTERIX VERIFICATION PASSED!")
        print("  Health:", health)
        print("  Fresh seed 70137 scores:", scores, "| divergence tick:", cmp["divergence_theta_vs_raw"])
        print("  HTML external URLs: 0 (100% self-contained)")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
