"""Dashboard server (read-only): http://127.0.0.1:8765

Serves autobot/web/index.html and the state the daemon writes. The page polls /state.json
every 30 seconds.

By default it listens on 127.0.0.1 only. On a cloud server, reach it through Tailscale or an
SSH tunnel (see docs/DEPLOY.md). To listen on another address set AUTOBOT_DASH_HOST, and a
password is then required: AUTOBOT_DASH_PASSWORD (any user name, this password).
"""

from __future__ import annotations

import argparse
import base64
import hmac
import json
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .config import ROOT, STATE

WEB = Path(__file__).parent / "web"


def _settings() -> tuple[str, str]:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    return os.environ.get("AUTOBOT_DASH_HOST", "127.0.0.1"), os.environ.get("AUTOBOT_DASH_PASSWORD", "")


class Handler(SimpleHTTPRequestHandler):
    password = ""

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB), **kw)

    def log_message(self, *_):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")   # always serve the current page
        super().end_headers()

    def _authorized(self) -> bool:
        if not self.password:
            return True
        h = self.headers.get("Authorization", "")
        if not h.startswith("Basic "):
            return False
        try:
            _, pw = base64.b64decode(h[6:]).decode().split(":", 1)
        except Exception:
            return False
        return hmac.compare_digest(pw, self.password)

    def do_GET(self):
        if not self._authorized():
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="autobot"')
            self.end_headers()
            return
        if self.path.startswith("/state.json"):
            p = STATE / "dashboard.json"
            if not p.exists():
                try:
                    from .report import build
                    build()
                except Exception as exc:  # show the error instead of a blank page
                    return self._send(json.dumps({"error": str(exc)}).encode())
            return self._send(p.read_bytes())
        if self.path.startswith("/trades.json"):
            p = STATE / "trades.json"
            return self._send(p.read_bytes() if p.exists() else b'{"trades": [], "days": {}}')
        if self.path.startswith("/chart.json"):
            return self._send(json.dumps(_chart(self.path)).encode())
        if self.path in ("/", ""):
            self.path = "/index.html"
        return super().do_GET()

    def _send(self, body: bytes):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _chart(path: str) -> dict:
    """One day's real 1-minute bars plus the squad's trades that day, for the price chart."""
    import re
    from urllib.parse import parse_qs, urlparse
    from .config import CONTRACTS
    from .data import load_real
    q = parse_qs(urlparse(path).query)
    sym = (q.get("symbol") or [""])[0]
    day = (q.get("day") or [""])[0]
    if sym not in CONTRACTS or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
        return {"error": "bad symbol or day"}
    bars = load_real(sym)
    bars = bars[bars["day"] == day].sort_values("minute")
    trades = []
    p = STATE / "trades.json"
    if p.exists():
        trades = [t for t in json.loads(p.read_text())["trades"] if t["day"] == day and t["symbol"] == sym]
    return {"symbol": sym, "day": day, "minute": bars["minute"].tolist(),
            "close": bars["close"].round(2).tolist(), "high": bars["high"].round(2).tolist(),
            "low": bars["low"].round(2).tolist(), "trades": trades}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    host, password = _settings()
    if host not in ("127.0.0.1", "localhost", "::1") and len(password) < 12:
        raise SystemExit("AUTOBOT_DASH_HOST is not localhost: set AUTOBOT_DASH_PASSWORD "
                         "(12+ characters) in .env first.")
    Handler.password = password
    srv = ThreadingHTTPServer((host, a.port), Handler)
    print(f"Autobot dashboard on http://{host}:{a.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
