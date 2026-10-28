"""
Regime Switching Strategy Workbench — Local Web Server (`src/dashboard_server.py`)
===================================================================================
Serves the interactive low-light strategy comparison & state-switch dashboard and
provides `/api/data` and `POST /api/backtest` (live <5ms Numba 2-State simulation).
"""

import json
import mimetypes
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dashboard_data import DashboardEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"
ENGINE: DashboardEngine = None


class WorkbenchRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler for static workbench assets and JSON telemetry endpoints."""

    def log_message(self, format: str, *args) -> None:
        # Keep console output clean
        pass

    def _send_json(self, payload: dict, status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _serve_file(self, file_path: Path) -> None:
        if not file_path.exists() or not file_path.is_file():
            self.send_error(404, "File not found")
            return
        ctype, _ = mimetypes.guess_type(str(file_path))
        if not ctype:
            ctype = "application/octet-stream"
        data = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8" if ctype.startswith("text/") or ctype == "application/javascript" else ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/data":
            self._send_json(ENGINE.base_payload)
            return
        if path == "/" or path == "/index.html":
            self._serve_file(STATIC_DIR / "index.html")
            return
        rel = path.lstrip("/")
        if rel.startswith("static/"):
            rel = rel[len("static/") :]
        candidate = (STATIC_DIR / rel).resolve()
        if str(candidate).startswith(str(STATIC_DIR.resolve())):
            self._serve_file(candidate)
        else:
            self.send_error(403, "Forbidden")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/backtest":
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            try:
                params = json.loads(body)
                result = ENGINE.run_custom_2state(params)
                self._send_json({"ok": True, "strategy": result})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return
        self.send_error(404, "Endpoint not found")


def run_server(host: str = "127.0.0.1", port: int = 8765) -> None:
    global ENGINE
    print("[Workbench] Precomputing market signals, 2-State & 3-State regime trajectories...")
    ENGINE = DashboardEngine()
    server = ThreadingHTTPServer((host, port), WorkbenchRequestHandler)
    print(f"[Workbench] Ready at http://{host}:{port}")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    port_arg = int(os.environ.get("PORT", "8765"))
    run_server(port=port_arg)
