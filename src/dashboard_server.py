"""
Regime Switching Strategy Workbench — Local Web Server (`src/dashboard_server.py`)
===================================================================================
Serves the interactive low-light strategy comparison & state-switch dashboard and
provides `/api/data` and `POST /api/backtest` (live <50ms Numba 2-State simulation).
"""

import json
import mimetypes
import os
import sys
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dashboard_data import DashboardEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"
ENGINE: Optional[DashboardEngine] = None
REFRESH_LOCK = threading.Lock()
STOP_EVENT = threading.Event()

DEFAULT_REFRESH_HOURS: float = float(os.environ.get("REFRESH_HOURS", "6.0"))
REFRESH_META: Dict[str, Any] = {
    "last_refresh_utc": None,
    "next_refresh_utc": None,
    "refresh_interval_hours": DEFAULT_REFRESH_HOURS,
    "refresh_count": 0,
    "last_error": None,
}


def refresh_engine_data(force_refresh: bool = True, interval_hours: float = DEFAULT_REFRESH_HOURS) -> DashboardEngine:
    """
    Build or refresh the DashboardEngine in a thread-safe manner and atomically swap the global ENGINE reference.
    """
    global ENGINE
    with REFRESH_LOCK:
        now_utc = datetime.now(timezone.utc)
        next_utc = now_utc + timedelta(hours=interval_hours) if interval_hours > 0 else None
        new_engine = DashboardEngine(use_extended=True, force_refresh=force_refresh)
        REFRESH_META["last_refresh_utc"] = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        REFRESH_META["next_refresh_utc"] = next_utc.strftime("%Y-%m-%dT%H:%M:%SZ") if next_utc else None
        REFRESH_META["refresh_interval_hours"] = interval_hours
        REFRESH_META["refresh_count"] = int(REFRESH_META.get("refresh_count", 0)) + 1
        REFRESH_META["last_error"] = None
        new_engine.base_payload["refresh_meta"] = dict(REFRESH_META)
        ENGINE = new_engine
        return new_engine


def _auto_refresh_worker(interval_hours: float) -> None:
    """Background daemon loop that refreshes market data and strategy telemetry every `interval_hours`."""
    interval_sec = max(60.0, float(interval_hours) * 3600.0)
    while not STOP_EVENT.wait(interval_sec):
        try:
            print(f"[Workbench] Scheduled {interval_hours:g}h auto-refresh triggered at {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}...")
            sys.stdout.flush()
            eng = refresh_engine_data(force_refresh=True, interval_hours=interval_hours)
            print(
                f"[Workbench] Auto-refresh complete ({len(eng.dates)} sessions: {eng.dates[0]} -> {eng.dates[-1]}). "
                f"Next refresh at {REFRESH_META['next_refresh_utc']}."
            )
            sys.stdout.flush()
        except Exception as exc:
            REFRESH_META["last_error"] = str(exc)
            print(f"[Workbench] Warning: Scheduled auto-refresh failed ({exc}); retaining previous in-memory telemetry.")
            sys.stdout.flush()


class WorkbenchServer(ThreadingHTTPServer):
    allow_reuse_address = True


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

    def do_HEAD(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            target = STATIC_DIR / "index.html"
            if target.exists():
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(target.stat().st_size))
                self.end_headers()
                return
        self.send_response(200)
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/api/data", "/api/data.json"):
            self._send_json(ENGINE.base_payload)
            return
        if path in ("/api/status", "/api/status.json"):
            self._send_json({
                "ok": True,
                "latest_date": ENGINE.dates[-1] if ENGINE and ENGINE.dates else None,
                "first_date": ENGINE.dates[0] if ENGINE and ENGINE.dates else None,
                "total_sessions": len(ENGINE.dates) if ENGINE and ENGINE.dates else 0,
                **REFRESH_META,
            })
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
        if parsed.path == "/api/refresh":
            try:
                print("[Workbench] On-demand data refresh requested via POST /api/refresh...")
                eng = refresh_engine_data(
                    force_refresh=True,
                    interval_hours=float(REFRESH_META.get("refresh_interval_hours", DEFAULT_REFRESH_HOURS)),
                )
                self._send_json({
                    "ok": True,
                    "message": f"Data refreshed through {eng.dates[-1]}",
                    "latest_date": eng.dates[-1],
                    "total_sessions": len(eng.dates),
                    **REFRESH_META,
                })
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return
        self.send_error(404, "Endpoint not found")


def run_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    force_refresh: bool = False,
    refresh_hours: float = DEFAULT_REFRESH_HOURS,
) -> None:
    STOP_EVENT.clear()
    print("[Workbench] Verifying market data freshness on startup...")
    eng = refresh_engine_data(force_refresh=force_refresh, interval_hours=refresh_hours)
    if refresh_hours > 0:
        refresh_thread = threading.Thread(
            target=_auto_refresh_worker,
            args=(refresh_hours,),
            name="WorkbenchAutoRefresh",
            daemon=True,
        )
        refresh_thread.start()
        print(f"[Workbench] Background auto-refresh enabled: every {refresh_hours:g} hours (next at {REFRESH_META['next_refresh_utc']}).")
    server = WorkbenchServer((host, port), WorkbenchRequestHandler)
    print(f"[Workbench] Ready at http://{host}:{port} ({len(eng.dates)} sessions: {eng.dates[0]} -> {eng.dates[-1]})")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        STOP_EVENT.set()
        server.server_close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Regime Switching Strategy Workbench Server")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")), help="Port to listen on (default: 8765)")
    parser.add_argument("--host", type=str, default=os.environ.get("HOST", "127.0.0.1"), help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--force-refresh", action="store_true", help="Force re-download of market data even if cache matches latest session")
    parser.add_argument(
        "--refresh-hours",
        type=float,
        default=DEFAULT_REFRESH_HOURS,
        help="Automatic background market data refresh interval in hours (default: 6.0; set 0 to disable)",
    )
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, force_refresh=args.force_refresh, refresh_hours=args.refresh_hours)
