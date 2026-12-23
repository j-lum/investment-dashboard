#!/usr/bin/env python3
"""
build_github_pages.py — Static GitHub Pages Dashboard Builder
=============================================================
Uses `DashboardEngine(use_extended=True)` with default parameters to compute all
strategies, backtest telemetry, and upcoming next-open moves, then packages the
separate read-only GitHub Pages dashboard (`src/pages_static/`) + static JSON
(`api/data.json`, `api/status.json`) into `_site/` for deployment.

Usage:
    python scripts/build_github_pages.py [--out-dir _site] [--force-refresh]
"""

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dashboard_data import DashboardEngine

PAGES_SRC_DIR = REPO_ROOT / "src" / "pages_static"


def build_static_site(out_dir: Path, force_refresh: bool = False) -> dict:
    if not PAGES_SRC_DIR.exists():
        raise FileNotFoundError(f"Missing GitHub Pages template directory: {PAGES_SRC_DIR}")

    print(f"[PagesBuild] Initializing DashboardEngine (force_refresh={force_refresh})...")
    eng = DashboardEngine(use_extended=True, force_refresh=force_refresh)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    refresh_meta = {
        "last_refresh_utc": now_utc,
        "next_refresh_utc": None,
        "refresh_interval_hours": 24.0,
        "mode": "github_pages_static",
    }
    payload = dict(eng.base_payload)
    payload["refresh_meta"] = refresh_meta

    strats = payload.get("strategies", [])
    pending_switches = [
        {
            "key": s["key"],
            "short_label": s.get("short_label") or s["label"],
            "from_asset": s["next_signal"]["current_asset"],
            "to_asset": s["next_signal"]["next_asset"],
            "trigger_reason": s["next_signal"].get("trigger_reason", ""),
        }
        for s in strats
        if s.get("next_signal") and s["next_signal"].get("has_change")
    ]

    if out_dir.exists():
        shutil.rmtree(out_dir)
    api_dir = out_dir / "api"
    api_dir.mkdir(parents=True, exist_ok=True)

    # Copy static frontend assets (HTML, CSS, JS) + .nojekyll
    for asset_name in ("index.html", "styles.css", "app.js"):
        src_file = PAGES_SRC_DIR / asset_name
        if not src_file.exists():
            raise FileNotFoundError(f"Missing required static asset: {src_file}")
        shutil.copy2(src_file, out_dir / asset_name)

    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    # Write compact precomputed JSON telemetry
    data_path = api_dir / "data.json"
    raw_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    data_path.write_text(raw_json, encoding="utf-8")

    status_payload = {
        "ok": True,
        "latest_date": eng.dates[-1] if eng.dates else None,
        "first_date": eng.dates[0] if eng.dates else None,
        "total_sessions": len(eng.dates),
        "strategy_count": len(strats),
        "pending_switch_count": len(pending_switches),
        "pending_switches": pending_switches,
        **refresh_meta,
    }
    status_path = api_dir / "status.json"
    status_path.write_text(json.dumps(status_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    size_mb = data_path.stat().st_size / (1024 * 1024)
    print(
        f"[PagesBuild] Built static GitHub Pages bundle at {out_dir}\n"
        f"  Sessions : {status_payload['first_date']} -> {status_payload['latest_date']} ({status_payload['total_sessions']} days)\n"
        f"  Strategies: {len(strats)} precomputed ({len(pending_switches)} next-open switches pending)\n"
        f"  Payload  : {data_path} ({size_mb:.2f} MB raw JSON)"
    )
    return status_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Build static GitHub Pages Strategy Monitor site")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(REPO_ROOT / "_site"),
        help="Output directory for built static site (default: _site)",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Force re-download of latest Yahoo Finance market data before building",
    )
    args = parser.parse_args()
    build_static_site(Path(args.out_dir).resolve(), force_refresh=args.force_refresh)


if __name__ == "__main__":
    main()
