#!/usr/bin/env python3
"""
check_weekly_signal.py - 2-State Weekly DEF Rotation Strategy Sentinel

Evaluates the latest market close data, computes signals for the 2-State Weekly DEF Rotation
strategy (TQQQ <-> DEF [TLT, GLD, XLU, XLE, BIL]), and determines whether a position change
or rebalance is required for the upcoming market session.

Usage:
    python src/check_weekly_signal.py [--force-refresh] [--json] [--save-status] [--webhook <URL>]
"""

import sys
import os
import json
import argparse
from pathlib import Path
from datetime import datetime, timezone

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dashboard_data import DashboardEngine


def compute_block_stats(blocks):
    if not blocks:
        return {"count": 0, "win_rate": 0.0, "avg_win": 0.0, "avg_loss": 0.0, "payoff": 0.0}
    count = len(blocks)
    wins = [b for b in blocks if b["return_pct"] > 0]
    losses = [b for b in blocks if b["return_pct"] <= 0]
    win_rate = (len(wins) / count) * 100.0
    avg_win = sum(b["return_pct"] for b in wins) / len(wins) if wins else 0.0
    avg_loss = sum(b["return_pct"] for b in losses) / len(losses) if losses else 0.0
    payoff = abs(avg_win / avg_loss) if avg_loss != 0 else (99.0 if avg_win > 0 else 0.0)
    return {
        "count": count,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(win_rate, 1),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "payoff": round(payoff, 2),
    }


def send_webhook_alert(webhook_url: str, title: str, description: str, fields: list, color: int = 0xF59E0B):
    try:
        import urllib.request
        payload = {
            "embeds": [
                {
                    "title": title,
                    "description": description,
                    "color": color,
                    "fields": fields,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "footer": {"text": "2-State Weekly DEF Rotation Sentinel"},
                }
            ]
        }
        req = urllib.request.Request(
            webhook_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "AntigravitySentinel/1.0"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status == 204 or resp.status == 200
    except Exception as e:
        print(f"[Webhook Error] Failed to dispatch alert: {e}", file=sys.stderr)
        return False


def run_sentinel(force_refresh: bool = False, json_only: bool = False, save_status: bool = True, webhook_url: str = None):
    # Initialize engine
    eng = DashboardEngine(use_extended=True, force_refresh=force_refresh)
    dates = eng.dates
    latest_date = dates[-1]

    # Find 2state_weekly_rot strategy
    strat = None
    for s in eng.base_payload.get("strategies", []):
        if s["key"] == "2state_weekly_rot":
            strat = s
            break

    if not strat:
        print("Error: Strategy '2state_weekly_rot' not found in engine payload.", file=sys.stderr)
        sys.exit(1)

    next_signal = strat.get("next_signal") or {}
    blocks = strat.get("blocks", [])
    active_block = blocks[-1] if blocks else {}
    
    # Block stats in Actual Era (2010+)
    actual_cutoff = "2010-02-11"
    actual_blocks = [b for b in blocks if b["start_date"] >= actual_cutoff]
    all_stats = compute_block_stats(actual_blocks)
    tqqq_stats = compute_block_stats([b for b in actual_blocks if b["regime"] == "TQQQ"])
    def_stats = compute_block_stats([b for b in actual_blocks if b["regime"] == "DEF"])

    has_change = next_signal.get("has_change", False)
    cur_reg = next_signal.get("current_regime", "TQQQ")
    cur_ast = next_signal.get("current_asset", "TQQQ")
    nxt_reg = next_signal.get("next_regime", "TQQQ")
    nxt_ast = next_signal.get("next_asset", "TQQQ")
    trigger = next_signal.get("trigger_reason", "None")

    # Determine action advice
    if has_change:
        if cur_reg != nxt_reg:
            action_text = f"REGIME SWITCH: Transition from {cur_reg} ({cur_ast}) -> {nxt_reg} ({nxt_ast})"
            instruction = f"At next market open, rebalance portfolio: liquidate {cur_ast} and allocate 100% to {nxt_ast}."
        else:
            action_text = f"DEFENSIVE ROTATION: Switch {cur_ast} -> {nxt_ast}"
            instruction = f"At next market open, rotate defensive sleeve: sell {cur_ast} and buy 100% {nxt_ast}."
    else:
        action_text = f"MAINTAIN HOLDING: 100% {nxt_ast} ({nxt_reg})"
        instruction = f"No action required. Keep existing 100% position in {nxt_ast}."

    result_data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "latest_market_date": latest_date,
        "strategy_key": "2state_weekly_rot",
        "strategy_name": "2-State Weekly DEF Rotation (TQQQ <-> DEF)",
        "has_change": has_change,
        "action": action_text,
        "instruction": instruction,
        "current_state": {
            "regime": cur_reg,
            "asset": cur_ast,
        },
        "next_state": {
            "regime": nxt_reg,
            "asset": nxt_ast,
            "trigger_reason": trigger,
        },
        "active_block": {
            "block_id": active_block.get("block_id"),
            "start_date": active_block.get("start_date"),
            "days_active": active_block.get("days"),
            "return_pct": active_block.get("return_pct"),
            "tqqq_return_pct": active_block.get("tqqq_return_pct"),
            "alpha_vs_tqqq_pct": active_block.get("alpha_vs_tqqq_pct"),
            "trigger_reason": active_block.get("trigger_reason"),
        },
        "actual_era_stats": {
            "all_blocks": all_stats,
            "tqqq_blocks": tqqq_stats,
            "def_blocks": def_stats,
        },
    }

    if save_status:
        out_file = PROJECT_ROOT / "data" / "weekly_strategy_status.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(result_data, f, indent=2)

    if json_only:
        print(json.dumps(result_data, indent=2))
        return 2 if has_change else 0

    # Pretty Console Output
    border = "=" * 70
    status_color = "\033[1;33m" if has_change else "\033[1;32m"  # Yellow if change, Green if hold
    reset_color = "\033[0m"

    print(f"\n{border}")
    print(f"  2-STATE WEEKLY DEF ROTATION SENTINEL  |  Market Date: {latest_date}")
    print(border)
    print(f"  Strategy: {result_data['strategy_name']}")
    print(f"  Current Holding : {cur_reg} ({cur_ast})")
    print(f"  Upcoming Signal : {nxt_reg} ({nxt_ast})")
    print(f"  Status          : {status_color}{'[ACTION REQUIRED]' if has_change else '[HOLD - NO CHANGE]'}{reset_color}")
    print(f"  Action Summary  : {action_text}")
    print(f"  Instruction     : {instruction}")
    if has_change and trigger:
        print(f"  Trigger Reason  : {trigger}")
    print("-" * 70)
    print(f"  Active Block    : Block #{active_block.get('block_id')} ({active_block.get('start_date')} -> Present, {active_block.get('days')} trading days)")
    ret_pct = active_block.get('return_pct', 0.0)
    tq_pct = active_block.get('tqqq_return_pct', 0.0)
    alpha_pct = active_block.get('alpha_vs_tqqq_pct', 0.0)
    print(f"  Block Return    : {ret_pct:+.2f}% (TQQQ: {tq_pct:+.2f}% | Alpha: {alpha_pct:+.2f}%)")
    print("-" * 70)
    print(f"  Historical Block Metrics (Actual TQQQ Era 2010 -> Present):")
    print(f"    - ALL Blocks  ({all_stats['count']} blks) : Win Rate: {all_stats['win_rate']}% | Avg Gain: +{all_stats['avg_win']}% | Avg Loss: {all_stats['avg_loss']}% | Payoff: {all_stats['payoff']}x")
    print(f"    - TQQQ Blocks ({tqqq_stats['count']} blks) : Win Rate: {tqqq_stats['win_rate']}% | Avg Gain: +{tqqq_stats['avg_win']}% | Avg Loss: {tqqq_stats['avg_loss']}% | Payoff: {tqqq_stats['payoff']}x")
    print(f"    - DEF Blocks  ({def_stats['count']} blks) : Win Rate: {def_stats['win_rate']}% | Avg Gain: +{def_stats['avg_win']}% | Avg Loss: {def_stats['avg_loss']}% | Payoff: {def_stats['payoff']}x")
    print(f"{border}\n")

    # Optional Webhook Dispatch
    if webhook_url:
        color = 0xF59E0B if has_change else 0x10B981
        title = f"{'[ACTION REQUIRED]' if has_change else '[HOLD]'} 2-State Weekly DEF Rotation ({latest_date})"
        fields = [
            {"name": "Current Holding", "value": f"{cur_reg} ({cur_ast})", "inline": True},
            {"name": "Next Session Target", "value": f"{nxt_reg} ({nxt_ast})", "inline": True},
            {"name": "Trigger Reason", "value": trigger if trigger else "Holding criteria maintained", "inline": False},
            {"name": "Instruction", "value": instruction, "inline": False},
            {"name": "Active Block Return", "value": f"{ret_pct:+.2f}% vs TQQQ {tq_pct:+.2f}% (Alpha: {alpha_pct:+.2f}%)", "inline": False},
            {"name": "Win Rate (2010+)", "value": f"Overall: {all_stats['win_rate']}% · TQQQ: {tqqq_stats['win_rate']}% · DEF: {def_stats['win_rate']}%", "inline": False},
        ]
        send_webhook_alert(webhook_url, title, action_text, fields, color)

    return 2 if has_change else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="2-State Weekly DEF Rotation Sentinel")
    parser.add_argument("--force-refresh", action="store_true", help="Force fresh download of market prices")
    parser.add_argument("--json", action="store_true", help="Output pure JSON")
    parser.add_argument("--save-status", action="store_true", default=True, help="Save status to data/weekly_strategy_status.json")
    parser.add_argument("--webhook", type=str, default=os.getenv("STRATEGY_WEBHOOK_URL"), help="Discord/Slack/Telegram webhook URL")
    parser.add_argument("--exit-code-on-change", action="store_true", help="Exit with code 2 when an action/rotation is required")
    args = parser.parse_args()

    status_code = run_sentinel(
        force_refresh=args.force_refresh,
        json_only=args.json,
        save_status=args.save_status,
        webhook_url=args.webhook,
    )
    # Default clean exit (0) for automated cron/task environments unless explicit exit-code flag is set
    exit_code = status_code if args.exit_code_on_change else 0
    sys.exit(exit_code)
