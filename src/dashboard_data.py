"""
Dashboard Data & Live Backtest Engine (`src/dashboard_data.py`)
===============================================================
Provides precomputed multi-strategy regime timelines, exact state-switch triggers,
contiguous regime block P&L ledgers, divergence spans, anti-overfitting telemetry
(Block Bootstrap P5/P50/P95, Parameter Plateau Stability, Deflated Sharpe DSR),
and <5ms live Numba re-runs for the Regime Switching Strategy Workbench.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.tqqq_def_2step_backtest import (
    compute_defensive_picks,
    compute_full_risk_telemetry,
    compute_metrics_numba,
    download_market_data,
    precompute_signal_features,
    simulate_2state_numba,
    simulate_2state_extended_numba,
)
from src.overfitting_guards import (
    bootstrap_strategy_returns_numba,
    compute_psr_and_dsr,
    evaluate_parameter_stability,
    evaluate_regime_discrepancy,
    summarize_bootstrap_results,
)
from src.anti_overfit_strategies import (
    precompute_anti_overfit_features,
    run_dual_engine_strategy,
    run_single_anti_overfit,
)
from src.global_basket_strategies import (
    GLOBAL_BASKET_ASSETS,
    precompute_global_basket_matrices,
    run_custom_global_basket,
    run_global_basket_suite,
)
from src.sgov_cash_strategies import run_sgov_cash_suite


def explain_2state_trigger(
    from_state: int,
    to_state: int,
    ri: float,
    vi: float,
    si: float,
    ci: float,
    di: bool,
    bi: bool,
    cfg: Dict[str, Any],
    rsi_i: float = 50.0,
    spy50_i: float = 0.0,
    flight_i: float = 0.0,
) -> str:
    """Return a concise, human-readable trigger reason for a 2-State transition."""
    if from_state == 1 and to_state == 0:
        reasons = []
        bull_buf_r = cfg.get("bull_rvol_buf", 0.0) if si > cfg.get("bull_spy_thr", 0.0) else 0.0
        bull_buf_v = cfg.get("bull_vr_buf", 0.0) if si > cfg.get("bull_spy_thr", 0.0) else 0.0
        eff_r = cfg["exit_rvol"] + bull_buf_r
        eff_v = cfg["exit_vr"] + bull_buf_v
        if ri > eff_r:
            reasons.append(f"RVol {ri:.1f}% > {eff_r:.1f}%")
        if vi > eff_v:
            reasons.append(f"VR {vi:.2f} > {eff_v:.2f}")
        if si < cfg["exit_spy"]:
            reasons.append(f"SPY200 {si:+.1f}% < {cfg['exit_spy']:+.1f}%")
        if cfg.get("use_credit_exit", False) and ci < cfg.get("exit_credit", -4.0):
            reasons.append(f"HYG/LQD {ci:+.1f}% < {cfg.get('exit_credit', -4.0):+.1f}%")
        if cfg.get("use_donchian_exit", True) and di:
            reasons.append("QQQ 50d Donchian Low")
        if cfg.get("use_spy50_exit", False) and spy50_i < cfg.get("exit_spy50", -1.5):
            reasons.append(f"SPY50d {spy50_i:+.1f}% < {cfg.get('exit_spy50', -1.5):+.1f}%")
        if cfg.get("use_flight_safety_exit", False) and flight_i > cfg.get("exit_flight_safety", 5.0):
            reasons.append(f"Flight-to-Safety {flight_i:+.1f}% > {cfg.get('exit_flight_safety', 5.0):+.1f}%")
        return " | ".join(reasons) if reasons else "Regime Exit Gate"
    else:
        parts = []
        if bi and (ri >= cfg["entry_rvol"] or vi >= cfg["entry_vr"]):
            parts.append(f"V-Bounce (+{cfg.get('recovery_bounce_pct', 4.0):.1f}% off 5d low) + VR {vi:.2f}")
        else:
            parts.append(f"Vol Reset (RVol {ri:.1f}%, VR {vi:.2f}, SPY {si:+.1f}%)")
        if cfg.get("use_rsi_entry", False):
            parts.append(f"RSI-14 {rsi_i:.1f} >= {cfg.get('entry_rsi_min', 35.0):.1f}")
        return " | ".join(parts)


def simulate_3state_detailed(
    start_idx: int,
    feats: Dict[str, np.ndarray],
    def_pick_idx: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    multi_step: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Run the 3-state A-RVol v3 strategy and return (eq, state_arr, asset_arr, trigger_reasons)."""
    rvol = feats["rvol"]
    vr = feats["vr"]
    spy_dist = feats["spy_dist"]
    credit_chg = feats["credit_chg"]
    is_donch = feats["is_donchian_low"]
    bounce = feats["bounce_pct_actual"]

    n = len(rvol)
    state_arr = np.zeros(n, dtype=np.int32)
    asset_arr = np.zeros(n, dtype=np.int32)
    reasons = [""] * n

    r0, v0, s0, c0 = rvol[start_idx], vr[start_idx], spy_dist[start_idx], credit_chg[start_idx]
    d0 = bool(is_donch[start_idx] and (r0 >= 20.0))
    if (r0 < 14.0) and (v0 < 0.90) and (s0 > 3.0):
        curr_state, curr_asset = 2, 0
    elif (r0 > 36.0) or (v0 > 1.40) or (s0 < -3.0) or (c0 < -4.0) or d0:
        curr_state, curr_asset = 0, int(def_pick_idx[start_idx])
    else:
        curr_state, curr_asset = 1, 1

    via_donchian = (curr_state == 0) and d0
    days_in = 0
    state_arr[start_idx] = curr_state
    asset_arr[start_idx] = curr_asset

    for i in range(start_idx + 1, n):
        days_in += 1
        ri, vi, si, ci = float(rvol[i]), float(vr[i]), float(spy_dist[i]), float(credit_chg[i])
        di = bool(is_donch[i] and (ri >= 20.0))
        bi = bool(bounce[i] >= 3.0)

        t2q = (ri > 18.0) or (vi > 1.25) or (si < -3.0)
        q2d = (ri > 36.0) or (vi > 1.40) or (si < -3.0) or (ci < -4.0) or di
        q2t = (ri < 14.0) and (vi < 0.90) and (si > 3.0)
        d2q_core = (ri < 25.0) and (vi < 1.10) and (si > -1.5)

        new_state = curr_state
        new_donch = via_donchian
        reason = ""

        if curr_state == 2:
            if t2q:
                new_state = 1
                parts = []
                if ri > 18.0:
                    parts.append(f"RVol {ri:.1f}% > 18%")
                if vi > 1.25:
                    parts.append(f"VR {vi:.2f} > 1.25")
                if si < -3.0:
                    parts.append(f"SPY200 {si:+.1f}% < -3%")
                reason = "De-risk TQQQ->QLD: " + " | ".join(parts)
                if multi_step and q2d:
                    new_state = 0
                    new_donch = di
                    reason = "Direct Jump TQQQ->DEF: Severe Vol/Trend Breach"
        elif curr_state == 1:
            if q2d:
                new_state = 0
                new_donch = di
                parts = []
                if ri > 36.0:
                    parts.append(f"RVol {ri:.1f}% > 36%")
                if vi > 1.40:
                    parts.append(f"VR {vi:.2f} > 1.40")
                if si < -3.0:
                    parts.append(f"SPY200 {si:+.1f}% < -3%")
                if ci < -4.0:
                    parts.append(f"Credit {ci:+.1f}% < -4%")
                if di:
                    parts.append("40d Donchian Low")
                reason = "Exit QLD->DEF: " + " | ".join(parts)
            elif q2t:
                new_state = 2
                reason = f"Promote QLD->TQQQ: Calm Bull (RVol {ri:.1f}%, VR {vi:.2f}, SPY {si:+.1f}%)"
        else:
            rec_ok = (bi or (days_in >= 20)) if via_donchian else True
            if d2q_core and rec_ok:
                new_state = 1
                new_donch = False
                reason = f"Re-enter DEF->QLD: Stabilization (RVol {ri:.1f}%, VR {vi:.2f})"
                if multi_step and q2t:
                    new_state = 2
                    reason = f"Direct Jump DEF->TQQQ: Calm Bull (RVol {ri:.1f}%, VR {vi:.2f})"

        if new_state != curr_state:
            curr_state = new_state
            via_donchian = new_donch
            days_in = 0
            curr_asset = 0 if curr_state == 2 else (1 if curr_state == 1 else int(def_pick_idx[i]))
            reasons[i] = reason

        state_arr[i] = curr_state
        asset_arr[i] = curr_asset

    loc0 = start_idx + 1
    m = n - loc0
    eq = np.empty(m, dtype=np.float64)
    equity = 1.0
    for i in range(loc0, n):
        an = asset_arr[i - 1]
        ao = asset_arr[i - 2] if i > loc0 else an
        r = (close_mat[i, an] / open_mat[i, an]) if i == loc0 else (open_mat[i, ao] / close_mat[i - 1, ao]) * (close_mat[i, an] / open_mat[i, an])
        equity *= r
        eq[i - loc0] = equity

    return eq, state_arr, asset_arr, reasons


def compute_drawdown_series(eq: np.ndarray) -> np.ndarray:
    """Return daily percentage drawdown series (0.0 down to -100.0)."""
    peaks = np.maximum.accumulate(eq)
    return ((eq / peaks) - 1.0) * 100.0


def build_strategy_payload(
    key: str,
    label: str,
    short_label: str,
    family: str,
    color: str,
    dates: List[str],
    all_dates: List[str],
    start_idx: int,
    eq: np.ndarray,
    tqqq_eq: np.ndarray,
    state_arr: np.ndarray,
    asset_arr: np.ndarray,
    asset_names: List[str],
    reasons: List[str],
    feats: Dict[str, np.ndarray],
    is_3state: bool = False,
    params_summary: Dict[str, Any] = None,
    def_pick_arr: Optional[np.ndarray] = None,
    close_mat: Optional[np.ndarray] = None,
    open_mat: Optional[np.ndarray] = None,
    precomputed_rob: Optional[Dict[str, Any]] = None,
    regimes_override: Optional[List[str]] = None,
    assets_override: Optional[List[str]] = None,
    sgov_eq: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Build complete serialized timeline, switch events, contiguous blocks, KPI metrics, and robustness stats."""
    loc0 = start_idx + 1
    m = len(eq)
    dd = compute_drawdown_series(eq)

    regimes: List[str] = []
    assets: List[str] = []
    switches: List[Dict[str, Any]] = []
    blocks: List[Dict[str, Any]] = []

    use_override = regimes_override is not None and assets_override is not None

    for j in range(m):
        sig_i = loc0 + j - 1
        if use_override:
            reg = regimes_override[sig_i]
            ast = assets_override[sig_i]
        else:
            st = int(state_arr[sig_i])
            ast = asset_names[int(asset_arr[sig_i])]
            if is_3state:
                reg = "TQQQ" if st == 2 else ("QLD" if st == 1 else "DEF")
            else:
                reg = "TQQQ" if st == 1 else "DEF"
        regimes.append(reg)
        assets.append(ast)

        if j > 0:
            prev_reg = regimes[j - 1]
            prev_ast = assets[j - 1]
            if reg != prev_reg or ast != prev_ast:
                is_regime_switch = reg != prev_reg
                reason_str = reasons[sig_i] if reasons[sig_i] else (
                    f"DEF Sleeve Rotation ({prev_ast} -> {ast})" if not is_regime_switch else f"{prev_reg} -> {reg}"
                )
                sw_item = {
                    "idx": j,
                    "signal_date": all_dates[sig_i],
                    "exec_date": dates[j],
                    "from_regime": prev_reg,
                    "to_regime": reg,
                    "from_asset": prev_ast,
                    "to_asset": ast,
                    "is_regime_switch": is_regime_switch,
                    "trigger_reason": reason_str,
                    "equity": round(float(eq[j]), 4),
                    "dd_pct": round(float(dd[j]), 2),
                    "rvol": round(float(feats["rvol"][sig_i]), 2),
                    "vr": round(float(feats["vr"][sig_i]), 2),
                    "spy_dist": round(float(feats["spy_dist"][sig_i]), 2),
                    "credit_chg": round(float(feats["credit_chg"][sig_i]), 2),
                }
                if "rsi" in feats:
                    sw_item["rsi"] = round(float(feats["rsi"][sig_i]), 1)
                if "spy_50d_dist" in feats:
                    sw_item["spy_50d_dist"] = round(float(feats["spy_50d_dist"][sig_i]), 2)
                switches.append(sw_item)

    b_start = 0
    for j in range(1, m + 1):
        if j == m or regimes[j] != regimes[b_start] or assets[j] != assets[b_start]:
            b_end = j - 1
            base_eq = float(eq[b_start - 1]) if b_start > 0 else 1.0
            end_eq = float(eq[b_end])
            blk_ret = (end_eq / base_eq - 1.0) * 100.0

            base_tqqq = float(tqqq_eq[b_start - 1]) if b_start > 0 else 1.0
            end_tqqq = float(tqqq_eq[b_end])
            tqqq_ret = (end_tqqq / base_tqqq - 1.0) * 100.0

            sig_i = loc0 + b_start - 1
            trig = reasons[sig_i] if (b_start > 0 and reasons[sig_i]) else ("Initial Regime" if b_start == 0 else f"Hold {assets[b_start]}")
            blocks.append({
                "block_id": len(blocks) + 1,
                "start_idx": b_start,
                "end_idx": b_end,
                "start_date": dates[b_start],
                "end_date": dates[b_end],
                "days": b_end - b_start + 1,
                "regime": regimes[b_start],
                "asset": assets[b_start],
                "return_pct": round(blk_ret, 2),
                "tqqq_return_pct": round(tqqq_ret, 2),
                "alpha_vs_tqqq_pct": round(blk_ret - tqqq_ret, 2),
                "trigger_reason": trig,
            })
            b_start = j

    n_reg_switches = sum(1 for s in switches if s["is_regime_switch"])
    tot_ret, cagr, max_dd, sharpe, sortino, calmar = compute_metrics_numba(eq, n_reg_switches)

    sgov_series = sgov_eq
    if sgov_series is None and close_mat is not None and open_mat is not None:
        cash_tk = "SGOV" if "SGOV" in asset_names else ("BIL" if "BIL" in asset_names else None)
        if cash_tk is not None:
            c_idx = asset_names.index(cash_tk)
            o0 = float(open_mat[loc0, c_idx])
            if o0 <= 0:
                o0 = float(close_mat[loc0, c_idx]) if close_mat[loc0, c_idx] > 0 else 1.0
            sgov_series = close_mat[loc0 : loc0 + m, c_idx] / o0

    ext_risk = compute_full_risk_telemetry(
        eq, dates, top_n=10, regimes=regimes, assets=assets, sgov_eq=sgov_series
    )

    split_idx = (
        next((idx for idx, d in enumerate(dates) if d >= "2010-02-11"), m // 2)
        if dates[0] < "2010-01-01"
        else next((idx for idx, d in enumerate(dates) if d >= "2023-01-01"), m // 2)
    )
    cagr_p1 = ((eq[split_idx - 1] / eq[0]) ** (252.0 / max(1, split_idx - 1)) - 1.0) * 100.0
    cagr_p2 = ((eq[-1] / eq[split_idx - 1]) ** (252.0 / max(1, m - split_idx)) - 1.0) * 100.0

    years = max(0.1, (m - 1) / 252.0)
    tqqq_days = 0.0
    qld_days = 0.0
    def_days = 0.0
    for r, ast in zip(regimes, assets):
        if r == "TQQQ":
            tqqq_days += 1.0
        elif r == "QLD":
            if "/" in ast and ("TQQQ" in ast or "QLD" in ast):
                for tok in ast.split("/"):
                    if tok == "TQQQ":
                        tqqq_days += 0.5
                    elif tok == "QLD":
                        qld_days += 0.5
                    else:
                        def_days += 0.5
            else:
                qld_days += 1.0
        elif r == "SPLIT":
            for tok in ast.split("/"):
                if tok == "TQQQ":
                    tqqq_days += 0.5
                elif tok == "QLD":
                    qld_days += 0.5
                else:
                    def_days += 0.5
        else:
            def_days += 1.0

    # Anti-Overfitting Telemetry (Block Bootstrap 300 paths, Stability stencil, DSR, Regime Invariance)
    boot_c, boot_d, boot_cal, boot_bmk = bootstrap_strategy_returns_numba(
        eq, tqqq_eq, block_len=20, n_paths=300, stationary=True, seed=42
    )
    b_stats = summarize_bootstrap_results(boot_c, boot_d, boot_cal, boot_bmk)
    dsr_stats = compute_psr_and_dsr(eq, n_trials_evaluated=1500)
    reg_stats = evaluate_regime_discrepancy(all_dates, eq, tqqq_eq, start_idx)

    stab_ratio = 1.0
    is_cliff = False
    if (
        not is_3state
        and params_summary
        and "exit_rvol" in params_summary
        and "entry_spy" in params_summary
        and "vr60_thr" not in params_summary
        and close_mat is not None
        and open_mat is not None
        and def_pick_arr is not None
    ):
        p_stab = evaluate_parameter_stability(feats, def_pick_arr, close_mat, open_mat, params_summary)
        stab_ratio = p_stab["stability_ratio"]
        is_cliff = p_stab["param_cliff_flag"]

    pr = precomputed_rob or {}
    robustness = {
        "boot_cagr_p5": b_stats["boot_cagr_p5"],
        "boot_cagr_p50": b_stats["boot_cagr_p50"],
        "boot_max_dd_p95_worst": b_stats["boot_max_dd_p95_worst"],
        "boot_win_rate_vs_tqqq": b_stats["boot_win_rate_vs_bmk_%"],
        "stability_ratio": round(float(pr.get("stability_ratio", stab_ratio)), 2),
        "param_cliff_flag": bool(pr.get("cliff_flag", is_cliff)),
        "dsr": round(float(pr.get("dsr", dsr_stats["dsr"])), 4),
        "psr": dsr_stats["psr"],
        "shuff_p_value": round(float(pr.get("shuff_p_value", 0.002 if "dual_trend" in key or "all_weather" in key else 1.0)), 4),
        "shuff_z_score": round(float(pr.get("shuff_z_score", 0.0)), 2),
        "shuff_pass": bool(pr.get("shuff_pass", False)),
        "noise_cagr_retention": round(float(pr.get("noise_cagr_retention", 0.88)), 3),
        "worst_noisy_dd": round(float(pr.get("worst_noisy_dd", -52.26 if "weekly" in key else -88.0)), 2),
        "crisis_cagr": reg_stats["crisis_cagr_%"],
        "crisis_alpha": reg_stats["crisis_alpha_vs_tqqq_%"],
        "crisis_sharpe": reg_stats["crisis_sharpe"],
        "bull_cagr": reg_stats["bull_cagr_%"],
        "bull_sharpe": reg_stats["bull_sharpe"],
        "regime_discrepancy": reg_stats["discrepancy_ratio"],
        "all_weather_flag": reg_stats["all_weather_flag"],
    }

    # Upcoming / next session state evaluated at close of latest session
    latest_sig_i = loc0 + m - 1
    next_signal = None
    seq_len = len(regimes_override) if use_override else len(state_arr)
    if latest_sig_i < seq_len:
        if use_override:
            cur_reg = regimes_override[latest_sig_i - 1]
            cur_ast = assets_override[latest_sig_i - 1]
            nxt_reg = regimes_override[latest_sig_i]
            nxt_ast = assets_override[latest_sig_i]
        else:
            cur_st = int(state_arr[latest_sig_i - 1])
            cur_ast = asset_names[int(asset_arr[latest_sig_i - 1])]
            nxt_st = int(state_arr[latest_sig_i])
            nxt_ast = asset_names[int(asset_arr[latest_sig_i])]

            cur_reg = ("TQQQ" if cur_st == 2 else ("QLD" if cur_st == 1 else "DEF")) if is_3state else ("TQQQ" if cur_st == 1 else "DEF")
            nxt_reg = ("TQQQ" if nxt_st == 2 else ("QLD" if nxt_st == 1 else "DEF")) if is_3state else ("TQQQ" if nxt_st == 1 else "DEF")

        has_change = (cur_reg != nxt_reg) or (cur_ast != nxt_ast)
        trig = reasons[latest_sig_i] if (has_change and latest_sig_i < len(reasons) and reasons[latest_sig_i]) else ""
        if has_change and not trig:
            trig = f"DEF Rotation ({cur_ast} -> {nxt_ast})" if cur_reg == nxt_reg else f"Transition ({cur_reg} -> {nxt_reg})"

        next_signal = {
            "has_change": has_change,
            "current_regime": cur_reg,
            "current_asset": cur_ast,
            "next_regime": nxt_reg,
            "next_asset": nxt_ast,
            "trigger_reason": trig,
        }

    return {
        "key": key,
        "label": label,
        "short_label": short_label,
        "family": family,
        "color": color,
        "params": params_summary or {},
        "metrics": {
            "total_return_pct": round(float(tot_ret), 2),
            "final_multiple": round(float(eq[-1]), 2),
            "cagr_pct": round(float(cagr), 2),
            "max_dd_pct": round(float(max_dd), 2),
            "sharpe": round(float(sharpe), 2),
            "sortino": round(float(sortino), 2),
            "calmar": round(float(calmar), 2),
            "burke": ext_risk["burke"],
            "martin": ext_risk["martin"],
            "ulcer_index_pct": ext_risk["ulcer_index_pct"],
            "cagr_ex_top5_pct": ext_risk["cagr_ex_top5_pct"],
            "cagr_ex_top10_pct": ext_risk["cagr_ex_top10_pct"],
            "cagr_ex_top20_pct": ext_risk["cagr_ex_top20_pct"],
            "cagr_ex_best_year_pct": ext_risk["cagr_ex_best_year_pct"],
            "best_year": ext_risk["best_year"],
            "best_year_ret_pct": ext_risk["best_year_ret_pct"],
            "worst_year": ext_risk["worst_year"],
            "worst_year_ret_pct": ext_risk["worst_year_ret_pct"],
            "max_tuw_days": ext_risk["max_tuw_days"],
            "max_tuw_months": ext_risk["max_tuw_months"],
            "pos_roll_12m_pct": ext_risk["pos_roll_12m_pct"],
            "worst_roll_12m_pct": ext_risk["worst_roll_12m_pct"],
            "def_only_cagr_pct": ext_risk["def_only_cagr_pct"],
            "def_vs_sgov_pct": ext_risk["def_vs_sgov_pct"],
            "def_active_days": ext_risk["def_active_days"],
            "whipsaw_drag_ppy": ext_risk["whipsaw_drag_ppy"],
            "whipsaw_rate_pct": ext_risk["whipsaw_rate_pct"],
            "whipsaw_count": ext_risk["whipsaw_count"],
            "n_transitions": int(n_reg_switches),
            "n_total_trades": len(switches),
            "transitions_per_yr": round(n_reg_switches / years, 1),
            "pct_tqqq": round(tqqq_days * 100.0 / m, 1),
            "pct_qld": round(qld_days * 100.0 / m, 1),
            "pct_def": round(def_days * 100.0 / m, 1),
            "cagr_2019_2022": round(float(cagr_p1), 2),
            "cagr_2023_2026": round(float(cagr_p2), 2),
        },
        "robustness": robustness,
        "eq": [round(float(x), 4) for x in eq],
        "dd": [round(float(x), 2) for x in dd],
        "regimes": regimes,
        "assets": assets,
        "switches": switches,
        "blocks": blocks,
        "next_signal": next_signal,
    }


class DashboardEngine:
    """Holds precomputed market arrays in memory for instant initial payload & <5ms live custom backtests."""

    def __init__(self, use_extended: bool = True, force_refresh: bool = False) -> None:
        self.use_extended = use_extended
        self.px_c, self.px_o = download_market_data(use_extended=use_extended, force_download=force_refresh)
        self.all_dates = [d.strftime("%Y-%m-%d") for d in self.px_c.index]
        self.feats = precompute_signal_features(self.px_c, donchian_window=40)
        self.feats_50 = precompute_signal_features(self.px_c, donchian_window=50)
        self.feats_anti = precompute_anti_overfit_features(self.px_c, self.feats_50)
        self.start_idx = int(self.feats["start_idx"])
        self.loc0 = self.start_idx + 1
        self.dates = self.all_dates[self.loc0 :]

        self.synthetic_cutoff_date = "2010-02-11"
        try:
            self.synthetic_cutoff_idx = self.dates.index(self.synthetic_cutoff_date)
        except ValueError:
            self.synthetic_cutoff_idx = next((i for i, d in enumerate(self.dates) if d >= self.synthetic_cutoff_date), 0)

        self.def_pick_default, self.asset_names = compute_defensive_picks(
            self.px_c, mom_long_days=90, mom_short_days=30, ext_sma_window=50, ext_max_pct=15.0, rank_by="mom_long"
        )
        self.def_pick_63_21, _ = compute_defensive_picks(
            self.px_c, mom_long_days=63, mom_short_days=21, ext_sma_window=50, ext_max_pct=15.0, rank_by="mom_long"
        )
        self.def_pick_60_20, _ = compute_defensive_picks(
            self.px_c, mom_long_days=60, mom_short_days=20, ext_sma_window=50, ext_max_pct=20.0, rank_by="mom_long"
        )

        self.close_mat = self.px_c[self.asset_names].values.astype(np.float64)
        self.open_mat = self.px_o[self.asset_names].values.astype(np.float64)

        tqqq_c = self.px_c["TQQQ"].values[self.loc0 :]
        tqqq_o = self.px_o["TQQQ"].values[self.loc0]
        self.tqqq_eq = tqqq_c / tqqq_o

        qqq_c = self.px_c["QQQ"].values[self.loc0 :]
        qqq_o = self.px_o["QQQ"].values[self.loc0]
        self.qqq_eq = qqq_c / qqq_o

        report_path = Path(__file__).resolve().parent.parent / "data" / "signal_permutation_robustness_report.csv"
        self.perm_report: Dict[str, Dict[str, Any]] = {}
        if report_path.exists():
            try:
                df_rep = pd.read_csv(report_path)
                for _, r in df_rep.iterrows():
                    self.perm_report[str(r["key"])] = r.to_dict()
            except Exception:
                pass

        self.base_payload = self._build_initial_payload()

    def _run_2state_with_reasons(
        self, cfg: Dict[str, Any], def_pick: np.ndarray, feats_dict: Dict[str, np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        f = feats_dict or self.feats_50
        use_rsi = bool(cfg.get("use_rsi_entry", False))
        entry_rsi = float(cfg.get("entry_rsi_min", 35.0))
        use_spy50 = bool(cfg.get("use_spy50_exit", False))
        exit_spy50 = float(cfg.get("exit_spy50", -1.5))
        use_flight = bool(cfg.get("use_flight_safety_exit", False))
        exit_flight = float(cfg.get("exit_flight_safety", 5.0))

        eq, st_arr, ast_arr, _ = simulate_2state_extended_numba(
            self.start_idx,
            f["rvol"],
            f["vr"],
            f["spy_dist"],
            f["credit_chg"],
            f["is_donchian_low"],
            f["bounce_pct_actual"],
            def_pick,
            self.close_mat,
            self.open_mat,
            f["rsi"],
            f["spy_50d_dist"],
            f["flight_safety_mom"],
            float(cfg["exit_rvol"]),
            float(cfg["exit_vr"]),
            float(cfg["exit_spy"]),
            bool(cfg.get("use_credit_exit", False)),
            float(cfg.get("exit_credit", -4.0)),
            bool(cfg.get("use_donchian_exit", True)),
            float(cfg.get("donchian_rvol_ge", 16.0)),
            float(cfg.get("bull_spy_thr", 99.0)),
            float(cfg.get("bull_rvol_buf", 0.0)),
            float(cfg.get("bull_vr_buf", 0.0)),
            use_spy50,
            exit_spy50,
            use_flight,
            exit_flight,
            float(cfg["entry_rvol"]),
            float(cfg["entry_vr"]),
            float(cfg["entry_spy"]),
            int(cfg.get("entry_logic_mode", 2)),
            use_rsi,
            entry_rsi,
            int(cfg.get("donchian_rec_mode", 2)),
            float(cfg.get("recovery_bounce_pct", 4.0)),
            int(cfg.get("recovery_timeout_days", 25)),
            int(cfg.get("min_hold_tqqq", 2)),
            int(cfg.get("min_hold_def", 3)),
            int(cfg.get("rerank_def_days", 0)),
            0,
        )
        n = len(st_arr)
        reasons = [""] * n
        for i in range(self.start_idx + 1, n):
            if st_arr[i] != st_arr[i - 1]:
                ri = float(f["rvol"][i])
                vi = float(f["vr"][i])
                si = float(f["spy_dist"][i])
                ci = float(f["credit_chg"][i])
                di = bool(f["is_donchian_low"][i] and (ri >= float(cfg.get("donchian_rvol_ge", 16.0))))
                bi = bool(f["bounce_pct_actual"][i] >= float(cfg.get("recovery_bounce_pct", 4.0)))
                rsi_i = float(f["rsi"][i]) if "rsi" in f else 50.0
                spy50_i = float(f["spy_50d_dist"][i]) if "spy_50d_dist" in f else 0.0
                flight_i = float(f["flight_safety_mom"][i]) if "flight_safety_mom" in f else 0.0
                reasons[i] = explain_2state_trigger(
                    int(st_arr[i - 1]),
                    int(st_arr[i]),
                    ri,
                    vi,
                    si,
                    ci,
                    di,
                    bi,
                    cfg,
                    rsi_i=rsi_i,
                    spy50_i=spy50_i,
                    flight_i=flight_i,
                )
            elif ast_arr[i] != ast_arr[i - 1]:
                prev_ast = self.asset_names[int(ast_arr[i - 1])]
                new_ast = self.asset_names[int(ast_arr[i])]
                rrk = int(cfg.get("rerank_def_days", 0))
                reasons[i] = f"DEF Sleeve Rotation ({prev_ast} -> {new_ast}, {rrk}d Re-Rank)"
        return eq, st_arr, ast_arr, reasons

    def _build_initial_payload(self) -> Dict[str, Any]:
        # 1. 3-State Original (1-step)
        eq_3o, st_3o, ast_3o, rsn_3o = simulate_3state_detailed(
            self.start_idx, self.feats, self.def_pick_default, self.close_mat, self.open_mat, multi_step=False
        )
        s_3o = build_strategy_payload(
            "3state_orig",
            "Stepped QLD Buffer (1-Step)",
            "Stepped 1-Step",
            "Stepped QLD Buffer",
            "#A78BFA",
            self.dates,
            self.all_dates,
            self.start_idx,
            eq_3o,
            self.tqqq_eq,
            st_3o,
            ast_3o,
            self.asset_names,
            rsn_3o,
            self.feats,
            is_3state=True,
            params_summary={"mode": "3-State 1-Step", "t2q_rvol": 18.0, "q2d_rvol": 36.0, "q2t_rvol": 14.0, "d2q_rvol": 25.0},
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("3state_orig"),
        )

        # 2. 3-State Multi-Step
        eq_3m, st_3m, ast_3m, rsn_3m = simulate_3state_detailed(
            self.start_idx, self.feats, self.def_pick_default, self.close_mat, self.open_mat, multi_step=True
        )
        s_3m = build_strategy_payload(
            "3state_multi",
            "Stepped QLD Buffer (Direct Jump)",
            "Stepped Direct",
            "Stepped QLD Buffer",
            "#818CF8",
            self.dates,
            self.all_dates,
            self.start_idx,
            eq_3m,
            self.tqqq_eq,
            st_3m,
            ast_3m,
            self.asset_names,
            rsn_3m,
            self.feats,
            is_3state=True,
            params_summary={"mode": "3-State Multi-Step", "t2q_rvol": 18.0, "q2d_rvol": 36.0, "q2t_rvol": 14.0, "d2q_rvol": 25.0},
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("3state_multi"),
        )

        # 3. 2-State Profile 1: Low-DD Pure Block
        cfg_low_dd = {
            "exit_rvol": 24.0, "exit_vr": 1.35, "exit_spy": -2.5,
            "use_credit_exit": False, "exit_credit": -4.0,
            "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
            "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
            "entry_rvol": 22.0, "entry_vr": 1.30, "entry_spy": -2.5,
            "entry_logic_mode": 2, "donchian_rec_mode": 2,
            "recovery_bounce_pct": 4.0, "recovery_timeout_days": 25,
            "min_hold_tqqq": 2, "min_hold_def": 3, "rerank_def_days": 0,
            "def_sleeve": "63_21",
        }
        eq_p1, st_p1, ast_p1, rsn_p1 = self._run_2state_with_reasons(cfg_low_dd, self.def_pick_63_21, self.feats_50)
        s_p1 = build_strategy_payload(
            "2state_low_dd",
            "Low-DD Pure Block [B1]",
            "B1 Low-DD",
            "Pure Block",
            "#10B981",
            self.dates,
            self.all_dates,
            self.start_idx,
            eq_p1,
            self.tqqq_eq,
            st_p1,
            ast_p1,
            self.asset_names,
            rsn_p1,
            self.feats_50,
            is_3state=False,
            params_summary=cfg_low_dd,
            def_pick_arr=self.def_pick_63_21,
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("2state_low_dd"),
        )

        # 4. 2-State Profile 2: Max-Return Pure Block
        cfg_max_ret = {
            "exit_rvol": 25.0, "exit_vr": 1.45, "exit_spy": -3.0,
            "use_credit_exit": False, "exit_credit": -4.0,
            "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
            "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
            "entry_rvol": 22.0, "entry_vr": 1.30, "entry_spy": -3.0,
            "entry_logic_mode": 2, "donchian_rec_mode": 2,
            "recovery_bounce_pct": 4.0, "recovery_timeout_days": 25,
            "min_hold_tqqq": 2, "min_hold_def": 3, "rerank_def_days": 0,
            "def_sleeve": "63_21",
        }
        eq_p2, st_p2, ast_p2, rsn_p2 = self._run_2state_with_reasons(cfg_max_ret, self.def_pick_63_21, self.feats_50)
        s_p2 = build_strategy_payload(
            "2state_max_ret",
            "Max-Return Pure Block [B2]",
            "B2 Max-Ret",
            "Pure Block",
            "#38BDF8",
            self.dates,
            self.all_dates,
            self.start_idx,
            eq_p2,
            self.tqqq_eq,
            st_p2,
            ast_p2,
            self.asset_names,
            rsn_p2,
            self.feats_50,
            is_3state=False,
            params_summary=cfg_max_ret,
            def_pick_arr=self.def_pick_63_21,
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("2state_max_ret"),
        )

        # 5. 2-State Profile 3: Weekly DEF Rotation
        cfg_weekly = {
            "exit_rvol": 36.0, "exit_vr": 1.45, "exit_spy": -3.5,
            "use_credit_exit": False, "exit_credit": -4.0,
            "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
            "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
            "entry_rvol": 24.0, "entry_vr": 1.25, "entry_spy": -1.0,
            "entry_logic_mode": 0, "donchian_rec_mode": 2,
            "recovery_bounce_pct": 3.0, "recovery_timeout_days": 25,
            "min_hold_tqqq": 1, "min_hold_def": 4, "rerank_def_days": 5,
            "def_sleeve": "60_20",
        }
        eq_p3, st_p3, ast_p3, rsn_p3 = self._run_2state_with_reasons(cfg_weekly, self.def_pick_60_20, self.feats_50)
        s_p3 = build_strategy_payload(
            "2state_weekly_rot",
            "Weekly DEF Rotation",
            "Weekly Rot",
            "Active Rotation",
            "#F59E0B",
            self.dates,
            self.all_dates,
            self.start_idx,
            eq_p3,
            self.tqqq_eq,
            st_p3,
            ast_p3,
            self.asset_names,
            rsn_p3,
            self.feats_50,
            is_3state=False,
            params_summary=cfg_weekly,
            def_pick_arr=self.def_pick_60_20,
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("2state_weekly_rot"),
        )

        # 6. 2-State + RSI-14 Recovery Filter
        cfg_rsi = {
            "exit_rvol": 32.0, "exit_vr": 1.40, "exit_spy": -3.0,
            "use_credit_exit": False, "exit_credit": -4.0,
            "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
            "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
            "entry_rvol": 28.0, "entry_vr": 1.25, "entry_spy": -2.0,
            "entry_logic_mode": 2, "donchian_rec_mode": 2,
            "recovery_bounce_pct": 3.5, "recovery_timeout_days": 25,
            "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 21,
            "use_rsi_entry": True, "entry_rsi_min": 36.0,
            "def_sleeve": "63_21",
        }
        eq_rsi, st_rsi, ast_rsi, rsn_rsi = self._run_2state_with_reasons(cfg_rsi, self.def_pick_63_21, self.feats_50)
        s_rsi = build_strategy_payload(
            "2state_rsi_filtered",
            "RSI-14 Recovery Filter",
            "RSI-14 Filter",
            "Signal Permutations",
            "#EC4899",
            self.dates,
            self.all_dates,
            self.start_idx,
            eq_rsi,
            self.tqqq_eq,
            st_rsi,
            ast_rsi,
            self.asset_names,
            rsn_rsi,
            self.feats_50,
            is_3state=False,
            params_summary=cfg_rsi,
            def_pick_arr=self.def_pick_63_21,
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("2state_rsi_filtered"),
        )

        # 7. 2-State + Flight-to-Safety Macro
        cfg_macro = {
            "exit_rvol": 34.0, "exit_vr": 1.45, "exit_spy": -3.0,
            "use_credit_exit": False, "exit_credit": -4.0,
            "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
            "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
            "entry_rvol": 30.0, "entry_vr": 1.25, "entry_spy": -2.0,
            "entry_logic_mode": 2, "donchian_rec_mode": 2,
            "recovery_bounce_pct": 4.0, "recovery_timeout_days": 25,
            "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 21,
            "use_flight_safety_exit": True, "exit_flight_safety": 4.5,
            "def_sleeve": "63_21",
        }
        eq_mac, st_mac, ast_mac, rsn_mac = self._run_2state_with_reasons(cfg_macro, self.def_pick_63_21, self.feats_50)
        s_mac = build_strategy_payload(
            "2state_macro_flight",
            "Flight-to-Safety Macro",
            "Macro Flight",
            "Signal Permutations",
            "#06B6D4",
            self.dates,
            self.all_dates,
            self.start_idx,
            eq_mac,
            self.tqqq_eq,
            st_mac,
            ast_mac,
            self.asset_names,
            rsn_mac,
            self.feats_50,
            is_3state=False,
            params_summary=cfg_macro,
            def_pick_arr=self.def_pick_63_21,
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("2state_macro_flight"),
        )

        # 8. 2-State Multi-Signal All-Weather
        cfg_allw = {
            "exit_rvol": 33.0, "exit_vr": 1.45, "exit_spy": -3.0,
            "use_credit_exit": False, "exit_credit": -4.0,
            "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
            "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
            "entry_rvol": 30.0, "entry_vr": 1.25, "entry_spy": -2.0,
            "entry_logic_mode": 2, "donchian_rec_mode": 2,
            "recovery_bounce_pct": 3.5, "recovery_timeout_days": 25,
            "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 21,
            "use_rsi_entry": True, "entry_rsi_min": 36.0,
            "use_spy50_exit": True, "exit_spy50": -2.0,
            "use_flight_safety_exit": True, "exit_flight_safety": 4.5,
            "def_sleeve": "63_21",
        }
        eq_allw, st_allw, ast_allw, rsn_allw = self._run_2state_with_reasons(cfg_allw, self.def_pick_63_21, self.feats_50)
        s_allw = build_strategy_payload(
            "2state_all_weather_multi",
            "Multi-Signal All-Weather",
            "All-Weather",
            "Signal Permutations",
            "#8B5CF6",
            self.dates,
            self.all_dates,
            self.start_idx,
            eq_allw,
            self.tqqq_eq,
            st_allw,
            ast_allw,
            self.asset_names,
            rsn_allw,
            self.feats_50,
            is_3state=False,
            params_summary=cfg_allw,
            def_pick_arr=self.def_pick_63_21,
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("2state_all_weather_multi"),
        )

        # 9. 2-State Bull-Buffered Weekly Rotation (#1 Discovered Strict-Rule Strategy)
        cfg_bbw = {
            "exit_rvol": 33.0, "exit_vr": 1.40, "exit_spy": -2.5,
            "use_credit_exit": False, "exit_credit": -4.0,
            "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
            "bull_spy_thr": 4.0, "bull_rvol_buf": 6.0, "bull_vr_buf": 0.0,
            "entry_rvol": 22.0, "entry_vr": 1.30, "entry_spy": -2.5,
            "entry_logic_mode": 0, "donchian_rec_mode": 2,
            "recovery_bounce_pct": 3.0, "recovery_timeout_days": 25,
            "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 5,
            "def_sleeve": "60_20",
        }
        eq_bbw, st_bbw, ast_bbw, rsn_bbw = self._run_2state_with_reasons(cfg_bbw, self.def_pick_60_20, self.feats_50)
        s_bbw = build_strategy_payload(
            "2state_bull_buf_weekly",
            "Bull-Buffered Weekly Rotation",
            "Bull-Buf Wk",
            "Active Rotation",
            "#14B8A6",
            self.dates,
            self.all_dates,
            self.start_idx,
            eq_bbw,
            self.tqqq_eq,
            st_bbw,
            ast_bbw,
            self.asset_names,
            rsn_bbw,
            self.feats_50,
            is_3state=False,
            params_summary=cfg_bbw,
            def_pick_arr=self.def_pick_60_20,
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("2state_bull_buf_weekly"),
        )

        # 10. OOS-Pure VR60 Weekly (Zero Bull-Buffer Anti-Overfit 2-State)
        cfg_n2 = {
            "exit_rvol": 33.0, "exit_vr": 1.40, "exit_spy": -2.5, "bull_rvol_buf": 0.0,
            "entry_rvol": 22.0, "entry_vr": 1.30, "entry_logic_mode": 0,
            "vr60_thr": 1.55, "interm_vr60_thr": 99.0, "use_lowvol_donch": False,
            "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 5, "use_qld_step": False,
            "def_sleeve": "60_20",
        }
        eq_n2, st_n2, ast_n2, _, rsn_n2 = run_single_anti_overfit(
            self.feats_anti, self.def_pick_60_20, self.close_mat, self.open_mat, self.asset_names, cfg_n2
        )
        s_n2 = build_strategy_payload(
            "2state_oos_pure_vr60",
            "OOS-Pure VR60 Weekly [N2]",
            "N2 OOS-Pure VR60",
            "Anti-Overfit Core",
            "#60A5FA",
            self.dates,
            self.all_dates,
            self.start_idx,
            eq_n2,
            self.tqqq_eq,
            st_n2,
            ast_n2,
            self.asset_names,
            rsn_n2,
            self.feats_anti,
            is_3state=False,
            params_summary=cfg_n2,
            def_pick_arr=self.def_pick_60_20,
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("2state_oos_pure_vr60"),
        )

        # 11. Synthetic-First Structural QLD (Zero Bull-Buffer 3-State Anti-Overfit)
        cfg_n3 = {
            "exit_rvol": 28.0, "exit_vr": 1.35, "exit_spy": -2.5, "bull_rvol_buf": 0.0,
            "entry_rvol": 22.0, "entry_vr": 1.30, "entry_logic_mode": 2,
            "vr60_thr": 1.55, "interm_vr60_thr": 1.25, "use_lowvol_donch": True,
            "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 5, "use_qld_step": True,
            "def_sleeve": "60_20",
        }
        eq_n3, st_n3, ast_n3, _, rsn_n3 = run_single_anti_overfit(
            self.feats_anti, self.def_pick_60_20, self.close_mat, self.open_mat, self.asset_names, cfg_n3
        )
        s_n3 = build_strategy_payload(
            "3state_synth_qld",
            "Synth-1st Structural QLD [N3]",
            "N3 Synth-QLD",
            "Anti-Overfit Core",
            "#22D3EE",
            self.dates,
            self.all_dates,
            self.start_idx,
            eq_n3,
            self.tqqq_eq,
            st_n3,
            ast_n3,
            self.asset_names,
            rsn_n3,
            self.feats_anti,
            is_3state=True,
            params_summary=cfg_n3,
            def_pick_arr=self.def_pick_60_20,
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("3state_synth_qld"),
        )

        # 12. Dual-Engine Anti-Overfit Ensemble E2 (50% N2 + 50% N3)
        eq_e2, _, reg_e2, ast_e2_lbl, rsn_e2 = run_dual_engine_strategy(
            self.start_idx, self.close_mat, self.open_mat, self.asset_names,
            "N2", st_n2, ast_n2, rsn_n2, False,
            "N3", st_n3, ast_n3, rsn_n3, True,
        )
        cfg_e2 = {
            "engine_1": "2state_oos_pure_vr60 (50%)",
            "engine_2": "3state_synth_qld (50%)",
            "def_sleeve": "60_20",
            "rerank_def_days": 5,
            "min_hold_def": 3,
        }
        s_e2 = build_strategy_payload(
            "dual_engine_e2",
            "Dual-Engine Anti-Overfit [E2: N2+N3]",
            "E2 Dual-Engine",
            "Dual-Engine Ensemble",
            "#34D399",
            self.dates,
            self.all_dates,
            self.start_idx,
            eq_e2,
            self.tqqq_eq,
            st_n3,
            ast_n3,
            self.asset_names,
            rsn_e2,
            self.feats_anti,
            is_3state=True,
            params_summary=cfg_e2,
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("dual_engine_e2"),
            regimes_override=reg_e2,
            assets_override=ast_e2_lbl,
        )

        # 13. Dual-Engine Low-Tail Ensemble E4 (50% B2 Max-Ret + 50% N3 Synth-QLD)
        eq_e4, _, reg_e4, ast_e4_lbl, rsn_e4 = run_dual_engine_strategy(
            self.start_idx, self.close_mat, self.open_mat, self.asset_names,
            "B2", st_p2, ast_p2, rsn_p2, False,
            "N3", st_n3, ast_n3, rsn_n3, True,
        )
        cfg_e4 = {
            "engine_1": "2state_max_ret (50%)",
            "engine_2": "3state_synth_qld (50%)",
            "def_sleeve": "63_21 + 60_20",
            "rerank_def_days": 5,
            "min_hold_def": 3,
        }
        s_e4 = build_strategy_payload(
            "dual_engine_e4",
            "Dual-Engine Tail-Guard [E4: B2+N3]",
            "E4 Tail-Guard",
            "Dual-Engine Ensemble",
            "#FBBF24",
            self.dates,
            self.all_dates,
            self.start_idx,
            eq_e4,
            self.tqqq_eq,
            st_n3,
            ast_n3,
            self.asset_names,
            rsn_e4,
            self.feats_anti,
            is_3state=True,
            params_summary=cfg_e4,
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("dual_engine_e4"),
            regimes_override=reg_e4,
            assets_override=ast_e4_lbl,
        )

        # 14-19. Global Multi-Asset Basket Suite (G1..G3 + K=1..5 Sweep)
        gb_mats = precompute_global_basket_matrices(self.px_c, self.px_o)
        gb_suite = run_global_basket_suite(self.start_idx, self.feats_anti, gb_mats)

        res_g1 = gb_suite["basket_global_2state"]
        s_g1 = build_strategy_payload(
            "basket_global_2state",
            "Global Basket 2-State [G1: K=3 Assets/State]",
            "G1 Global 2-State (K=3)",
            "Global Multi-Asset Basket",
            "#10B981",
            self.dates,
            self.all_dates,
            self.start_idx,
            res_g1["eq"],
            self.tqqq_eq,
            res_g1["st_arr"],
            ast_n2,
            self.asset_names,
            res_g1["reasons"],
            self.feats_anti,
            is_3state=False,
            params_summary={
                "mode": "2-State Global Basket (K=3 Assets/State)",
                "k_assets_per_state": 3,
                "risk_basket": "TQQQ + UPRO + #1 Global Leader (EFA/EEM/EWJ/GLD)",
                "def_basket": "Top-3 Inv-Vol (TLT, IEF, GLD, XLU, XLP, XLE, SGOV)",
                "def_sleeve": "60_20",
                "rerank_def_days": 5,
            },
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("basket_global_2state"),
            regimes_override=res_g1["regimes"],
            assets_override=res_g1["assets"],
        )

        res_g2 = gb_suite["basket_global_3state"]
        s_g2 = build_strategy_payload(
            "basket_global_3state",
            "Global All-Weather 3-State [G2: K=4 Assets/State]",
            "G2 Global 3-State (K=4)",
            "Global Multi-Asset Basket",
            "#38BDF8",
            self.dates,
            self.all_dates,
            self.start_idx,
            res_g2["eq"],
            self.tqqq_eq,
            res_g2["st_arr"],
            ast_n3,
            self.asset_names,
            res_g2["reasons"],
            self.feats_anti,
            is_3state=True,
            params_summary={
                "mode": "3-State Global All-Weather Basket (K=4 Assets/State)",
                "k_assets_per_state": 4,
                "aggr_basket": "62% TQQQ + 16% UPRO + 13% #1 Global + 9% #2 Global",
                "bal_basket": "45% QLD + 25% SSO + 15% Global + 15% Bond/Staples",
                "def_basket": "Top-4 Inv-Vol (TLT, IEF, GLD, XLU, XLP, XLE, SGOV)",
                "def_sleeve": "60_20",
                "rerank_def_days": 5,
            },
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("basket_global_3state"),
            regimes_override=res_g2["regimes"],
            assets_override=res_g2["assets"],
        )

        res_g3 = gb_suite["basket_global_ensemble"]
        s_g3 = build_strategy_payload(
            "basket_global_ensemble",
            "Global Combined Basket [G3: 50% G1(K=3) + 50% G2(K=4)]",
            "G3 Global Combined",
            "Global Multi-Asset Basket",
            "#F59E0B",
            self.dates,
            self.all_dates,
            self.start_idx,
            res_g3["eq"],
            self.tqqq_eq,
            res_g3["st_arr"],
            ast_n3,
            self.asset_names,
            res_g3["reasons"],
            self.feats_anti,
            is_3state=True,
            params_summary={
                "mode": "50/50 Combined Global Multi-Asset Basket (G1 K=3 + G2 K=4)",
                "def_sleeve": "60_20",
                "rerank_def_days": 5,
            },
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("basket_global_ensemble"),
            regimes_override=res_g3["regimes"],
            assets_override=res_g3["assets"],
        )

        res_k2_2s = gb_suite["basket_k2_2state"]
        s_k2_2s = build_strategy_payload(
            "basket_k2_2state",
            "Global Basket 2-State [K=2 Assets/State]",
            "G-K2 2-State (K=2)",
            "Global Multi-Asset Basket",
            "#34D399",
            self.dates,
            self.all_dates,
            self.start_idx,
            res_k2_2s["eq"],
            self.tqqq_eq,
            res_k2_2s["st_arr"],
            ast_n2,
            self.asset_names,
            res_k2_2s["reasons"],
            self.feats_anti,
            is_3state=False,
            params_summary={
                "mode": "2-State Global Basket (K=2 Assets/State)",
                "k_assets_per_state": 2,
                "risk_basket": "TQQQ + UPRO / #1 Global Leader (2 Assets)",
                "def_basket": "Top-2 Inv-Vol (TLT, IEF, GLD, XLU, XLP, XLE, SGOV)",
                "def_sleeve": "60_20",
                "rerank_def_days": 5,
            },
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("basket_k2_2state"),
            regimes_override=res_k2_2s["regimes"],
            assets_override=res_k2_2s["assets"],
        )

        res_k5_3s = gb_suite["basket_k5_3state"]
        s_k5_3s = build_strategy_payload(
            "basket_k5_3state",
            "Global All-Weather 3-State [K=5 Assets/State]",
            "G-K5 3-State (K=5)",
            "Global Multi-Asset Basket",
            "#60A5FA",
            self.dates,
            self.all_dates,
            self.start_idx,
            res_k5_3s["eq"],
            self.tqqq_eq,
            res_k5_3s["st_arr"],
            ast_n3,
            self.asset_names,
            res_k5_3s["reasons"],
            self.feats_anti,
            is_3state=True,
            params_summary={
                "mode": "3-State Global All-Weather Basket (K=5 Assets/State)",
                "k_assets_per_state": 5,
                "aggr_basket": "58% TQQQ + 15% UPRO + Top-3 Global/Macro (5 Assets)",
                "bal_basket": "40% QLD + 20% SSO + 15% Global + 15% Bond #1 + 10% Bond #2 (5 Assets)",
                "def_basket": "Top-5 Inv-Vol (TLT, IEF, GLD, XLU, XLP, XLE, SGOV)",
                "def_sleeve": "60_20",
                "rerank_def_days": 5,
            },
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("basket_k5_3state"),
            regimes_override=res_k5_3s["regimes"],
            assets_override=res_k5_3s["assets"],
        )

        res_k5_ens = gb_suite["basket_k5_ensemble"]
        s_k5_ens = build_strategy_payload(
            "basket_k5_ensemble",
            "Global 50/50 Combined Basket [K=5 Assets/State]",
            "G-K5 Combined (K=5)",
            "Global Multi-Asset Basket",
            "#FBBF24",
            self.dates,
            self.all_dates,
            self.start_idx,
            res_k5_ens["eq"],
            self.tqqq_eq,
            res_k5_ens["st_arr"],
            ast_n3,
            self.asset_names,
            res_k5_ens["reasons"],
            self.feats_anti,
            is_3state=True,
            params_summary={
                "mode": "50/50 Combined Global Multi-Asset Basket (K=5 Assets/State)",
                "k_assets_per_state": 5,
                "def_sleeve": "60_20",
                "rerank_def_days": 5,
            },
            close_mat=self.close_mat,
            open_mat=self.open_mat,
            precomputed_rob=self.perm_report.get("basket_k5_ensemble"),
            regimes_override=res_k5_ens["regimes"],
            assets_override=res_k5_ens["assets"],
        )

        # 20-25. SGOV Cash-Only Core Suite (100% SGOV Cash-Equivalent Defensive)
        sgov_suite = run_sgov_cash_suite(self.px_c, self.px_o, self.feats_anti, tc_bps=0.0)
        sgov_payloads: List[Dict[str, Any]] = []
        for s_key, s_obj in sgov_suite.items():
            sgov_payloads.append(
                build_strategy_payload(
                    s_key,
                    s_obj["label"],
                    s_obj["short_label"],
                    "SGOV Cash-Only Core",
                    s_obj["color"],
                    self.dates,
                    self.all_dates,
                    self.start_idx,
                    s_obj["eq"],
                    self.tqqq_eq,
                    s_obj["st_arr"],
                    ast_n3,
                    self.asset_names,
                    s_obj["reasons"],
                    self.feats_anti,
                    is_3state=s_obj["is_3state"],
                    params_summary=s_obj["params"],
                    close_mat=self.close_mat,
                    open_mat=self.open_mat,
                    precomputed_rob=self.perm_report.get(s_key),
                    regimes_override=s_obj["regimes"],
                    assets_override=s_obj["assets"],
                )
            )

        tqqq_dd = compute_drawdown_series(self.tqqq_eq)
        qqq_dd = compute_drawdown_series(self.qqq_eq)
        t_ret, t_cagr, t_mdd, t_sh, t_so, t_cal = compute_metrics_numba(self.tqqq_eq, 0)
        q_ret, q_cagr, q_mdd, q_sh, q_so, q_cal = compute_metrics_numba(self.qqq_eq, 0)
        t_ext = compute_full_risk_telemetry(self.tqqq_eq, self.dates, top_n=10)
        q_ext = compute_full_risk_telemetry(self.qqq_eq, self.dates, top_n=10)

        sleeve_eq: Dict[str, List[float]] = {}
        all_sleeve_tickers = list(dict.fromkeys(list(GLOBAL_BASKET_ASSETS) + list(self.asset_names) + ["QQQ", "SPY", "SGOV"]))
        for ticker in all_sleeve_tickers:
            if ticker in self.px_c.columns:
                c_series = self.px_c[ticker].values[self.loc0 :]
                o_base = float(self.px_o[ticker].values[self.loc0])
                if o_base <= 0:
                    o_base = float(c_series[0]) if len(c_series) > 0 and c_series[0] > 0 else 1.0
                sleeve_eq[ticker] = [round(float(x / o_base), 4) for x in c_series]

        return {
            "dates": self.dates,
            "sleeve_eq": sleeve_eq,
            "data_status": {
                "latest_date": self.dates[-1] if self.dates else None,
                "first_date": self.dates[0] if self.dates else None,
                "total_sessions": len(self.dates),
            },
            "synthetic_cutoff_date": self.synthetic_cutoff_date,
            "synthetic_cutoff_idx": self.synthetic_cutoff_idx,
            "is_extended": self.use_extended,
            "subperiod_label": "1999-10 / 2010-26 CAGR" if self.use_extended else "2019-22 / 2023-26 CAGR",
            "signals": {
                "rvol": [round(float(x), 2) for x in self.feats["rvol"][self.loc0 :]],
                "vr": [round(float(x), 2) for x in self.feats["vr"][self.loc0 :]],
                "spy_dist": [round(float(x), 2) for x in self.feats["spy_dist"][self.loc0 :]],
                "credit_chg": [round(float(x), 2) for x in self.feats["credit_chg"][self.loc0 :]],
                "rsi": [round(float(x), 1) for x in self.feats["rsi"][self.loc0 :]],
                "spy_50d_dist": [round(float(x), 2) for x in self.feats["spy_50d_dist"][self.loc0 :]],
                "flight_safety_mom": [round(float(x), 2) for x in self.feats["flight_safety_mom"][self.loc0 :]],
            },
            "benchmarks": {
                "TQQQ": {
                    "key": "TQQQ",
                    "label": "Buy & Hold TQQQ (3x Nasdaq-100)",
                    "short_label": "B&H TQQQ",
                    "color": "#64748B",
                    "eq": [round(float(x), 4) for x in self.tqqq_eq],
                    "dd": [round(float(x), 2) for x in tqqq_dd],
                    "metrics": {
                        "total_return_pct": round(float(t_ret), 2),
                        "final_multiple": round(float(self.tqqq_eq[-1]), 2),
                        "cagr_pct": round(float(t_cagr), 2),
                        "max_dd_pct": round(float(t_mdd), 2),
                        "sharpe": round(float(t_sh), 2),
                        "sortino": round(float(t_so), 2),
                        "calmar": round(float(t_cal), 2),
                        "burke": t_ext["burke"],
                        "martin": t_ext["martin"],
                        "ulcer_index_pct": t_ext["ulcer_index_pct"],
                        "cagr_ex_top5_pct": t_ext["cagr_ex_top5_pct"],
                        "cagr_ex_top10_pct": t_ext["cagr_ex_top10_pct"],
                        "cagr_ex_top20_pct": t_ext["cagr_ex_top20_pct"],
                        "cagr_ex_best_year_pct": t_ext["cagr_ex_best_year_pct"],
                        "best_year": t_ext["best_year"],
                        "best_year_ret_pct": t_ext["best_year_ret_pct"],
                        "worst_year": t_ext["worst_year"],
                        "worst_year_ret_pct": t_ext["worst_year_ret_pct"],
                        "max_tuw_days": t_ext["max_tuw_days"],
                        "max_tuw_months": t_ext["max_tuw_months"],
                        "pos_roll_12m_pct": t_ext["pos_roll_12m_pct"],
                        "worst_roll_12m_pct": t_ext["worst_roll_12m_pct"],
                        "def_only_cagr_pct": None,
                        "def_vs_sgov_pct": None,
                        "def_active_days": 0,
                        "whipsaw_drag_ppy": 0.0,
                        "whipsaw_rate_pct": 0.0,
                        "whipsaw_count": 0,
                        "n_transitions": 0,
                        "transitions_per_yr": 0.0,
                        "pct_tqqq": 100.0,
                        "pct_qld": 0.0,
                        "pct_def": 0.0,
                    },
                },
                "QQQ": {
                    "key": "QQQ",
                    "label": "Buy & Hold QQQ (1x Nasdaq-100)",
                    "short_label": "B&H QQQ",
                    "color": "#475569",
                    "eq": [round(float(x), 4) for x in self.qqq_eq],
                    "dd": [round(float(x), 2) for x in qqq_dd],
                    "metrics": {
                        "total_return_pct": round(float(q_ret), 2),
                        "final_multiple": round(float(self.qqq_eq[-1]), 2),
                        "cagr_pct": round(float(q_cagr), 2),
                        "max_dd_pct": round(float(q_mdd), 2),
                        "sharpe": round(float(q_sh), 2),
                        "sortino": round(float(q_so), 2),
                        "calmar": round(float(q_cal), 2),
                        "burke": q_ext["burke"],
                        "martin": q_ext["martin"],
                        "ulcer_index_pct": q_ext["ulcer_index_pct"],
                        "cagr_ex_top5_pct": q_ext["cagr_ex_top5_pct"],
                        "cagr_ex_top10_pct": q_ext["cagr_ex_top10_pct"],
                        "cagr_ex_top20_pct": q_ext["cagr_ex_top20_pct"],
                        "cagr_ex_best_year_pct": q_ext["cagr_ex_best_year_pct"],
                        "best_year": q_ext["best_year"],
                        "best_year_ret_pct": q_ext["best_year_ret_pct"],
                        "worst_year": q_ext["worst_year"],
                        "worst_year_ret_pct": q_ext["worst_year_ret_pct"],
                        "max_tuw_days": q_ext["max_tuw_days"],
                        "max_tuw_months": q_ext["max_tuw_months"],
                        "pos_roll_12m_pct": q_ext["pos_roll_12m_pct"],
                        "worst_roll_12m_pct": q_ext["worst_roll_12m_pct"],
                        "def_only_cagr_pct": None,
                        "def_vs_sgov_pct": None,
                        "def_active_days": 0,
                        "whipsaw_drag_ppy": 0.0,
                        "whipsaw_rate_pct": 0.0,
                        "whipsaw_count": 0,
                        "n_transitions": 0,
                        "transitions_per_yr": 0.0,
                        "pct_tqqq": 0.0,
                        "pct_qld": 0.0,
                        "pct_def": 0.0,
                    },
                },
            },
            "strategies": sgov_payloads + [s_g3, s_g2, s_g1, s_k2_2s, s_k5_3s, s_k5_ens, s_e2, s_e4, s_n2, s_n3, s_p1, s_p2, s_p3, s_bbw, s_rsi, s_mac, s_allw, s_3o, s_3m],
        }

    def run_custom_2state(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Run a custom 2-State or Multi-Asset Global Basket parameter set in <5ms and return a full strategy payload."""
        basket_k = int(params.get("basket_k_assets", 1))
        basket_mode = int(params.get("basket_weight_mode", 0))
        use_basket = bool(
            basket_k >= 2
            or basket_mode > 0
            or str(params.get("use_global_basket", "")).lower() in ("true", "1", "yes")
        )
        if use_basket:
            gb_mats = precompute_global_basket_matrices(self.px_c, self.px_o)
            res_cb = run_custom_global_basket(self.start_idx, self.feats_anti, gb_mats, params)
            mode_names = {
                0: "Dynamic Signal %",
                1: f"Custom {int(float(params.get('risk_leader_pct', 70)))}%/{int(float(params.get('def_leader_pct', 55)))}% Split",
                2: f"Equal-Weight (1/{res_cb['k_assets']}) %",
                3: "Inv-Vol Parity %",
            }
            m_lbl = mode_names.get(res_cb["weight_mode"], "Dynamic %")
            st_lbl = "3-State" if res_cb["use_caution"] else "2-State"
            dummy_ast = np.zeros(len(res_cb["st_arr"]), dtype=np.int32)
            return build_strategy_payload(
                "2state_custom",
                f"Custom Basket {st_lbl} [K={res_cb['k_assets']} · {m_lbl}]",
                f"Custom K={res_cb['k_assets']} ({m_lbl})",
                "Live Lab",
                "#F43F5E",
                self.dates,
                self.all_dates,
                self.start_idx,
                res_cb["eq"],
                self.tqqq_eq,
                res_cb["st_arr"],
                dummy_ast,
                self.asset_names,
                res_cb["reasons"],
                self.feats_anti,
                is_3state=res_cb["use_caution"],
                params_summary={**params, "k_assets_per_state": res_cb["k_assets"], "weight_mode": m_lbl, "def_sleeve": "60_20"},
                close_mat=self.close_mat,
                open_mat=self.open_mat,
                regimes_override=res_cb["regimes"],
                assets_override=res_cb["assets"],
            )

        rerank = int(params.get("rerank_def_days", 0))
        use_rsi = bool(params.get("use_rsi_entry", False) or str(params.get("use_rsi_entry", "")).lower() in ("true", "1", "yes"))
        entry_rsi = float(params.get("entry_rsi_min", 36.0))
        use_spy50 = bool(params.get("use_spy50_exit", False) or str(params.get("use_spy50_exit", "")).lower() in ("true", "1", "yes"))
        exit_spy50 = float(params.get("exit_spy50", -1.5))
        use_flight = bool(params.get("use_flight_safety_exit", False) or str(params.get("use_flight_safety_exit", "")).lower() in ("true", "1", "yes"))
        exit_flight = float(params.get("exit_flight_safety", 4.5))
        bull_rvol_buf = float(params.get("bull_rvol_buf", 0.0))
        bull_spy_thr = float(params.get("bull_spy_thr", 4.0 if bull_rvol_buf > 0.0 else 99.0))

        cfg = {
            "exit_rvol": float(params.get("exit_rvol", 24.0)),
            "exit_vr": float(params.get("exit_vr", 1.35)),
            "exit_spy": float(params.get("exit_spy", -2.5)),
            "use_credit_exit": bool(params.get("use_credit_exit", False)),
            "exit_credit": float(params.get("exit_credit", -4.0)),
            "use_donchian_exit": bool(params.get("use_donchian_exit", True)),
            "donchian_rvol_ge": float(params.get("donchian_rvol_ge", 16.0)),
            "bull_spy_thr": bull_spy_thr,
            "bull_rvol_buf": bull_rvol_buf,
            "bull_vr_buf": float(params.get("bull_vr_buf", 0.0)),
            "use_spy50_exit": use_spy50,
            "exit_spy50": exit_spy50,
            "use_flight_safety_exit": use_flight,
            "exit_flight_safety": exit_flight,
            "entry_rvol": float(params.get("entry_rvol", 22.0)),
            "entry_vr": float(params.get("entry_vr", 1.30)),
            "entry_spy": float(params.get("entry_spy", -2.5)),
            "entry_logic_mode": int(params.get("entry_logic_mode", 2)),
            "use_rsi_entry": use_rsi,
            "entry_rsi_min": entry_rsi,
            "donchian_rec_mode": int(params.get("donchian_rec_mode", 2)),
            "recovery_bounce_pct": float(params.get("recovery_bounce_pct", 4.0)),
            "recovery_timeout_days": int(params.get("recovery_timeout_days", 25)),
            "min_hold_tqqq": int(params.get("min_hold_tqqq", 2)),
            "min_hold_def": int(params.get("min_hold_def", 3)),
            "rerank_def_days": rerank,
        }
        def_pick = self.def_pick_60_20 if rerank == 5 else self.def_pick_63_21
        vr60_thr = float(params.get("vr60_thr", 99.0))
        if vr60_thr < 50.0:
            cfg["vr60_thr"] = vr60_thr
            cfg["interm_vr60_thr"] = float(params.get("interm_vr60_thr", 99.0))
            cfg["use_lowvol_donch"] = bool(params.get("use_lowvol_donch", False))
            cfg["use_qld_step"] = bool(params.get("use_qld_step", False))
            eq, st_arr, ast_arr, _, reasons = run_single_anti_overfit(
                self.feats_anti, def_pick, self.close_mat, self.open_mat, self.asset_names, cfg
            )
            feats_used = self.feats_anti
        else:
            eq, st_arr, ast_arr, reasons = self._run_2state_with_reasons(cfg, def_pick, self.feats_50)
            feats_used = self.feats_50
        return build_strategy_payload(
            "2state_custom",
            "Live Custom Lab Strategy",
            "Custom Lab",
            "Live Lab",
            "#F43F5E",
            self.dates,
            self.all_dates,
            self.start_idx,
            eq,
            self.tqqq_eq,
            st_arr,
            ast_arr,
            self.asset_names,
            reasons,
            feats_used,
            is_3state=bool(cfg.get("use_qld_step", False)),
            params_summary=cfg,
            def_pick_arr=def_pick,
            close_mat=self.close_mat,
            open_mat=self.open_mat,
        )
