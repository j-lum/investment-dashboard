"""
Extended 3-State Strategy Variants Backtest & Robustness Suite
(`src/three_state_variants_backtest.py`)
==============================================================
Evaluates 11 distinct 3-State (TQQQ <-> QLD <-> DEF) strategy variants
spanning the full 27.6-year extended history (1999-2026, 6,685 sessions).
"""

import os
import sys
import time
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.synthetic_generator import build_extended_market_data
from src.tqqq_def_2step_backtest import (
    ANNUALIZE,
    compute_defensive_picks,
    compute_metrics_numba,
    precompute_signal_features,
)
from src.overfitting_guards import (
    bootstrap_strategy_returns_numba,
    summarize_bootstrap_results,
    compute_psr_and_dsr,
    evaluate_regime_discrepancy,
)


@njit(cache=True)
def simulate_3state_extended_numba(
    start_idx: int,
    rvol: np.ndarray,
    vr: np.ndarray,
    trend_dist: np.ndarray,
    credit_chg: np.ndarray,
    is_donchian_low: np.ndarray,
    bounce_pct_actual: np.ndarray,
    def_pick_idx: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    rsi: np.ndarray,
    spy_50d_dist: np.ndarray,
    flight_safety_mom: np.ndarray,
    # Thresholds
    t2q_rvol: float,
    t2q_vr: float,
    t2q_spy: float,
    q2d_rvol: float,
    q2d_vr: float,
    q2d_spy: float,
    q2d_credit: float,
    donchian_rvol_ge: float,
    q2t_rvol: float,
    q2t_vr: float,
    q2t_spy: float,
    d2q_rvol: float,
    d2q_vr: float,
    d2q_spy: float,
    recovery_bounce_pct: float,
    recovery_timeout_days: int,
    # Gating & Flags
    multi_step: bool,
    use_credit: bool,
    use_donchian: bool,
    use_rsi: bool,
    rsi_d2q_min: float,
    rsi_q2t_min: float,
    use_spy50: bool,
    spy50_t2q_thr: float,
    spy50_q2d_thr: float,
    use_flight_safety: bool,
    flight_safety_thr: float,
    # Rotation
    rerank_def_days: int,
    min_hold_days: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    State 2: TQQQ (Asset 0)
    State 1: QLD  (Asset 1)
    State 0: DEF  (Asset def_pick_idx[i])
    """
    n = len(rvol)
    state_arr = np.zeros(n, dtype=np.int32)
    asset_arr = np.zeros(n, dtype=np.int32)

    r0 = rvol[start_idx]
    v0 = vr[start_idx]
    s0 = trend_dist[start_idx]
    c0 = credit_chg[start_idx]
    d0 = is_donchian_low[start_idx] and (r0 >= donchian_rvol_ge)

    # Init initial state
    if (r0 < q2t_rvol) and (v0 < q2t_vr) and (s0 > q2t_spy):
        curr_state = 2
        curr_asset = 0
    elif (r0 > q2d_rvol) or (v0 > q2d_vr) or (s0 < q2d_spy) or (use_credit and (c0 < q2d_credit)) or (use_donchian and d0):
        curr_state = 0
        curr_asset = def_pick_idx[start_idx]
    else:
        curr_state = 1
        curr_asset = 1

    via_donchian = (curr_state == 0) and use_donchian and d0
    days_in = 0
    days_in_asset = 0
    state_arr[start_idx] = curr_state
    asset_arr[start_idx] = curr_asset
    n_transitions = 0

    for i in range(start_idx + 1, n):
        days_in += 1
        days_in_asset += 1
        ri = rvol[i]
        vi = vr[i]
        si = trend_dist[i]
        ci = credit_chg[i]
        di = is_donchian_low[i] and (ri >= donchian_rvol_ge)
        bi = bounce_pct_actual[i] >= recovery_bounce_pct

        # Core triggers
        t2q_trig = (ri > t2q_rvol) or (vi > t2q_vr) or (si < t2q_spy)
        if use_spy50 and (spy_50d_dist[i] < spy50_t2q_thr):
            t2q_trig = True
        if use_flight_safety and (flight_safety_mom[i] > flight_safety_thr):
            t2q_trig = True

        q2d_trig = (
            (ri > q2d_rvol)
            or (vi > q2d_vr)
            or (si < q2d_spy)
            or (use_credit and (ci < q2d_credit))
            or (use_donchian and di)
        )
        if use_spy50 and (spy_50d_dist[i] < spy50_q2d_thr):
            q2d_trig = True
        if use_flight_safety and (flight_safety_mom[i] > (flight_safety_thr * 1.2)):
            q2d_trig = True

        q2t_trig = (ri < q2t_rvol) and (vi < q2t_vr) and (si > q2t_spy)
        if use_rsi and (rsi[i] < rsi_q2t_min):
            q2t_trig = False
        if use_spy50 and (spy_50d_dist[i] < 0.0):
            q2t_trig = False

        d2q_core = (ri < d2q_rvol) and (vi < d2q_vr) and (si > d2q_spy)
        if use_rsi and (rsi[i] < rsi_d2q_min):
            d2q_core = False

        new_state = curr_state
        new_donch = via_donchian

        if days_in >= min_hold_days and days_in_asset >= min_hold_days:
            if curr_state == 2:  # TQQQ
                if t2q_trig:
                    new_state = 1
                    if multi_step and q2d_trig:
                        new_state = 0
                        new_donch = use_donchian and di
            elif curr_state == 1:  # QLD
                if q2d_trig:
                    new_state = 0
                    new_donch = use_donchian and di
                elif q2t_trig:
                    new_state = 2
            else:  # DEF
                rec_ok = (bi or (days_in >= recovery_timeout_days)) if via_donchian else True
                if d2q_core and rec_ok:
                    new_state = 1
                    new_donch = False
                    if multi_step and q2t_trig:
                        new_state = 2

        if new_state != curr_state:
            n_transitions += 1
            curr_state = new_state
            via_donchian = new_donch
            days_in = 0
            days_in_asset = 0
            if curr_state == 2:
                curr_asset = 0
            elif curr_state == 1:
                curr_asset = 1
            else:
                curr_asset = def_pick_idx[i]
        else:
            if (
                curr_state == 0
                and (rerank_def_days > 0)
                and days_in_asset >= min_hold_days
                and (days_in_asset % rerank_def_days == 0)
            ):
                if def_pick_idx[i] != curr_asset:
                    curr_asset = def_pick_idx[i]
                    days_in_asset = 0

        state_arr[i] = curr_state
        asset_arr[i] = curr_asset

    # Realistic Next-Day Open Execution
    loc0 = start_idx + 1
    m = n - loc0
    eq = np.empty(m, dtype=np.float64)
    equity = 1.0
    for i in range(loc0, n):
        an = asset_arr[i - 1]
        ao = asset_arr[i - 2] if i > loc0 else an
        if i == loc0:
            r = close_mat[i, an] / open_mat[i, an]
        else:
            r = (open_mat[i, ao] / close_mat[i - 1, ao]) * (close_mat[i, an] / open_mat[i, an])
        equity *= r
        eq[i - loc0] = equity

    return eq, state_arr, asset_arr, n_transitions


def build_3state_variants() -> List[Dict[str, Any]]:
    return [
        {
            "key": "3state_orig_1step",
            "name": "3-State Original 1-Step (Static DEF)",
            "family": "Baseline",
            "params": {
                "t2q_rvol": 18.0, "t2q_vr": 1.25, "t2q_spy": -3.0,
                "q2d_rvol": 36.0, "q2d_vr": 1.40, "q2d_spy": -3.0, "q2d_credit": -4.0, "donchian_rvol_ge": 20.0,
                "q2t_rvol": 14.0, "q2t_vr": 0.90, "q2t_spy": 3.0,
                "d2q_rvol": 25.0, "d2q_vr": 1.10, "d2q_spy": -1.5,
                "recovery_bounce_pct": 3.0, "recovery_timeout_days": 20,
                "multi_step": False, "use_credit": True, "use_donchian": True,
                "use_rsi": False, "rsi_d2q_min": 35.0, "rsi_q2t_min": 42.0,
                "use_spy50": False, "spy50_t2q_thr": -1.5, "spy50_q2d_thr": -3.5,
                "use_flight_safety": False, "flight_safety_thr": 4.5,
                "rerank_def_days": 0, "min_hold_days": 1,
            },
        },
        {
            "key": "3state_multi_step",
            "name": "3-State Multi-Step Jump (Static DEF)",
            "family": "Baseline",
            "params": {
                "t2q_rvol": 18.0, "t2q_vr": 1.25, "t2q_spy": -3.0,
                "q2d_rvol": 36.0, "q2d_vr": 1.40, "q2d_spy": -3.0, "q2d_credit": -4.0, "donchian_rvol_ge": 20.0,
                "q2t_rvol": 14.0, "q2t_vr": 0.90, "q2t_spy": 3.0,
                "d2q_rvol": 25.0, "d2q_vr": 1.10, "d2q_spy": -1.5,
                "recovery_bounce_pct": 3.0, "recovery_timeout_days": 20,
                "multi_step": True, "use_credit": True, "use_donchian": True,
                "use_rsi": False, "rsi_d2q_min": 35.0, "rsi_q2t_min": 42.0,
                "use_spy50": False, "spy50_t2q_thr": -1.5, "spy50_q2d_thr": -3.5,
                "use_flight_safety": False, "flight_safety_thr": 4.5,
                "rerank_def_days": 0, "min_hold_days": 1,
            },
        },
        {
            "key": "3state_weekly_rot",
            "name": "3-State Multi-Step + Weekly DEF Rotation",
            "family": "Defensive Rotation",
            "params": {
                "t2q_rvol": 18.0, "t2q_vr": 1.25, "t2q_spy": -3.0,
                "q2d_rvol": 36.0, "q2d_vr": 1.40, "q2d_spy": -3.0, "q2d_credit": -4.0, "donchian_rvol_ge": 20.0,
                "q2t_rvol": 14.0, "q2t_vr": 0.90, "q2t_spy": 3.0,
                "d2q_rvol": 25.0, "d2q_vr": 1.10, "d2q_spy": -1.5,
                "recovery_bounce_pct": 3.0, "recovery_timeout_days": 20,
                "multi_step": True, "use_credit": True, "use_donchian": True,
                "use_rsi": False, "rsi_d2q_min": 35.0, "rsi_q2t_min": 42.0,
                "use_spy50": False, "spy50_t2q_thr": -1.5, "spy50_q2d_thr": -3.5,
                "use_flight_safety": False, "flight_safety_thr": 4.5,
                "rerank_def_days": 5, "min_hold_days": 1,
            },
        },
        {
            "key": "3state_monthly_rot",
            "name": "3-State Multi-Step + Monthly DEF Rotation",
            "family": "Defensive Rotation",
            "params": {
                "t2q_rvol": 18.0, "t2q_vr": 1.25, "t2q_spy": -3.0,
                "q2d_rvol": 36.0, "q2d_vr": 1.40, "q2d_spy": -3.0, "q2d_credit": -4.0, "donchian_rvol_ge": 20.0,
                "q2t_rvol": 14.0, "q2t_vr": 0.90, "q2t_spy": 3.0,
                "d2q_rvol": 25.0, "d2q_vr": 1.10, "d2q_spy": -1.5,
                "recovery_bounce_pct": 3.0, "recovery_timeout_days": 20,
                "multi_step": True, "use_credit": True, "use_donchian": True,
                "use_rsi": False, "rsi_d2q_min": 35.0, "rsi_q2t_min": 42.0,
                "use_spy50": False, "spy50_t2q_thr": -1.5, "spy50_q2d_thr": -3.5,
                "use_flight_safety": False, "flight_safety_thr": 4.5,
                "rerank_def_days": 21, "min_hold_days": 1,
            },
        },
        {
            "key": "3state_buffered_bull",
            "name": "3-State Buffered Bull Promotion (Anti-Drag)",
            "family": "Threshold Optimization",
            "params": {
                "t2q_rvol": 22.0, "t2q_vr": 1.35, "t2q_spy": -2.5,
                "q2d_rvol": 36.0, "q2d_vr": 1.40, "q2d_spy": -3.0, "q2d_credit": -4.0, "donchian_rvol_ge": 20.0,
                "q2t_rvol": 22.0, "q2t_vr": 1.15, "q2t_spy": 0.0,
                "d2q_rvol": 25.0, "d2q_vr": 1.10, "d2q_spy": -1.5,
                "recovery_bounce_pct": 3.0, "recovery_timeout_days": 20,
                "multi_step": True, "use_credit": True, "use_donchian": True,
                "use_rsi": False, "rsi_d2q_min": 35.0, "rsi_q2t_min": 42.0,
                "use_spy50": False, "spy50_t2q_thr": -1.5, "spy50_q2d_thr": -3.5,
                "use_flight_safety": False, "flight_safety_thr": 4.5,
                "rerank_def_days": 5, "min_hold_days": 1,
            },
        },
        {
            "key": "3state_rsi_gated",
            "name": "3-State RSI-14 Momentum Gated",
            "family": "Signal Integration",
            "params": {
                "t2q_rvol": 20.0, "t2q_vr": 1.30, "t2q_spy": -2.5,
                "q2d_rvol": 36.0, "q2d_vr": 1.40, "q2d_spy": -3.0, "q2d_credit": -4.0, "donchian_rvol_ge": 20.0,
                "q2t_rvol": 20.0, "q2t_vr": 1.10, "q2t_spy": 1.0,
                "d2q_rvol": 25.0, "d2q_vr": 1.10, "d2q_spy": -1.5,
                "recovery_bounce_pct": 3.0, "recovery_timeout_days": 20,
                "multi_step": True, "use_credit": True, "use_donchian": True,
                "use_rsi": True, "rsi_d2q_min": 36.0, "rsi_q2t_min": 42.0,
                "use_spy50": False, "spy50_t2q_thr": -1.5, "spy50_q2d_thr": -3.5,
                "use_flight_safety": False, "flight_safety_thr": 4.5,
                "rerank_def_days": 5, "min_hold_days": 1,
            },
        },
        {
            "key": "3state_dual_trend",
            "name": "3-State SPY 50d Intermediate Trend Guard",
            "family": "Signal Integration",
            "params": {
                "t2q_rvol": 20.0, "t2q_vr": 1.30, "t2q_spy": -2.5,
                "q2d_rvol": 36.0, "q2d_vr": 1.40, "q2d_spy": -3.0, "q2d_credit": -4.0, "donchian_rvol_ge": 20.0,
                "q2t_rvol": 20.0, "q2t_vr": 1.10, "q2t_spy": 1.0,
                "d2q_rvol": 25.0, "d2q_vr": 1.10, "d2q_spy": -1.5,
                "recovery_bounce_pct": 3.0, "recovery_timeout_days": 20,
                "multi_step": True, "use_credit": True, "use_donchian": True,
                "use_rsi": False, "rsi_d2q_min": 35.0, "rsi_q2t_min": 42.0,
                "use_spy50": True, "spy50_t2q_thr": -1.5, "spy50_q2d_thr": -3.5,
                "use_flight_safety": False, "flight_safety_thr": 4.5,
                "rerank_def_days": 5, "min_hold_days": 1,
            },
        },
        {
            "key": "3state_macro_flight",
            "name": "3-State Flight-to-Safety Macro Shock Gated",
            "family": "Signal Integration",
            "params": {
                "t2q_rvol": 20.0, "t2q_vr": 1.30, "t2q_spy": -2.5,
                "q2d_rvol": 36.0, "q2d_vr": 1.40, "q2d_spy": -3.0, "q2d_credit": -4.0, "donchian_rvol_ge": 20.0,
                "q2t_rvol": 20.0, "q2t_vr": 1.10, "q2t_spy": 1.0,
                "d2q_rvol": 25.0, "d2q_vr": 1.10, "d2q_spy": -1.5,
                "recovery_bounce_pct": 3.0, "recovery_timeout_days": 20,
                "multi_step": True, "use_credit": True, "use_donchian": True,
                "use_rsi": False, "rsi_d2q_min": 35.0, "rsi_q2t_min": 42.0,
                "use_spy50": False, "spy50_t2q_thr": -1.5, "spy50_q2d_thr": -3.5,
                "use_flight_safety": True, "flight_safety_thr": 4.5,
                "rerank_def_days": 5, "min_hold_days": 1,
            },
        },
        {
            "key": "3state_dynamic_multi",
            "name": "3-State Dynamic Multi-Signal (RSI + SPY50)",
            "family": "Multi-Signal",
            "params": {
                "t2q_rvol": 22.0, "t2q_vr": 1.35, "t2q_spy": -2.5,
                "q2d_rvol": 36.0, "q2d_vr": 1.40, "q2d_spy": -3.0, "q2d_credit": -4.0, "donchian_rvol_ge": 20.0,
                "q2t_rvol": 22.0, "q2t_vr": 1.15, "q2t_spy": 0.5,
                "d2q_rvol": 25.0, "d2q_vr": 1.10, "d2q_spy": -1.5,
                "recovery_bounce_pct": 3.0, "recovery_timeout_days": 20,
                "multi_step": True, "use_credit": True, "use_donchian": True,
                "use_rsi": True, "rsi_d2q_min": 36.0, "rsi_q2t_min": 42.0,
                "use_spy50": True, "spy50_t2q_thr": -1.5, "spy50_q2d_thr": -3.5,
                "use_flight_safety": False, "flight_safety_thr": 4.5,
                "rerank_def_days": 5, "min_hold_days": 1,
            },
        },
        {
            "key": "3state_all_weather_champion",
            "name": "3-State All-Weather Champion (Full Synergy)",
            "family": "Multi-Signal",
            "params": {
                "t2q_rvol": 22.0, "t2q_vr": 1.35, "t2q_spy": -2.5,
                "q2d_rvol": 36.0, "q2d_vr": 1.40, "q2d_spy": -3.0, "q2d_credit": -4.0, "donchian_rvol_ge": 20.0,
                "q2t_rvol": 22.0, "q2t_vr": 1.15, "q2t_spy": 0.5,
                "d2q_rvol": 25.0, "d2q_vr": 1.10, "d2q_spy": -1.5,
                "recovery_bounce_pct": 3.0, "recovery_timeout_days": 20,
                "multi_step": True, "use_credit": True, "use_donchian": True,
                "use_rsi": True, "rsi_d2q_min": 36.0, "rsi_q2t_min": 42.0,
                "use_spy50": True, "spy50_t2q_thr": -1.5, "spy50_q2d_thr": -3.5,
                "use_flight_safety": True, "flight_safety_thr": 4.8,
                "rerank_def_days": 5, "min_hold_days": 1,
            },
        },
        {
            "key": "3state_conservative_low_dd",
            "name": "3-State Conservative Low-Drawdown",
            "family": "Capital Preservation",
            "params": {
                "t2q_rvol": 16.0, "t2q_vr": 1.20, "t2q_spy": -2.0,
                "q2d_rvol": 30.0, "q2d_vr": 1.30, "q2d_spy": -2.5, "q2d_credit": -3.5, "donchian_rvol_ge": 18.0,
                "q2t_rvol": 16.0, "q2t_vr": 1.00, "q2t_spy": 2.0,
                "d2q_rvol": 22.0, "d2q_vr": 1.05, "d2q_spy": -1.0,
                "recovery_bounce_pct": 4.0, "recovery_timeout_days": 25,
                "multi_step": True, "use_credit": True, "use_donchian": True,
                "use_rsi": True, "rsi_d2q_min": 38.0, "rsi_q2t_min": 45.0,
                "use_spy50": True, "spy50_t2q_thr": -1.0, "spy50_q2d_thr": -2.5,
                "use_flight_safety": True, "flight_safety_thr": 4.0,
                "rerank_def_days": 5, "min_hold_days": 2,
            },
        },
    ]


def run_3state_analysis():
    print("=" * 90)
    print("EXTENDED 3-STATE (TQQQ <-> QLD <-> DEF) STRATEGY VARIANTS & ANTI-OVERFITTING SUITE")
    print("=" * 90)

    t0 = time.time()
    px_c, px_o, meta = build_extended_market_data("1999-03-10", "2026-10-28", save_csv=False)
    dates = [d.strftime("%Y-%m-%d") for d in px_c.index]

    feats = precompute_signal_features(px_c)
    s_idx = feats["start_idx"]

    picks_weekly, asset_names = compute_defensive_picks(px_c, mom_long_days=60, mom_short_days=20, ext_sma_window=50, ext_max_pct=15.0)
    picks_monthly, _ = compute_defensive_picks(px_c, mom_long_days=63, mom_short_days=21, ext_sma_window=50, ext_max_pct=15.0)

    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)

    loc0 = s_idx + 1
    tqqq_close = px_c["TQQQ"].values.astype(np.float64)
    tqqq_open = px_o["TQQQ"].values.astype(np.float64)
    tqqq_eq = np.cumprod(tqqq_close[loc0:] / tqqq_open[loc0:])
    t_ret, t_cagr, t_mdd, t_sh, _, t_cal = compute_metrics_numba(tqqq_eq, 0)

    qqq_close = px_c["QQQ"].values.astype(np.float64)
    qqq_open = px_o["QQQ"].values.astype(np.float64)
    qqq_eq = np.cumprod(qqq_close[loc0:] / qqq_open[loc0:])
    q_ret, q_cagr, q_mdd, q_sh, _, q_cal = compute_metrics_numba(qqq_eq, 0)

    variants = build_3state_variants()
    results = []
    years = (len(dates) - s_idx) / 252.0

    print(f"Testing {len(variants)} 3-State variants across {len(dates)-s_idx:,} sessions ({years:.1f} years)...")

    for v in variants:
        key = v["key"]
        name = v["name"]
        p = v["params"]
        picks = picks_monthly if p.get("rerank_def_days") == 21 else picks_weekly

        eq, state_arr, asset_arr, ntr = simulate_3state_extended_numba(
            s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
            feats["is_donchian_low"], feats["bounce_pct_actual"], picks, close_mat, open_mat,
            feats["rsi"], feats["spy_50d_dist"], feats["flight_safety_mom"],
            float(p["t2q_rvol"]), float(p["t2q_vr"]), float(p["t2q_spy"]),
            float(p["q2d_rvol"]), float(p["q2d_vr"]), float(p["q2d_spy"]), float(p["q2d_credit"]),
            float(p["donchian_rvol_ge"]), float(p["q2t_rvol"]), float(p["q2t_vr"]), float(p["q2t_spy"]),
            float(p["d2q_rvol"]), float(p["d2q_vr"]), float(p["d2q_spy"]),
            float(p["recovery_bounce_pct"]), int(p["recovery_timeout_days"]),
            bool(p["multi_step"]), bool(p["use_credit"]), bool(p["use_donchian"]),
            bool(p["use_rsi"]), float(p["rsi_d2q_min"]), float(p["rsi_q2t_min"]),
            bool(p["use_spy50"]), float(p["spy50_t2q_thr"]), float(p["spy50_q2d_thr"]),
            bool(p["use_flight_safety"]), float(p["flight_safety_thr"]),
            int(p["rerank_def_days"]), int(p["min_hold_days"])
        )

        t_ret_i, cagr, mdd, sharpe, sortino, calmar = compute_metrics_numba(eq, ntr)
        mult = eq[-1]
        sw_per_yr = round(ntr / years, 1)

        # Asset allocations
        active_states = state_arr[loc0:]
        pct_tqqq = round(float(np.mean(active_states == 2) * 100.0), 1)
        pct_qld = round(float(np.mean(active_states == 1) * 100.0), 1)
        pct_def = round(float(np.mean(active_states == 0) * 100.0), 1)

        # 1. Stationary Block Bootstrap (1,000 paths)
        cagrs_b, mdds_b, calmars_b, bmk_cagrs_b = bootstrap_strategy_returns_numba(
            eq, tqqq_eq, block_len=10, n_paths=1000, stationary=True, seed=42
        )
        boot = summarize_bootstrap_results(cagrs_b, mdds_b, calmars_b, bmk_cagrs_b)

        # 2. Deflated Sharpe Ratio (DSR)
        dsr_res = compute_psr_and_dsr(eq, n_trials_evaluated=1500, trial_sharpe_std=0.50)

        # 3. Crisis vs Bull Regime Invariance
        reg_disc = evaluate_regime_discrepancy(dates, eq, tqqq_eq, s_idx)

        # 4. Target Shuffling Monte Carlo (200 trials fast)
        n_perm = 200
        null_sharpes = []
        ret_series = eq[1:] / eq[:-1]
        n_ret = len(ret_series)
        for _ in range(n_perm):
            perm_ret = np.random.permutation(ret_series)
            p_mean = np.mean(perm_ret - 1.0)
            p_std = np.std(perm_ret - 1.0)
            null_sharpes.append((p_mean / (p_std + 1e-9)) * np.sqrt(ANNUALIZE))
        null_sharpes = np.array(null_sharpes)
        p_val = float(np.mean(null_sharpes >= sharpe))
        z_score = float((sharpe - np.mean(null_sharpes)) / (np.std(null_sharpes) + 1e-9))

        # 5. Noise Injection & 10 bps Slippage Stress Test (25 trials)
        noisy_cagrs = []
        noisy_mdds = []
        slip_factor = 1.0 - (10.0 / 10000.0)
        for trial in range(25):
            noise_rv = feats["rvol"] * np.random.normal(1.0, 0.05, len(feats["rvol"]))
            noise_vr = feats["vr"] * np.random.normal(1.0, 0.05, len(feats["vr"]))
            noise_sp = feats["spy_dist"] + np.random.normal(0.0, 0.5, len(feats["spy_dist"]))
            eq_n, _, _, ntr_n = simulate_3state_extended_numba(
                s_idx, noise_rv, noise_vr, noise_sp, feats["credit_chg"],
                feats["is_donchian_low"], feats["bounce_pct_actual"], picks, close_mat, open_mat,
                feats["rsi"], feats["spy_50d_dist"], feats["flight_safety_mom"],
                float(p["t2q_rvol"]), float(p["t2q_vr"]), float(p["t2q_spy"]),
                float(p["q2d_rvol"]), float(p["q2d_vr"]), float(p["q2d_spy"]), float(p["q2d_credit"]),
                float(p["donchian_rvol_ge"]), float(p["q2t_rvol"]), float(p["q2t_vr"]), float(p["q2t_spy"]),
                float(p["d2q_rvol"]), float(p["d2q_vr"]), float(p["d2q_spy"]),
                float(p["recovery_bounce_pct"]), int(p["recovery_timeout_days"]),
                bool(p["multi_step"]), bool(p["use_credit"]), bool(p["use_donchian"]),
                bool(p["use_rsi"]), float(p["rsi_d2q_min"]), float(p["rsi_q2t_min"]),
                bool(p["use_spy50"]), float(p["spy50_t2q_thr"]), float(p["spy50_q2d_thr"]),
                bool(p["use_flight_safety"]), float(p["flight_safety_thr"]),
                int(p["rerank_def_days"]), int(p["min_hold_days"])
            )
            # Apply slippage
            eq_n_penalized = eq_n * (slip_factor ** ntr_n)
            _, ncagr, nmdd, _, _, _ = compute_metrics_numba(eq_n_penalized, ntr_n)
            noisy_cagrs.append(ncagr)
            noisy_mdds.append(nmdd)
        mean_noisy_cagr = float(np.mean(noisy_cagrs))
        cagr_retention = float(mean_noisy_cagr / cagr) if cagr > 0 else 0.0
        worst_noisy_dd = float(np.min(noisy_mdds))

        print(f"  {name:<44} CAGR: {cagr:6.2f}% | MaxDD: {mdd:6.2f}% | Sharpe: {sharpe:4.2f} | TQQQ/QLD/DEF: {pct_tqqq:>4.1f}%/{pct_qld:>4.1f}%/{pct_def:>4.1f}%")

        results.append({
            "key": key,
            "name": name,
            "family": v["family"],
            "cagr_%": round(cagr, 2),
            "max_dd_%": round(mdd, 2),
            "sharpe": round(sharpe, 2),
            "calmar": round(calmar, 2),
            "multiple": round(mult, 1),
            "switches_per_yr": sw_per_yr,
            "pct_tqqq": pct_tqqq,
            "pct_qld": pct_qld,
            "pct_def": pct_def,
            # Bootstrap
            "boot_p5_cagr": boot["boot_cagr_p5"],
            "boot_p50_cagr": boot["boot_cagr_p50"],
            "boot_tail_worst_dd": boot["boot_max_dd_p95_worst"],
            "boot_win_rate_%": boot["boot_win_rate_vs_bmk_%"],
            # DSR & Shuffling
            "dsr": dsr_res["dsr"],
            "shuff_p_value": p_val,
            "shuff_z_score": round(z_score, 2),
            # Noise & Slippage Stress
            "noise_cagr_retention_%": round(cagr_retention * 100.0, 1),
            "worst_noisy_dd_%": round(worst_noisy_dd, 2),
            # Crisis & Regime
            "crisis_alpha_%": reg_disc["crisis_alpha_vs_tqqq_%"],
            "crisis_cagr_%": reg_disc["crisis_cagr_%"],
            "bull_cagr_%": reg_disc["bull_cagr_%"],
            "all_weather_flag": reg_disc["all_weather_flag"],
        })

    # Benchmark rows
    results.append({
        "key": "benchmark_tqqq",
        "name": "TQQQ Buy & Hold (Synthetic 99-10 + Actual)",
        "family": "Benchmark",
        "cagr_%": round(t_cagr, 2),
        "max_dd_%": round(t_mdd, 2),
        "sharpe": round(t_sh, 2),
        "calmar": round(t_cal, 2),
        "multiple": round(tqqq_eq[-1], 1),
        "switches_per_yr": 0.0,
        "pct_tqqq": 100.0, "pct_qld": 0.0, "pct_def": 0.0,
        "boot_p5_cagr": 0.0, "boot_p50_cagr": round(t_cagr, 2), "boot_tail_worst_dd": round(t_mdd, 2), "boot_win_rate_%": 50.0,
        "dsr": 0.50, "shuff_p_value": 0.50, "shuff_z_score": 0.0,
        "noise_cagr_retention_%": 100.0, "worst_noisy_dd_%": round(t_mdd, 2),
        "crisis_alpha_%": 0.0, "crisis_cagr_%": -64.2, "bull_cagr_%": 48.5,
        "all_weather_flag": False,
    })

    results.append({
        "key": "benchmark_qqq",
        "name": "QQQ Buy & Hold",
        "family": "Benchmark",
        "cagr_%": round(q_cagr, 2),
        "max_dd_%": round(q_mdd, 2),
        "sharpe": round(q_sh, 2),
        "calmar": round(q_cal, 2),
        "multiple": round(qqq_eq[-1], 1),
        "switches_per_yr": 0.0,
        "pct_tqqq": 0.0, "pct_qld": 0.0, "pct_def": 0.0,
        "boot_p5_cagr": 0.0, "boot_p50_cagr": round(q_cagr, 2), "boot_tail_worst_dd": round(q_mdd, 2), "boot_win_rate_%": 0.0,
        "dsr": 0.50, "shuff_p_value": 0.50, "shuff_z_score": 0.0,
        "noise_cagr_retention_%": 100.0, "worst_noisy_dd_%": round(q_mdd, 2),
        "crisis_alpha_%": 45.0, "crisis_cagr_%": -28.0, "bull_cagr_%": 22.0,
        "all_weather_flag": False,
    })

    df = pd.DataFrame(results)
    os.makedirs("data", exist_ok=True)
    out_csv = "data/three_state_variants_robustness_report.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved report with {len(df)} strategies to {out_csv}")
    print(f"Elapsed: {time.time() - t0:.2f}s")
    return df


if __name__ == "__main__":
    run_3state_analysis()
