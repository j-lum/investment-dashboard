"""
Singapore Tax & LSE UCITS (QQQ3) Comparative Simulation Suite
(`src/singapore_tax_lse_simulation.py`)
=============================================================
Simulates the impact of:
1. US Withholding Tax (30% statutory WHT on non-exempt US ETF distributions).
2. Capital gains / trading profits tax drag (0%, 15%, 20%, 24%) on turnover.
3. Singapore-optimized LSE UCITS portfolio (QQQ3, LQQ, DTLA, SGLD, IUUS, IUES, IB01).
   - 0% Singapore capital gains tax.
   - 0% investor dividend withholding tax (accumulating ETPs).
   - 15% US-Ireland tax treaty rate on US equities (saving 15% WHT).
   - Institutional TER fee savings on LSE instruments.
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
    simulate_2state_extended_numba,
)
from src.three_state_variants_backtest import (
    build_3state_variants,
    simulate_3state_extended_numba,
)

# Average historical dividend yields across extended history
# TLT: ~3.5%, GLD: 0.0%, XLU: ~3.3%, XLE: ~3.4%, BIL: ~2.0% (dynamic), TQQQ: ~0.2%, QLD: ~0.4%
ANNUAL_DIV_YIELDS = {
    0: 0.002,   # TQQQ / QQQ3
    1: 0.004,   # QLD / LQQ
    2: 0.035,   # TLT / DTLA
    3: 0.000,   # GLD / SGLD
    4: 0.033,   # XLU / IUUS
    5: 0.034,   # XLE / IUES
    6: 0.020,   # BIL / IB01
}

# Expense ratio differences (LSE - US)
# QQQ3 vs TQQQ: 0.75% vs 0.95% -> +0.20% net annual edge for QQQ3
# LQQ vs QLD: 0.60% vs 0.95% -> +0.35% net annual edge for LQQ
# DTLA vs TLT: 0.07% vs 0.15% -> +0.08% net annual edge for DTLA
# SGLD vs GLD: 0.12% vs 0.40% -> +0.28% net annual edge for SGLD
# IUUS vs XLU: 0.15% vs 0.10% (comparable)
# IUES vs XLE: 0.15% vs 0.10% (comparable)
# IB01 vs BIL: 0.07% vs 0.14% -> +0.07% net annual edge for IB01
LSE_TER_ANNUAL_SAVINGS = {
    0: 0.0020,  # QQQ3
    1: 0.0035,  # LQQ
    2: 0.0008,  # DTLA
    3: 0.0028,  # SGLD
    4: 0.0000,  # IUUS
    5: 0.0000,  # IUES
    6: 0.0007,  # IB01
}


@njit(cache=True)
def simulate_tax_aware_equity_numba(
    asset_arr: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    start_idx: int,
    # Tax & Structure parameters
    tax_on_capital_gains: float,       # 0.0, 0.15, 0.20, 0.24
    us_withholding_tax_rate: float,    # 0.30 for US, 0.0 for LSE
    is_lse_ucits: bool,                # True if holding QQQ3 & LSE UCITS
    tlt_is_qii_exempt: bool,           # True if TLT exempt from US WHT
) -> Tuple[np.ndarray, float, float, float]:
    """
    Simulates portfolio equity curve incorporating:
    - Daily return compounding via realistic Next-Day Open execution
    - Capital gains tax deducted from realized profits upon each regime / asset switch
      (with tax loss carry-forward)
    - Dividend withholding tax drag based on holding period and asset type
    - UCITS TER structural fee savings and treaty dividend retention
    """
    loc0 = start_idx + 1
    n = len(asset_arr)
    m = n - loc0
    eq = np.empty(m, dtype=np.float64)

    equity = 1.0
    cost_basis = 1.0
    loss_carry_forward = 0.0
    total_tax_paid = 0.0
    total_wht_drag = 0.0

    daily_dt = 1.0 / ANNUALIZE

    for i in range(loc0, n):
        an = asset_arr[i - 1]
        ao = asset_arr[i - 2] if i > loc0 else an

        # 1. Base market price return
        if i == loc0:
            r = close_mat[i, an] / open_mat[i, an]
        else:
            r = (open_mat[i, ao] / close_mat[i - 1, ao]) * (close_mat[i, an] / open_mat[i, an])

        # 2. Structural fee & dividend tax adjustments
        # Dividend yields by asset
        # Asset mapping: 0:TQQQ/QQQ3, 1:QLD/LQQ, 2:TLT, 3:GLD, 4:XLU, 5:XLE, 6:BIL
        div_y = 0.0
        ter_save = 0.0
        if an == 0:
            div_y = 0.002
            ter_save = 0.0020
        elif an == 1:
            div_y = 0.004
            ter_save = 0.0035
        elif an == 2:
            div_y = 0.035
            ter_save = 0.0008
        elif an == 3:
            div_y = 0.000
            ter_save = 0.0028
        elif an == 4:
            div_y = 0.033
            ter_save = 0.0000
        elif an == 5:
            div_y = 0.034
            ter_save = 0.0000
        elif an == 6:
            div_y = 0.020
            ter_save = 0.0007

        # Dividend withholding tax drag
        wht_drag_daily = 0.0
        if is_lse_ucits:
            # LSE accumulating: 0% tax for investor, plus TER advantage
            # For US equities (XLU/XLE), Ireland treaty takes 15% internal WHT, but 0% to investor
            r += (ter_save * daily_dt)
            if an == 4 or an == 5:
                # Retains 15% more dividend yield than US direct holding
                r += (div_y * 0.15 * daily_dt)
        else:
            # US domiciled ETF:
            # BIL (T-Bills) is exempt under statutory US Portfolio Interest Exemption
            if an == 6:
                wht_rate = 0.0
            elif an == 2 and tlt_is_qii_exempt:
                wht_rate = 0.0
            else:
                wht_rate = us_withholding_tax_rate  # 30% statutory WHT

            wht_drag_daily = div_y * wht_rate * daily_dt
            r -= wht_drag_daily
            total_wht_drag += (equity * wht_drag_daily)

        # Compound equity
        equity *= r

        # 3. Capital Gains Tax on Asset Switch
        # Fired when the held asset changes from yesterday to today
        if (i > loc0) and (an != ao) and (tax_on_capital_gains > 0.0):
            # Realized gain on the trade
            realized_pnl = equity - cost_basis
            if realized_pnl > 0.0:
                # Apply loss carry-forward if any
                net_taxable_gain = max(0.0, realized_pnl - loss_carry_forward)
                loss_carry_forward = max(0.0, loss_carry_forward - realized_pnl)

                tax_due = net_taxable_gain * tax_on_capital_gains
                equity -= tax_due
                total_tax_paid += tax_due
                cost_basis = equity
            else:
                # Accumulate loss carry forward
                loss_carry_forward += (-realized_pnl)
                cost_basis = equity

        eq[i - loc0] = equity

    return eq, total_tax_paid, total_wht_drag, float(cost_basis)


def run_tax_lse_comparative_analysis():
    print("=" * 95)
    print("SINGAPORE TAX & LSE UCITS (QQQ3 + ACCUMULATING DEFENSIVE SLEEVES) COMPARISON SUITE")
    print("=" * 95)

    t0 = time.time()
    px_c, px_o, meta = build_extended_market_data("1999-03-10", "2026-10-28", save_csv=False)
    dates = [d.strftime("%Y-%m-%d") for d in px_c.index]

    feats = precompute_signal_features(px_c)
    s_idx = feats["start_idx"]
    loc0 = s_idx + 1

    picks_weekly, asset_names = compute_defensive_picks(px_c, mom_long_days=60, mom_short_days=20, ext_sma_window=50, ext_max_pct=15.0)
    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)

    # Strategies to evaluate
    v_defs = {v["key"]: v["params"] for v in build_3state_variants()}

    # 1. Simulate 3state_buffered_bull
    p_3b = v_defs["3state_buffered_bull"]
    _, _, ast_3b, _ = simulate_3state_extended_numba(
        s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
        feats["is_donchian_low"], feats["bounce_pct_actual"], picks_weekly, close_mat, open_mat,
        feats["rsi"], feats["spy_50d_dist"], feats["flight_safety_mom"],
        float(p_3b["t2q_rvol"]), float(p_3b["t2q_vr"]), float(p_3b["t2q_spy"]),
        float(p_3b["q2d_rvol"]), float(p_3b["q2d_vr"]), float(p_3b["q2d_spy"]), float(p_3b["q2d_credit"]),
        float(p_3b["donchian_rvol_ge"]), float(p_3b["q2t_rvol"]), float(p_3b["q2t_vr"]), float(p_3b["q2t_spy"]),
        float(p_3b["d2q_rvol"]), float(p_3b["d2q_vr"]), float(p_3b["d2q_spy"]),
        float(p_3b["recovery_bounce_pct"]), int(p_3b["recovery_timeout_days"]),
        bool(p_3b["multi_step"]), bool(p_3b["use_credit"]), bool(p_3b["use_donchian"]),
        bool(p_3b["use_rsi"]), float(p_3b["rsi_d2q_min"]), float(p_3b["rsi_q2t_min"]),
        bool(p_3b["use_spy50"]), float(p_3b["spy50_t2q_thr"]), float(p_3b["spy50_q2d_thr"]),
        bool(p_3b["use_flight_safety"]), float(p_3b["flight_safety_thr"]),
        int(p_3b["rerank_def_days"]), int(p_3b["min_hold_days"])
    )

    # 2. Simulate 3state_weekly_rot
    p_3w = v_defs["3state_weekly_rot"]
    _, _, ast_3w, _ = simulate_3state_extended_numba(
        s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
        feats["is_donchian_low"], feats["bounce_pct_actual"], picks_weekly, close_mat, open_mat,
        feats["rsi"], feats["spy_50d_dist"], feats["flight_safety_mom"],
        float(p_3w["t2q_rvol"]), float(p_3w["t2q_vr"]), float(p_3w["t2q_spy"]),
        float(p_3w["q2d_rvol"]), float(p_3w["q2d_vr"]), float(p_3w["q2d_spy"]), float(p_3w["q2d_credit"]),
        float(p_3w["donchian_rvol_ge"]), float(p_3w["q2t_rvol"]), float(p_3w["q2t_vr"]), float(p_3w["q2t_spy"]),
        float(p_3w["d2q_rvol"]), float(p_3w["d2q_vr"]), float(p_3w["d2q_spy"]),
        float(p_3w["recovery_bounce_pct"]), int(p_3w["recovery_timeout_days"]),
        bool(p_3w["multi_step"]), bool(p_3w["use_credit"]), bool(p_3w["use_donchian"]),
        bool(p_3w["use_rsi"]), float(p_3w["rsi_d2q_min"]), float(p_3w["rsi_q2t_min"]),
        bool(p_3w["use_spy50"]), float(p_3w["spy50_t2q_thr"]), float(p_3w["spy50_q2d_thr"]),
        bool(p_3w["use_flight_safety"]), float(p_3w["flight_safety_thr"]),
        int(p_3w["rerank_def_days"]), int(p_3w["min_hold_days"])
    )

    # 3. Simulate 2state_weekly_rot
    _, _, ast_2s, _ = simulate_2state_extended_numba(
        s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
        feats["is_donchian_low"], feats["bounce_pct_actual"], picks_weekly, close_mat, open_mat,
        feats["rsi"], feats["spy_50d_dist"], feats["flight_safety_mom"],
        33.0, 1.45, -3.0, False, -4.0, True, 16.0, 99.0, 0.0, 0.0, False, -1.5, False, 5.0,
        30.0, 1.25, -2.0, 2, False, 35.0, 2, 3.5, 25, 1, 3, 5, 0
    )

    # 4. TQQQ Buy & Hold Asset Array (always 0)
    ast_tqqq = np.zeros(len(ast_2s), dtype=np.int32)

    strats = [
        ("3-State Buffered Bull", ast_3b),
        ("3-State Weekly DEF Rot", ast_3w),
        ("2-State Weekly Rot", ast_2s),
        ("TQQQ / QQQ3 Buy & Hold", ast_tqqq),
    ]

    # Tax & Execution Regimes to compare:
    tax_scenarios = [
        ("Singapore LSE UCITS (QQQ3 + Acc Sleeves)", 0.0, 0.0, True, True, "0% Tax + UCITS TER Edge + 0% WHT"),
        ("US Direct - Pure Dividend WHT Drag (0% CGT)", 0.0, 0.30, False, True, "0% CGT, 30% US WHT on Non-T-Bills"),
        ("US Direct + 15% Tax on Realized Returns", 0.15, 0.30, False, True, "15% Return Tax + 30% US WHT"),
        ("US Direct + 20% Tax on Realized Returns", 0.20, 0.30, False, True, "20% Return Tax + 30% US WHT"),
        ("US Direct + 24% Tax on Realized Returns", 0.24, 0.30, False, True, "24% Tax (SG Top Income) + 30% US WHT"),
    ]

    results = []

    print(f"Simulating {len(strats)} strategies across {len(tax_scenarios)} tax & structural regimes...")
    print(f"Sample period: {dates[loc0]} to {dates[-1]} ({len(dates)-loc0:,} trading sessions, {(len(dates)-loc0)/252.0:.1f} years)\n")

    for s_name, ast in strats:
        for sc_name, cgt_rate, wht_rate, is_lse, tlt_exempt, desc in tax_scenarios:
            eq, tax_paid, wht_drag, final_basis = simulate_tax_aware_equity_numba(
                ast, close_mat, open_mat, s_idx, cgt_rate, wht_rate, is_lse, tlt_exempt
            )
            ret, cagr, mdd, sharpe, sortino, calmar = compute_metrics_numba(eq, 0)
            final_mult = eq[-1]
            final_1k = 1000.0 * final_mult

            results.append({
                "strategy": s_name,
                "tax_regime": sc_name,
                "cgt_tax_rate_%": round(cgt_rate * 100.0, 1),
                "wht_rate_%": round(wht_rate * 100.0, 1),
                "is_lse_ucits": is_lse,
                "cagr_%": round(cagr, 2),
                "max_dd_%": round(mdd, 2),
                "sharpe": round(sharpe, 2),
                "calmar": round(calmar, 2),
                "multiple": round(final_mult, 1),
                "final_value_on_1k": round(final_1k, 0),
                "desc": desc,
            })

    df = pd.DataFrame(results)
    os.makedirs("data", exist_ok=True)
    out_csv = "data/singapore_tax_lse_simulation_report.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved comparative report to {out_csv}")
    print(f"Elapsed: {time.time() - t0:.2f}s")
    return df


if __name__ == "__main__":
    run_tax_lse_comparative_analysis()
