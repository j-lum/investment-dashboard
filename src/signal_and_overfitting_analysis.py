"""
Comprehensive Signal & Overfitting Analysis Suite (`src/signal_and_overfitting_analysis.py`)
============================================================================================
Tests new market signals and evaluates existing and new permutations of the 2-State
regime-switching strategy against the expanded anti-overfitting battery across the
full 27.6-year extended history (1999–2026, 6,685 tradeable sessions).

New Signals Evaluated:
1. RSI-14 on QQQ: Momentum exhaustion and capitulation bounce re-entry filter.
2. SPY 50-day SMA Distance & 50d/200d Cross: Intermediate trend breakdown trigger.
3. Flight-to-Safety Macro Momentum (TLT / SPY 10-day ratio change): Liquidity crisis detection.
4. MACD Histogram: Momentum acceleration and reversal filter.

Expanded Anti-Overfitting Battery:
1. Stationary Block Bootstrap (Politis & Romano 1994, 1000 paths, L=10).
2. Combinatorial Purged Cross-Validation (CPCV) & PBO (Bailey & Lopez de Prado 2014).
3. Parameter Stability Stencil (Cliff vs Plateau ratio).
4. Deflated Sharpe Ratio (DSR) & Probabilistic Sharpe Ratio (PSR).
5. Target Shuffling / Monte Carlo Permutation Test (Aronson 2006, 500 trials).
6. Signal Noise Injection & 10 bps Slippage Stress Test (50 trials).
7. Crisis vs Secular Bull Regime Discrepancy & Invariance Index.
"""

import argparse
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.overfitting_guards import (
    bootstrap_strategy_returns_numba,
    compute_psr_and_dsr,
    evaluate_parameter_stability,
    evaluate_regime_discrepancy,
    noise_injection_stress_test,
    run_cpcv_and_pbo,
    summarize_bootstrap_results,
    target_shuffling_permutation_test,
)
from src.synthetic_generator import build_extended_market_data
from src.tqqq_def_2step_backtest import (
    ANNUALIZE,
    compute_defensive_picks,
    compute_full_risk_telemetry,
    compute_metrics_numba,
    download_market_data,
    precompute_signal_features,
    simulate_2state_extended_numba,
    simulate_2state_numba,
)


def load_extended_dataset() -> Tuple[pd.DataFrame, pd.DataFrame, List[str], str, int]:
    """Load or build the complete 27.6-year extended dataset."""
    px_c, px_o = download_market_data(use_extended=True)
    dates = [d.strftime("%Y-%m-%d") for d in px_c.index]
    cutoff_date = "2010-02-11"
    cutoff_idx = dates.index(cutoff_date) if cutoff_date in dates else 2482
    return px_c, px_o, dates, cutoff_date, cutoff_idx


def build_candidate_permutations() -> List[Dict[str, Any]]:
    """Define key strategy permutations spanning baseline and new signal gates."""
    return [
        {
            "key": "2state_low_dd",
            "name": "2-State Low-DD Pure Block",
            "family": "Baseline Pure Block",
            "params": {
                "exit_rvol": 24.0, "exit_vr": 1.35, "exit_spy": -2.5,
                "use_credit_exit": False, "exit_credit": -4.0,
                "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
                "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
                "entry_rvol": 22.0, "entry_vr": 1.30, "entry_spy": -2.5,
                "entry_logic_mode": 2, "donchian_rec_mode": 2,
                "recovery_bounce_pct": 4.0, "recovery_timeout_days": 25,
                "min_hold_tqqq": 2, "min_hold_def": 3, "rerank_def_days": 0,
                "use_rsi_entry": False, "entry_rsi_min": 35.0,
                "use_spy50_exit": False, "exit_spy50": -1.5,
                "use_flight_safety_exit": False, "exit_flight_safety": 5.0,
                "def_sleeve": "63_21",
            },
        },
        {
            "key": "2state_max_ret",
            "name": "2-State Max-Return Pure Block",
            "family": "Baseline Pure Block",
            "params": {
                "exit_rvol": 25.0, "exit_vr": 1.45, "exit_spy": -3.0,
                "use_credit_exit": False, "exit_credit": -4.0,
                "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
                "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
                "entry_rvol": 22.0, "entry_vr": 1.30, "entry_spy": -3.0,
                "entry_logic_mode": 2, "donchian_rec_mode": 2,
                "recovery_bounce_pct": 4.0, "recovery_timeout_days": 25,
                "min_hold_tqqq": 2, "min_hold_def": 3, "rerank_def_days": 0,
                "use_rsi_entry": False, "entry_rsi_min": 35.0,
                "use_spy50_exit": False, "exit_spy50": -1.5,
                "use_flight_safety_exit": False, "exit_flight_safety": 5.0,
                "def_sleeve": "63_21",
            },
        },
        {
            "key": "2state_weekly_rot",
            "name": "2-State Weekly DEF Rotation",
            "family": "Baseline Active Sleeve",
            "params": {
                "exit_rvol": 36.0, "exit_vr": 1.45, "exit_spy": -3.5,
                "use_credit_exit": False, "exit_credit": -4.0,
                "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
                "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
                "entry_rvol": 24.0, "entry_vr": 1.25, "entry_spy": -1.0,
                "entry_logic_mode": 0, "donchian_rec_mode": 2,
                "recovery_bounce_pct": 3.0, "recovery_timeout_days": 25,
                "min_hold_tqqq": 1, "min_hold_def": 4, "rerank_def_days": 5,
                "use_rsi_entry": False, "entry_rsi_min": 35.0,
                "use_spy50_exit": False, "exit_spy50": -1.5,
                "use_flight_safety_exit": False, "exit_flight_safety": 5.0,
                "def_sleeve": "60_20",
            },
        },
        {
            "key": "2state_bull_buf_weekly",
            "name": "2-State Bull-Buffered Weekly Rotation",
            "family": "Discovered Champion",
            "params": {
                "exit_rvol": 33.0, "exit_vr": 1.40, "exit_spy": -2.5,
                "use_credit_exit": False, "exit_credit": -4.0,
                "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
                "bull_spy_thr": 4.0, "bull_rvol_buf": 6.0, "bull_vr_buf": 0.0,
                "entry_rvol": 22.0, "entry_vr": 1.30, "entry_spy": -2.5,
                "entry_logic_mode": 0, "donchian_rec_mode": 2,
                "recovery_bounce_pct": 3.0, "recovery_timeout_days": 25,
                "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 5,
                "use_rsi_entry": False, "entry_rsi_min": 35.0,
                "use_spy50_exit": False, "exit_spy50": -1.5,
                "use_flight_safety_exit": False, "exit_flight_safety": 5.0,
                "def_sleeve": "60_20",
            },
        },
        {
            "key": "2state_monthly_rot",
            "name": "2-State Monthly DEF Rotation",
            "family": "Baseline Active Sleeve",
            "params": {
                "exit_rvol": 33.0, "exit_vr": 1.45, "exit_spy": -3.0,
                "use_credit_exit": False, "exit_credit": -4.0,
                "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
                "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
                "entry_rvol": 32.0, "entry_vr": 1.25, "entry_spy": -2.0,
                "entry_logic_mode": 2, "donchian_rec_mode": 2,
                "recovery_bounce_pct": 4.0, "recovery_timeout_days": 25,
                "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 21,
                "use_rsi_entry": False, "entry_rsi_min": 35.0,
                "use_spy50_exit": False, "exit_spy50": -1.5,
                "use_flight_safety_exit": False, "exit_flight_safety": 5.0,
                "def_sleeve": "63_21",
            },
        },
        {
            "key": "2state_rsi_filtered",
            "name": "2-State + RSI-14 Recovery Filter",
            "family": "New Signal Permutation",
            "params": {
                "exit_rvol": 32.0, "exit_vr": 1.40, "exit_spy": -3.0,
                "use_credit_exit": False, "exit_credit": -4.0,
                "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
                "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
                "entry_rvol": 28.0, "entry_vr": 1.25, "entry_spy": -2.0,
                "entry_logic_mode": 2, "donchian_rec_mode": 2,
                "recovery_bounce_pct": 3.5, "recovery_timeout_days": 25,
                "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 21,
                "use_rsi_entry": True, "entry_rsi_min": 36.0,
                "use_spy50_exit": False, "exit_spy50": -1.5,
                "use_flight_safety_exit": False, "exit_flight_safety": 5.0,
                "def_sleeve": "63_21",
            },
        },
        {
            "key": "2state_dual_trend",
            "name": "2-State + Dual Trend (SPY 50d/200d)",
            "family": "New Signal Permutation",
            "params": {
                "exit_rvol": 34.0, "exit_vr": 1.45, "exit_spy": -3.0,
                "use_credit_exit": False, "exit_credit": -4.0,
                "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
                "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
                "entry_rvol": 30.0, "entry_vr": 1.25, "entry_spy": -2.0,
                "entry_logic_mode": 2, "donchian_rec_mode": 2,
                "recovery_bounce_pct": 4.0, "recovery_timeout_days": 25,
                "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 21,
                "use_rsi_entry": False, "entry_rsi_min": 35.0,
                "use_spy50_exit": True, "exit_spy50": -2.0,
                "use_flight_safety_exit": False, "exit_flight_safety": 5.0,
                "def_sleeve": "63_21",
            },
        },
        {
            "key": "2state_macro_flight",
            "name": "2-State + Flight-to-Safety Macro",
            "family": "New Signal Permutation",
            "params": {
                "exit_rvol": 34.0, "exit_vr": 1.45, "exit_spy": -3.0,
                "use_credit_exit": False, "exit_credit": -4.0,
                "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
                "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
                "entry_rvol": 30.0, "entry_vr": 1.25, "entry_spy": -2.0,
                "entry_logic_mode": 2, "donchian_rec_mode": 2,
                "recovery_bounce_pct": 4.0, "recovery_timeout_days": 25,
                "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 21,
                "use_rsi_entry": False, "entry_rsi_min": 35.0,
                "use_spy50_exit": False, "exit_spy50": -1.5,
                "use_flight_safety_exit": True, "exit_flight_safety": 4.5,
                "def_sleeve": "63_21",
            },
        },
        {
            "key": "2state_all_weather_multi",
            "name": "2-State Multi-Signal All-Weather",
            "family": "Combined Multi-Signal",
            "params": {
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
            },
        },
    ]


def run_full_analysis():
    print("=" * 88)
    print("EXTENDED (1999-2026) SIGNAL TESTING & ANTI-OVERFITTING VALIDATION SUITE")
    print("=" * 88)

    t0 = time.time()
    px_c, px_o, dates, cutoff_date, cutoff_idx = load_extended_dataset()
    print(f"Loaded {len(px_c):,} sessions from {dates[0]} to {dates[-1]}")
    print(f"Synthetic cutoff date: {cutoff_date} (Index {cutoff_idx:,} | {len(px_c) - cutoff_idx:,} actual sessions)\n")

    # Precompute features
    print("[1/5] Precomputing existing and new signal features...")
    feats_40 = precompute_signal_features(px_c, donchian_window=40)
    feats = precompute_signal_features(px_c, donchian_window=50)
    s_idx = int(feats_40["start_idx"])
    print(f"Signal features ready. Start index: {s_idx} ({dates[s_idx]}) | Evaluation length: {len(dates) - s_idx - 1:,} sessions")

    # Defensive sleeves
    print("[2/5] Precomputing defensive sleeve selections...")
    picks_63_21, asset_names = compute_defensive_picks(px_c, mom_long_days=63, mom_short_days=21, ext_sma_window=50, ext_max_pct=15.0)
    picks_60_20, _ = compute_defensive_picks(px_c, mom_long_days=60, mom_short_days=20, ext_sma_window=50, ext_max_pct=20.0)

    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)

    # Benchmarks
    loc0 = s_idx + 1
    tqqq_close = px_c["TQQQ"].values.astype(np.float64)
    tqqq_open = px_o["TQQQ"].values.astype(np.float64)
    tqqq_eq = tqqq_close[loc0:] / tqqq_open[loc0]
    t_ret, t_cagr, t_mdd, t_sh, _, t_cal = compute_metrics_numba(tqqq_eq, 0)

    qqq_close = px_c["QQQ"].values.astype(np.float64)
    qqq_open = px_o["QQQ"].values.astype(np.float64)
    qqq_eq = qqq_close[loc0:] / qqq_open[loc0]
    q_ret, q_cagr, q_mdd, q_sh, _, q_cal = compute_metrics_numba(qqq_eq, 0)

    cash_tk = "SGOV" if "SGOV" in px_c.columns else "BIL"
    sgov_eq = px_c[cash_tk].values[loc0:] / px_o[cash_tk].values[loc0]

    print(f"Benchmarks over sample: TQQQ CAGR={t_cagr:.2f}% (MaxDD={t_mdd:.2f}%) | QQQ CAGR={q_cagr:.2f}% (MaxDD={q_mdd:.2f}%)\n")

    # Candidates
    candidates = build_candidate_permutations()
    print(f"[3/5] Simulating {len(candidates)} strategy permutations across 1999-2026...")

    results = []

    for cand in candidates:
        key = cand["key"]
        name = cand["name"]
        params = cand["params"]
        picks = picks_60_20 if params.get("def_sleeve") == "60_20" else picks_63_21

        eq, st, ast, ntr = simulate_2state_extended_numba(
            s_idx,
            feats["rvol"],
            feats["vr"],
            feats["spy_dist"],
            feats["credit_chg"],
            feats["is_donchian_low"],
            feats["bounce_pct_actual"],
            picks,
            close_mat,
            open_mat,
            feats["rsi"],
            feats["spy_50d_dist"],
            feats["flight_safety_mom"],
            float(params["exit_rvol"]),
            float(params["exit_vr"]),
            float(params["exit_spy"]),
            bool(params.get("use_credit_exit", False)),
            float(params.get("exit_credit", -4.0)),
            bool(params.get("use_donchian_exit", True)),
            float(params.get("donchian_rvol_ge", 16.0)),
            float(params.get("bull_spy_thr", 99.0)),
            float(params.get("bull_rvol_buf", 0.0)),
            float(params.get("bull_vr_buf", 0.0)),
            bool(params.get("use_spy50_exit", False)),
            float(params.get("exit_spy50", -1.5)),
            bool(params.get("use_flight_safety_exit", False)),
            float(params.get("exit_flight_safety", 5.0)),
            float(params["entry_rvol"]),
            float(params["entry_vr"]),
            float(params["entry_spy"]),
            int(params.get("entry_logic_mode", 2)),
            bool(params.get("use_rsi_entry", False)),
            float(params.get("entry_rsi_min", 35.0)),
            int(params.get("donchian_rec_mode", 2)),
            float(params.get("recovery_bounce_pct", 4.0)),
            int(params.get("recovery_timeout_days", 25)),
            int(params.get("min_hold_tqqq", 2)),
            int(params.get("min_hold_def", 3)),
            int(params.get("rerank_def_days", 0)),
            0,
        )

        t_ret, cagr, mdd, sharpe, sortino, calmar = compute_metrics_numba(eq, ntr)
        multiple = eq[-1]
        final_1k = 1000.0 * multiple
        t_per_yr = round(ntr / ((len(dates) - s_idx) / 252.0), 1)

        print(f"  -> {name:<36} CAGR: {cagr:6.2f}% | MaxDD: {mdd:6.2f}% | Sharpe: {sharpe:4.2f} | Multiple: {multiple:8.0f}x")

        # Run Anti-Overfitting battery
        # 1. Stationary Block Bootstrap (1,000 paths)
        cagrs_b, mdds_b, calmars_b, bmk_cagrs_b = bootstrap_strategy_returns_numba(
            eq, tqqq_eq, block_len=10, n_paths=1000, stationary=True, seed=42
        )
        boot = summarize_bootstrap_results(cagrs_b, mdds_b, calmars_b, bmk_cagrs_b)

        # 2. Parameter Stability Stencil
        stab = evaluate_parameter_stability(feats, picks, close_mat, open_mat, params)

        # 3. DSR (Bailey & Lopez de Prado 2014) across 1500 trials
        dsr_res = compute_psr_and_dsr(eq, n_trials_evaluated=1500, trial_sharpe_std=0.50)

        # 4. Target Shuffling / Monte Carlo Permutation Test (500 paths)
        shuff = target_shuffling_permutation_test(feats, picks, close_mat, open_mat, params, n_permutations=500, seed=42)

        # 5. Noise Injection & 10 bps Slippage Stress Test (50 runs)
        noise = noise_injection_stress_test(feats, picks, close_mat, open_mat, params, signal_noise_pct=0.05, slippage_bps=10.0, n_runs=50, seed=42)

        # 6. Crisis vs Bull Regime Invariance
        reg_disc = evaluate_regime_discrepancy(dates, eq, tqqq_eq, s_idx)

        # 7. Burke, Martin (UPI), Top-N Day, Best/Worst Year, TUW, Rolling 12M, DEF-Only CAGR & Whipsaw Drag
        m_eq = len(eq)
        reg_seq = ["TQQQ" if int(st[loc0 + j - 1]) == 1 else "DEF" for j in range(m_eq)]
        ast_seq = [asset_names[int(ast[loc0 + j - 1])] for j in range(m_eq)]
        ext_r = compute_full_risk_telemetry(
            eq, dates[loc0:], top_n=10, regimes=reg_seq, assets=ast_seq, sgov_eq=sgov_eq
        )

        results.append({
            "key": key,
            "name": name,
            "family": cand["family"],
            "total_return_%": round(t_ret, 2),
            "multiple": round(multiple, 1),
            "cagr_%": round(cagr, 2),
            "max_dd_%": round(mdd, 2),
            "sharpe": round(sharpe, 2),
            "calmar": round(calmar, 2),
            "burke": ext_r["burke"],
            "martin": ext_r["martin"],
            "ulcer_index_%": ext_r["ulcer_index_pct"],
            "cagr_ex_top10_%": ext_r["cagr_ex_top10_pct"],
            "cagr_ex_best_yr_%": ext_r["cagr_ex_best_year_pct"],
            "best_year": ext_r["best_year"],
            "worst_year": ext_r["worst_year"],
            "worst_year_ret_%": ext_r["worst_year_ret_pct"],
            "max_tuw_days": ext_r["max_tuw_days"],
            "pos_roll_12m_%": ext_r["pos_roll_12m_pct"],
            "def_only_cagr_%": ext_r["def_only_cagr_pct"],
            "def_vs_sgov_%": ext_r["def_vs_sgov_pct"],
            "whipsaw_drag_%/yr": ext_r["whipsaw_drag_ppy"],
            "whipsaw_rate_%": ext_r["whipsaw_rate_pct"],
            "switches_per_yr": t_per_yr,
            # Bootstrap
            "boot_p5_cagr": boot["boot_cagr_p5"],
            "boot_p50_cagr": boot["boot_cagr_p50"],
            "boot_tail_worst_dd": boot["boot_max_dd_p95_worst"],
            "boot_win_rate_%": boot["boot_win_rate_vs_bmk_%"],
            # Stability & DSR
            "stability_ratio": stab["stability_ratio"],
            "cliff_flag": stab["param_cliff_flag"],
            "dsr": dsr_res["dsr"],
            # Target Shuffling
            "shuff_p_value": shuff["p_value_sharpe"],
            "shuff_z_score": shuff["z_score"],
            "shuff_pass": shuff["target_shuffling_pass"],
            # Noise & Slippage Stress
            "noise_cagr_retention": noise["cagr_retention_ratio"],
            "worst_noisy_dd": noise["worst_noisy_mdd"],
            "noise_fragility_flag": noise["noise_fragility_flag"],
            # Regime Discrepancy
            "crisis_cagr": reg_disc["crisis_cagr_%"],
            "crisis_sharpe": reg_disc["crisis_sharpe"],
            "crisis_alpha": reg_disc["crisis_alpha_vs_tqqq_%"],
            "bull_cagr": reg_disc["bull_cagr_%"],
            "bull_sharpe": reg_disc["bull_sharpe"],
            "regime_discrepancy_ratio": reg_disc["discrepancy_ratio"],
            "all_weather_flag": reg_disc["all_weather_flag"],
            "eq": eq,
        })

    # CPCV and PBO across candidates
    print("[4/5] Running CPCV & Probability of Backtest Overfitting (PBO)...")
    cand_configs = [c["params"] for c in candidates]
    cpcv_res = run_cpcv_and_pbo(feats, picks_63_21, close_mat, open_mat, cand_configs, n_blocks=6, purge_days=5)
    print(f"CPCV Results across {cpcv_res['n_partitions_tested']} combinatorial partitions:")
    print(f"  PBO (Probability of Backtest Overfitting): {cpcv_res['pbo']:.3f}")
    print(f"  OOS Rank Median: {cpcv_res['oos_rank_median']:.3f} | Degradation Ratio: {cpcv_res['degradation_ratio']:.3f}\n")

    # Print Comparison Table
    print("[5/5] Generating Comprehensive Anti-Overfitting Scorecard...")
    df_res = pd.DataFrame(results)

    # Save CSV
    out_csv = "data/signal_permutation_robustness_report.csv"
    os.makedirs("data", exist_ok=True)
    df_export = df_res.drop(columns=["eq"])
    df_export.to_csv(out_csv, index=False)
    print(f"Saved full report to {out_csv}\n")

    # Display Ascii Table
    print("=" * 135)
    print(f"{'Strategy Name':<35} | {'CAGR':<7} | {'MaxDD':<7} | {'Sharpe':<6} | {'Boot P5':<8} | {'Boot P50':<8} | {'Tail DD':<8} | {'Stab':<5} | {'DSR':<5} | {'Shuff p':<7} | {'Noise Ret':<9} | {'AllWeather'}")
    print("-" * 135)
    for _, r in df_res.iterrows():
        cliff_str = "!" if r["cliff_flag"] else " "
        frag_str = "!" if r["noise_fragility_flag"] else " "
        aw_str = "YES" if r["all_weather_flag"] else "NO"
        print(
            f"{r['name']:<35} | "
            f"{r['cagr_%']:>6.2f}% | "
            f"{r['max_dd_%']:>6.2f}% | "
            f"{r['sharpe']:>6.2f} | "
            f"{r['boot_p5_cagr']:>7.2f}% | "
            f"{r['boot_p50_cagr']:>7.2f}% | "
            f"{r['boot_tail_worst_dd']:>7.2f}% | "
            f"{r['stability_ratio']:>4.2f}{cliff_str} | "
            f"{r['dsr']:>5.2f} | "
            f"{r['shuff_p_value']:>7.4f} | "
            f"{r['noise_cagr_retention']:>8.1%}{frag_str} | "
            f"{aw_str}"
        )
    print("=" * 135)
    print(f"Completed analysis across 6,685 sessions in {time.time() - t0:.2f}s.\n")

    return results, cpcv_res


if __name__ == "__main__":
    run_full_analysis()
