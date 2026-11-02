"""
Choppy Regime Random Walk & Block Resampling Stress Test
(`src/choppy_random_walk_stress_test.py`)
=========================================================
Generates synthetic multi-year random walks with replacement from historical
choppy, range-bound, and crisis market regimes to test strategy resilience
when secular golden bull runs terminate and high-volatility regime shifts occur.
"""

import os
import sys
import time
from typing import Dict, List, Tuple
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


@njit(cache=True)
def generate_resampled_random_walk_indices(
    candidate_pool: np.ndarray,
    n_steps: int,
    block_len: int,
    n_paths: int,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate synthetic paths by sampling blocks WITH REPLACEMENT from a candidate index pool.
    The same block can be reused multiple times within the same path or across paths.
    """
    np.random.seed(seed)
    out = np.empty((n_paths, n_steps), dtype=np.int32)
    pool_len = len(candidate_pool)
    n_blocks = (n_steps + block_len - 1) // block_len

    for p in range(n_paths):
        step_idx = 0
        for _ in range(n_blocks):
            # Pick a starting point in the candidate pool
            start_pos = np.random.randint(0, pool_len)
            for b in range(block_len):
                if step_idx < n_steps:
                    out[p, step_idx] = candidate_pool[(start_pos + b) % pool_len]
                    step_idx += 1
                else:
                    break
    return out


@njit(cache=True)
def evaluate_random_walk_paths_numba(
    strat_daily_rets: np.ndarray,
    path_indices: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    For a given strategy's daily returns, evaluate performance across all random walk paths.
    Returns: (cagrs, max_dds, terminal_multiples, win_rate_prob)
    """
    n_paths, n_steps = path_indices.shape
    years = n_steps / ANNUALIZE

    cagrs = np.empty(n_paths, dtype=np.float64)
    max_dds = np.empty(n_paths, dtype=np.float64)
    multiples = np.empty(n_paths, dtype=np.float64)

    for p in range(n_paths):
        equity = 1.0
        peak = 1.0
        mdd = 0.0

        for t in range(n_steps):
            idx = path_indices[p, t]
            r = strat_daily_rets[idx]
            equity *= r
            if equity > peak:
                peak = equity
            dd = (equity / peak) - 1.0
            if dd < mdd:
                mdd = dd

        multiples[p] = equity
        cagrs[p] = ((equity ** (1.0 / years)) - 1.0) * 100.0 if equity > 0 else -100.0
        max_dds[p] = mdd * 100.0

    return cagrs, max_dds, multiples, np.array([years])


def run_choppy_stress_analysis():
    print("=" * 90)
    print("RANDOM WALK RESAMPLING STRESS TEST: END OF THE GOLDEN BULL RUN")
    print("=" * 90)

    t0 = time.time()
    px_c, px_o, meta = build_extended_market_data("1999-03-10", "2026-10-28", save_csv=False)
    dates = [d.strftime("%Y-%m-%d") for d in px_c.index]

    feats = precompute_signal_features(px_c)
    s_idx = feats["start_idx"]
    loc0 = s_idx + 1
    eval_dates = dates[loc0:]
    n_sessions = len(eval_dates)

    picks_weekly, asset_names = compute_defensive_picks(px_c, mom_long_days=60, mom_short_days=20, ext_sma_window=50, ext_max_pct=15.0)
    picks_monthly, _ = compute_defensive_picks(px_c, mom_long_days=63, mom_short_days=21, ext_sma_window=50, ext_max_pct=15.0)

    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)

    # 1. Define Historical Choppy & Crisis Regime Intervals
    # These represent market phases where secular trend compounding broke down
    choppy_intervals = [
        ("2000-03-29", "2003-03-31"),  # Dot-Com Crash & Aftermath Chop
        ("2007-10-01", "2009-03-31"),  # 2008 GFC Crash & Chop
        ("2011-05-01", "2012-11-30"),  # US Debt Downgrade & Eurozone Debt Crisis Chop
        ("2015-06-01", "2016-11-01"),  # 16-Month Sideways Consolidation & China Devaluation
        ("2018-01-15", "2018-12-31"),  # Volmageddon & Fed QT Correction
        ("2020-02-15", "2020-05-31"),  # COVID Crash & Extreme Volatility Spike
        ("2021-12-01", "2022-12-31"),  # Fed Rate Hike Stagflation Bear Market
    ]

    is_choppy = np.zeros(n_sessions, dtype=np.bool_)
    for i, d in enumerate(eval_dates):
        for c_start, c_end in choppy_intervals:
            if c_start <= d <= c_end:
                is_choppy[i] = True
                break

    choppy_pool = np.where(is_choppy)[0].astype(np.int32)
    bull_pool = np.where(~is_choppy)[0].astype(np.int32)
    all_pool = np.arange(n_sessions, dtype=np.int32)

    print(f"Identified {len(choppy_pool):,} historical choppy/crisis sessions ({len(choppy_pool)/n_sessions*100:.1f}% of history)")
    print(f"Identified {len(bull_pool):,} secular bull market sessions ({len(bull_pool)/n_sessions*100:.1f}% of history)")

    # 2. Simulate Key Strategies to get daily return vectors
    # TQQQ Benchmark
    tqqq_c = px_c["TQQQ"].values.astype(np.float64)[loc0:]
    tqqq_o = px_o["TQQQ"].values.astype(np.float64)[loc0:]
    tqqq_rets = np.empty(n_sessions, dtype=np.float64)
    tqqq_rets[0] = tqqq_c[0] / tqqq_o[0]
    for i in range(1, n_sessions):
        tqqq_rets[i] = (tqqq_o[i] / tqqq_c[i-1]) * (tqqq_c[i] / tqqq_o[i])

    # QQQ Benchmark
    qqq_c = px_c["QQQ"].values.astype(np.float64)[loc0:]
    qqq_o = px_o["QQQ"].values.astype(np.float64)[loc0:]
    qqq_rets = np.empty(n_sessions, dtype=np.float64)
    qqq_rets[0] = qqq_c[0] / qqq_o[0]
    for i in range(1, n_sessions):
        qqq_rets[i] = (qqq_o[i] / qqq_c[i-1]) * (qqq_c[i] / qqq_o[i])

    # 2-State Weekly Rot Champion
    eq_2s, _, _, _ = simulate_2state_extended_numba(
        s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
        feats["is_donchian_low"], feats["bounce_pct_actual"], picks_weekly, close_mat, open_mat,
        feats["rsi"], feats["spy_50d_dist"], feats["flight_safety_mom"],
        33.0, 1.45, -3.0, False, -4.0, True, 16.0, 99.0, 0.0, 0.0, False, -1.5, False, 5.0,
        30.0, 1.25, -2.0, 2, False, 35.0, 2, 3.5, 25, 1, 3, 5, 0
    )
    rets_2s = np.empty(n_sessions, dtype=np.float64)
    rets_2s[0] = eq_2s[0]
    rets_2s[1:] = eq_2s[1:] / eq_2s[:-1]

    # 3-State Variants
    v_defs = {v["key"]: v["params"] for v in build_3state_variants()}
    strat_daily_rets = {
        "TQQQ Buy & Hold": tqqq_rets,
        "QQQ Buy & Hold": qqq_rets,
        "2-State Weekly Rot (Champion)": rets_2s,
    }

    selected_3states = [
        ("3-State Buffered Bull", "3state_buffered_bull"),
        ("3-State Weekly DEF Rot", "3state_weekly_rot"),
        ("3-State RSI-14 Gated", "3state_rsi_gated"),
        ("3-State Conservative Low-DD", "3state_conservative_low_dd"),
    ]

    for label, vkey in selected_3states:
        p = v_defs[vkey]
        eq_3s, _, _, _ = simulate_3state_extended_numba(
            s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
            feats["is_donchian_low"], feats["bounce_pct_actual"], picks_weekly, close_mat, open_mat,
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
        r = np.empty(n_sessions, dtype=np.float64)
        r[0] = eq_3s[0]
        r[1:] = eq_3s[1:] / eq_3s[:-1]
        strat_daily_rets[label] = r

    # 3. Define the Three Future Random Walk Stress Scenarios
    # Each horizon is 10 years (2,520 trading days), 1,000 synthetic paths with replacement
    n_steps = 2520  # 10 years
    n_paths = 1000
    block_len = 10  # 2-week continuous blocks to preserve autocorrelated volatility bursts

    # Scenario A: 100% Choppy / Lost Decade (Blocks sampled with replacement exclusively from choppy/crisis periods)
    paths_lost_decade = generate_resampled_random_walk_indices(choppy_pool, n_steps, block_len, n_paths, seed=101)

    # Scenario B: 70% Choppy / 30% Bull (Realistic "Golden Bull Exhaustion")
    # Build synthetic pool with 70% choppy blocks and 30% bull blocks
    np.random.seed(202)
    pool_70_30 = np.concatenate([
        np.random.choice(choppy_pool, size=int(len(all_pool) * 0.70), replace=True),
        np.random.choice(bull_pool, size=int(len(all_pool) * 0.30), replace=True),
    ])
    paths_70_30 = generate_resampled_random_walk_indices(pool_70_30, n_steps, block_len, n_paths, seed=303)

    # Scenario C: 100% Unconstrained Random Walk with Replacement (Sampling across all history, blocks re-used arbitrarily)
    paths_unconstrained = generate_resampled_random_walk_indices(all_pool, n_steps, block_len, n_paths, seed=404)

    scenarios = [
        ("Scenario A: 'The Lost Decade / Endless Chop' (100% Choppy Regimes Resampled)", paths_lost_decade),
        ("Scenario B: 'End-of-Bull Exhaustion' (70% Choppy / 30% Bull Bias)", paths_70_30),
        ("Scenario C: 'Unconstrained 10-Year Random Walk' (All History Resampled)", paths_unconstrained),
    ]

    all_scenario_results = []

    for sc_name, paths_mat in scenarios:
        print(f"\nEvaluating {sc_name} (1,000 paths of 10-year random walks)...")
        for s_label, daily_r in strat_daily_rets.items():
            cagrs, mdds, mults, _ = evaluate_random_walk_paths_numba(daily_r, paths_mat)

            p5_cagr = float(np.percentile(cagrs, 5))
            med_cagr = float(np.percentile(cagrs, 50))
            p95_cagr = float(np.percentile(cagrs, 95))
            med_mdd = float(np.percentile(mdds, 50))
            p95_worst_dd = float(np.percentile(mdds, 5))  # 5th percentile is worst drawdown
            med_mult = float(np.percentile(mults, 50))
            surv_rate = float(np.mean(mdds > -90.0) * 100.0)  # Survival without 90% wipeout
            pos_rate = float(np.mean(cagrs > 0.0) * 100.0)

            all_scenario_results.append({
                "scenario": sc_name,
                "strategy": s_label,
                "med_cagr_%": round(med_cagr, 2),
                "p5_cagr_%": round(p5_cagr, 2),
                "p95_cagr_%": round(p95_cagr, 2),
                "med_max_dd_%": round(med_mdd, 2),
                "worst_tail_dd_%": round(p95_worst_dd, 2),
                "med_10yr_multiple": round(med_mult, 2),
                "profitable_paths_%": round(pos_rate, 1),
                "survival_rate_%": round(surv_rate, 1),
            })

    df_out = pd.DataFrame(all_scenario_results)
    os.makedirs("data", exist_ok=True)
    out_csv = "data/choppy_random_walk_stress_report.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved random walk stress test results to {out_csv}")
    print(f"Elapsed time: {time.time() - t0:.2f}s")
    return df_out


if __name__ == "__main__":
    run_choppy_stress_analysis()
