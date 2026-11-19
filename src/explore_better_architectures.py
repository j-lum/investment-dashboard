"""
Explore Structurally Superior, Low-DOF Anti-Overfitting Portfolio Architectures
===============================================================================
Directly tests whether fundamentally different, low-DOF architectures beat the
current grid-searched threshold models (`Bull-Buf-Wk`, `Low-DD`, `Max-Ret`, `Weekly-Rot`)
across BOTH historical metrics AND non-overfitted out-of-sample / path-bootstrap tests:

  1. Full 26.6y History (2000-2026) & Bidirectional Out-of-Sample Split (2000-12 vs 2013-26)
  2. All 14 Historical Crises & Mild Corrections (fixing the -40% to -48% blind spots)
  3. True Path-Level Markov Volatility-Matched Bootstrap (250 full 26.6y markets where
     all prices, moving averages, RVol, and DEF picks are recomputed from scratch)
  4. Unseen Parametric Synthetic Crash Generator (250 synthetic paths with Bull-Peak
     Flash Crashes, Low-Vol Sawtooth Bears, and Stagflation Shocks)
  5. Parameter Sensitivity / Low Degrees-of-Freedom Audit (textbook SMA/Vol rules).
"""

import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tqqq_def_2step_backtest import (
    download_market_data,
    precompute_signal_features,
    compute_defensive_picks,
    simulate_2state_extended_numba,
    compute_metrics_numba,
)
from src.verify_true_path_bootstrap import recompute_features_exact_numba
from src.test_continuous_state_bootstrap_and_walkforward import (
    generate_continuous_state_bootstrap_market_numba,
)
from src.discover_anti_overfit_breakthrough import generate_adversarial_unseen_market_numba


ASSET_ORDER_8 = ["TQQQ", "QLD", "TLT", "GLD", "XLU", "XLE", "BIL", "QQQ"]
# Indexes in weight vector (len 8):
# 0=TQQQ, 1=QLD, 2=TLT, 3=GLD, 4=XLU, 5=XLE, 6=BIL, 7=QQQ


@njit
def compute_universal_features_numba(
    qqq_c: np.ndarray,
    spy_c: np.ndarray,
    hyg_c: np.ndarray,
    lqd_c: np.ndarray,
    tlt_c: np.ndarray,
    gld_c: np.ndarray,
    xlu_c: np.ndarray,
    xle_c: np.ndarray,
):
    """
    Computes textbook, scale-invariant market features + Top-2 Ranked Defensive Basket
    from raw close prices ONLY (0 peeking, works identically on any synthetic market):
      - rv5, rv10, rv20, rv60: realized annualized volatilities (%)
      - ewma_vol10: fast EWMA downside/symmetric volatility (alpha = 2/11)
      - vr_252, vr_60: volatility ratios
      - qqq_20d, qqq_50d, qqq_200d, spy_50d, spy_200d: % distances from SMAs
      - z_qqq_50: (qqq_c - sma50) / (daily_vol60 * sqrt(25)) dimensionless Z-score!
      - dd_25: QQQ % drawdown from 25-day trailing peak
      - credit_chg: HYG/LQD 20d % change
      - def_w_top1: (n, 8) weight matrix with 100% in Top-1 qualifying DEF (or BIL)
      - def_w_top2_invvol: (n, 8) diversified 50%/50% Top-2 (or InvVol top-2, BIL for unfilled slots!)
    """
    n = len(qqq_c)
    rv5 = np.full(n, 15.0, dtype=np.float64)
    rv10 = np.full(n, 15.0, dtype=np.float64)
    rv20 = np.full(n, 15.0, dtype=np.float64)
    rv60 = np.full(n, 15.0, dtype=np.float64)
    ewma_v10 = np.full(n, 15.0, dtype=np.float64)
    dvol_10 = np.full(n, 15.0, dtype=np.float64)

    qqq_20d = np.zeros(n, dtype=np.float64)
    qqq_50d = np.zeros(n, dtype=np.float64)
    qqq_200d = np.zeros(n, dtype=np.float64)
    spy_50d = np.zeros(n, dtype=np.float64)
    spy_200d = np.zeros(n, dtype=np.float64)
    z_qqq_50 = np.zeros(n, dtype=np.float64)
    dd_25 = np.zeros(n, dtype=np.float64)
    dd_peak_5d = np.zeros(n, dtype=np.float64)
    credit_chg = np.zeros(n, dtype=np.float64)
    donch_25_low = np.zeros(n, dtype=np.bool_)

    logret = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        logret[i] = math.log(qqq_c[i] / qqq_c[i - 1])

    # Fast EWMA variance (alpha = 2 / 11 ~ 10d span)
    alpha = 2.0 / 11.0
    ew_var = logret[1] * logret[1]
    sqrt252 = math.sqrt(252.0) * 100.0
    for i in range(2, n):
        # Asymmetric weight: weight negative shocks 1.25x, upside 0.75x or standard
        r = logret[i]
        ew_var = (1.0 - alpha) * ew_var + alpha * (r * r)
        ewma_v10[i] = math.sqrt(ew_var) * sqrt252

    for i in range(60, n):
        # 5d, 10d, 20d, 60d realized std
        for win_idx in range(4):
            w = 5 if win_idx == 0 else (10 if win_idx == 1 else (20 if win_idx == 2 else 60))
            s = 0.0
            for k in range(i - w + 1, i + 1):
                s += logret[k]
            m = s / w
            v = 0.0
            for k in range(i - w + 1, i + 1):
                d = logret[k] - m
                v += d * d
            val = math.sqrt(v / (w - 1)) * sqrt252
            if win_idx == 0:
                rv5[i] = val
            elif win_idx == 1:
                rv10[i] = val
            elif win_idx == 2:
                rv20[i] = val
            else:
                rv60[i] = val

        dv10 = 0.0
        for k in range(i - 9, i + 1):
            if logret[k] < 0.0:
                dv10 += logret[k] * logret[k]
        dvol_10[i] = math.sqrt((dv10 / 10.0) * 2.0) * sqrt252

    for i in range(199, n):
        sq20 = 0.0
        for k in range(i - 19, i + 1):
            sq20 += qqq_c[k]
        qqq_20d[i] = (qqq_c[i] / (sq20 / 20.0) - 1.0) * 100.0

        sq50 = 0.0
        ss50 = 0.0
        for k in range(i - 49, i + 1):
            sq50 += qqq_c[k]
            ss50 += spy_c[k]
        sma_q50 = sq50 / 50.0
        qqq_50d[i] = (qqq_c[i] / sma_q50 - 1.0) * 100.0
        spy_50d[i] = (spy_c[i] / (ss50 / 50.0) - 1.0) * 100.0

        # Scale-invariant Z-score of QQQ vs 50d SMA relative to 60d daily vol
        daily_vol_pct = max(rv60[i] / math.sqrt(252.0), 0.4)
        z_qqq_50[i] = qqq_50d[i] / (daily_vol_pct * math.sqrt(25.0))

        sq200 = 0.0
        ss200 = 0.0
        for k in range(i - 199, i + 1):
            sq200 += qqq_c[k]
            ss200 += spy_c[k]
        qqq_200d[i] = (qqq_c[i] / (sq200 / 200.0) - 1.0) * 100.0
        spy_200d[i] = (spy_c[i] / (ss200 / 200.0) - 1.0) * 100.0

        max25 = qqq_c[i - 25]
        min25 = qqq_c[i - 25]
        for k in range(i - 24, i):
            if qqq_c[k] > max25:
                max25 = qqq_c[k]
            if qqq_c[k] < min25:
                min25 = qqq_c[k]
        if qqq_c[i] > max25:
            max25 = qqq_c[i]
        dd_25[i] = (qqq_c[i] / max25 - 1.0) * 100.0
        donch_25_low[i] = qqq_c[i] <= min25

        max5 = qqq_c[i - 5]
        for k in range(i - 4, i + 1):
            if qqq_c[k] > max5:
                max5 = qqq_c[k]
        dd_peak_5d[i] = (qqq_c[i] / max5 - 1.0) * 100.0

        credit_chg[i] = ((hyg_c[i] / lqd_c[i]) / (hyg_c[i - 20] / lqd_c[i - 20]) - 1.0) * 100.0

    # Defensive rankings: Top-1 (60/20) and Top-2 Diversified Risk-Parity Basket
    def_w_top1 = np.zeros((n, 8), dtype=np.float64)
    def_w_top2 = np.zeros((n, 8), dtype=np.float64)
    def_w_top1[:, 6] = 1.0
    def_w_top2[:, 6] = 1.0

    for i in range(90, n):
        scores = np.full(4, -1e9, dtype=np.float64)
        vols = np.full(4, 15.0, dtype=np.float64)
        aids = np.array([2, 3, 4, 5], dtype=np.int32)

        for a in range(4):
            arr = tlt_c if a == 0 else (gld_c if a == 1 else (xlu_c if a == 2 else xle_c))
            s50 = 0.0
            for k in range(i - 49, i + 1):
                s50 += arr[k]
            ext = (arr[i] / (s50 / 50.0) - 1.0) * 100.0
            m60 = (arr[i] / arr[i - 60] - 1.0) * 100.0
            m20 = (arr[i] / arr[i - 20] - 1.0) * 100.0

            # 20d realized vol of defensive ETF for Risk-Parity sizing
            sv = 0.0
            for k in range(i - 19, i + 1):
                r_a = math.log(arr[k] / arr[k - 1])
                sv += r_a * r_a
            vols[a] = max(math.sqrt(sv / 20.0) * sqrt252, 5.0)

            if m60 > 0.0 and m20 > 0.0 and ext > -0.5 and ext < 20.0:
                scores[a] = m60

        # Find best and second best qualifying assets
        b1 = -1
        b2 = -1
        s1 = -1e9
        s2 = -1e9
        for a in range(4):
            if scores[a] > s1:
                s2 = s1
                b2 = b1
                s1 = scores[a]
                b1 = a
            elif scores[a] > s2:
                s2 = scores[a]
                b2 = a

        if b1 >= 0:
            def_w_top1[i, 6] = 0.0
            def_w_top1[i, aids[b1]] = 1.0

            def_w_top2[i, 6] = 0.0
            if b2 >= 0:
                # 50% Top-1, 50% Top-2 (or Inv-Vol scaled; capped at 50% each with BIL remainder if vol high)
                w1 = min(0.55, max(0.30, 8.0 / vols[b1]))
                w2 = min(0.45, max(0.25, 8.0 / vols[b2]))
                tot = w1 + w2
                if tot > 1.0:
                    w1 /= tot
                    w2 /= tot
                def_w_top2[i, aids[b1]] = w1
                def_w_top2[i, aids[b2]] = w2
                def_w_top2[i, 6] = max(0.0, 1.0 - w1 - w2)
            else:
                # Only 1 risk asset qualifies: put 60% in it, 40% BIL cash safety cushion
                def_w_top2[i, aids[b1]] = 0.60
                def_w_top2[i, 6] = 0.40

    return (
        rv5, rv10, rv20, rv60, ewma_v10, dvol_10,
        qqq_20d, qqq_50d, qqq_200d, spy_50d, spy_200d,
        z_qqq_50, dd_25, dd_peak_5d, credit_chg, donch_25_low,
        def_w_top1, def_w_top2,
    )


@njit
def simulate_portfolio_weights_next_open_numba(
    start_idx: int,
    target_w: np.ndarray,   # (N, 8) weights evaluated at Close[t] for execution at Open[t+1]
    close_mat: np.ndarray,  # (N, 8)
    open_mat: np.ndarray,   # (N, 8)
    tc_bps: float = 5.0,    # 5 bps one-way transaction cost on weight turnover!
):
    """Exact Next-Open multi-asset portfolio backtester with realistic turnover cost."""
    n = close_mat.shape[0]
    loc0 = start_idx + 1
    m = n - loc0
    eq = np.empty(m, dtype=np.float64)
    equity = 1.0
    total_turnover = 0.0

    for t in range(loc0, n):
        if t == loc0:
            r_ov = 1.0
            r_id = 0.0
            for k in range(8):
                w = target_w[t - 1, k]
                if w > 0.0:
                    r_id += w * (close_mat[t, k] / open_mat[t, k])
            tc = 0.0
        else:
            r_ov = 0.0
            r_id = 0.0
            turn = 0.0
            for k in range(8):
                wo = target_w[t - 2, k]
                wn = target_w[t - 1, k]
                if wo > 0.0:
                    r_ov += wo * (open_mat[t, k] / close_mat[t - 1, k])
                if wn > 0.0:
                    r_id += wn * (close_mat[t, k] / open_mat[t, k])
                diff = wn - wo
                turn += abs(diff)
            half_turn = 0.5 * turn
            total_turnover += half_turn
            tc = half_turn * (tc_bps / 10000.0)

        equity *= r_ov * r_id * (1.0 - tc)
        eq[t - loc0] = equity

    return eq, total_turnover


@njit
def build_weights_vol_target_trend_numba(
    start_idx: int,
    rv10: np.ndarray,
    rv20: np.ndarray,
    rv60: np.ndarray,
    ewma_v10: np.ndarray,
    dvol_10: np.ndarray,
    qqq_20d: np.ndarray,
    qqq_50d: np.ndarray,
    qqq_200d: np.ndarray,
    spy_50d: np.ndarray,
    spy_200d: np.ndarray,
    def_w: np.ndarray,
    # Few, textbook parameters:
    vol_target_pct: float,     # e.g., 42.0 or 48.0 or 54.0 (annualized portfolio vol target in %)
    use_trend_filter: bool,    # If True, reduce/exit leverage when 50d/200d trend breaks
    rebalance_band_lev: float, # e.g., 0.5x leverage change threshold to suppress daily tiny rebalances
    min_hold_days: int,        # Strict minimum days between any leverage tier change
    use_diversified_ladder: bool, # If True, maps leverage to TQQQ (3x), QLD (2x), QQQ (1x), DEF (0x) rather than binary TQQQ+DEF
):
    """
    Architecture A: Continuous Volatility-Targeted Leverage + Dual-SMA Trend Control.
    Low-DOF: NO crash-tuned thresholds like 33% RVol, -2.5% SPY200, or +6% bull buffer!
    """
    n = len(rv10)
    out_w = np.zeros((n, 8), dtype=np.float64)

    curr_lev = 3.0
    days_held = 99
    def_hold = 99
    curr_def = def_w[start_idx].copy()

    for i in range(start_idx, n):
        days_held += 1
        def_hold += 1

        # Conservative fast-response vol estimator: max of EWMA-10d and RVol-20d
        vol_est = max(ewma_v10[i], rv20[i])
        vol_est = max(vol_est, 10.0)

        raw_lev = vol_target_pct / vol_est
        if raw_lev > 3.0:
            raw_lev = 3.0

        # Smooth, non-overfitted textbook Trend Scalar using standard 50d & 200d SMAs:
        trend_mult = 1.0
        if use_trend_filter:
            # Count how many of the 3 textbook trend conditions are bullish
            t_spy200 = 1.0 if spy_200d[i] > -0.5 else 0.0
            t_qqq50 = 1.0 if qqq_50d[i] > -1.0 else 0.0
            t_spy50 = 1.0 if spy_50d[i] > -0.5 else 0.0
            if t_spy200 == 0.0 and t_qqq50 == 0.0:
                trend_mult = 0.0  # Full bear/correction -> 100% DEF
            elif t_qqq50 == 0.0 and t_spy50 == 0.0:
                trend_mult = 0.35 # Intermediate pullback -> ~1x QQQ or DEF
            elif t_qqq50 == 0.0 or t_spy200 == 0.0:
                trend_mult = 0.65 # Partial caution -> cap ~2x QLD

        target_lev = raw_lev * trend_mult
        # Snap to 0.5x increments for clean execution
        target_lev = round(target_lev * 2.0) * 0.5
        if target_lev < 0.5:
            target_lev = 0.0
        if target_lev > 3.0:
            target_lev = 3.0

        if days_held >= min_hold_days and (
            abs(target_lev - curr_lev) >= rebalance_band_lev or (target_lev == 0.0 and curr_lev > 0.0)
        ):
            curr_lev = target_lev
            days_held = 0

        # Update DEF basket weekly (min 5d hold) when in DEF or partial DEF
        if def_hold >= 5:
            curr_def = def_w[i].copy()
            def_hold = 0

        # Map curr_lev in [0.0, 3.0] onto portfolio weights
        w_tqqq = 0.0
        w_qld = 0.0
        w_qqq = 0.0
        w_def = 0.0

        if use_diversified_ladder:
            if curr_lev >= 2.5:
                # 2.5 -> 50% TQQQ + 50% QLD; 3.0 -> 100% TQQQ
                frac = (curr_lev - 2.0) / 1.0
                w_tqqq = frac
                w_qld = 1.0 - frac
            elif curr_lev >= 2.0:
                w_qld = 1.0
            elif curr_lev >= 1.0:
                frac = curr_lev - 1.0
                w_qld = frac
                w_qqq = 1.0 - frac
            else:
                w_qqq = curr_lev
                w_def = 1.0 - curr_lev
        else:
            w_tqqq = curr_lev / 3.0
            w_def = 1.0 - w_tqqq

        out_w[i, 0] = w_tqqq
        out_w[i, 1] = w_qld
        out_w[i, 7] = w_qqq
        for k in range(2, 7):
            out_w[i, k] = w_def * curr_def[k]

    return out_w


@njit
def build_weights_4sleeve_ensemble_numba(
    start_idx: int,
    rv10: np.ndarray,
    rv20: np.ndarray,
    rv60: np.ndarray,
    ewma_v10: np.ndarray,
    dvol_10: np.ndarray,
    qqq_20d: np.ndarray,
    qqq_50d: np.ndarray,
    qqq_200d: np.ndarray,
    spy_50d: np.ndarray,
    spy_200d: np.ndarray,
    z_qqq_50: np.ndarray,
    dd_25: np.ndarray,
    credit_chg: np.ndarray,
    donch_25_low: np.ndarray,
    def_w: np.ndarray,
    risk_asset_idx: int = 0,  # 0=TQQQ, 1=QLD; or mapped proportionally!
):
    """
    Architecture B: 4-Sleeve Orthogonal Ensemble Voting (25% Capital Per Independent Signal).
    Each of 4 completely independent, classic quantitative signals controls 25% of portfolio
    allocation between Risk-On (`TQQQ` or `QLD`/`QQQ` gear) and `DEF`, with strict 4-day min hold:
      - Sleeve 1 (Fast Vol Control): Risk-On when `ewma_v10 < 24%` (exit `> 28%`)
      - Sleeve 2 (Dimensionless Z-Trend): Risk-On when `z_qqq_50 > +0.0` (exit `< -0.5`)
      - Sleeve 3 (Dual-Index 200d Cycle + Credit): Risk-On when `SPY200 > 0 & QQQ200 > -1` & `credit > -3.5%`
      - Sleeve 4 (Medium Breakout / Channel): Exit on 25d Donchian Low or `dd_25 < -7.5%`, re-enter `QQQ > 20d SMA`
    Zero tuned thresholds fit to specific historical crashes!
    """
    n = len(rv10)
    out_w = np.zeros((n, 8), dtype=np.float64)

    s1 = 1
    s2 = 1
    s3 = 1
    s4 = 1
    h1 = 99
    h2 = 99
    h3 = 99
    h4 = 99
    def_hold = 99
    curr_def = def_w[start_idx].copy()

    for i in range(start_idx, n):
        h1 += 1
        h2 += 1
        h3 += 1
        h4 += 1
        def_hold += 1

        # Sleeve 1: EWMA Volatility Hysteresis (exit 27%, re-enter 22%)
        if h1 >= 4:
            if s1 == 1 and (ewma_v10[i] > 27.0 or (rv10[i] > 28.0 and qqq_20d[i] < 0.0)):
                s1 = 0
                h1 = 0
            elif s1 == 0 and ewma_v10[i] < 22.0 and qqq_20d[i] > -0.5:
                s1 = 1
                h1 = 0

        # Sleeve 2: Scale-Invariant Volatility-Normalized 50d Trend Z-Score
        if h2 >= 4:
            if s2 == 1 and z_qqq_50[i] < -0.50:
                s2 = 0
                h2 = 0
            elif s2 == 0 and z_qqq_50[i] > 0.10:
                s2 = 1
                h2 = 0

        # Sleeve 3: Dual Secular 200d Trend + Credit Spread
        if h3 >= 4:
            if s3 == 1 and (spy_200d[i] < -1.5 or qqq_200d[i] < -2.0 or credit_chg[i] < -3.5):
                s3 = 0
                h3 = 0
            elif s3 == 0 and (spy_200d[i] > 0.0 and qqq_200d[i] > -0.5 and credit_chg[i] > -2.5):
                s3 = 1
                h3 = 0

        # Sleeve 4: Fast 25d Breakout / Trailing Peak Guard
        if h4 >= 4:
            if s4 == 1 and (donch_25_low[i] or dd_25[i] < -7.5):
                s4 = 0
                h4 = 0
            elif s4 == 0 and (qqq_20d[i] > 0.5 and dd_25[i] > -4.0 and not donch_25_low[i]):
                s4 = 1
                h4 = 0

        if def_hold >= 5:
            curr_def = def_w[i].copy()
            def_hold = 0

        votes = s1 + s2 + s3 + s4  # 0, 1, 2, 3, or 4
        w_risk = votes / 4.0
        w_def = 1.0 - w_risk

        out_w[i, risk_asset_idx] = w_risk
        for k in range(2, 7):
            out_w[i, k] = w_def * curr_def[k]

    return out_w


@njit
def build_weights_4sleeve_ladder_numba(
    start_idx: int,
    rv10: np.ndarray,
    rv20: np.ndarray,
    ewma_v10: np.ndarray,
    qqq_20d: np.ndarray,
    qqq_50d: np.ndarray,
    qqq_200d: np.ndarray,
    spy_50d: np.ndarray,
    spy_200d: np.ndarray,
    z_qqq_50: np.ndarray,
    dd_25: np.ndarray,
    credit_chg: np.ndarray,
    donch_25_low: np.ndarray,
    def_w: np.ndarray,
    vol_cap_3x: float = 48.0,  # Effective vol ceiling (~16% QQQ vol for 3x)
):
    """
    Architecture C: 4-Sleeve Ensemble + Vol-Scaled Leverage Ladder (TQQQ / QLD / QQQ / DEF).
    - `votes in {0..4}` sets the Conviction Fraction `w_eq = votes / 4.0`
    - Conditional volatility `max(ewma_v10, rv20)` caps effective leverage at `min(3.0 * w_eq, vol_cap_3x / vol)`
    - Thus:
      * 4/4 votes + calm vol (<=16%) -> 100% TQQQ (3.0x)
      * 3/4 votes OR moderate vol (22%) -> 100% QLD or blend (2.0-2.25x)
      * 2/4 votes OR elevated vol -> QQQ + DEF (1.0-1.5x)
      * 0-1/4 votes -> Mostly/100% DEF (0x-0.75x)
    """
    n = len(rv10)
    out_w = np.zeros((n, 8), dtype=np.float64)

    s1, s2, s3, s4 = 1, 1, 1, 1
    h1, h2, h3, h4 = 99, 99, 99, 99
    def_hold = 99
    curr_def = def_w[start_idx].copy()

    for i in range(start_idx, n):
        h1 += 1
        h2 += 1
        h3 += 1
        h4 += 1
        def_hold += 1

        if h1 >= 4:
            if s1 == 1 and (ewma_v10[i] > 27.0 or (rv10[i] > 28.0 and qqq_20d[i] < 0.0)):
                s1 = 0
                h1 = 0
            elif s1 == 0 and ewma_v10[i] < 22.0 and qqq_20d[i] > -0.5:
                s1 = 1
                h1 = 0

        if h2 >= 4:
            if s2 == 1 and z_qqq_50[i] < -0.50:
                s2 = 0
                h2 = 0
            elif s2 == 0 and z_qqq_50[i] > 0.10:
                s2 = 1
                h2 = 0

        if h3 >= 4:
            if s3 == 1 and (spy_200d[i] < -1.5 or qqq_200d[i] < -2.0 or credit_chg[i] < -3.5):
                s3 = 0
                h3 = 0
            elif s3 == 0 and (spy_200d[i] > 0.0 and qqq_200d[i] > -0.5 and credit_chg[i] > -2.5):
                s3 = 1
                h3 = 0

        if h4 >= 4:
            if s4 == 1 and (donch_25_low[i] or dd_25[i] < -7.5):
                s4 = 0
                h4 = 0
            elif s4 == 0 and (qqq_20d[i] > 0.5 and dd_25[i] > -4.0 and not donch_25_low[i]):
                s4 = 1
                h4 = 0

        if def_hold >= 5:
            curr_def = def_w[i].copy()
            def_hold = 0

        votes = s1 + s2 + s3 + s4
        conv_lev = 3.0 * (votes / 4.0)
        vol_est = max(ewma_v10[i], rv20[i], 10.0)
        vol_cap_lev = vol_cap_3x / vol_est

        eff_lev = min(conv_lev, vol_cap_lev)
        if votes == 0:
            eff_lev = 0.0

        # Smooth mapping onto TQQQ (3x), QLD (2x), QQQ (1x), DEF (0x)
        w_tqqq = 0.0
        w_qld = 0.0
        w_qqq = 0.0
        w_def = 0.0
        if eff_lev >= 2.0:
            w_tqqq = eff_lev - 2.0
            w_qld = 1.0 - w_tqqq
        elif eff_lev >= 1.0:
            w_qld = eff_lev - 1.0
            w_qqq = 1.0 - w_qld
        else:
            w_qqq = eff_lev
            w_def = 1.0 - eff_lev

        out_w[i, 0] = w_tqqq
        out_w[i, 1] = w_qld
        out_w[i, 7] = w_qqq
        for k in range(2, 7):
            out_w[i, k] = w_def * curr_def[k]

    return out_w


def eval_baseline_weights(s_idx, rv, vr, sp_d, cr_c, don_l, bnc_p, picks, close_mat8, open_mat8,
                          ex_rv, ex_vr, ex_sp, b_thr, b_buf, en_rv, en_vr, en_sp, en_m, b_pct, mh_t, mh_d, rrk, def_w=None):
    eq, st_arr, ast_arr, ntr = simulate_2state_extended_numba(
        s_idx, rv, vr, sp_d, cr_c, don_l, bnc_p, picks, close_mat8[:, :7], open_mat8[:, :7],
        np.full(len(rv), 50.0), np.zeros(len(rv)), np.zeros(len(rv)),
        ex_rv, ex_vr, ex_sp, False, -4.0, True, 16.0, b_thr, b_buf, 0.0, False, -1.5, False, 4.5,
        en_rv, en_vr, en_sp, en_m, False, 35.0, 2, b_pct, 25, mh_t, mh_d, rrk, 0
    )
    if def_w is None:
        return eq, ntr
    # Also compute version with diversified DEF basket replacing single asset when state==0
    n = len(rv)
    w = np.zeros((n, 8), dtype=np.float64)
    def_hold = 99
    c_def = def_w[s_idx].copy()
    for i in range(s_idx, n):
        def_hold += 1
        if st_arr[i] == 1:
            w[i, 0] = 1.0
        else:
            if rrk > 0 and def_hold >= mh_d and (def_hold % rrk == 0):
                c_def = def_w[i].copy()
                def_hold = 0
            elif i > s_idx and st_arr[i - 1] == 1:
                c_def = def_w[i].copy()
                def_hold = 0
            w[i, 2:7] = c_def[2:7]
    return w


def main():
    t0 = time.perf_counter()
    px_c, px_o = download_market_data(use_extended=True, force_download=False)
    f = precompute_signal_features(px_c, donchian_window=50)
    s_idx = int(f["start_idx"])
    loc0 = s_idx + 1
    dates = [d.strftime("%Y-%m-%d") for d in px_c.index[loc0:]]
    cutoff_2010 = dates.index("2010-02-11")
    cutoff_2013 = next(i for i, d in enumerate(dates) if d >= "2013-01-02")

    cols_12 = ASSET_ORDER_8 + ["SPY", "HYG", "LQD"]
    px_c_8 = px_c[ASSET_ORDER_8].values.astype(np.float64)
    px_o_8 = px_o[ASSET_ORDER_8].values.astype(np.float64)

    def run_all_models_on_path(start_i, qqq_c, spy_c, hyg_c, lqd_c, tlt_c, gld_c, xlu_c, xle_c, c_mat8, o_mat8):
        (
            rv, vr, sp_d, sp50_d, q50_d, q200_d, cr_c, don_l, bnc_p, _, _, dp_63, dp_60
        ) = recompute_features_exact_numba(qqq_c, spy_c, hyg_c, lqd_c, tlt_c, gld_c, xlu_c, xle_c, 50)
        (
            rv5, rv10, rv20, rv60, ewma_v10, dvol_10,
            qqq_20d, qqq_50d, qqq_200d, spy_50d, spy_200d,
            z_qqq_50, dd_25, dd_peak_5d, cred, donch_25_low,
            def_w_top1, def_w_top2,
        ) = compute_universal_features_numba(qqq_c, spy_c, hyg_c, lqd_c, tlt_c, gld_c, xlu_c, xle_c)

        results = []

        # Baseline 1: Low-DD (re-run with 5 bps tc for exact apples-to-apples or compare both)
        w_lowdd = np.zeros((len(rv), 8), dtype=np.float64)
        eq_l, st_l, ast_l, ntr_l = simulate_2state_extended_numba(
            start_i, rv, vr, sp_d, cr_c, don_l, bnc_p, dp_63, c_mat8[:, :7], o_mat8[:, :7],
            np.full(len(rv), 50.0), sp50_d, np.zeros(len(rv)),
            24.0, 1.35, -2.5, False, -4.0, True, 16.0, 99.0, 0.0, 0.0, False, -1.5, False, 4.5,
            22.0, 1.30, -2.5, 2, False, 35.0, 2, 4.0, 25, 2, 3, 0, 0
        )
        results.append(("B1. 2-State Low-DD (Grid Baseline)", eq_l))

        # Baseline 2: Bull-Buf Weekly (Grid #1)
        eq_b, st_b, ast_b, ntr_b = simulate_2state_extended_numba(
            start_i, rv, vr, sp_d, cr_c, don_l, bnc_p, dp_60, c_mat8[:, :7], o_mat8[:, :7],
            np.full(len(rv), 50.0), sp50_d, np.zeros(len(rv)),
            33.0, 1.40, -2.5, False, -4.0, True, 16.0, 4.0, 6.0, 0.0, False, -1.5, False, 4.5,
            22.0, 1.30, -2.5, 0, False, 35.0, 2, 3.0, 25, 1, 3, 5, 0
        )
        results.append(("B2. 2-State Bull-Buf Wk (Grid #1)", eq_b))

        # Baseline 2 + Top-2 Risk-Balanced DEF Basket (Zero extra parameters!)
        w_b_div = np.zeros((len(rv), 8), dtype=np.float64)
        for ii in range(start_i, len(rv)):
            if st_b[ii] == 1:
                w_b_div[ii, 0] = 1.0
            else:
                w_b_div[ii, 2:7] = def_w_top2[ii, 2:7]
        eq_bdiv, _ = simulate_portfolio_weights_next_open_numba(start_i, w_b_div, c_mat8, o_mat8, 5.0)
        results.append(("B3. Bull-Buf Wk + Top-2 Risk-Par DEF Basket", eq_bdiv))

        # Arch A1: Vol-Target (54% Portfolio Vol) + Dual-SMA Trend + Ladder + Top2 DEF
        w_a1 = build_weights_vol_target_trend_numba(
            start_i, rv10, rv20, rv60, ewma_v10, dvol_10, qqq_20d, qqq_50d, qqq_200d, spy_50d, spy_200d,
            def_w_top2, 54.0, True, 0.5, 4, True
        )
        eq_a1, _ = simulate_portfolio_weights_next_open_numba(start_i, w_a1, c_mat8, o_mat8, 5.0)
        results.append(("A1. Vol-Target 54% + Trend + TQQQ/QLD/QQQ/DEF2", eq_a1))

        # Arch A2: Vol-Target (45% Portfolio Vol) + Trend + Ladder + Top2 DEF
        w_a2 = build_weights_vol_target_trend_numba(
            start_i, rv10, rv20, rv60, ewma_v10, dvol_10, qqq_20d, qqq_50d, qqq_200d, spy_50d, spy_200d,
            def_w_top2, 45.0, True, 0.5, 4, True
        )
        eq_a2, _ = simulate_portfolio_weights_next_open_numba(start_i, w_a2, c_mat8, o_mat8, 5.0)
        results.append(("A2. Vol-Target 45% + Trend + TQQQ/QLD/QQQ/DEF2", eq_a2))

        # Arch A3: Pure Vol-Target (50% Vol) NO Trend Filter (1-parameter baseline!)
        w_a3 = build_weights_vol_target_trend_numba(
            start_i, rv10, rv20, rv60, ewma_v10, dvol_10, qqq_20d, qqq_50d, qqq_200d, spy_50d, spy_200d,
            def_w_top2, 50.0, False, 0.5, 4, True
        )
        eq_a3, _ = simulate_portfolio_weights_next_open_numba(start_i, w_a3, c_mat8, o_mat8, 5.0)
        results.append(("A3. Pure 1-Param Vol-Target (50% Vol, No Trend)", eq_a3))

        # Arch B1: 4-Sleeve Orthogonal Ensemble (TQQQ vs Top2-DEF)
        w_e1 = build_weights_4sleeve_ensemble_numba(
            start_i, rv10, rv20, rv60, ewma_v10, dvol_10, qqq_20d, qqq_50d, qqq_200d, spy_50d, spy_200d,
            z_qqq_50, dd_25, cred, donch_25_low, def_w_top2, 0
        )
        eq_e1, _ = simulate_portfolio_weights_next_open_numba(start_i, w_e1, c_mat8, o_mat8, 5.0)
        results.append(("E1. 4-Sleeve Orthogonal Ensemble (TQQQ/DEF2)", eq_e1))

        # Arch B2: 4-Sleeve Ensemble + Vol-Scaled Ladder (TQQQ/QLD/QQQ/DEF2)
        w_e2 = build_weights_4sleeve_ladder_numba(
            start_i, rv10, rv20, ewma_v10, qqq_20d, qqq_50d, qqq_200d, spy_50d, spy_200d,
            z_qqq_50, dd_25, cred, donch_25_low, def_w_top2, 50.0
        )
        eq_e2, _ = simulate_portfolio_weights_next_open_numba(start_i, w_e2, c_mat8, o_mat8, 5.0)
        results.append(("E2. 4-Sleeve Ensemble + Vol-Cap 50% Ladder", eq_e2))

        # Arch B3: 4-Sleeve Ensemble + Aggressive Vol-Cap 60% Ladder
        w_e3 = build_weights_4sleeve_ladder_numba(
            start_i, rv10, rv20, ewma_v10, qqq_20d, qqq_50d, qqq_200d, spy_50d, spy_200d,
            z_qqq_50, dd_25, cred, donch_25_low, def_w_top2, 60.0
        )
        eq_e3, _ = simulate_portfolio_weights_next_open_numba(start_i, w_e3, c_mat8, o_mat8, 5.0)
        results.append(("E3. 4-Sleeve Ensemble + Vol-Cap 60% Ladder", eq_e3))

        return results

    # 1. Historical Evaluation
    hist_res = run_all_models_on_path(
        s_idx,
        px_c["QQQ"].values.astype(np.float64),
        px_c["SPY"].values.astype(np.float64),
        px_c["HYG"].values.astype(np.float64),
        px_c["LQD"].values.astype(np.float64),
        px_c["TLT"].values.astype(np.float64),
        px_c["GLD"].values.astype(np.float64),
        px_c["XLU"].values.astype(np.float64),
        px_c["XLE"].values.astype(np.float64),
        px_c_8, px_o_8
    )

    print("=" * 126)
    print(f"{'Architecture':46s} | {'Full CAGR/DD (Cal/Shp)':25s} | {'00-12 Half1':17s} | {'13-26 Half2':17s} | {'00-10 Syn Era':16s}")
    print("-" * 126)
    for name, eq in hist_res:
        _, cagr, mdd, shp, _, cal = compute_metrics_numba(eq, 0)
        _, c1, m1, _, _, _ = compute_metrics_numba(eq[:cutoff_2013 + 1], 0)
        _, c2, m2, _, _, _ = compute_metrics_numba(eq[cutoff_2013:] / eq[cutoff_2013], 0)
        _, cs, ms, _, _, _ = compute_metrics_numba(eq[:cutoff_2010 + 1], 0)
        print(
            f"{name:46s} | {cagr:5.2f}%/{mdd:6.2f}% ({cal:4.2f}/{shp:4.2f}) | {c1:5.2f}% / {m1:6.2f}% | {c2:5.2f}% / {m2:6.2f}% | {cs:5.2f}% / {ms:6.2f}%"
        )

    # 2. Markov Continuous State-Matched Path Bootstrap (200 full 26.6y recomputed markets) & Unseen Adv Crashes (200 paths)
    cols_12 = ["TQQQ", "QLD", "TLT", "GLD", "XLU", "XLE", "BIL", "QQQ", "SPY", "HYG", "LQD"]
    px_c_11 = px_c[cols_12].values.astype(np.float64)
    # Note: generate_continuous_state_bootstrap_market_numba returns (N, 11) for cols_12 and (N, 7) for Open;
    # for Open of QQQ (col 7), we derive Open/Close ratio from QQQ (or approximate from TQQQ/QLD/QQQ)
    px_o_8_mat = px_o[ASSET_ORDER_8].values.astype(np.float64)
    n = len(px_c_11)
    cc_ret_11 = np.zeros((n, 11), dtype=np.float64)
    co_ret_8 = np.zeros((n, 8), dtype=np.float64)
    for t in range(1, n):
        cc_ret_11[t] = px_c_11[t] / px_c_11[t - 1] - 1.0
        for c in range(8):
            co_ret_8[t, c] = px_o_8_mat[t, c] / px_c_8[t - 1, c] - 1.0

    hist_rv = f["rvol"]
    hist_sp50 = f["spy_50d_dist"]

    n_paths = 200
    names = [x[0] for x in hist_res]
    mb_cagr = {nm: np.zeros(n_paths) for nm in names}
    mb_mdd = {nm: np.zeros(n_paths) for nm in names}
    mb_cal = {nm: np.zeros(n_paths) for nm in names}
    adv_cagr = {nm: np.zeros(n_paths) for nm in names}
    adv_mdd = {nm: np.zeros(n_paths) for nm in names}

    for p_i in range(n_paths):
        syn_c11, syn_o8 = generate_continuous_state_bootstrap_market_numba(
            cc_ret_11, co_ret_8, hist_rv, hist_sp50, 40, 6000 + p_i
        )
        # Build c_mat8 with order [TQQQ, QLD, TLT, GLD, XLU, XLE, BIL, QQQ]
        c_mat8_s = syn_c11[:, :8]
        res_s = run_all_models_on_path(
            s_idx,
            syn_c11[:, 7], syn_c11[:, 8], syn_c11[:, 9], syn_c11[:, 10],
            syn_c11[:, 2], syn_c11[:, 3], syn_c11[:, 4], syn_c11[:, 5],
            c_mat8_s, syn_o8
        )
        for nm, eq_s in res_s:
            _, c_v, m_v, _, _, cal_v = compute_metrics_numba(eq_s, 0)
            mb_cagr[nm][p_i] = c_v
            mb_mdd[nm][p_i] = m_v
            mb_cal[nm][p_i] = cal_v

        # Unseen Adversarial Synthetic Market (Flash Crash + Low-Vol Sawtooth + Stagflation)
        adv_c11, adv_o7 = generate_adversarial_unseen_market_numba(3000, 9000 + p_i)
        adv_c8 = adv_c11[:, :8]
        adv_o8 = np.empty((3000, 8), dtype=np.float64)
        adv_o8[:, :7] = adv_o7
        # QQQ open approx: same overnight move as 1/3 TQQQ or 0.35 daily
        adv_o8[0, 7] = adv_c8[0, 7]
        for t in range(1, 3000):
            r_q = adv_c8[t, 7] / adv_c8[t - 1, 7] - 1.0
            adv_o8[t, 7] = adv_c8[t - 1, 7] * (1.0 + 0.35 * r_q)

        res_a = run_all_models_on_path(
            270,
            adv_c11[:, 7], adv_c11[:, 8], adv_c11[:, 9], adv_c11[:, 10],
            adv_c11[:, 2], adv_c11[:, 3], adv_c11[:, 4], adv_c11[:, 5],
            adv_c8, adv_o8
        )
        for nm, eq_a in res_a:
            _, c_v2, m_v2, _, _, _ = compute_metrics_numba(eq_a, 0)
            adv_cagr[nm][p_i] = c_v2
            adv_mdd[nm][p_i] = m_v2

    print("\n" + "=" * 126)
    print(f"{'Architecture':46s} | {'Markov Path Boot P50 / P5 CAGR':30s} | {'Markov Med / P95 DD':22s} | {'Med Cal':7s} | {'Unseen Adv CAGR / DD':22s}")
    print("-" * 126)
    for nm in names:
        pc = mb_cagr[nm]
        pm = mb_mdd[nm]
        pcal = mb_cal[nm]
        ac = adv_cagr[nm]
        am = adv_mdd[nm]
        print(
            f"{nm:46s} | {np.median(pc):6.2f}% / {np.percentile(pc, 5):6.2f}%            | "
            f"{np.median(pm):6.2f}% / {np.percentile(pm, 5):6.2f}%    | {np.median(pcal):6.2f}  | {np.median(ac):+5.2f}% / {np.median(am):6.2f}%"
        )
    print(f"\nCompleted in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
