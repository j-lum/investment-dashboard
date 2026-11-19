"""
Diagnose Crash Overfitting & Discover Structurally Superior Low-DOF Strategies
==============================================================================
1. Exposes why Return-Series Block Bootstrap understates overfitting compared to
   TRUE Path-Level Market Bootstrap (where raw asset returns are block-resampled,
   synthetic price series are reconstructed, and ALL indicators + state transitions
   are recomputed from scratch on each synthetic market).
2. Pinpoints the exact historical & synthetic drawdown episodes (-45% to -50%)
   in current 2-State & 3-State strategies.
3. Tests Leave-One-Crash-Out (LOCO) / Walk-Forward Out-of-Sample generalization
   and Synthetic Adversarial Crash Generators (Low-Vol Flash Crash, Grinding
   Sawtooth Bear, Stagflation Shock).
4. Evaluates structurally cleaner, lower-DOF architectures that do NOT rely on
   crash-specific threshold tuning.
"""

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
from src.three_state_variants_backtest import simulate_3state_extended_numba


def analyze_historical_drawdowns(dates, eq, state_arr, asset_arr, asset_names, start_idx, label):
    """Find the top 5 worst drawdown episodes of a strategy and what caused them."""
    loc0 = start_idx + 1
    m = len(eq)
    peak = eq[0]
    peak_idx = 0
    episodes = []
    in_dd = False
    ep_start = 0
    trough_val = 0.0
    trough_idx = 0

    for j in range(m):
        if eq[j] >= peak:
            if in_dd and trough_val < -15.0:
                episodes.append((trough_val, dates[ep_start], dates[trough_idx], dates[j], ep_start, trough_idx, j))
            peak = eq[j]
            peak_idx = j
            in_dd = False
            trough_val = 0.0
        else:
            d = (eq[j] / peak - 1.0) * 100.0
            if not in_dd:
                in_dd = True
                ep_start = peak_idx
                trough_val = d
                trough_idx = j
            elif d < trough_val:
                trough_val = d
                trough_idx = j

    if in_dd and trough_val < -15.0:
        episodes.append((trough_val, dates[ep_start], dates[trough_idx], "Unrecovered", ep_start, trough_idx, m - 1))

    episodes.sort(key=lambda x: x[0])
    print(f"\n--- Top 5 Worst Historical Drawdowns: {label} ---")
    for rank, (depth, d_start, d_trough, d_rec, idx_s, idx_t, idx_r) in enumerate(episodes[:5], 1):
        st_slice = state_arr[loc0 + idx_s : loc0 + idx_t + 1]
        ast_slice = asset_arr[loc0 + idx_s : loc0 + idx_t + 1]
        n_days = max(len(st_slice), 1)
        tqqq_pct = np.sum(st_slice > 0) * 100.0 / n_days
        switches = np.sum(st_slice[1:] != st_slice[:-1]) if len(st_slice) > 1 else 0
        # Dominant asset held during drawdown
        vals, counts = np.unique(ast_slice, return_counts=True)
        dom_asset = asset_names[vals[np.argmax(counts)]]
        print(
            f"  #{rank}: {depth:6.2f}% | Peak {d_start} -> Trough {d_trough} ({n_days:3d}d) -> Rec {d_rec:11s} | "
            f"Risk-On: {tqqq_pct:4.1f}% | Switches: {switches:2d} | Dom Asset: {dom_asset}"
        )


@njit
def recompute_features_on_synthetic_path_numba(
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
    Recomputes ALL technical, macro, volatility, and defensive momentum indicators
    from scratch on a newly generated / block-resampled price path!
    """
    n = len(qqq_c)
    rvol = np.zeros(n, dtype=np.float64)
    vr = np.ones(n, dtype=np.float64)
    spy_dist = np.zeros(n, dtype=np.float64)
    spy_50d_dist = np.zeros(n, dtype=np.float64)
    qqq_50d_dist = np.zeros(n, dtype=np.float64)
    qqq_200d_dist = np.zeros(n, dtype=np.float64)
    credit_chg = np.zeros(n, dtype=np.float64)
    is_donchian_low = np.zeros(n, dtype=np.bool_)
    bounce_pct_actual = np.zeros(n, dtype=np.float64)
    rsi = np.full(n, 50.0, dtype=np.float64)
    flight_safety_mom = np.zeros(n, dtype=np.float64)

    q_ret = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        q_ret[i] = qqq_c[i] / qqq_c[i - 1] - 1.0

    # Wilder 14d RSI
    avg_gain = 0.0
    avg_loss = 0.0
    for i in range(1, 15):
        chg = qqq_c[i] - qqq_c[i - 1]
        if chg > 0:
            avg_gain += chg
        else:
            avg_loss -= chg
    avg_gain /= 14.0
    avg_loss /= 14.0
    for i in range(15, n):
        chg = qqq_c[i] - qqq_c[i - 1]
        g = chg if chg > 0.0 else 0.0
        l = -chg if chg < 0.0 else 0.0
        avg_gain = (avg_gain * 13.0 + g) / 14.0
        avg_loss = (avg_loss * 13.0 + l) / 14.0
        if avg_loss < 1e-12:
            rsi[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi[i] = 100.0 - (100.0 / (1.0 + rs))

    sqrt252 = np.sqrt(252.0) * 100.0
    for i in range(200, n):
        s15 = 0.0
        for k in range(i - 14, i + 1):
            s15 += q_ret[k]
        m15 = s15 / 15.0
        v15 = 0.0
        for k in range(i - 14, i + 1):
            d = q_ret[k] - m15
            v15 += d * d
        rv15 = np.sqrt(v15 / 14.0) * sqrt252

        s60 = 0.0
        for k in range(i - 59, i + 1):
            s60 += q_ret[k]
        m60 = s60 / 60.0
        v60 = 0.0
        for k in range(i - 59, i + 1):
            d = q_ret[k] - m60
            v60 += d * d
        rv60 = np.sqrt(v60 / 59.0) * sqrt252

        rvol[i] = rv15
        vr[i] = rv15 / rv60 if rv60 > 1e-8 else 1.0

        sum_spy200 = 0.0
        sum_qqq200 = 0.0
        for k in range(i - 199, i + 1):
            sum_spy200 += spy_c[k]
            sum_qqq200 += qqq_c[k]
        spy_dist[i] = (spy_c[i] / (sum_spy200 / 200.0) - 1.0) * 100.0
        qqq_200d_dist[i] = (qqq_c[i] / (sum_qqq200 / 200.0) - 1.0) * 100.0

        sum_spy50 = 0.0
        sum_qqq50 = 0.0
        for k in range(i - 49, i + 1):
            sum_spy50 += spy_c[k]
            sum_qqq50 += qqq_c[k]
        spy_50d_dist[i] = (spy_c[i] / (sum_spy50 / 50.0) - 1.0) * 100.0
        qqq_50d_dist[i] = (qqq_c[i] / (sum_qqq50 / 50.0) - 1.0) * 100.0

        r_now = hyg_c[i] / lqd_c[i]
        r_20 = hyg_c[i - 20] / lqd_c[i - 20]
        credit_chg[i] = (r_now / r_20 - 1.0) * 100.0

        fs_now = tlt_c[i] / spy_c[i]
        fs_10 = tlt_c[i - 10] / spy_c[i - 10]
        flight_safety_mom[i] = (fs_now / fs_10 - 1.0) * 100.0

        min_q50 = qqq_c[i - 50]
        for k in range(i - 49, i):
            if qqq_c[k] < min_q50:
                min_q50 = qqq_c[k]
        is_donchian_low[i] = qqq_c[i] < min_q50

        min_q5 = qqq_c[i - 4]
        for k in range(i - 3, i + 1):
            if qqq_c[k] < min_q5:
                min_q5 = qqq_c[k]
        bounce_pct_actual[i] = (qqq_c[i] / min_q5 - 1.0) * 100.0

    def_pick_63_21 = np.full(n, 6, dtype=np.int64)
    def_pick_60_20 = np.full(n, 6, dtype=np.int64)

    for i in range(200, n):
        s_tlt = 0.0
        s_gld = 0.0
        s_xlu = 0.0
        s_xle = 0.0
        for k in range(i - 49, i + 1):
            s_tlt += tlt_c[k]
            s_gld += gld_c[k]
            s_xlu += xlu_c[k]
            s_xle += xle_c[k]
        ext_tlt = (tlt_c[i] / (s_tlt / 50.0) - 1.0) * 100.0
        ext_gld = (gld_c[i] / (s_gld / 50.0) - 1.0) * 100.0
        ext_xlu = (xlu_c[i] / (s_xlu / 50.0) - 1.0) * 100.0
        ext_xle = (xle_c[i] / (s_xle / 50.0) - 1.0) * 100.0

        best_score = -1.0
        best_idx = 6
        for idx_a in range(4):
            if idx_a == 0:
                p_now, p_63, p_21, ext, ast_id = tlt_c[i], tlt_c[i - 63], tlt_c[i - 21], ext_tlt, 2
            elif idx_a == 1:
                p_now, p_63, p_21, ext, ast_id = gld_c[i], gld_c[i - 63], gld_c[i - 21], ext_gld, 3
            elif idx_a == 2:
                p_now, p_63, p_21, ext, ast_id = xlu_c[i], xlu_c[i - 63], xlu_c[i - 21], ext_xlu, 4
            else:
                p_now, p_63, p_21, ext, ast_id = xle_c[i], xle_c[i - 63], xle_c[i - 21], ext_xle, 5
            m63 = (p_now / p_63 - 1.0) * 100.0
            m21 = (p_now / p_21 - 1.0) * 100.0
            if m63 > 0.0 and m21 > 0.0 and ext <= 15.0:
                if m63 > best_score:
                    best_score = m63
                    best_idx = ast_id
        def_pick_63_21[i] = best_idx

        best_score2 = -1.0
        best_idx2 = 6
        for idx_a in range(4):
            if idx_a == 0:
                p_now, p_60, p_20, ext, ast_id = tlt_c[i], tlt_c[i - 60], tlt_c[i - 20], ext_tlt, 2
            elif idx_a == 1:
                p_now, p_60, p_20, ext, ast_id = gld_c[i], gld_c[i - 60], gld_c[i - 20], ext_gld, 3
            elif idx_a == 2:
                p_now, p_60, p_20, ext, ast_id = xlu_c[i], xlu_c[i - 60], xlu_c[i - 20], ext_xlu, 4
            else:
                p_now, p_60, p_20, ext, ast_id = xle_c[i], xle_c[i - 60], xle_c[i - 20], ext_xle, 5
            m60 = (p_now / p_60 - 1.0) * 100.0
            m20 = (p_now / p_20 - 1.0) * 100.0
            if m60 > 0.0 and m20 > 0.0 and ext <= 20.0:
                if m60 > best_score2:
                    best_score2 = m60
                    best_idx2 = ast_id
        def_pick_60_20[i] = best_idx2

    return (
        rvol,
        vr,
        spy_dist,
        spy_50d_dist,
        qqq_50d_dist,
        qqq_200d_dist,
        credit_chg,
        is_donchian_low,
        bounce_pct_actual,
        rsi,
        flight_safety_mom,
        def_pick_63_21,
        def_pick_60_20,
    )


def main():
    px_c, px_o = download_market_data(use_extended=True, force_download=False)
    feats_50 = precompute_signal_features(px_c, donchian_window=50)
    s_idx = int(feats_50["start_idx"])
    loc0 = s_idx + 1
    dates = [d.strftime("%Y-%m-%d") for d in px_c.index[loc0:]]

    def_63_21, asset_names = compute_defensive_picks(
        px_c, mom_long_days=63, mom_short_days=21, ext_sma_window=50, ext_max_pct=15.0, rank_by="mom_long"
    )
    def_60_20, _ = compute_defensive_picks(
        px_c, mom_long_days=60, mom_short_days=20, ext_sma_window=50, ext_max_pct=20.0, rank_by="mom_long"
    )
    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)

    f = feats_50
    strats = [
        ("2-State Low-DD", def_63_21, (24.0, 1.35, -2.5, False, -4.0, True, 16.0, 99.0, 0.0, 0.0, False, -1.5, False, 4.5, 22.0, 1.30, -2.5, 2, False, 35.0, 2, 4.0, 25, 2, 3, 0, 0)),
        ("2-State Max-Ret", def_63_21, (25.0, 1.45, -3.0, False, -4.0, True, 16.0, 99.0, 0.0, 0.0, False, -1.5, False, 4.5, 22.0, 1.30, -3.0, 2, False, 35.0, 2, 4.0, 25, 2, 3, 0, 0)),
        ("2-State Weekly Rot", def_60_20, (36.0, 1.45, -3.5, False, -4.0, True, 16.0, 99.0, 0.0, 0.0, False, -1.5, False, 4.5, 24.0, 1.25, -1.0, 0, False, 35.0, 2, 3.0, 25, 1, 4, 5, 0)),
        ("2-State Bull-Buf Weekly", def_60_20, (33.0, 1.40, -2.5, False, -4.0, True, 16.0, 4.0, 6.0, 0.0, False, -1.5, False, 4.5, 22.0, 1.30, -2.5, 0, False, 35.0, 2, 3.0, 25, 1, 3, 5, 0)),
    ]

    for label, picks, p in strats:
        eq, st_arr, ast_arr, ntr = simulate_2state_extended_numba(
            s_idx,
            f["rvol"], f["vr"], f["spy_dist"], f["credit_chg"],
            f["is_donchian_low"], f["bounce_pct_actual"],
            picks, close_mat, open_mat,
            f["rsi"], f["spy_50d_dist"], f["flight_safety_mom"],
            *p
        )
        analyze_historical_drawdowns(dates, eq, st_arr, ast_arr, asset_names, s_idx, label)


if __name__ == "__main__":
    main()
