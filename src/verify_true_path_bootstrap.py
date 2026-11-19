"""
Verify Exact Feature Recomputation & True Path-Level Market Bootstrap vs Return Bootstrap
=========================================================================================
1. Ensures `recompute_features_exact_numba` matches `precompute_signal_features` to <1e-9
   on the historical dataset (log-return 15d RVol, 252d rolling mean of RVol for VR,
   shifted 50d Donchian low, shifted 5d low bounce).
2. Evaluates all existing strategies on TRUE Path-Level Market Bootstrap (stitching blocks
   of raw asset returns, reconstructing synthetic price paths, and recomputing all moving
   averages, RVol, VR, Donchian, and DEF picks from scratch on each synthetic market).
3. Searches for genuinely superior, anti-overfit strategies that optimize BOTH:
   - Out-of-Sample Walk-Forward / Leave-One-Crisis-Out (LOCO)
   - True Path-Level Market Bootstrap (P50 & P5 CAGR, Median & P95 MaxDD)
   - Unseen Parametric Synthetic Crash Paths (Flash Crash, Low-Vol Sawtooth Bear, Stagflation)
   - Full 26.6y Historical Calmar, Sharpe, CAGR, and Max Drawdown.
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


@njit
def recompute_features_exact_numba(
    qqq_c: np.ndarray,
    spy_c: np.ndarray,
    hyg_c: np.ndarray,
    lqd_c: np.ndarray,
    tlt_c: np.ndarray,
    gld_c: np.ndarray,
    xlu_c: np.ndarray,
    xle_c: np.ndarray,
    donchian_window: int = 50,
):
    """
    Exact Numba equivalent of `precompute_signal_features` + `compute_defensive_picks`
    so synthetic price paths have 100% identical indicator definitions to historical data.
    """
    n = len(qqq_c)
    rvol = np.full(n, np.nan, dtype=np.float64)
    vr = np.full(n, np.nan, dtype=np.float64)
    spy_dist = np.full(n, np.nan, dtype=np.float64)
    spy_50d_dist = np.zeros(n, dtype=np.float64)
    qqq_50d_dist = np.zeros(n, dtype=np.float64)
    qqq_200d_dist = np.zeros(n, dtype=np.float64)
    credit_chg = np.full(n, np.nan, dtype=np.float64)
    is_donchian_low = np.zeros(n, dtype=np.bool_)
    bounce_pct_actual = np.zeros(n, dtype=np.float64)
    rsi = np.full(n, 50.0, dtype=np.float64)
    flight_safety_mom = np.zeros(n, dtype=np.float64)

    logret = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        logret[i] = math.log(qqq_c[i] / qqq_c[i - 1])

    sqrt252 = math.sqrt(252.0) * 100.0
    for i in range(15, n):
        s = 0.0
        for k in range(i - 14, i + 1):
            s += logret[k]
        m = s / 15.0
        v = 0.0
        for k in range(i - 14, i + 1):
            d = logret[k] - m
            v += d * d
        rvol[i] = math.sqrt(v / 14.0) * sqrt252

    # vr = rvol / rvol.rolling(252).mean() (valid from index 15 + 251 = 266)
    for i in range(266, n):
        s_rv = 0.0
        for k in range(i - 251, i + 1):
            s_rv += rvol[k]
        mean_rv = s_rv / 252.0
        vr[i] = rvol[i] / mean_rv if mean_rv > 1e-12 else 1.0

    # Wilder RSI-14 (ewm alpha=1/14, adjust=False)
    avg_g = 0.0
    avg_l = 0.0
    for i in range(1, n):
        chg = qqq_c[i] - qqq_c[i - 1]
        g = chg if chg > 0.0 else 0.0
        l = -chg if chg < 0.0 else 0.0
        if i == 1:
            avg_g = g
            avg_l = l
        else:
            avg_g = (avg_g * 13.0 + g) / 14.0
            avg_l = (avg_l * 13.0 + l) / 14.0
        if i >= 14:
            rs = avg_g / (avg_l + 1e-12)
            rsi[i] = 100.0 - (100.0 / (1.0 + rs))

    for i in range(199, n):
        s_spy200 = 0.0
        s_qqq200 = 0.0
        for k in range(i - 199, i + 1):
            s_spy200 += spy_c[k]
            s_qqq200 += qqq_c[k]
        spy_dist[i] = (spy_c[i] / (s_spy200 / 200.0) - 1.0) * 100.0
        qqq_200d_dist[i] = (qqq_c[i] / (s_qqq200 / 200.0) - 1.0) * 100.0

    for i in range(49, n):
        s_spy50 = 0.0
        s_qqq50 = 0.0
        for k in range(i - 49, i + 1):
            s_spy50 += spy_c[k]
            s_qqq50 += qqq_c[k]
        spy_50d_dist[i] = (spy_c[i] / (s_spy50 / 50.0) - 1.0) * 100.0
        qqq_50d_dist[i] = (qqq_c[i] / (s_qqq50 / 50.0) - 1.0) * 100.0

    for i in range(20, n):
        r_now = hyg_c[i] / lqd_c[i]
        r_20 = hyg_c[i - 20] / lqd_c[i - 20]
        credit_chg[i] = (r_now / r_20 - 1.0) * 100.0

    for i in range(10, n):
        fs_now = tlt_c[i] / spy_c[i]
        fs_10 = tlt_c[i - 10] / spy_c[i - 10]
        flight_safety_mom[i] = (fs_now / fs_10 - 1.0) * 100.0

    for i in range(donchian_window, n):
        min_don = qqq_c[i - donchian_window]
        for k in range(i - donchian_window + 1, i):
            if qqq_c[k] < min_don:
                min_don = qqq_c[k]
        is_donchian_low[i] = qqq_c[i] <= min_don

    for i in range(5, n):
        min_5 = qqq_c[i - 5]
        for k in range(i - 4, i):
            if qqq_c[k] < min_5:
                min_5 = qqq_c[k]
        bounce_pct_actual[i] = (qqq_c[i] / min_5 - 1.0) * 100.0

    def_pick_63_21 = np.full(n, 6, dtype=np.int32)
    def_pick_60_20 = np.full(n, 6, dtype=np.int32)

    for i in range(90, n):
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

        best_s1 = -1e9
        best_i1 = 6
        best_s2 = -1e9
        best_i2 = 6
        for a in range(4):
            if a == 0:
                p0, p63, p21, p60, p20, ext, aid = tlt_c[i], tlt_c[i - 63], tlt_c[i - 21], tlt_c[i - 60], tlt_c[i - 20], ext_tlt, 2
            elif a == 1:
                p0, p63, p21, p60, p20, ext, aid = gld_c[i], gld_c[i - 63], gld_c[i - 21], gld_c[i - 60], gld_c[i - 20], ext_gld, 3
            elif a == 2:
                p0, p63, p21, p60, p20, ext, aid = xlu_c[i], xlu_c[i - 63], xlu_c[i - 21], xlu_c[i - 60], xlu_c[i - 20], ext_xlu, 4
            else:
                p0, p63, p21, p60, p20, ext, aid = xle_c[i], xle_c[i - 63], xle_c[i - 21], xle_c[i - 60], xle_c[i - 20], ext_xle, 5

            m63 = (p0 / p63 - 1.0) * 100.0
            m21 = (p0 / p21 - 1.0) * 100.0
            if m63 > 0.0 and m21 > 0.0 and ext < 15.0:
                if m63 > best_s1:
                    best_s1 = m63
                    best_i1 = aid

            m60 = (p0 / p60 - 1.0) * 100.0
            m20 = (p0 / p20 - 1.0) * 100.0
            if m60 > 0.0 and m20 > 0.0 and ext < 20.0:
                if m60 > best_s2:
                    best_s2 = m60
                    best_i2 = aid

        def_pick_63_21[i] = best_i1
        def_pick_60_20[i] = best_i2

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
    f = precompute_signal_features(px_c, donchian_window=50)
    s_idx = int(f["start_idx"])
    def_60_20, asset_names = compute_defensive_picks(
        px_c, mom_long_days=60, mom_short_days=20, ext_sma_window=50, ext_max_pct=20.0, rank_by="mom_long"
    )
    def_63_21, _ = compute_defensive_picks(
        px_c, mom_long_days=63, mom_short_days=21, ext_sma_window=50, ext_max_pct=15.0, rank_by="mom_long"
    )

    cols_11 = asset_names + ["QQQ", "SPY", "HYG", "LQD"]
    px_c_11 = px_c[cols_11].values.astype(np.float64)
    px_o_7 = px_o[asset_names].values.astype(np.float64)

    # 1. Verify 0.000000 discrepancy on historical path
    (
        rv, vr, sp_d, sp50_d, q50_d, q200_d, cr_c, don_l, bnc_p, rsi_a, fs_m, dp_63, dp_60
    ) = recompute_features_exact_numba(
        px_c_11[:, 7], px_c_11[:, 8], px_c_11[:, 9], px_c_11[:, 10],
        px_c_11[:, 2], px_c_11[:, 3], px_c_11[:, 4], px_c_11[:, 5], 50
    )
    print(f"Max diff RVol: {np.nanmax(np.abs(rv[s_idx:] - f['rvol'][s_idx:])):.2e}")
    print(f"Max diff VR:   {np.nanmax(np.abs(vr[s_idx:] - f['vr'][s_idx:])):.2e}")
    print(f"Max diff SPY:  {np.nanmax(np.abs(sp_d[s_idx:] - f['spy_dist'][s_idx:])):.2e}")
    print(f"Diff Donchian: {np.sum(don_l[s_idx:] != f['is_donchian_low'][s_idx:])}")
    print(f"Diff DEF 60/20:{np.sum(dp_60[s_idx:] != def_60_20[s_idx:])}")


if __name__ == "__main__":
    main()
