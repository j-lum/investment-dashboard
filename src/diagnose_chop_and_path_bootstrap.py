"""
Deep-Dive Diagnostic:
1. True Path-Level Market Bootstrap (recomputing indicators from scratch on stitched raw asset return blocks)
   vs Naive Return-Series Bootstrap.
2. Synthetic Parametric Market Generator (GARCH(1,1) + Merton Jump-Diffusion + Markov Regime-Switching)
   generating completely unseen crashes (never in historical data).
3. Leave-One-Crisis-Out (LOCO) & Anchored Walk-Forward Validation.
4. Why do 2004, 2010, and 2015-2016 cause -40% to -45% drawdowns, and what general (non-crash-fitted)
   mechanism fixes them?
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
from src.diagnose_crash_overfitting_and_better_models import (
    recompute_features_on_synthetic_path_numba,
)


def inspect_chop_episodes(px_c, feats, s_idx, eq, st_arr, ast_arr, asset_names):
    loc0 = s_idx + 1
    dates = [d.strftime("%Y-%m-%d") for d in px_c.index[loc0:]]
    windows = [
        ("2004 Tech Grind", "2004-01-15", "2004-08-20"),
        ("2005 Q1 Pullback", "2004-12-10", "2005-05-05"),
        ("2010 Flash Crash Chop", "2010-04-20", "2010-09-05"),
        ("2015-2016 Range Chop", "2015-07-15", "2016-07-01"),
    ]
    for title, d0, d1 in windows:
        i0 = next(i for i, d in enumerate(dates) if d >= d0)
        i1 = next(i for i, d in enumerate(dates) if d >= d1)
        sub_eq = eq[i0 : i1 + 1] / eq[i0]
        mdd = np.min((sub_eq / np.maximum.accumulate(sub_eq) - 1.0) * 100.0)
        sig_slice = slice(loc0 + i0 - 1, loc0 + i1)
        rv_sub = feats["rvol"][sig_slice]
        vr_sub = feats["vr"][sig_slice]
        spy_sub = feats["spy_dist"][sig_slice]
        spy50_sub = feats["spy_50d_dist"][sig_slice]
        rsi_sub = feats["rsi"][sig_slice]
        st_sub = st_arr[sig_slice]
        print(
            f"\n[{title}: {d0} -> {d1}] Window Ret: {(sub_eq[-1]-1)*100:+.1f}% | Window MaxDD: {mdd:.2f}%"
        )
        print(
            f"  RVol-15: min={np.min(rv_sub):.1f}%, med={np.median(rv_sub):.1f}%, max={np.max(rv_sub):.1f}% | "
            f"VR: med={np.median(vr_sub):.2f}, max={np.max(vr_sub):.2f} | "
            f"SPY200: min={np.min(spy_sub):.1f}%, med={np.median(spy_sub):.1f}% | "
            f"SPY50: min={np.min(spy50_sub):.1f}%, med={np.median(spy50_sub):.1f}% | "
            f"Time in TQQQ: {np.mean(st_sub > 0)*100:.1f}%"
        )
        # Print block-by-block P&L inside this window
        b_s = i0
        for j in range(i0 + 1, i1 + 1):
            st_prev = st_arr[loc0 + j - 2]
            st_cur = st_arr[loc0 + j - 1]
            ast_prev = ast_arr[loc0 + j - 2]
            ast_cur = ast_arr[loc0 + j - 1]
            if st_cur != st_prev or ast_cur != ast_prev or j == i1:
                blk_ret = (eq[j] / eq[b_s] - 1.0) * 100.0
                if abs(blk_ret) > 4.0:
                    sig_d = loc0 + b_s - 1
                    print(
                        f"    {dates[b_s]} -> {dates[j]} ({j-b_s:3d}d) | Hold {asset_names[ast_prev]:4s} | "
                        f"Ret: {blk_ret:+6.2f}% | Entry RVol={feats['rvol'][sig_d]:.1f}%, VR={feats['vr'][sig_d]:.2f}, SPY200={feats['spy_dist'][sig_d]:+.1f}%"
                    )
                b_s = j


def main():
    px_c, px_o = download_market_data(use_extended=True, force_download=False)
    f = precompute_signal_features(px_c, donchian_window=50)
    s_idx = int(f["start_idx"])
    def_60_20, asset_names = compute_defensive_picks(
        px_c, mom_long_days=60, mom_short_days=20, ext_sma_window=50, ext_max_pct=20.0, rank_by="mom_long"
    )
    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)

    p_bbw = (33.0, 1.40, -2.5, False, -4.0, True, 16.0, 4.0, 6.0, 0.0, False, -1.5, False, 4.5, 22.0, 1.30, -2.5, 0, False, 35.0, 2, 3.0, 25, 1, 3, 5, 0)
    eq, st_arr, ast_arr, _ = simulate_2state_extended_numba(
        s_idx,
        f["rvol"], f["vr"], f["spy_dist"], f["credit_chg"],
        f["is_donchian_low"], f["bounce_pct_actual"],
        def_60_20, close_mat, open_mat,
        f["rsi"], f["spy_50d_dist"], f["flight_safety_mom"],
        *p_bbw
    )
    inspect_chop_episodes(px_c, f, s_idx, eq, st_arr, ast_arr, asset_names)


if __name__ == "__main__":
    main()
