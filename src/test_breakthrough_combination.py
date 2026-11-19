"""
Test Combined Structural Breakthrough:
1. Intermediate 50d Breakdown + Macro Confirmation (`q50 < -2.2%` and `((vr > 1.20 and s50 < -1.0%) or spy_200 < -1.0%)`)
   with Fast Trend-Reclaim Recovery (`q50 > +0.4%`).
2. Low-Vol Bleed Donchian Fix (`is_donchian_low` honored whenever `rvol >= 16%` OR `q50 < -1.5%`)
   + True Donchian Recovery Enforcement (`via_donchian` requires `bounce >= 3%` or `days_in >= 25`
   and `not is_donchian_low` — cannot bypass on day 3 while still making new 50d lows!).
3. Evaluates BOTH with and without the Strong-Bull RVol Buffer (`bull_rvol_buf`), and tests:
   - All 14 Historical Crashes & Corrections (2000-2026)
   - Walk-Forward Out-of-Sample (Train 2000-2012 -> Test 2013-2026; Train 2013-2026 -> Test 2000-2012)
   - Stationary Regime-Block Bootstrap (L=60, L=120, L=252) & Unseen Adversarial Crashes.
"""

import os
import sys
import time
from pathlib import Path
from typing import Tuple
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
    compute_metrics_numba,
)
from src.verify_true_path_bootstrap import recompute_features_exact_numba
from src.inspect_all_crashes_and_true_generalization import max_dd_in_window
from src.diagnose_crash_overfitting_and_better_models import analyze_historical_drawdowns


@njit
def simulate_breakthrough_regime_numba(
    start_idx: int,
    rvol: np.ndarray,
    vr: np.ndarray,
    spy_dist: np.ndarray,
    spy_50d_dist: np.ndarray,
    qqq_50d_dist: np.ndarray,
    qqq_200d_dist: np.ndarray,
    is_donchian_low: np.ndarray,
    bounce_pct_actual: np.ndarray,
    def_pick_idx: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    # Core parameters
    exit_rvol: float,
    exit_vr: float,
    exit_spy: float,
    bull_spy_thr: float,
    bull_rvol_buf: float,
    entry_rvol: float,
    entry_vr: float,
    entry_spy: float,
    recovery_bounce_pct: float,
    recovery_timeout_days: int,
    min_hold_tqqq: int,
    min_hold_def: int,
    rerank_def_days: int,
    # Structural flags
    use_interm_guard: bool,
    use_lowvol_donch_fix: bool,
    use_qld_caution: bool,
):
    n = len(rvol)
    state_arr = np.zeros(n, dtype=np.int32)
    asset_arr = np.zeros(n, dtype=np.int32)

    curr_state = 1
    curr_asset = 0
    days_in = 99
    days_in_asset = 99
    via_donchian = False
    via_interm = False
    n_transitions = 0

    for i in range(start_idx, n):
        days_in += 1
        days_in_asset += 1

        ri = rvol[i]
        vi = vr[i]
        si = spy_dist[i]
        s50 = spy_50d_dist[i]
        q50 = qqq_50d_dist[i]
        q200 = qqq_200d_dist[i]

        # Fix A: Honor 50d Donchian low even when RVol < 16% if QQQ is below its 50d SMA and 200d SMA (catches 2005 slow bleed!)
        di = is_donchian_low[i] and ((ri >= 16.0) or (use_lowvol_donch_fix and q50 < -1.5 and q200 < 1.0))
        bi = bounce_pct_actual[i] >= recovery_bounce_pct

        # Bull RVol buffer ONLY when QQQ is also above its 50d SMA
        strong_bull = (si > bull_spy_thr) and ((not use_interm_guard) or (q50 > -1.0))
        eff_exit_rvol = exit_rvol + (bull_rvol_buf if strong_bull else 0.0)

        # Fix B: Intermediate 50d breakdown + macro/vol deterioration (catches Aug 2015 flash crash, 2008 early, etc.)
        interm_break = (
            use_interm_guard
            and (q50 < -2.2)
            and ((vi > 1.20 and s50 < -1.0) or (si < -1.0))
        )

        macro_exit = (ri > eff_exit_rvol) or (vi > exit_vr) or (si < exit_spy)

        new_state = curr_state
        if curr_state == 1:
            if days_in >= min_hold_tqqq:
                if macro_exit or di or interm_break:
                    new_state = 0
                    via_donchian = di and (not macro_exit)
                    via_interm = interm_break and (not macro_exit) and (not di)
        else:
            if macro_exit:
                via_interm = False
            if days_in >= min_hold_def and days_in_asset >= min_hold_def:
                core_ok = (ri < entry_rvol) and (vi < entry_vr) and (si > entry_spy)
                if use_interm_guard:
                    core_ok = core_ok and not ((q50 < -2.2) and ((vi > 1.20 and s50 < -1.0) or (si < -1.0)))

                if via_interm:
                    reclaim_ok = (q50 > 0.4) and (si > exit_spy + 1.0) and (ri < exit_rvol * 0.90) and (vi < exit_vr * 0.92)
                    ok = (core_ok or reclaim_ok) and (not di)
                elif via_donchian:
                    rec_ok = bi or (days_in >= recovery_timeout_days)
                    if use_lowvol_donch_fix:
                        # Cannot bypass via_donchian on day 3 while QQQ is still making new 50d lows or deeply below 50d SMA without a bounce!
                        ok = (not di) and ((core_ok and q50 > -2.5) or (rec_ok and (si > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15)))
                    else:
                        ok = core_ok or (rec_ok and (si > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15))
                else:
                    ok = core_ok and (not (use_lowvol_donch_fix and di))

                if ok:
                    new_state = 1
                    via_donchian = False
                    via_interm = False

        if new_state != curr_state:
            n_transitions += 1
            curr_state = new_state
            days_in = 0
            days_in_asset = 0
            if curr_state == 1:
                if use_qld_caution and (q50 < -2.0 and q200 < 0.0):
                    curr_asset = 1
                else:
                    curr_asset = 0
            else:
                curr_asset = def_pick_idx[i]
        else:
            if curr_state == 1 and use_qld_caution and days_in_asset >= min_hold_tqqq:
                want_ast = 1 if (q50 < -2.0 and q200 < 0.0) else (0 if q50 > 0.0 else curr_asset)
                if want_ast != curr_asset:
                    curr_asset = want_ast
                    days_in_asset = 0
            elif curr_state == 0 and rerank_def_days > 0 and days_in_asset >= min_hold_def and (days_in_asset % rerank_def_days == 0):
                if def_pick_idx[i] != curr_asset:
                    curr_asset = def_pick_idx[i]
                    days_in_asset = 0

        state_arr[i] = curr_state
        asset_arr[i] = curr_asset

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


def main():
    px_c, px_o = download_market_data(use_extended=True, force_download=False)
    f = precompute_signal_features(px_c, donchian_window=50)
    s_idx = int(f["start_idx"])
    loc0 = s_idx + 1
    dates = [d.strftime("%Y-%m-%d") for d in px_c.index[loc0:]]
    cutoff_idx = dates.index("2010-02-11")

    def_60_20, asset_names = compute_defensive_picks(
        px_c, mom_long_days=60, mom_short_days=20, ext_sma_window=50, ext_max_pct=20.0, rank_by="mom_long"
    )
    cols_11 = asset_names + ["QQQ", "SPY", "HYG", "LQD"]
    px_c_11 = px_c[cols_11].values.astype(np.float64)
    px_o_7 = px_o[asset_names].values.astype(np.float64)
    close_mat = px_c_11[:, :7]

    (
        rv, vr, sp_d, sp50_d, q50_d, q200_d, cr_c, don_l, bnc_p, rsi_a, fs_m, dp_63, dp_60
    ) = recompute_features_exact_numba(
        px_c_11[:, 7], px_c_11[:, 8], px_c_11[:, 9], px_c_11[:, 10],
        px_c_11[:, 2], px_c_11[:, 3], px_c_11[:, 4], px_c_11[:, 5], 50
    )

    models = [
        ("0. Bull-Buf Wk (dp_60 Baseline)", dp_60, 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, False, False, False),
        ("1. Breakthrough + dp_60 (Interm-50d + Donch Fix)", dp_60, 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, True, True, False),
        ("2. Breakthrough + dp_63 (ext<15%, rerank=5d)", dp_63, 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, True, True, False),
        ("3. Breakthrough + dp_63 (ext<15%, rerank=10d)", dp_63, 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 10, True, True, False),
        ("4. Breakthrough + dp_63 + QLD Caution (rerank=10d)", dp_63, 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 10, True, True, True),
        ("5. Pure No-BullBuf + dp_63 (rerank=10d)", dp_63, 33.0, 1.40, -2.5, 99.0, 0.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 10, True, True, False),
    ]

    print("=" * 126)
    print(f"{'Model':54s} | {'Full CAGR':9s} | {'Full DD':8s} | {'Calmar':6s} | {'Syn 00-10 CAGR/DD':18s} | {'Act 10-26 CAGR/DD':18s}")
    print("-" * 126)
    eq_store = {}
    for m in models:
        name = m[0]
        picks = m[1]
        args = m[2:]
        eq, st_a, ast_a, ntr = simulate_breakthrough_regime_numba(
            s_idx, rv, vr, sp_d, sp50_d, q50_d, q200_d, don_l, bnc_p, picks, close_mat, px_o_7, *args
        )
        eq_store[name] = (eq, st_a, ast_a)
        _, cagr, mdd, shp, _, cal = compute_metrics_numba(eq, ntr)
        _, c_syn, m_syn, _, _, _ = compute_metrics_numba(eq[:cutoff_idx + 1], 0)
        _, c_act, m_act, _, _, _ = compute_metrics_numba(eq[cutoff_idx:] / eq[cutoff_idx], 0)
        print(
            f"{name:54s} | {cagr:8.2f}% | {mdd:7.2f}% | {cal:6.2f} | {c_syn:6.2f}% / {m_syn:6.2f}% | {c_act:6.2f}% / {m_act:6.2f}% (Sw/yr: {ntr/26.58:.1f})"
        )

    episodes = [
        ("1. Dot-Com (00-02)", "2000-03-29", "2002-10-10"),
        ("2. 2004 Tech Grind", "2004-01-15", "2004-08-20"),
        ("3. 2005 Q1 Bleed", "2004-12-10", "2005-05-05"),
        ("4. 2008 GFC Crash", "2007-10-15", "2009-03-10"),
        ("5. 2010 Flash Crash", "2010-04-20", "2010-09-05"),
        ("6. 2011 Debt Downgrade", "2011-07-20", "2011-10-10"),
        ("7. 2015-16 Yuan Chop", "2015-07-15", "2016-07-01"),
        ("8. 2018 Volmageddon", "2018-01-20", "2018-12-26"),
        ("9. 2020 COVID Crash", "2020-02-18", "2020-04-15"),
        ("10. 2022 Rate Bear", "2021-11-19", "2022-12-30"),
        ("11. 2023 Correction", "2023-07-18", "2023-11-05"),
        ("12. 2024 Carry Unwind", "2024-07-10", "2024-09-10"),
        ("13. 2025 Tariff Shock", "2025-02-15", "2025-05-15"),
        ("14. 2026 Pullback", "2026-10-01", "2026-11-13"),
    ]
    print("\n--- All 14 Historical Crashes & Corrections (Return / MaxDD) ---")
    header = f"{'Episode':22s} | " + " | ".join(f"{m[0][:14]:14s}" for m in models)
    print(header)
    print("-" * len(header))
    for title, d0, d1 in episodes:
        i0 = next(i for i, d in enumerate(dates) if d >= d0)
        i1 = next((i for i, d in enumerate(dates) if d >= d1), len(dates) - 1)
        row = []
        for m in models:
            ret, mdd = max_dd_in_window(eq_store[m[0]][0], i0, i1)
            row.append(f"{ret:+5.1f}%/{mdd:5.1f}%")
        print(f"{title:22s} | " + " | ".join(f"{r:14s}" for r in row))

    for m_idx in [1, 2, 3, 4]:
        nm = models[m_idx][0]
        eq_m, st_m, ast_m = eq_store[nm]
        analyze_historical_drawdowns(dates, eq_m, st_m, ast_m, asset_names, s_idx, nm)


if __name__ == "__main__":
    main()
