"""
Test the 3 Pure Logical & Structural Fixes Across All 14 Historical Episodes & Stress Tests
===========================================================================================
1. Logical Fix 1 (True Donchian Recovery Enforcement):
   In the old engine, `donchian_rec_mode == 2` wrote `ok = core_ok or (rec_ok and ...)`,
   which meant that whenever a 50d Donchian breakdown occurred at moderate volatility
   (`RVol < 22%`, as in 2004 and 2005), `core_ok` was already True, so the strategy
   ignored `via_donchian` and re-entered TQQQ 3 days later while QQQ was still -6% below
   its 50d SMA without any bounce!
   Fix: When `via_donchian` is True, `rec_ok` (V-bounce + trend reclaim OR timeout) AND
   `not is_donchian_low[i]` is mandatory.

2. Logical Fix 2 (Defensive Sleeve Hold-While-Trending / Anti-Ping-Pong Hysteresis):
   In Summer 2010, TLT and GLD both rose +12%, yet weekly re-ranking lost -15.4% by
   ping-ponging `GLD -> TLT -> GLD -> TLT` every 10 days and selling TLT whenever a
   flight-to-safety rally pushed it past the entry extension cap.
   Fix: Once holding a defensive asset (TLT, GLD, XLU, XLE), keep holding it as long as
   its own trend remains positive (`mom_60 > 0` and `mom_20 > 0` and `price > SMA_50`),
   and only rotate when the held asset's trend weakens (`mom_20 <= 0` or `price < SMA_50`)!

3. Logical Fix 3 (Intermediate 50d Breakdown + Expanding Volatility Early Guard):
   When QQQ breaks `<-2.2%` below its 50d SMA AND SPY breaks `<-1.0%` below its 50d SMA
   WITH expanding volatility (`VR > 1.20`), de-risk early rather than waiting for SPY's
   lagging 200d SMA to break at the bottom of a flash crash (e.g. Aug 2015).
"""

import math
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
    simulate_2state_extended_numba,
    compute_metrics_numba,
)
from src.inspect_all_crashes_and_true_generalization import max_dd_in_window
from src.diagnose_crash_overfitting_and_better_models import analyze_historical_drawdowns


@njit
def compute_defensive_hold_valid_mask_numba(
    tlt_c: np.ndarray,
    gld_c: np.ndarray,
    xlu_c: np.ndarray,
    xle_c: np.ndarray,
    mom_long_days: int = 60,
    mom_short_days: int = 20,
):
    """
    Computes whether each defensive asset (2=TLT, 3=GLD, 4=XLU, 5=XLE) still has an intact
    uptrend (`mom_long > 0` and `mom_short > 0` and `price >= SMA_50`), so an already-held
    defensive winner is NOT dumped due to entry-extension caps or 0.1% rank flip-flops!
    """
    n = len(tlt_c)
    hold_valid = np.zeros((n, 7), dtype=np.bool_)
    hold_valid[:, 6] = True  # BIL cash is if nothing else qualifies

    for i in range(90, n):
        for a in range(4):
            if a == 0:
                arr, aid = tlt_c, 2
            elif a == 1:
                arr, aid = gld_c, 3
            elif a == 2:
                arr, aid = xlu_c, 4
            else:
                arr, aid = xle_c, 5

            s50 = 0.0
            for k in range(i - 49, i + 1):
                s50 += arr[k]
            sma50 = s50 / 50.0
            ml = (arr[i] / arr[i - mom_long_days] - 1.0) * 100.0
            ms = (arr[i] / arr[i - mom_short_days] - 1.0) * 100.0
            if ml > 0.0 and ms > 0.0 and arr[i] >= sma50 * 0.99:
                hold_valid[i, aid] = True

    return hold_valid


@njit
def simulate_logical_fixed_regime_numba(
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
    def_hold_valid: np.ndarray,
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
    # The 3 Logical / Structural Fixes
    fix1_true_donchian_rec: bool,
    fix2_def_anti_pingpong: bool,
    fix3_interm_vol_exit: bool,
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

        # Fix 1a: Honor 50d Donchian low unconditionally if QQQ < 50d SMA (no RVol>=16% blind spot in low-vol bleeds like 2005!)
        di = is_donchian_low[i] and ((ri >= 16.0) or (fix1_true_donchian_rec and q50 < -1.0))
        bi = bounce_pct_actual[i] >= recovery_bounce_pct

        # Bull RVol buffer ONLY when QQQ is also above its 50d SMA
        strong_bull = (si > bull_spy_thr) and ((not fix3_interm_vol_exit) or (q50 > -1.0))
        eff_exit_rvol = exit_rvol + (bull_rvol_buf if strong_bull else 0.0)

        # Fix 3: Intermediate 50d breakdown + expanding vol (VR > 1.20)
        interm_break = fix3_interm_vol_exit and (q50 < -2.2) and (s50 < -1.0) and (vi > 1.20)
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
            if di and not via_donchian:
                via_donchian = True
                via_interm = False

            if days_in >= min_hold_def and days_in_asset >= min_hold_def:
                core_ok = (ri < entry_rvol) and (vi < entry_vr) and (si > entry_spy)
                if fix3_interm_vol_exit:
                    core_ok = core_ok and not ((q50 < -2.2) and (s50 < -1.0) and (vi > 1.20))

                if via_interm:
                    reclaim_ok = (q50 > 0.4) and (si > exit_spy + 1.0) and (ri < exit_rvol * 0.90) and (vi < exit_vr * 0.92)
                    ok = (core_ok or reclaim_ok) and (not di)
                elif via_donchian:
                    if fix1_true_donchian_rec:
                        # Mandatory: cannot bypass via_donchian just because core_ok is True!
                        # Must have either (a) reclaimed 50d SMA (`q50 > -0.5%`), OR (b) bounced >= bounce_pct with QQQ50 > -3.0%, OR (c) 25d timeout when not making new lows
                        rec_ok = (q50 > -0.5) or (bi and q50 > -3.0) or (days_in >= recovery_timeout_days and q50 > -2.5)
                        ok = (not di) and rec_ok and (si > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15)
                    else:
                        rec_ok = bi or (days_in >= recovery_timeout_days)
                        ok = core_ok or (rec_ok and (si > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15))
                else:
                    ok = core_ok and (not (fix1_true_donchian_rec and di))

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
                curr_asset = 0
            else:
                curr_asset = def_pick_idx[i]
        else:
            if curr_state == 0 and rerank_def_days > 0 and days_in_asset >= min_hold_def and (days_in_asset % rerank_def_days == 0):
                cand = def_pick_idx[i]
                if cand != curr_asset:
                    if fix2_def_anti_pingpong:
                        # Only switch away from a currently held non-cash defensive asset if its own trend is no longer valid!
                        if curr_asset == 6 or (not def_hold_valid[i, curr_asset]):
                            curr_asset = cand
                            days_in_asset = 0
                    else:
                        curr_asset = cand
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
    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)

    qqq_s = px_c["QQQ"]
    qqq_50d = ((qqq_s / qqq_s.rolling(50).mean() - 1.0) * 100.0).fillna(0.0).values.astype(np.float64)
    qqq_200d = ((qqq_s / qqq_s.rolling(200).mean() - 1.0) * 100.0).fillna(0.0).values.astype(np.float64)

    hold_valid = compute_defensive_hold_valid_mask_numba(
        px_c["TLT"].values.astype(np.float64),
        px_c["GLD"].values.astype(np.float64),
        px_c["XLU"].values.astype(np.float64),
        px_c["XLE"].values.astype(np.float64),
        60, 20
    )

    models = [
        # (Name, ex_rv, ex_vr, ex_sp, b_thr, b_buf, en_rv, en_vr, en_sp, b_pct, tout, mh_t, mh_d, rrk, fix1, fix2, fix3)
        ("0. Bull-Buf Wk (Baseline)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, False, False, False),
        ("1. + Fix 1 Only (True Donchian Recovery Gate)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, True, False, False),
        ("2. + Fix 1 & Fix 2 (DEF Hold-While-Trending)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, True, True, False),
        ("3. + All 3 Fixes (Donchian + DEF Hold + Interm 50d)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, True, True, True),
        ("4. Pure Structural (No Bull-Buf + All 3 Fixes)", 33.0, 1.40, -2.5, 99.0, 0.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, True, True, True),
        ("5. Low-DD Structural (Exit RVol 26% + All 3 Fixes)", 26.0, 1.38, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 2, 3, 5, True, True, True),
    ]

    print("=" * 126)
    print(f"{'Model':54s} | {'Full CAGR':9s} | {'Full DD':8s} | {'Calmar':6s} | {'Syn 00-10 CAGR/DD':18s} | {'Act 10-26 CAGR/DD':18s}")
    print("-" * 126)
    eq_store = {}
    for m in models:
        name = m[0]
        args = m[1:]
        eq, st_a, ast_a, ntr = simulate_logical_fixed_regime_numba(
            s_idx, f["rvol"], f["vr"], f["spy_dist"], f["spy_50d_dist"], qqq_50d, qqq_200d,
            f["is_donchian_low"], f["bounce_pct_actual"], def_60_20, hold_valid, close_mat, open_mat, *args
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
