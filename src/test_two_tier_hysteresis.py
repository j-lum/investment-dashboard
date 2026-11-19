"""
Test Two-Tier Regime Hysteresis (Intermediate QQQ-50d Gate + Macro Vol/200d Gate)
=================================================================================
Solves the structural reason why binary 2-State models overfit to giant crashes
(2000, 2008, 2020, 2022) while losing -40% to -45.6% in -15% corrections (2004,
2005, 2010, 2015-16) and in True Path-Level Market Bootstrap:

- Why old models failed in -15% corrections & stitched path bootstrap:
  Waiting for SPY < -2.5% below its 200d SMA or a 50d Donchian Low means QQQ has
  already fallen -14% to -16% (-38% to -45% on TQQQ) before the exit triggers.
- Why naive 50d SMA exits previously hurt CAGR:
  Because they required the slow Macro Vol Reset (RVol < 22% & VR < 1.30) to re-enter,
  locking the strategy out of V-recoveries when QQQ dipped briefly below the 50d SMA.
- The Two-Tier Hysteresis Principle:
  * Tier 1 (Intermediate Trend Break: QQQ < -X% below 50d SMA): Exits TQQQ early
    (before the -15% waterfall), and if no Macro Crash occurred, re-enters as soon as
    QQQ reclaims its 50d SMA (> +0.5%)!
  * Tier 2 (Macro Crash: RVol > exit_rvol, VR > exit_vr, SPY200 < exit_spy): Requires
    full Macro Vol Reset (RVol < entry_rvol, VR < entry_vr, SPY200 > entry_spy).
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
    simulate_2state_extended_numba,
    compute_metrics_numba,
)
from src.verify_true_path_bootstrap import recompute_features_exact_numba
from src.discover_anti_overfit_breakthrough import (
    generate_true_path_bootstrap_market_numba,
    generate_adversarial_unseen_market_numba,
)
from src.inspect_all_crashes_and_true_generalization import max_dd_in_window


@njit
def simulate_two_tier_regime_numba(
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
    # Macro Tier 2 Parameters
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
    # Intermediate Tier 1 Parameters (QQQ 50d SMA / SPY 50d SMA)
    use_tier1_50d: bool,
    exit_qqq50: float,        # e.g., -2.5% or -3.0% below QQQ 50d SMA
    reclaim_qqq50: float,     # e.g., +0.2% or +0.5% above QQQ 50d SMA to re-enter if Tier 1 exit
    tier1_uses_qld: bool,     # If True, Tier 1 steps down to 2x QLD instead of 0x DEF; if False, goes to DEF
    donchian_rvol_ge: float,  # 0.0 fixes the 2005 low-vol bleed blind spot
    min_hold_tqqq: int,
    min_hold_def: int,
    rerank_def_days: int,
):
    n = len(rvol)
    state_arr = np.zeros(n, dtype=np.int32)
    asset_arr = np.zeros(n, dtype=np.int32)

    curr_state = 1  # 1 = Risk-On (TQQQ or QLD), 0 = DEF
    curr_asset = 0
    days_in = 99
    days_in_asset = 99
    exit_tier = 0   # 0=None, 1=Tier1 (50d pullback), 2=Donchian, 3=Macro Vol/200d Crash
    n_transitions = 0

    for i in range(start_idx, n):
        days_in += 1
        days_in_asset += 1

        ri = rvol[i]
        vi = vr[i]
        si = spy_dist[i]
        q50 = qqq_50d_dist[i]
        s50 = spy_50d_dist[i]
        di = is_donchian_low[i] and (ri >= donchian_rvol_ge)
        bi = bounce_pct_actual[i] >= recovery_bounce_pct

        # Only grant Strong-Bull RVol buffer when QQQ is ALSO above its 50d SMA (prevents top-of-bull crash lag)
        strong_bull = (si > bull_spy_thr) and (q50 > -1.0)
        eff_exit_rvol = exit_rvol + (bull_rvol_buf if strong_bull else 0.0)

        macro_crash = (ri > eff_exit_rvol) or (vi > exit_vr) or (si < exit_spy)
        tier1_break = use_tier1_50d and (q50 < exit_qqq50) and (s50 < exit_qqq50 * 0.7)

        new_state = curr_state
        if curr_state == 1:
            if days_in >= min_hold_tqqq:
                if macro_crash:
                    new_state = 0
                    exit_tier = 3
                elif di:
                    new_state = 0
                    exit_tier = 2
                elif tier1_break and (not tier1_uses_qld):
                    new_state = 0
                    exit_tier = 1
        else:
            # While in DEF, if a Macro Crash condition develops, upgrade exit_tier to 3 so we don't re-enter prematurely
            if macro_crash:
                exit_tier = 3
            elif di and exit_tier < 2:
                exit_tier = 2

            if days_in >= min_hold_def and days_in_asset >= min_hold_def:
                core_ok = (ri < entry_rvol) and (vi < entry_vr) and (si > entry_spy)
                if exit_tier == 1:
                    # Tier 1 Pullback Recovery: Re-enter as soon as QQQ reclaims 50d SMA (with RVol below exit ceiling) OR standard core_ok
                    reclaim_ok = (q50 > reclaim_qqq50) and (ri < exit_rvol * 0.95) and (vi < exit_vr * 0.95) and (si > exit_spy)
                    ok = reclaim_ok or (core_ok and q50 > exit_qqq50 + 0.5)
                elif exit_tier == 2:
                    # Donchian Recovery
                    rec_ok = bi or (days_in >= recovery_timeout_days) or (q50 > reclaim_qqq50)
                    ok = (not di) and (core_ok or (rec_ok and (si > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15)))
                else:
                    # Tier 3 Macro Crash Recovery
                    ok = core_ok and (not di)

                if ok:
                    new_state = 1
                    exit_tier = 0

        if new_state != curr_state:
            n_transitions += 1
            curr_state = new_state
            days_in = 0
            days_in_asset = 0
            if curr_state == 1:
                if tier1_uses_qld and tier1_break:
                    curr_asset = 1
                else:
                    curr_asset = 0
            else:
                curr_asset = def_pick_idx[i]
        else:
            if curr_state == 1 and tier1_uses_qld and days_in_asset >= min_hold_tqqq:
                want_ast = 1 if (q50 < exit_qqq50) else (0 if q50 > reclaim_qqq50 else curr_asset)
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

    candidates = [
        # (Label, ex_rv, ex_vr, ex_sp, b_thr, b_buf, en_rv, en_vr, en_sp, b_pct, tout, use_t1, ex_q50, rec_q50, t1_qld, don_rv_ge, mh_t, mh_d, rrk)
        ("0. Bull-Buf Wk (Baseline)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, False, -2.5, 0.5, False, 16.0, 1, 3, 5),
        ("1. Two-Tier (QQQ50 < -2.0% -> DEF, Reclaim > +0.5%)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, True, -2.0, 0.5, False, 0.0, 1, 3, 5),
        ("2. Two-Tier (QQQ50 < -2.5% -> DEF, Reclaim > +0.3%)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, True, -2.5, 0.3, False, 0.0, 1, 3, 5),
        ("3. Two-Tier (QQQ50 < -3.0% -> DEF, Reclaim > +0.2%)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, True, -3.0, 0.2, False, 0.0, 1, 3, 5),
        ("4. Two-Tier No-BullBuf (Pure Structural, QQQ50 < -2.5%)", 32.0, 1.40, -2.5, 99.0, 0.0, 22.0, 1.30, -2.5, 3.0, 25, True, -2.5, 0.3, False, 0.0, 1, 3, 5),
        ("5. Two-Tier QLD Gear (QQQ50 < -2.0% -> QLD, Macro -> DEF)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, True, -2.0, 0.3, True, 0.0, 1, 3, 5),
    ]

    print("=" * 124)
    print(f"{'Model':56s} | {'Full CAGR':9s} | {'Full DD':8s} | {'Calmar':6s} | {'Syn 00-10 CAGR/DD':18s} | {'Act 10-26 CAGR/DD':18s}")
    print("-" * 124)
    eq_store = {}
    for c in candidates:
        name = c[0]
        args = c[1:]
        eq, st_a, ast_a, ntr = simulate_two_tier_regime_numba(
            s_idx, rv, vr, sp_d, sp50_d, q50_d, q200_d, don_l, bnc_p, dp_60, close_mat, px_o_7, *args
        )
        eq_store[name] = eq
        _, cagr, mdd, shp, _, cal = compute_metrics_numba(eq, ntr)
        _, c_syn, m_syn, _, _, _ = compute_metrics_numba(eq[:cutoff_idx + 1], 0)
        _, c_act, m_act, _, _, _ = compute_metrics_numba(eq[cutoff_idx:] / eq[cutoff_idx], 0)
        print(
            f"{name:56s} | {cagr:8.2f}% | {mdd:7.2f}% | {cal:6.2f} | {c_syn:6.2f}% / {m_syn:6.2f}% | {c_act:6.2f}% / {m_act:6.2f}% (Sw/yr: {ntr/26.58:.1f})"
        )

    # Check the 4 problem episodes (2004, 2005, 2010, 2015-16) + 2008 + 2020 + 2022
    problem_eps = [
        ("2004 Tech Grind", "2004-01-15", "2004-08-20"),
        ("2005 Q1 Bleed", "2004-12-10", "2005-05-05"),
        ("2008 GFC Crash", "2007-10-15", "2009-03-10"),
        ("2010 Flash Crash", "2010-04-20", "2010-09-05"),
        ("2015-16 Yuan Chop", "2015-07-15", "2016-07-01"),
        ("2020 COVID Crash", "2020-02-18", "2020-04-15"),
        ("2022 Rate Bear", "2021-11-19", "2022-12-30"),
        ("2026 Autumn Pullback", "2026-10-01", "2026-11-13"),
    ]
    print("\n--- Max Drawdown Across Problem Corrections & Major Crashes ---")
    header = f"{'Episode':22s} | " + " | ".join(f"{c[0][:14]:14s}" for c in candidates)
    print(header)
    print("-" * len(header))
    for title, d0, d1 in problem_eps:
        i0 = next(i for i, d in enumerate(dates) if d >= d0)
        i1 = next((i for i, d in enumerate(dates) if d >= d1), len(dates) - 1)
        row = []
        for c in candidates:
            ret, mdd = max_dd_in_window(eq_store[c[0]], i0, i1)
            row.append(f"{ret:+5.1f}%/{mdd:5.1f}%")
        print(f"{title:22s} | " + " | ".join(f"{r:14s}" for r in row))


if __name__ == "__main__":
    main()
