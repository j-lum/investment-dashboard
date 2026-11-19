"""
Test the General First-Principles Regime Rule Across All 14 Episodes & Synthetic Stress Tests
=============================================================================================
Principle:
Why did existing 2-State models suffer -40% to -48% drawdowns in 2004, 2005, 2010, and 2015-16
while avoiding 2000, 2008, 2020, and 2022?
Because they only checked SPY's 200-day SMA (`SPY < -2.5%`) and extreme RVol (`> 33-39%`):
  1. In 2004 and 2005, SPY stayed +4% to +5% above its 200d SMA while QQQ (the actual underlying
     of TQQQ!) fell below BOTH its 50-day SMA and its 200-day SMA at low volatility.
  2. In May 2010 and Aug 2015, QQQ broke below its 50-day SMA with expanding Volatility Ratio
     (VR > 1.20) days BEFORE the waterfall flash crash broke SPY's 200d SMA by -2.5%.

General Non-Overfitted Principle (Dual-Index & Volatility-Confirmed Intermediate Trend):
  - Check secular 200d trend on BOTH QQQ and SPY: `sec_trend = min(SPY_200d, QQQ_200d)`.
  - Check intermediate 50d trend + volatility expansion: if `QQQ_50d < -2.0%` AND
    (`VR > 1.20` OR `sec_trend < -0.5%`), de-risk before the waterfall crash!
  - If de-risked via intermediate 50d break (without full macro vol spike), re-enter when
    `QQQ_50d > +0.3%` and `sec_trend > -1.0%` (or standard calm vol reset).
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
from src.inspect_all_crashes_and_true_generalization import max_dd_in_window


@njit
def simulate_general_regime_numba(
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
    # Parameters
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
    # General Structural Rules
    use_dual_qqq_spy_200: bool,    # Use min(spy_200d, qqq_200d) so QQQ secular breakdowns (2004/2005) aren't masked by SPY!
    use_interm_vol_exit: bool,     # Exit early when QQQ_50d < interm_q50_thr AND (VR > interm_vr_thr OR min(spy200, qqq200) < -0.5%)
    interm_q50_thr: float,         # e.g., -2.2%
    interm_vr_thr: float,          # e.g., 1.20
    reclaim_q50_thr: float,        # e.g., +0.4%
    use_qld_on_qqq_lag: bool,      # Step to 2x QLD when SPY > 200d SMA but QQQ < 50d SMA (calm divergence)
    min_hold_tqqq: int,
    min_hold_def: int,
    rerank_def_days: int,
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
        q200 = qqq_200d_dist[i]
        q50 = qqq_50d_dist[i]
        s50 = spy_50d_dist[i]

        # Dual secular trend: if QQQ is lagging SPY badly, don't let SPY mask a QQQ bear market
        sec_trend = min(si, q200) if use_dual_qqq_spy_200 else si

        # Donchian low: if QQQ is already below its 200d SMA (like 2005 bleed), honor Donchian low even if RVol < 16%
        di = is_donchian_low[i] and ((ri >= 16.0) or (use_dual_qqq_spy_200 and q200 < 0.0))
        bi = bounce_pct_actual[i] >= recovery_bounce_pct

        # Bull RVol buffer ONLY when BOTH SPY and QQQ are in a genuine uptrend (above 200d and 50d SMAs)
        strong_bull = (sec_trend > bull_spy_thr) and (q50 > -1.0)
        eff_exit_rvol = exit_rvol + (bull_rvol_buf if strong_bull else 0.0)

        # Intermediate breakdown with expanding vol OR weakened secular trend (catches Aug 20, 2015 & May 2010 & Jan 2005!)
        interm_break = (
            use_interm_vol_exit
            and (q50 < interm_q50_thr)
            and ((vi > interm_vr_thr and s50 < -1.0) or (sec_trend < -1.0))
        )

        macro_exit = (ri > eff_exit_rvol) or (vi > exit_vr) or (sec_trend < exit_spy)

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
                core_ok = (ri < entry_rvol) and (vi < entry_vr) and (sec_trend > entry_spy)
                if use_interm_vol_exit:
                    # Do not re-enter straight into an active intermediate breakdown
                    core_ok = core_ok and not ((q50 < interm_q50_thr) and ((vi > interm_vr_thr and s50 < -1.0) or (sec_trend < -1.0)))

                if via_interm:
                    # Fast reclaim if exited on intermediate breakdown without full macro crash
                    reclaim_ok = (q50 > reclaim_q50_thr) and (sec_trend > exit_spy + 1.0) and (ri < exit_rvol * 0.90) and (vi < exit_vr * 0.92)
                    ok = core_ok or reclaim_ok
                elif via_donchian:
                    rec_ok = bi or (days_in >= recovery_timeout_days)
                    ok = core_ok or (rec_ok and (sec_trend > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15))
                else:
                    ok = core_ok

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
                if use_qld_on_qqq_lag and (q50 < -1.5 or q200 < 0.0):
                    curr_asset = 1  # 2x QLD
                else:
                    curr_asset = 0  # 3x TQQQ
            else:
                curr_asset = def_pick_idx[i]
        else:
            if curr_state == 1 and use_qld_on_qqq_lag and days_in_asset >= min_hold_tqqq:
                want_ast = 1 if (q50 < -1.5 or q200 < 0.0) else (0 if (q50 > 0.5 and q200 > 0.5) else curr_asset)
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
        # (Label, ex_rv, ex_vr, ex_sp, b_thr, b_buf, en_rv, en_vr, en_sp, b_pct, tout, dual200, int_ex, q50_t, vr_t, rec_q50, qld_lag, mh_t, mh_d, rrk)
        ("0. Bull-Buf Wk (Baseline)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, False, False, -2.2, 1.20, 0.4, False, 1, 3, 5),
        ("1. + Interm 50d + Vol-Expand ONLY (dual200=False)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, False, True, -2.2, 1.20, 0.4, False, 1, 3, 5),
        ("2. + Interm 50d (-2.5%, VR>1.22, dual200=False)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, False, True, -2.5, 1.22, 0.3, False, 1, 3, 5),
        ("3. + Interm 50d + QLD Gear on QQQ50<-2% (dual200=False)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, False, True, -2.5, 1.22, 0.3, True, 1, 3, 5),
        ("4. Pure No-BullBuf + Interm 50d (dual200=False)", 33.0, 1.40, -2.5, 99.0, 0.0, 22.0, 1.30, -2.5, 3.0, 25, False, True, -2.2, 1.20, 0.4, False, 1, 3, 5),
        ("5. Tight Exit RVol 28% + BullBuf + Interm 50d", 28.0, 1.38, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, False, True, -2.5, 1.22, 0.3, False, 1, 3, 5),
    ]

    print("=" * 126)
    print(f"{'Model':54s} | {'Full CAGR':9s} | {'Full DD':8s} | {'Calmar':6s} | {'Syn 00-10 CAGR/DD':18s} | {'Act 10-26 CAGR/DD':18s}")
    print("-" * 126)
    eq_store = {}
    for m in models:
        name = m[0]
        args = m[1:]
        eq, st_a, ast_a, ntr = simulate_general_regime_numba(
            s_idx, rv, vr, sp_d, sp50_d, q50_d, q200_d, don_l, bnc_p, dp_60, close_mat, px_o_7, *args
        )
        eq_store[name] = eq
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
            ret, mdd = max_dd_in_window(eq_store[m[0]], i0, i1)
            row.append(f"{ret:+5.1f}%/{mdd:5.1f}%")
        print(f"{title:22s} | " + " | ".join(f"{r:14s}" for r in row))

    # Print exact blocks of Model 1 during 2010 Flash Crash and 2004 Tech Grind
    eq1, st1, ast1, _ = simulate_general_regime_numba(
        s_idx, rv, vr, sp_d, sp50_d, q50_d, q200_d, don_l, bnc_p, dp_60, close_mat, px_o_7, *models[1][1:]
    )
    for ep_name, d0, d1 in [("2010 Flash Crash", "2010-04-20", "2010-09-05"), ("2004 Tech Grind", "2004-01-15", "2004-08-20")]:
        print(f"\n=== Exact Blocks in {ep_name} for Model 1 ===")
        i0 = next(i for i, d in enumerate(dates) if d >= d0)
        i1 = next(i for i, d in enumerate(dates) if d >= d1)
        b_s = i0
        for j in range(i0 + 1, i1 + 1):
            ap = ast1[loc0 + j - 2]
            ac = ast1[loc0 + j - 1]
            if ac != ap or j == i1:
                bret = (eq1[j] / eq1[b_s] - 1.0) * 100.0
                sd = loc0 + b_s - 1
                print(
                    f"  {dates[b_s]} -> {dates[j]} ({j-b_s:2d}d) | Asset: {asset_names[ap]:4s} | Ret: {bret:+6.2f}% | "
                    f"RVol={rv[sd]:.1f}%, VR={vr[sd]:.2f}, SPY200={sp_d[sd]:+.1f}%, QQQ50={q50_d[sd]:+.1f}%, SPY50={sp50_d[sd]:+.1f}%"
                )
                b_s = j


if __name__ == "__main__":
    main()
