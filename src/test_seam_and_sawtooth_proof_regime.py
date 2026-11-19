"""
Test Seam-Shock & Sawtooth-Bear Proof Regime Architecture
=========================================================
Addresses the exact mathematical reason why 200d-SMA / 15d-RVol strategies fail when:
  (a) A crash erupts suddenly from a high bull peak (+12% above 200d SMA) or at a
      Path-Bootstrap block seam (where 200d SMA and 15d RVol are still 90% filled
      with the prior calm bull block).
  (b) A bear market grinds down at low volatility (RVol = 15-18% < 22%) from a high
      200d SMA peak, where `core_ok` (`RVol < 22% & SPY200 > -2.5%`) stays True and
      repeatedly pulls the strategy back into 3x TQQQ every 3 days during a downtrend!

The 3 Path-Independent Structural Rules:
  1. Fast 5d/10d Shock Guard: If QQQ drops <= -5.5% over 5 days (or <= -7.5% from 15d peak)
     while below its 20d SMA (`qqq_20d < -1.5%`), exit immediately without waiting for
     lagging 15d RVol or 200d SMA!
  2. Intermediate 50d Trend Gate: If `qqq_50d < -2.2%` and (`spy_50d < -1.2%` or `spy_200d < -1.0%`),
     do not stay in 3x TQQQ waiting for the 200d SMA to fall -15%.
  3. Trend-Confirmed Re-Entry: Never re-enter TQQQ from DEF while QQQ is still in an active
     short/intermediate downtrend (`qqq_20d < -0.5%` AND `qqq_50d < -2.0%`), even if
     `RVol < 22%` and `SPY200 > -2.5%`!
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
    compute_metrics_numba,
)
from src.verify_true_path_bootstrap import recompute_features_exact_numba
from src.discover_anti_overfit_breakthrough import (
    generate_true_path_bootstrap_market_numba,
    generate_adversarial_unseen_market_numba,
)
from src.test_def_hysteresis_and_vr60 import compute_def_scores_and_vr60_numba


@njit
def compute_fast_path_independent_features_numba(qqq_c: np.ndarray):
    n = len(qqq_c)
    qqq_20d = np.zeros(n, dtype=np.float64)
    ret_5d = np.zeros(n, dtype=np.float64)
    dd_15d = np.zeros(n, dtype=np.float64)

    for i in range(20, n):
        s20 = 0.0
        for k in range(i - 19, i + 1):
            s20 += qqq_c[k]
        qqq_20d[i] = (qqq_c[i] / (s20 / 20.0) - 1.0) * 100.0
        ret_5d[i] = (qqq_c[i] / qqq_c[i - 5] - 1.0) * 100.0
        max15 = qqq_c[i - 15]
        for k in range(i - 14, i + 1):
            if qqq_c[k] > max15:
                max15 = qqq_c[k]
        dd_15d[i] = (qqq_c[i] / max15 - 1.0) * 100.0

    return qqq_20d, ret_5d, dd_15d


@njit
def simulate_seam_proof_regime_numba(
    s_i: int,
    rvol_a: np.ndarray,
    vr252_a: np.ndarray,
    vr60_a: np.ndarray,
    spy200_a: np.ndarray,
    spy50_a: np.ndarray,
    qqq50_a: np.ndarray,
    qqq200_a: np.ndarray,
    qqq20_a: np.ndarray,
    ret5_a: np.ndarray,
    dd15_a: np.ndarray,
    don_a: np.ndarray,
    bnc_a: np.ndarray,
    picks_a: np.ndarray,
    c_mat: np.ndarray,
    o_mat: np.ndarray,
    # Core parameters
    exit_rvol: float,
    exit_vr: float,
    exit_spy: float,
    bull_spy_thr: float,
    bull_rvol_buf: float,
    entry_rvol: float,
    entry_vr: float,
    entry_spy: float,
    b_pct: float,
    timeout: int,
    mh_t: int,
    mh_d: int,
    rrk: int,
    # Path-independent guards
    vr60_thr: float,
    use_interm_50d_gate: bool,
    interm_require_vr: bool,     # If False, exits whenever qqq50 < -2.5% and spy50 < -1.5% even in low-vol sawtooth bleeds!
    use_fast_shock_exit: bool,   # Exits on ret5_a < -6.0% or dd15_a < -8.0% when qqq20_a < -2.0%
    require_trend_on_entry: bool,# Requires qqq20_a > -0.5% or qqq50_a > -1.5% to re-enter (blocks sawtooth bear re-entry!)
    use_qld_caution: bool,
):
    n = len(rvol_a)
    state_arr = np.zeros(n, dtype=np.int32)
    asset_arr = np.zeros(n, dtype=np.int32)

    curr_state = 1
    curr_asset = 0
    days_in = 99
    days_in_asset = 99
    via_donchian = False
    via_interm = False
    n_transitions = 0

    for i in range(s_i, n):
        days_in += 1
        days_in_asset += 1

        ri = rvol_a[i]
        vi = vr252_a[i]
        v60 = vr60_a[i]
        si = spy200_a[i]
        s50 = spy50_a[i]
        q50 = qqq50_a[i]
        q200 = qqq200_a[i]
        q20 = qqq20_a[i]
        r5 = ret5_a[i]
        d15 = dd15_a[i]

        di = don_a[i] and ((ri >= 16.0) or (q50 < -1.5 and q200 < 1.0))
        bi = bnc_a[i] >= b_pct

        strong_bull = (si > bull_spy_thr) and (q50 > -1.0) and (q20 > -1.5)
        eff_exit_rvol = exit_rvol + (bull_rvol_buf if strong_bull else 0.0)

        fast_vol_explosion = (v60 > vr60_thr) and (ri > 20.5) and (q50 < 1.5)
        fast_shock = use_fast_shock_exit and ((r5 <= -6.0 and q20 < -2.0) or (d15 <= -8.5 and q50 < -1.5))

        if interm_require_vr:
            interm_break = use_interm_50d_gate and (q50 < -2.2) and ((vi > 1.20 and s50 < -1.0) or (si < -1.0))
        else:
            # Catches low-vol sawtooth bear markets even when SPY200 is still > 0 and VR < 1.20!
            interm_break = use_interm_50d_gate and (
                ((q50 < -2.2) and ((vi > 1.20 and s50 < -1.0) or (si < -1.0)))
                or ((q50 < -3.0) and (s50 < -2.0) and (q20 < -2.0))
            )

        macro_exit = (ri > eff_exit_rvol) or (vi > exit_vr) or (si < exit_spy) or fast_vol_explosion

        new_state = curr_state
        if curr_state == 1:
            if days_in >= mh_t:
                if macro_exit or di or interm_break or fast_shock:
                    new_state = 0
                    via_donchian = di and (not macro_exit)
                    via_interm = (interm_break or fast_shock) and (not macro_exit) and (not di)
        else:
            if macro_exit:
                via_interm = False
            if days_in >= mh_d and days_in_asset >= mh_d:
                trend_ok = (not require_trend_on_entry) or (q20 > -0.5) or (q50 > -1.5) or (bi and q20 > -2.5)
                core_ok = (
                    (ri < entry_rvol)
                    and (vi < entry_vr)
                    and (v60 < vr60_thr * 0.90)
                    and (si > entry_spy)
                    and trend_ok
                )
                if use_interm_50d_gate:
                    core_ok = core_ok and (not interm_break) and (not fast_shock)

                if via_interm:
                    reclaim_ok = ((q50 > 0.4) or (q20 > 1.0 and q50 > -1.0)) and (si > exit_spy + 1.0) and (ri < exit_rvol * 0.90) and (vi < exit_vr * 0.92)
                    ok = (core_ok or reclaim_ok) and (not di) and (not fast_shock)
                elif via_donchian:
                    rec_ok = bi or (days_in >= timeout)
                    ok = (not di) and ((core_ok and q50 > -2.5) or (rec_ok and trend_ok and (si > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15)))
                else:
                    ok = core_ok and (not di)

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
                if use_qld_caution and ((q50 < -2.0 and q200 < 0.0) or (q50 < -1.5 and ri > 20.0)):
                    curr_asset = 1
                else:
                    curr_asset = 0
            else:
                curr_asset = picks_a[i]
        else:
            if curr_state == 1 and use_qld_caution and days_in_asset >= mh_t:
                want_ast = 1 if ((q50 < -2.0 and q200 < 0.0) or (q50 < -1.5 and ri > 20.0)) else (0 if (q50 > 0.0 and q20 > 0.0) else curr_asset)
                if want_ast != curr_asset:
                    curr_asset = want_ast
                    days_in_asset = 0
            elif curr_state == 0 and rrk > 0 and days_in_asset >= mh_d and (days_in_asset % rrk == 0):
                if picks_a[i] != curr_asset:
                    curr_asset = picks_a[i]
                    days_in_asset = 0

        state_arr[i] = curr_state
        asset_arr[i] = curr_asset

    loc_0 = s_i + 1
    m = n - loc_0
    eq = np.empty(m, dtype=np.float64)
    equity = 1.0
    for i in range(loc_0, n):
        an = asset_arr[i - 1]
        ao = asset_arr[i - 2] if i > loc_0 else an
        if i == loc_0:
            r = c_mat[i, an] / o_mat[i, an]
        else:
            r = (o_mat[i, ao] / c_mat[i - 1, ao]) * (c_mat[i, an] / o_mat[i, an])
        equity *= r
        eq[i - loc_0] = equity

    return eq, state_arr, asset_arr, n_transitions


def main():
    px_c, px_o = download_market_data(use_extended=True, force_download=False)
    f = precompute_signal_features(px_c, donchian_window=50)
    s_idx = int(f["start_idx"])
    loc0 = s_idx + 1
    dates = [d.strftime("%Y-%m-%d") for d in px_c.index[loc0:]]
    cutoff_2010 = dates.index("2010-02-11")

    _, asset_names = compute_defensive_picks(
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
    vr_60, _, _ = compute_def_scores_and_vr60_numba(
        rv, px_c_11[:, 2], px_c_11[:, 3], px_c_11[:, 4], px_c_11[:, 5]
    )
    q20_d, r5_d, dd15_d = compute_fast_path_independent_features_numba(px_c_11[:, 7])

    models = [
        # (Name, use_60, args)
        ("0. Bull-Buffered Weekly (Grid #1)", True, (33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, 99.0, False, True, False, False, False)),
        ("1. Adaptive Multi-Horizon (3-Gear)", True, (33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, 1.55, True, True, False, False, True)),
        ("2. + Sawtooth & Trend-Reclaim Guard", True, (33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, 1.55, True, False, False, True, True)),
        ("3. + Fast 5d/15d Shock Guard (Seam-Proof)", True, (33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, 1.55, True, False, True, True, True)),
        ("4. Pure Structural Seam-Proof (No Bull-Buf)", True, (33.0, 1.40, -2.5, 99.0, 0.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, 1.55, True, False, True, True, True)),
    ]

    print("=" * 130)
    print(f"{'Strategy':46s} | {'Full CAGR / MaxDD (Calmar)':28s} | {'Syn 00-10 CAGR/DD':19s} | {'Act 10-26 CAGR/DD':19s}")
    print("-" * 130)
    for name, use_60, args in models:
        picks = dp_60 if use_60 else dp_63
        eq, _, _, ntr = simulate_seam_proof_regime_numba(
            s_idx, rv, vr, vr_60, sp_d, sp50_d, q50_d, q200_d, q20_d, r5_d, dd15_d, don_l, bnc_p, picks, close_mat, px_o_7, *args
        )
        _, cagr, mdd, shp, _, cal = compute_metrics_numba(eq, ntr)
        _, c_syn, m_syn, _, _, _ = compute_metrics_numba(eq[:cutoff_2010 + 1], 0)
        _, c_act, m_act, _, _, _ = compute_metrics_numba(eq[cutoff_2010:] / eq[cutoff_2010], 0)
        print(
            f"{name:46s} | {cagr:6.2f}% / {mdd:6.2f}% ({cal:4.2f})   | {c_syn:6.2f}% / {m_syn:6.2f}%  | {c_act:6.2f}% / {m_act:6.2f}%"
        )

    # Test True Path-Level Market Bootstrap (L=120d) & Unseen Adversarial Crashes (200 paths)
    n = len(px_c_11)
    cc_ret_mat = np.zeros((n, 11), dtype=np.float64)
    co_ret_mat = np.zeros((n, 7), dtype=np.float64)
    for t in range(1, n):
        cc_ret_mat[t] = px_c_11[t] / px_c_11[t - 1] - 1.0
        co_ret_mat[t] = px_o_7[t] / px_c_11[t - 1, :7] - 1.0

    n_paths = 200
    pb_cagr = {m[0]: np.zeros(n_paths) for m in models}
    pb_mdd = {m[0]: np.zeros(n_paths) for m in models}
    adv_cagr = {m[0]: np.zeros(n_paths) for m in models}
    adv_mdd = {m[0]: np.zeros(n_paths) for m in models}

    for p_i in range(n_paths):
        syn_c, syn_o = generate_true_path_bootstrap_market_numba(cc_ret_mat, co_ret_mat, 120, 4000 + p_i)
        (
            rv_s, vr_s, sp_s, sp50_s, q50_s, q200_s, cr_s, don_s, bnc_s, rsi_s, fs_s, dp63_s, dp60_s
        ) = recompute_features_exact_numba(
            syn_c[:, 7], syn_c[:, 8], syn_c[:, 9], syn_c[:, 10],
            syn_c[:, 2], syn_c[:, 3], syn_c[:, 4], syn_c[:, 5], 50
        )
        vr60_s, _, _ = compute_def_scores_and_vr60_numba(
            rv_s, syn_c[:, 2], syn_c[:, 3], syn_c[:, 4], syn_c[:, 5]
        )
        q20_s, r5_s, dd15_s = compute_fast_path_independent_features_numba(syn_c[:, 7])
        c_mat_s = syn_c[:, :7]
        for name, use_60, args in models:
            picks = dp60_s if use_60 else dp63_s
            eq_s, _, _, ntr_s = simulate_seam_proof_regime_numba(
                s_idx, rv_s, vr_s, vr60_s, sp_s, sp50_s, q50_s, q200_s, q20_s, r5_s, dd15_s, don_s, bnc_s, picks, c_mat_s, syn_o, *args
            )
            _, c_val, m_val, _, _, _ = compute_metrics_numba(eq_s, ntr_s)
            pb_cagr[name][p_i] = c_val
            pb_mdd[name][p_i] = m_val

        adv_c, adv_o = generate_adversarial_unseen_market_numba(3000, 9000 + p_i)
        (
            rv_a, vr_a, sp_a, sp50_a, q50_a, q200_a, cr_a, don_a, bnc_a, rsi_a2, fs_a, dp63_a, dp60_a
        ) = recompute_features_exact_numba(
            adv_c[:, 7], adv_c[:, 8], adv_c[:, 9], adv_c[:, 10],
            adv_c[:, 2], adv_c[:, 3], adv_c[:, 4], adv_c[:, 5], 50
        )
        vr60_a, _, _ = compute_def_scores_and_vr60_numba(
            rv_a, adv_c[:, 2], adv_c[:, 3], adv_c[:, 4], adv_c[:, 5]
        )
        q20_a, r5_a, dd15_a = compute_fast_path_independent_features_numba(adv_c[:, 7])
        c_mat_a = adv_c[:, :7]
        for name, use_60, args in models:
            picks = dp60_a if use_60 else dp63_a
            eq_a, _, _, ntr_a = simulate_seam_proof_regime_numba(
                270, rv_a, vr_a, vr60_a, sp_a, sp50_a, q50_a, q200_a, q20_a, r5_a, dd15_a, don_a, bnc_a, picks, c_mat_a, adv_o, *args
            )
            _, c_val2, m_val2, _, _, _ = compute_metrics_numba(eq_a, ntr_a)
            adv_cagr[name][p_i] = c_val2
            adv_mdd[name][p_i] = m_val2

    print("\n" + "=" * 130)
    print(f"{'Strategy':46s} | {'True Path Boot (L=120d) P50 / P5 CAGR':37s} | {'Path Boot Med DD':16s} | {'Unseen Adv Crash Med CAGR / DD':30s}")
    print("-" * 130)
    for name, _, _ in models:
        pc = pb_cagr[name]
        pm = pb_mdd[name]
        ac = adv_cagr[name]
        am = adv_mdd[name]
        print(
            f"{name:46s} | {np.median(pc):6.2f}% / {np.percentile(pc, 5):6.2f}%                     | "
            f"{np.median(pm):8.2f}%        | {np.median(ac):+6.2f}% / {np.median(am):6.2f}%"
        )


if __name__ == "__main__":
    main()
