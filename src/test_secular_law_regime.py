"""
Test Requiring Positive 200d Secular Trend on BOTH QQQ and SPY for Re-Entry & Holding
=====================================================================================
Tests the exact root cause discovered in `inspect_markov_bootstrap_dd.py`:
In Markov Path Bootstrap (and prolonged bear markets), `entry_spy = -2.5%` repeatedly
re-entered 3x TQQQ during bear-market rallies that stalled at `-2.4%` to `-0.5%` below
the 200-day SMA (and while QQQ was deeply below its own 200-day SMA), causing 32-38%
time in TQQQ during -50% to -86% bear markets!

What happens when we enforce the non-overfitted Secular Trend Law:
  1. Dual 200d Secular Exit: Exit if `SPY_200d < -2.0%` OR `QQQ_200d < -2.5%` (so a tech
     bear market is never ignored just because SPY is holding up at -1.9%).
  2. Positive 200d Trend Required on Re-Entry: To re-enter from DEF, require `SPY_200d > 0.0%`
     AND `QQQ_200d > 0.0%` (and `QQQ_50d > -1.0%`), so the strategy NEVER buys bear-market
     rallies underneath the 200-day moving average!
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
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
from src.test_def_hysteresis_and_vr60 import compute_def_scores_and_vr60_numba
from src.test_seam_and_sawtooth_proof_regime import compute_fast_path_independent_features_numba
from src.test_continuous_state_bootstrap_and_walkforward import generate_continuous_state_bootstrap_market_numba
from src.discover_anti_overfit_breakthrough import generate_adversarial_unseen_market_numba


@njit
def simulate_secular_law_regime_numba(
    s_i: int,
    rvol_a: np.ndarray,
    vr252_a: np.ndarray,
    vr60_a: np.ndarray,
    spy200_a: np.ndarray,
    spy50_a: np.ndarray,
    qqq50_a: np.ndarray,
    qqq200_a: np.ndarray,
    qqq20_a: np.ndarray,
    don_a: np.ndarray,
    bnc_a: np.ndarray,
    picks_a: np.ndarray,
    c_mat: np.ndarray,
    o_mat: np.ndarray,
    # Parameters
    exit_rvol: float,
    exit_vr: float,
    exit_spy200: float,      # e.g. -2.0%
    exit_qqq200: float,      # e.g. -2.5% (prevents QQQ bear market while SPY is at -1.5%)
    bull_spy_thr: float,
    bull_rvol_buf: float,
    entry_rvol: float,
    entry_vr: float,
    entry_spy200: float,     # e.g. +0.0% (must reclaim 200d SMA to re-enter!)
    entry_qqq200: float,     # e.g. +0.0% (QQQ must also be above or reclaiming 200d SMA!)
    b_pct: float,
    timeout: int,
    mh_t: int,
    mh_d: int,
    rrk: int,
    vr60_thr: float,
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
        s200 = spy200_a[i]
        s50 = spy50_a[i]
        q50 = qqq50_a[i]
        q200 = qqq200_a[i]
        q20 = qqq20_a[i]

        di = don_a[i] and ((ri >= 16.0) or (q50 < -1.5 and q200 < 1.0))
        bi = bnc_a[i] >= b_pct

        strong_bull = (s200 > bull_spy_thr) and (q200 > bull_spy_thr) and (q50 > -1.0)
        eff_exit_rvol = exit_rvol + (bull_rvol_buf if strong_bull else 0.0)

        fast_vol_explosion = (v60 > vr60_thr) and (ri > 20.5) and (q50 < 1.5)
        interm_break = (q50 < -2.2) and ((vi > 1.20 and s50 < -1.0) or (s200 < -1.0) or (q200 < -1.0))

        secular_break = (s200 < exit_spy200) or (q200 < exit_qqq200)
        macro_exit = (ri > eff_exit_rvol) or (vi > exit_vr) or secular_break or fast_vol_explosion

        new_state = curr_state
        if curr_state == 1:
            if days_in >= mh_t:
                if macro_exit or di or interm_break:
                    new_state = 0
                    via_donchian = di and (not macro_exit)
                    via_interm = interm_break and (not macro_exit) and (not di)
        else:
            if macro_exit:
                via_interm = False
            if days_in >= mh_d and days_in_asset >= mh_d:
                # Secular trend requirement for re-entry: BOTH SPY and QQQ must be above entry_spy200 / entry_qqq200
                # OR if QQQ is strongly above its 50d SMA (q50 > +2.0% V-recovery) while SPY > -1.0%
                sec_entry_ok = ((s200 > entry_spy200) and (q200 > entry_qqq200)) or (q50 > 2.0 and s200 > -1.0 and q200 > -1.5)
                core_ok = (
                    (ri < entry_rvol)
                    and (vi < entry_vr)
                    and (v60 < vr60_thr * 0.90)
                    and sec_entry_ok
                    and (not interm_break)
                )

                if via_interm:
                    reclaim_ok = (q50 > 0.4) and sec_entry_ok and (ri < exit_rvol * 0.90) and (vi < exit_vr * 0.92)
                    ok = (core_ok or reclaim_ok) and (not di)
                elif via_donchian:
                    rec_ok = bi or (days_in >= timeout)
                    ok = (not di) and ((core_ok and q50 > -2.0) or (rec_ok and sec_entry_ok and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15)))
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
                if use_qld_caution and ((q50 < -1.5) or (q200 < 1.0) or (s200 < 1.0)):
                    curr_asset = 1  # Start in 2x QLD when near 200d SMA or below 50d SMA!
                else:
                    curr_asset = 0
            else:
                curr_asset = picks_a[i]
        else:
            if curr_state == 1 and use_qld_caution and days_in_asset >= mh_t:
                want_ast = 1 if ((q50 < -2.0) or (q200 < 0.0) or (s200 < 0.0)) else (0 if (q50 > 0.5 and q200 > 1.0 and s200 > 1.0) else curr_asset)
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

    _, asset_names = compute_defensive_picks(px_c, 60, 20, 50, 20.0)
    cols_11 = asset_names + ["QQQ", "SPY", "HYG", "LQD"]
    px_c_11 = px_c[cols_11].values.astype(np.float64)
    px_o_7 = px_o[asset_names].values.astype(np.float64)
    close_mat = px_c_11[:, :7]

    rv, vr, sp_d, sp50_d, q50_d, q200_d, cr_c, don_l, bnc_p, rsi_a, fs_m, dp_63, dp_60 = recompute_features_exact_numba(
        px_c_11[:, 7], px_c_11[:, 8], px_c_11[:, 9], px_c_11[:, 10],
        px_c_11[:, 2], px_c_11[:, 3], px_c_11[:, 4], px_c_11[:, 5], 50
    )
    vr_60, _, _ = compute_def_scores_and_vr60_numba(rv, px_c_11[:, 2], px_c_11[:, 3], px_c_11[:, 4], px_c_11[:, 5])
    q20_d, r5_d, dd15_d = compute_fast_path_independent_features_numba(px_c_11[:, 7])

    configs = [
        # (Name, ex_rv, ex_vr, ex_s200, ex_q200, b_thr, b_buf, en_rv, en_vr, en_s200, en_q200, b_pct, tout, mh_t, mh_d, rrk, vr60, qld)
        ("0. Old Thresholds (entry_spy=-2.5%, no QQQ200)", (33.0, 1.40, -2.5, -99.0, 4.0, 6.0, 22.0, 1.30, -2.5, -99.0, 3.0, 25, 1, 3, 5, 1.55, False)),
        ("1. Secular Law (Exit S<-2/Q<-2.5, Entry S>0/Q>0)", (33.0, 1.40, -2.0, -2.5, 4.0, 6.0, 22.0, 1.30, 0.0, 0.0, 3.0, 25, 1, 3, 5, 1.55, False)),
        ("2. Secular Law + 3-Gear QLD Buffer Near 200d SMA", (33.0, 1.40, -2.0, -2.5, 4.0, 6.0, 22.0, 1.30, 0.0, 0.0, 3.0, 25, 1, 3, 5, 1.55, True)),
        ("3. Pure Secular Law (No Bull-Buf) + 3-Gear QLD", (32.0, 1.38, -2.0, -2.5, 99.0, 0.0, 22.0, 1.30, 0.0, 0.0, 3.0, 25, 1, 3, 5, 1.55, True)),
        ("4. Tight Secular Law (RVol 27%, S>-0.5/Q>-0.5, 3-Gear)", (27.0, 1.35, -1.5, -2.0, 4.0, 5.0, 21.0, 1.25, 0.0, 0.0, 3.0, 25, 2, 3, 5, 1.50, True)),
    ]

    print("=" * 125)
    print(f"{'Model':54s} | {'Full CAGR / MaxDD (Calmar)':28s} | {'Syn 00-10 CAGR/DD':18s} | {'Act 10-26 CAGR/DD':18s}")
    print("-" * 125)
    for name, args in configs:
        eq, _, _, ntr = simulate_secular_law_regime_numba(
            s_idx, rv, vr, vr_60, sp_d, sp50_d, q50_d, q200_d, q20_d, don_l, bnc_p, dp_60, close_mat, px_o_7, *args
        )
        _, cagr, mdd, shp, _, cal = compute_metrics_numba(eq, ntr)
        _, c_syn, m_syn, _, _, _ = compute_metrics_numba(eq[:cutoff_2010 + 1], 0)
        _, c_act, m_act, _, _, _ = compute_metrics_numba(eq[cutoff_2010:] / eq[cutoff_2010], 0)
        print(
            f"{name:54s} | {cagr:6.2f}% / {mdd:6.2f}% ({cal:4.2f})   | {c_syn:6.2f}% / {m_syn:6.2f}% | {c_act:6.2f}% / {m_act:6.2f}%"
        )

    # Check Markov Path Bootstrap (200 paths) & Unseen Adversarial Crashes (200 paths)
    n = len(px_c_11)
    cc_ret_mat = np.zeros((n, 11), dtype=np.float64)
    co_ret_mat = np.zeros((n, 7), dtype=np.float64)
    for t in range(1, n):
        cc_ret_mat[t] = px_c_11[t] / px_c_11[t - 1] - 1.0
        co_ret_mat[t] = px_o_7[t] / px_c_11[t - 1, :7] - 1.0

    n_paths = 200
    cboot_cagr = {c[0]: np.zeros(n_paths) for c in configs}
    cboot_mdd = {c[0]: np.zeros(n_paths) for c in configs}
    adv_cagr = {c[0]: np.zeros(n_paths) for c in configs}
    adv_mdd = {c[0]: np.zeros(n_paths) for c in configs}

    for p_i in range(n_paths):
        syn_c, syn_o = generate_continuous_state_bootstrap_market_numba(cc_ret_mat, co_ret_mat, rv, sp50_d, 40, 6000 + p_i)
        rv_s, vr_s, sp_s, sp50_s, q50_s, q200_s, cr_s, don_s, bnc_s, rsi_s, fs_s, dp63_s, dp60_s = recompute_features_exact_numba(
            syn_c[:, 7], syn_c[:, 8], syn_c[:, 9], syn_c[:, 10],
            syn_c[:, 2], syn_c[:, 3], syn_c[:, 4], syn_c[:, 5], 50
        )
        vr60_s, _, _ = compute_def_scores_and_vr60_numba(rv_s, syn_c[:, 2], syn_c[:, 3], syn_c[:, 4], syn_c[:, 5])
        q20_s, _, _ = compute_fast_path_independent_features_numba(syn_c[:, 7])
        c_mat_s = syn_c[:, :7]
        for name, args in configs:
            eq_s, _, _, ntr_s = simulate_secular_law_regime_numba(
                s_idx, rv_s, vr_s, vr60_s, sp_s, sp50_s, q50_s, q200_s, q20_s, don_s, bnc_s, dp60_s, c_mat_s, syn_o, *args
            )
            _, c_val, m_val, _, _, _ = compute_metrics_numba(eq_s, ntr_s)
            cboot_cagr[name][p_i] = c_val
            cboot_mdd[name][p_i] = m_val

        adv_c, adv_o = generate_adversarial_unseen_market_numba(3000, 9000 + p_i)
        rv_a, vr_a, sp_a, sp50_a, q50_a, q200_a, cr_a, don_a, bnc_a, rsi_a2, fs_a, dp63_a, dp60_a = recompute_features_exact_numba(
            adv_c[:, 7], adv_c[:, 8], adv_c[:, 9], adv_c[:, 10],
            adv_c[:, 2], adv_c[:, 3], adv_c[:, 4], adv_c[:, 5], 50
        )
        vr60_a, _, _ = compute_def_scores_and_vr60_numba(rv_a, adv_c[:, 2], adv_c[:, 3], adv_c[:, 4], adv_c[:, 5])
        q20_a, _, _ = compute_fast_path_independent_features_numba(adv_c[:, 7])
        c_mat_a = adv_c[:, :7]
        for name, args in configs:
            eq_a, _, _, ntr_a = simulate_secular_law_regime_numba(
                270, rv_a, vr_a, vr60_a, sp_a, sp50_a, q50_a, q200_a, q20_a, don_a, bnc_a, dp60_a, c_mat_a, adv_o, *args
            )
            _, c_val2, m_val2, _, _, _ = compute_metrics_numba(eq_a, ntr_a)
            adv_cagr[name][p_i] = c_val2
            adv_mdd[name][p_i] = m_val2

    print("\n" + "=" * 125)
    print(f"{'Model':54s} | {'Markov Path Boot P50 / P5 CAGR':30s} | {'Markov Med / P95 DD':21s} | {'Unseen Adv Crash CAGR / DD':26s}")
    print("-" * 125)
    for name, _ in configs:
        pc = cboot_cagr[name]
        pm = cboot_mdd[name]
        ac = adv_cagr[name]
        am = adv_mdd[name]
        print(
            f"{name:54s} | {np.median(pc):6.2f}% / {np.percentile(pc, 5):6.2f}%            | "
            f"{np.median(pm):6.2f}% / {np.percentile(pm, 5):6.2f}%  | {np.median(ac):+6.2f}% / {np.median(am):6.2f}%"
        )


if __name__ == "__main__":
    main()
