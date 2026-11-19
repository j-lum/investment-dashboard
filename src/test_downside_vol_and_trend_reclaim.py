"""
Test Downside Semivolatility, Peak-Anchored Drawdown & Trend-Reclaim Architectures
==================================================================================
Tests whether separating Downside Semivolatility from Upside Rally Volatility and using
Peak-Anchored / Intermediate Trend Guards solves:
  1. The True Path-Level Market Bootstrap collapse (when crash blocks occur right after
     bull blocks high above the 200d SMA).
  2. The 2004, 2005, 2010, 2015-2016, and 2026 -36% to -48% historical drawdowns.
  3. Unseen Adversarial Parametric Crashes (Flash Crashes, Low-Vol Sawtooth Bears).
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
    compute_metrics_numba,
)
from src.discover_anti_overfit_breakthrough import (
    generate_true_path_bootstrap_market_numba,
    generate_adversarial_unseen_market_numba,
)
from src.diagnose_crash_overfitting_and_better_models import analyze_historical_drawdowns


@njit
def compute_downside_and_structural_features_numba(
    qqq_c: np.ndarray,
    spy_c: np.ndarray,
    tlt_c: np.ndarray,
    gld_c: np.ndarray,
    xlu_c: np.ndarray,
    xle_c: np.ndarray,
):
    """
    Computes path-independent / fast-adapting structural features on any price path:
      - rvol_15: standard 15d realized vol (%)
      - dvol_10: 10d Downside Semivolatility (only negative log returns, annualized %)
      - dvol_20: 20d Downside Semivolatility (annualized %)
      - vr_252: rvol_15 / 252d mean of rvol_15
      - spy_200: SPY distance from 200d SMA (%)
      - qqq_200: QQQ distance from 200d SMA (%)
      - qqq_50: QQQ distance from 50d SMA (%)
      - qqq_20: QQQ distance from 20d SMA (%)
      - dd_from_25d_high: QQQ drawdown from trailing 25d peak (%)
      - dd_from_50d_high: QQQ drawdown from trailing 50d peak (%)
      - donch_50_low: QQQ <= prior 50d low
      - donch_25_low: QQQ <= prior 25d low
      - bounce_5d: QQQ % bounce off prior 5d low
      - def_pick_60_20: Top defensive asset (TLT, GLD, XLU, XLE, BIL)
      - def_pick_safe: Defensive pick excluding high-beta equity sectors (XLE/XLU) when QQQ is in high-vol crash
    """
    n = len(qqq_c)
    rvol_15 = np.full(n, 15.0, dtype=np.float64)
    dvol_10 = np.full(n, 10.0, dtype=np.float64)
    dvol_20 = np.full(n, 10.0, dtype=np.float64)
    vr_252 = np.ones(n, dtype=np.float64)
    spy_200 = np.zeros(n, dtype=np.float64)
    qqq_200 = np.zeros(n, dtype=np.float64)
    qqq_50 = np.zeros(n, dtype=np.float64)
    qqq_20 = np.zeros(n, dtype=np.float64)
    dd_25 = np.zeros(n, dtype=np.float64)
    dd_50 = np.zeros(n, dtype=np.float64)
    donch_50 = np.zeros(n, dtype=np.bool_)
    donch_25 = np.zeros(n, dtype=np.bool_)
    bounce_5d = np.zeros(n, dtype=np.float64)

    logret = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        logret[i] = math.log(qqq_c[i] / qqq_c[i - 1])

    sqrt252 = math.sqrt(252.0) * 100.0
    for i in range(20, n):
        # 15d RVol
        s15 = 0.0
        for k in range(i - 14, i + 1):
            s15 += logret[k]
        m15 = s15 / 15.0
        v15 = 0.0
        for k in range(i - 14, i + 1):
            d = logret[k] - m15
            v15 += d * d
        rvol_15[i] = math.sqrt(v15 / 14.0) * sqrt252

        # 10d Downside Semivolatility (annualized, scaled by sqrt(2) so magnitude matches symmetric vol)
        dv10 = 0.0
        for k in range(i - 9, i + 1):
            if logret[k] < 0.0:
                dv10 += logret[k] * logret[k]
        dvol_10[i] = math.sqrt((dv10 / 10.0) * 2.0) * sqrt252

        # 20d Downside Semivolatility
        dv20 = 0.0
        for k in range(i - 19, i + 1):
            if logret[k] < 0.0:
                dv20 += logret[k] * logret[k]
        dvol_20[i] = math.sqrt((dv20 / 20.0) * 2.0) * sqrt252

    for i in range(266, n):
        s_rv = 0.0
        for k in range(i - 251, i + 1):
            s_rv += rvol_15[k]
        m_rv = s_rv / 252.0
        vr_252[i] = rvol_15[i] / m_rv if m_rv > 1e-12 else 1.0

    for i in range(199, n):
        s_s200 = 0.0
        s_q200 = 0.0
        for k in range(i - 199, i + 1):
            s_s200 += spy_c[k]
            s_q200 += qqq_c[k]
        spy_200[i] = (spy_c[i] / (s_s200 / 200.0) - 1.0) * 100.0
        qqq_200[i] = (qqq_c[i] / (s_q200 / 200.0) - 1.0) * 100.0

        s_q50 = 0.0
        for k in range(i - 49, i + 1):
            s_q50 += qqq_c[k]
        qqq_50[i] = (qqq_c[i] / (s_q50 / 50.0) - 1.0) * 100.0

        s_q20 = 0.0
        for k in range(i - 19, i + 1):
            s_q20 += qqq_c[k]
        qqq_20[i] = (qqq_c[i] / (s_q20 / 20.0) - 1.0) * 100.0

        # Peak drawdowns & prior Donchian lows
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
        donch_25[i] = qqq_c[i] <= min25

        max50 = qqq_c[i - 50]
        min50 = qqq_c[i - 50]
        for k in range(i - 49, i):
            if qqq_c[k] > max50:
                max50 = qqq_c[k]
            if qqq_c[k] < min50:
                min50 = qqq_c[k]
        if qqq_c[i] > max50:
            max50 = qqq_c[i]
        dd_50[i] = (qqq_c[i] / max50 - 1.0) * 100.0
        donch_50[i] = qqq_c[i] <= min50

        min5 = qqq_c[i - 5]
        for k in range(i - 4, i):
            if qqq_c[k] < min5:
                min5 = qqq_c[k]
        bounce_5d[i] = (qqq_c[i] / min5 - 1.0) * 100.0

    def_pick_60_20 = np.full(n, 6, dtype=np.int32)
    def_pick_pure_haven = np.full(n, 6, dtype=np.int32)  # Only TLT, GLD, or BIL (no equity sectors XLE/XLU during high-vol crashes)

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

        best_s = -1e9
        best_i = 6
        best_sh = -1e9
        best_ih = 6
        for a in range(4):
            if a == 0:
                p0, p60, p20, ext, aid = tlt_c[i], tlt_c[i - 60], tlt_c[i - 20], ext_tlt, 2
            elif a == 1:
                p0, p60, p20, ext, aid = gld_c[i], gld_c[i - 60], gld_c[i - 20], ext_gld, 3
            elif a == 2:
                p0, p60, p20, ext, aid = xlu_c[i], xlu_c[i - 60], xlu_c[i - 20], ext_xlu, 4
            else:
                p0, p60, p20, ext, aid = xle_c[i], xle_c[i - 60], xle_c[i - 20], ext_xle, 5

            m60 = (p0 / p60 - 1.0) * 100.0
            m20 = (p0 / p20 - 1.0) * 100.0
            if m60 > 0.0 and m20 > 0.0 and ext < 20.0:
                if m60 > best_s:
                    best_s = m60
                    best_i = aid
                if a <= 1 and m60 > best_sh:  # TLT or GLD only
                    best_sh = m60
                    best_ih = aid

        def_pick_60_20[i] = best_i
        def_pick_pure_haven[i] = best_ih

    return (
        rvol_15,
        dvol_10,
        dvol_20,
        vr_252,
        spy_200,
        qqq_200,
        qqq_50,
        qqq_20,
        dd_25,
        dd_50,
        donch_50,
        donch_25,
        bounce_5d,
        def_pick_60_20,
        def_pick_pure_haven,
    )


@njit
def simulate_downside_vol_regime_numba(
    start_idx: int,
    rvol_15: np.ndarray,
    dvol_10: np.ndarray,
    dvol_20: np.ndarray,
    vr_252: np.ndarray,
    spy_200: np.ndarray,
    qqq_200: np.ndarray,
    qqq_50: np.ndarray,
    qqq_20: np.ndarray,
    dd_25: np.ndarray,
    dd_50: np.ndarray,
    donch_50: np.ndarray,
    donch_25: np.ndarray,
    bounce_5d: np.ndarray,
    def_pick_60_20: np.ndarray,
    def_pick_pure_haven: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    # Parameters
    exit_dvol: float,         # Max 10d/20d Downside Vol (e.g. 24% or 26%)
    exit_rvol: float,         # Max 15d RVol (e.g. 30% or 33%)
    exit_vr: float,           # Max VR (e.g. 1.38)
    exit_spy: float,          # SPY 200d floor (e.g. -2.5%)
    peak_dd_cap: float,       # Max QQQ drawdown from 50d peak before de-risking (e.g. -9.5% or -11.0% -> catches crashes starting high above 200d SMA!)
    use_qld_gear: bool,       # Step down to 2x QLD when QQQ < 50d SMA or dvol_10 > 19%
    use_pure_haven_in_crash: bool,  # Use TLT/GLD/BIL (no equity sectors XLE/XLU) when RVol > 25%
    entry_dvol: float,        # Re-entry Downside Vol (e.g. 19% or 21% - recovers fast on V-bounces!)
    entry_rvol: float,        # Re-entry symmetric RVol cap (e.g. 25%)
    entry_vr: float,          # Re-entry VR cap (e.g. 1.30)
    entry_spy: float,         # Re-entry SPY 200d floor (e.g. -2.5%)
    min_hold_tqqq: int,
    min_hold_def: int,
    rerank_def_days: int,
):
    n = len(rvol_15)
    state_arr = np.zeros(n, dtype=np.int32)
    asset_arr = np.zeros(n, dtype=np.int32)

    curr_state = 1
    curr_asset = 0
    days_in = 99
    days_in_asset = 99
    via_donchian = False
    n_transitions = 0

    for i in range(start_idx, n):
        days_in += 1
        days_in_asset += 1

        rv = rvol_15[i]
        dv10 = dvol_10[i]
        dv20 = dvol_20[i]
        dv = max(dv10, dv20)
        vr = vr_252[i]
        s200 = spy_200[i]
        q200 = qqq_200[i]
        q50 = qqq_50[i]
        q20 = qqq_20[i]
        d50 = dd_50[i]
        dl50 = donch_50[i]
        b5 = bounce_5d[i]

        # Strong bull buffer ONLY when QQQ is ALSO in an uptrend (q50 > 0)
        bull_uptrend = (s200 > 4.0) and (q50 > 0.0)
        eff_rvol = exit_rvol + (6.0 if bull_uptrend else 0.0)
        eff_dvol = exit_dvol + (5.0 if bull_uptrend else 0.0)

        # Pick defensive asset: if high vol crash, prefer pure haven (TLT/GLD/BIL) over equity sectors (XLE/XLU)
        dpick = def_pick_pure_haven[i] if (use_pure_haven_in_crash and rv > 26.0) else def_pick_60_20[i]

        new_state = curr_state
        if curr_state == 1:
            if days_in >= min_hold_tqqq:
                # Peak-drawdown stop catches sudden crashes starting +15% above the 200d SMA!
                peak_stop = (d50 <= peak_dd_cap) and (q20 < -2.0)
                vol_or_trend_exit = (
                    (dv > eff_dvol)
                    or (rv > eff_rvol)
                    or (vr > exit_vr)
                    or (s200 < exit_spy)
                    or peak_stop
                )
                if vol_or_trend_exit or dl50:
                    new_state = 0
                    via_donchian = (dl50 or peak_stop) and (not ((dv > eff_dvol) or (rv > eff_rvol) or (vr > exit_vr) or (s200 < exit_spy)))
        else:
            if days_in >= min_hold_def and days_in_asset >= min_hold_def:
                # Re-entry: either standard calm vol OR Downside Vol has calmed + price reclaimed 20d/50d trend
                calm_entry = (
                    ((rv < entry_rvol) or (dv10 < entry_dvol and q20 > 0.0))
                    and (vr < entry_vr)
                    and (s200 > entry_spy)
                    and (d50 > peak_dd_cap * 0.85)
                )
                if via_donchian:
                    rec_ok = (b5 >= 3.0) or (q20 > 0.5) or (days_in >= 25)
                    ok = (not dl50) and rec_ok and (s200 > entry_spy) and (rv < entry_rvol * 1.15) and (vr < entry_vr * 1.15)
                else:
                    ok = calm_entry and (not dl50)

                if ok:
                    new_state = 1
                    via_donchian = False

        if new_state != curr_state:
            n_transitions += 1
            curr_state = new_state
            days_in = 0
            days_in_asset = 0
            if curr_state == 1:
                if use_qld_gear and ((q50 < -1.5) or (dv10 > 18.0 and q50 < 1.0) or (q200 < 0.0)):
                    curr_asset = 1  # 2x QLD
                else:
                    curr_asset = 0  # 3x TQQQ
            else:
                curr_asset = dpick
        else:
            if curr_state == 1 and use_qld_gear and days_in_asset >= min_hold_tqqq:
                want_ast = 1 if ((q50 < -1.5) or (dv10 > 18.0 and q50 < 1.0) or (q200 < 0.0)) else 0
                if want_ast != curr_asset:
                    curr_asset = want_ast
                    days_in_asset = 0
            elif curr_state == 0 and rerank_def_days > 0 and days_in_asset >= min_hold_def and (days_in_asset % rerank_def_days == 0):
                if dpick != curr_asset:
                    curr_asset = dpick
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

    _, asset_names = compute_defensive_picks(
        px_c, mom_long_days=60, mom_short_days=20, ext_sma_window=50, ext_max_pct=20.0, rank_by="mom_long"
    )
    cols_11 = asset_names + ["QQQ", "SPY", "HYG", "LQD"]
    px_c_11 = px_c[cols_11].values.astype(np.float64)
    px_o_7 = px_o[asset_names].values.astype(np.float64)
    close_mat = px_c_11[:, :7]

    feats_d = compute_downside_and_structural_features_numba(
        px_c_11[:, 7], px_c_11[:, 8], px_c_11[:, 2], px_c_11[:, 3], px_c_11[:, 4], px_c_11[:, 5]
    )

    configs = [
        # (Name, exit_dvol, exit_rvol, exit_vr, exit_spy, peak_dd_cap, use_qld_gear, use_pure_haven, entry_dvol, entry_rvol, entry_vr, entry_spy, mh_t, mh_d, rrk)
        ("0. Baseline Bull-Buf Wk (Ref)", 99.0, 33.0, 1.40, -2.5, -99.0, False, False, 0.0, 22.0, 1.30, -2.5, 1, 3, 5),
        ("1. Downside-Vol (25%) + Peak-DD (-10%) + Wk DEF", 25.0, 32.0, 1.38, -2.5, -10.0, False, False, 18.0, 22.0, 1.28, -2.5, 1, 3, 5),
        ("2. Downside-Vol (24%) + Peak-DD (-9%) + Pure-Haven Crash", 24.0, 30.0, 1.35, -2.5, -9.0, False, True, 18.0, 22.0, 1.28, -2.5, 1, 3, 5),
        ("3. 3-Gear (TQQQ/QLD/DEF) + Downside-Vol + Peak-DD (-9.5%)", 25.0, 32.0, 1.38, -2.5, -9.5, True, True, 18.0, 22.0, 1.28, -2.5, 1, 3, 5),
        ("4. 3-Gear Ultra-Low-DD (DVol 22%, RVol 26%, Peak-DD -8.5%)", 22.0, 26.0, 1.32, -2.0, -8.5, True, True, 16.0, 20.0, 1.25, -2.0, 2, 3, 5),
    ]

    print("=" * 120)
    print(f"{'Model':56s} | {'Full CAGR':9s} | {'Full DD':8s} | {'Calmar':6s} | {'Syn 00-10 CAGR/DD':18s} | {'Act 10-26 CAGR/DD':18s}")
    print("-" * 120)
    for cfg in configs:
        name = cfg[0]
        args = cfg[1:]
        eq, st_a, ast_a, ntr = simulate_downside_vol_regime_numba(s_idx, *feats_d, close_mat, px_o_7, *args)
        _, cagr, mdd, shp, _, cal = compute_metrics_numba(eq, ntr)
        _, c_syn, m_syn, _, _, _ = compute_metrics_numba(eq[:cutoff_idx + 1], 0)
        _, c_act, m_act, _, _, _ = compute_metrics_numba(eq[cutoff_idx:] / eq[cutoff_idx], 0)
        print(
            f"{name:56s} | {cagr:8.2f}% | {mdd:7.2f}% | {cal:6.2f} | {c_syn:6.2f}% / {m_syn:6.2f}% | {c_act:6.2f}% / {m_act:6.2f}%"
        )

    # Test on 200 True Path-Level Market Bootstrap paths & 200 Unseen Adversarial Crash paths
    n = len(px_c_11)
    cc_ret_mat = np.zeros((n, 11), dtype=np.float64)
    co_ret_mat = np.zeros((n, 7), dtype=np.float64)
    for t in range(1, n):
        cc_ret_mat[t] = px_c_11[t] / px_c_11[t - 1] - 1.0
        co_ret_mat[t] = px_o_7[t] / px_c_11[t - 1, :7] - 1.0

    n_paths = 200
    path_cagr = {c[0]: np.zeros(n_paths) for c in configs}
    path_mdd = {c[0]: np.zeros(n_paths) for c in configs}
    adv_cagr = {c[0]: np.zeros(n_paths) for c in configs}
    adv_mdd = {c[0]: np.zeros(n_paths) for c in configs}

    for p_i in range(n_paths):
        syn_c, syn_o = generate_true_path_bootstrap_market_numba(cc_ret_mat, co_ret_mat, 20, 3000 + p_i)
        fd_s = compute_downside_and_structural_features_numba(
            syn_c[:, 7], syn_c[:, 8], syn_c[:, 2], syn_c[:, 3], syn_c[:, 4], syn_c[:, 5]
        )
        c_mat_s = syn_c[:, :7]
        for cfg in configs:
            name = cfg[0]
            args = cfg[1:]
            eq_s, _, _, ntr_s = simulate_downside_vol_regime_numba(s_idx, *fd_s, c_mat_s, syn_o, *args)
            _, c_val, m_val, _, _, _ = compute_metrics_numba(eq_s, ntr_s)
            path_cagr[name][p_i] = c_val
            path_mdd[name][p_i] = m_val

        adv_c, adv_o = generate_adversarial_unseen_market_numba(3000, 8000 + p_i)
        fd_a = compute_downside_and_structural_features_numba(
            adv_c[:, 7], adv_c[:, 8], adv_c[:, 2], adv_c[:, 3], adv_c[:, 4], adv_c[:, 5]
        )
        c_mat_a = adv_c[:, :7]
        for cfg in configs:
            name = cfg[0]
            args = cfg[1:]
            eq_a, _, _, ntr_a = simulate_downside_vol_regime_numba(270, *fd_a, c_mat_a, adv_o, *args)
            _, c_val2, m_val2, _, _, _ = compute_metrics_numba(eq_a, ntr_a)
            adv_cagr[name][p_i] = c_val2
            adv_mdd[name][p_i] = m_val2

    print("\n" + "=" * 120)
    print(f"{'Model':56s} | {'True Path Boot P50 / P5 CAGR':28s} | {'True Path Med / P95 DD':22s} | {'Unseen Adv Crash Med CAGR / DD':30s}")
    print("-" * 120)
    for cfg in configs:
        name = cfg[0]
        pc = path_cagr[name]
        pm = path_mdd[name]
        ac = adv_cagr[name]
        am = adv_mdd[name]
        print(
            f"{name:56s} | {np.median(pc):6.2f}% / {np.percentile(pc, 5):6.2f}%          | "
            f"{np.median(pm):6.2f}% / {np.percentile(pm, 5):6.2f}%    | "
            f"{np.median(ac):+6.2f}% / {np.median(am):6.2f}%"
        )


if __name__ == "__main__":
    main()
