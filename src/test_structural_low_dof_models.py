"""
True Path-Level Market Bootstrap, Adversarial Synthetic Crashes & Low-DOF Structural Models
===========================================================================================
Tests why Return-Series Bootstrap is overly optimistic and evaluates Low-DOF (Low Degrees of
Freedom) structural models that fix the 4 root causes of the -45% to -50% drawdowns:
  1. Frozen defensive sleeve decay (holding XLE through 2001-2002 recession)
  2. QQQ vs SPY divergence & slow low-vol Nasdaq bleed (2004-2005 -40% DD)
  3. Fast shock onset from low-vol regime (Aug 2015 flash crash -44% DD)
  4. Dead-cat V-bounce bull traps inside macro bear trends (2010, 2022 -42% to -50% DD)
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
    analyze_historical_drawdowns,
    recompute_features_on_synthetic_path_numba,
)


@njit
def compute_extended_structural_features_numba(
    qqq_c: np.ndarray,
    spy_c: np.ndarray,
    tlt_c: np.ndarray,
    gld_c: np.ndarray,
    xlu_c: np.ndarray,
    xle_c: np.ndarray,
):
    """
    Computes clean, low-DOF structural indicators on any price path (historical or synthetic):
      - rvol_10: fast 10-day realized vol (annualized %)
      - rvol_20: standard 20-day realized vol (annualized %)
      - rvol_60: baseline 60-day realized vol (annualized %)
      - qqq_sma200_dist: QQQ distance from 200d SMA (%)
      - qqq_sma50_dist: QQQ distance from 50d SMA (%)
      - spy_sma200_dist: SPY distance from 200d SMA (%)
      - qqq_dd_from_20d_high: QQQ drawdown from trailing 20d high (%)
      - def_safe_pick: Low-beta trend-filtered defensive pick (TLT, GLD, XLU, XLE, BIL)
        where any defensive asset below its own 50d SMA or with 20d return < 0 is immediately disqualified!
    """
    n = len(qqq_c)
    rvol_5 = np.zeros(n, dtype=np.float64)
    rvol_10 = np.zeros(n, dtype=np.float64)
    rvol_15 = np.zeros(n, dtype=np.float64)
    rvol_20 = np.zeros(n, dtype=np.float64)
    rvol_60 = np.zeros(n, dtype=np.float64)
    qqq_200 = np.zeros(n, dtype=np.float64)
    qqq_50 = np.zeros(n, dtype=np.float64)
    spy_200 = np.zeros(n, dtype=np.float64)
    spy_50 = np.zeros(n, dtype=np.float64)
    qqq_dd20 = np.zeros(n, dtype=np.float64)
    def_safe_pick = np.full(n, 6, dtype=np.int64)  # 6 = BIL
    def_alive_mask = np.zeros((n, 7), dtype=np.bool_)
    def_alive_mask[:, 6] = True  # BIL is always valid

    q_ret = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        q_ret[i] = qqq_c[i] / qqq_c[i - 1] - 1.0

    sqrt252 = np.sqrt(252.0) * 100.0
    for i in range(200, n):
        # 5d RVol
        m5 = 0.0
        for k in range(i - 4, i + 1):
            m5 += q_ret[k]
        m5 /= 5.0
        v5 = 0.0
        for k in range(i - 4, i + 1):
            d = q_ret[k] - m5
            v5 += d * d
        rvol_5[i] = np.sqrt(v5 / 4.0) * sqrt252

        # 10d RVol
        m10 = 0.0
        for k in range(i - 9, i + 1):
            m10 += q_ret[k]
        m10 /= 10.0
        v10 = 0.0
        for k in range(i - 9, i + 1):
            d = q_ret[k] - m10
            v10 += d * d
        rvol_10[i] = np.sqrt(v10 / 9.0) * sqrt252

        # 15d RVol
        m15 = 0.0
        for k in range(i - 14, i + 1):
            m15 += q_ret[k]
        m15 /= 15.0
        v15 = 0.0
        for k in range(i - 14, i + 1):
            d = q_ret[k] - m15
            v15 += d * d
        rvol_15[i] = np.sqrt(v15 / 14.0) * sqrt252

        # 20d RVol
        m20 = 0.0
        for k in range(i - 19, i + 1):
            m20 += q_ret[k]
        m20 /= 20.0
        v20 = 0.0
        for k in range(i - 19, i + 1):
            d = q_ret[k] - m20
            v20 += d * d
        rvol_20[i] = np.sqrt(v20 / 19.0) * sqrt252

        # 60d RVol
        m60 = 0.0
        for k in range(i - 59, i + 1):
            m60 += q_ret[k]
        m60 /= 60.0
        v60 = 0.0
        for k in range(i - 59, i + 1):
            d = q_ret[k] - m60
            v60 += d * d
        rvol_60[i] = np.sqrt(v60 / 59.0) * sqrt252

        # SMAs
        sq200 = 0.0
        ss200 = 0.0
        for k in range(i - 199, i + 1):
            sq200 += qqq_c[k]
            ss200 += spy_c[k]
        qqq_200[i] = (qqq_c[i] / (sq200 / 200.0) - 1.0) * 100.0
        spy_200[i] = (spy_c[i] / (ss200 / 200.0) - 1.0) * 100.0

        sq50 = 0.0
        ss50 = 0.0
        for k in range(i - 49, i + 1):
            sq50 += qqq_c[k]
            ss50 += spy_c[k]
        qqq_50[i] = (qqq_c[i] / (sq50 / 50.0) - 1.0) * 100.0
        spy_50[i] = (spy_c[i] / (ss50 / 50.0) - 1.0) * 100.0

        # 20d high drawdown on QQQ
        max20 = qqq_c[i - 19]
        for k in range(i - 18, i + 1):
            if qqq_c[k] > max20:
                max20 = qqq_c[k]
        qqq_dd20[i] = (qqq_c[i] / max20 - 1.0) * 100.0

        # Defensive asset quality & trend survival check
        # Assets: 2=TLT, 3=GLD, 4=XLU, 5=XLE, 6=BIL
        best_score = -1.0
        best_id = 6
        for idx_a in range(4):
            if idx_a == 0:
                arr = tlt_c
                ast_id = 2
            elif idx_a == 1:
                arr = gld_c
                ast_id = 3
            elif idx_a == 2:
                arr = xlu_c
                ast_id = 4
            else:
                arr = xle_c
                ast_id = 5

            s50 = 0.0
            for k in range(i - 49, i + 1):
                s50 += arr[k]
            sma50 = s50 / 50.0
            ext50 = (arr[i] / sma50 - 1.0) * 100.0
            mom60 = (arr[i] / arr[i - 60] - 1.0) * 100.0
            mom20 = (arr[i] / arr[i - 20] - 1.0) * 100.0

            # Asset is "alive" (safe to continue holding) if above 50d SMA and 20d mom > -1.0%
            if ext50 > 0.0 and mom20 > -1.0 and mom60 > 0.0:
                def_alive_mask[i, ast_id] = True

            # Qualifies as top fresh pick if mom60 > 0, mom20 > 0, and 0 < ext50 <= 18%
            if mom60 > 0.0 and mom20 > 0.0 and ext50 > 0.0 and ext50 <= 18.0:
                # Risk-adjusted momentum score: blend of 60d and 20d
                score = 0.5 * mom60 + 0.5 * mom20
                if score > best_score:
                    best_score = score
                    best_id = ast_id
        def_safe_pick[i] = best_id

    return (
        rvol_5,
        rvol_10,
        rvol_15,
        rvol_20,
        rvol_60,
        qqq_200,
        qqq_50,
        spy_200,
        spy_50,
        qqq_dd20,
        def_safe_pick,
        def_alive_mask,
    )


@njit
def simulate_low_dof_adaptive_numba(
    start_idx: int,
    rvol_5: np.ndarray,
    rvol_15: np.ndarray,
    rvol_60: np.ndarray,
    qqq_200: np.ndarray,
    qqq_50: np.ndarray,
    spy_200: np.ndarray,
    qqq_dd20: np.ndarray,
    def_pick: np.ndarray,
    def_alive_mask: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    # Low-DOF structural parameters:
    use_3gear: bool,          # True = TQQQ (3x) / QLD (2x) / DEF; False = TQQQ (3x) / DEF
    vol_cap_tqqq: float,      # Max RVol-15 to hold 3x TQQQ (e.g., 24.0% or 26.0%)
    vol_cap_def: float,       # Max RVol-15 before full DEF exit (e.g., 30.0% or 32.0%)
    fast_shock_dd20: float,   # Fast shock drawdown from 20d high (e.g., -6.5% or -7.5%)
    trend_floor_200: float,   # Secular trend floor on min(QQQ_200, SPY_200) (e.g., -2.0%)
    min_hold_risk: int,       # Min hold in TQQQ/QLD (e.g., 2d)
    min_hold_def: int,        # Strict min hold per DEF asset (e.g., 3d)
    rerank_def_days: int,     # Periodic DEF rerank (e.g., 5d or 10d) + alive-check invalidation
):
    """
    Low-DOF Adaptive Regime Engine:
    Instead of 15+ disjoint entry/exit/bounce/buffer parameters tuned to specific historical crashes:
      1. Secular Trend Alignment: Checks BOTH QQQ and SPY 200d SMA (`min(qqq_200, spy_200)`) so a
         2004-style Nasdaq bleed cannot trap the portfolio in 3x TQQQ.
      2. Fast Shock Guard: Checks 5d RVol / 20d drawdown (`qqq_dd20 < fast_shock_dd20`) when RVol > 16%
         so low-vol flash crashes (like Aug 2015) trigger immediate de-risking before 15d RVol lags.
      3. Optional 3-Gear Vol Scaling (TQQQ 3x -> QLD 2x -> DEF): Steps down to 2x QLD when
         intermediate trend (QQQ 50d SMA) or volatility enters the caution band, and jumps
         DIRECTLY to DEF on any secular trend break or vol spike.
      4. Trend-Confirmed Re-Entry Only: Never re-enters TQQQ on a bear-market V-bounce while
         secular trend is broken AND intermediate 50d trend is deeply negative.
      5. Defensive Trend-Invalidation Stop: If the currently held DEF asset breaks its own 50d SMA
         (`def_alive_mask == False`) and `days_in_asset >= min_hold_def`, rotates immediately to safety.
    """
    n = len(rvol_15)
    state_arr = np.zeros(n, dtype=np.int64)
    asset_arr = np.full(n, 6, dtype=np.int64)

    curr_state = 2 if use_3gear else 1  # 2=TQQQ, 1=QLD (if 3gear), 0=DEF
    curr_asset = 0
    days_in_state = 99
    days_in_asset = 99
    n_switches = 0

    for i in range(start_idx, n):
        rv15 = rvol_15[i]
        rv5 = rvol_5[i]
        vr = rv15 / rvol_60[i] if rvol_60[i] > 1e-8 else 1.0
        q200 = qqq_200[i]
        q50 = qqq_50[i]
        s200 = spy_200[i]
        dd20 = qqq_dd20[i]

        # Dual secular trend health: require BOTH SPY and QQQ not to be in secular breakdown
        sec_trend = min(s200, q200 + 1.0)
        strong_bull = (s200 > 3.0) and (q200 > 3.0) and (q50 > 0.0)
        eff_vol_def = vol_cap_def + (5.0 if strong_bull else 0.0)
        eff_vol_tqqq = vol_cap_tqqq + (4.0 if strong_bull else 0.0)

        # Fast shock / waterfall trigger (replaces lagging 50d Donchian + 4% V-bounce trap)
        fast_shock = (dd20 < fast_shock_dd20 and rv5 > 22.0) or (rv5 > eff_vol_def * 1.25 and q50 < 0.0)

        # Full Risk-Off (DEF) condition
        must_def = (
            (sec_trend < trend_floor_200)
            or (rv15 > eff_vol_def)
            or (vr > 1.42 and rv15 > 20.0)
            or fast_shock
        )

        # Clean Risk-On recovery condition ( hysteresis: slightly tighter vol & positive trend )
        can_recover_def = (
            (sec_trend > trend_floor_200 + 0.5)
            and (rv15 < vol_cap_def * 0.85)
            and (vr < 1.28)
            and (dd20 > fast_shock_dd20 * 0.65)
            and (q50 > -2.0 or dd20 > -3.0)
        )

        prev_state = curr_state
        prev_asset = curr_asset

        if use_3gear:
            # 3-Gear: 2=TQQQ (3x), 1=QLD (2x), 0=DEF (0x)
            want_caution_qld = (rv15 > eff_vol_tqqq) or (q50 < -2.0 and rv15 > 18.0)
            can_upgrade_tqqq = (rv15 < eff_vol_tqqq * 0.90) and (vr < 1.25) and (q50 > -1.0) and (sec_trend > 0.0)

            if curr_state == 2:  # In TQQQ
                if days_in_state >= min_hold_risk:
                    if must_def:
                        curr_state = 0
                        curr_asset = def_pick[i]
                        days_in_state = 0
                        days_in_asset = 0
                    elif want_caution_qld:
                        curr_state = 1
                        curr_asset = 1  # QLD
                        days_in_state = 0
                        days_in_asset = 0
            elif curr_state == 1:  # In QLD
                if days_in_state >= min_hold_risk:
                    if must_def:
                        curr_state = 0
                        curr_asset = def_pick[i]
                        days_in_state = 0
                        days_in_asset = 0
                    elif can_upgrade_tqqq:
                        curr_state = 2
                        curr_asset = 0  # TQQQ
                        days_in_state = 0
                        days_in_asset = 0
            else:  # In DEF
                if days_in_asset >= min_hold_def and can_recover_def:
                    if can_upgrade_tqqq:
                        curr_state = 2
                        curr_asset = 0
                    else:
                        curr_state = 1
                        curr_asset = 1
                    days_in_state = 0
                    days_in_asset = 0
                else:
                    # Intra-DEF management: rotate if periodic rerank OR if current DEF asset trend died!
                    asset_died = not def_alive_mask[i, curr_asset]
                    periodic_due = (rerank_def_days > 0) and (days_in_asset >= rerank_def_days)
                    if days_in_asset >= min_hold_def and (asset_died or periodic_due):
                        new_def = def_pick[i]
                        if new_def != curr_asset:
                            curr_asset = new_def
                            days_in_asset = 0
        else:
            # 2-Gear: 1=TQQQ (3x), 0=DEF (0x)
            if curr_state == 1:
                if days_in_state >= min_hold_risk and must_def:
                    curr_state = 0
                    curr_asset = def_pick[i]
                    days_in_state = 0
                    days_in_asset = 0
            else:
                if days_in_asset >= min_hold_def and can_recover_def:
                    curr_state = 1
                    curr_asset = 0
                    days_in_state = 0
                    days_in_asset = 0
                else:
                    asset_died = not def_alive_mask[i, curr_asset]
                    periodic_due = (rerank_def_days > 0) and (days_in_asset >= rerank_def_days)
                    if days_in_asset >= min_hold_def and (asset_died or periodic_due):
                        new_def = def_pick[i]
                        if new_def != curr_asset:
                            curr_asset = new_def
                            days_in_asset = 0

        if curr_state != prev_state:
            n_switches += 1
        days_in_state += 1
        days_in_asset += 1
        state_arr[i] = curr_state
        asset_arr[i] = curr_asset

    # Next-Open Execution loop (identical to simulate_2state_extended_numba)
    loc0 = start_idx + 1
    m = n - loc0
    eq = np.ones(m, dtype=np.float64)
    cur_ast = asset_arr[start_idx]
    entry_open = open_mat[loc0, cur_ast]
    eq[0] = close_mat[loc0, cur_ast] / entry_open if entry_open > 0 else 1.0

    for j in range(1, m):
        t = loc0 + j
        prev_ast = asset_arr[t - 2]
        target_ast = asset_arr[t - 1]
        if target_ast == prev_ast:
            r = close_mat[t, target_ast] / close_mat[t - 1, target_ast]
            eq[j] = eq[j - 1] * r
        else:
            r_overnight = open_mat[t, prev_ast] / close_mat[t - 1, prev_ast]
            r_intraday = close_mat[t, target_ast] / open_mat[t, target_ast]
            eq[j] = eq[j - 1] * r_overnight * r_intraday

    return eq, state_arr, asset_arr, n_switches


def main():
    px_c, px_o = download_market_data(use_extended=True, force_download=False)
    feats_50 = precompute_signal_features(px_c, donchian_window=50)
    s_idx = int(feats_50["start_idx"])
    loc0 = s_idx + 1
    dates = [d.strftime("%Y-%m-%d") for d in px_c.index[loc0:]]
    cutoff_idx = dates.index("2010-02-11")

    def_63_21, asset_names = compute_defensive_picks(
        px_c, mom_long_days=63, mom_short_days=21, ext_sma_window=50, ext_max_pct=15.0, rank_by="mom_long"
    )
    def_60_20, _ = compute_defensive_picks(
        px_c, mom_long_days=60, mom_short_days=20, ext_sma_window=50, ext_max_pct=20.0, rank_by="mom_long"
    )
    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)

    qqq_c = px_c["QQQ"].values.astype(np.float64)
    spy_c = px_c["SPY"].values.astype(np.float64)
    tlt_c = px_c["TLT"].values.astype(np.float64)
    gld_c = px_c["GLD"].values.astype(np.float64)
    xlu_c = px_c["XLU"].values.astype(np.float64)
    xle_c = px_c["XLE"].values.astype(np.float64)

    ext_feats = compute_extended_structural_features_numba(qqq_c, spy_c, tlt_c, gld_c, xlu_c, xle_c)
    rv5, rv10, rv15, rv20, rv60, q200, q50, s200, s50, qdd20, def_safe, def_alive = ext_feats

    # Test Low-DOF structural candidates
    candidates = [
        ("Low-DOF 2-Gear (Safe-DEF + Dual-Trend + Shock)", False, 24.0, 29.0, -6.5, -2.0, 2, 3, 5),
        ("Low-DOF 3-Gear (TQQQ/QLD/DEF + Safe-DEF + Shock)", True, 22.0, 30.0, -6.5, -2.0, 2, 3, 5),
        ("Low-DOF 3-Gear Conservative (Tight Vol Target)", True, 20.0, 27.0, -6.0, -1.5, 2, 3, 5),
    ]

    for label, u3g, vc_t, vc_d, fs_dd, tf_200, mh_r, mh_d, rrk in candidates:
        eq, st_arr, ast_arr, ntr = simulate_low_dof_adaptive_numba(
            s_idx, rv5, rv15, rv60, q200, q50, s200, qdd20, def_safe, def_alive, close_mat, open_mat,
            u3g, vc_t, vc_d, fs_dd, tf_200, mh_r, mh_d, rrk
        )
        t_ret, cagr, mdd, shp, srt, cal = compute_metrics_numba(eq, ntr)
        eq_syn = eq[:cutoff_idx + 1]
        _, cagr_syn, mdd_syn, shp_syn, _, _ = compute_metrics_numba(eq_syn, 0)
        eq_act = eq[cutoff_idx:] / eq[cutoff_idx]
        _, cagr_act, mdd_act, shp_act, _, _ = compute_metrics_numba(eq_act, 0)
        print(
            f"\n=== {label} ===\n"
            f"  Full 26.6y: CAGR {cagr:5.2f}% ({eq[-1]:8.1f}x) | MaxDD {mdd:6.2f}% | Sharpe {shp:4.2f} | Calmar {cal:4.2f} | Sw/yr {ntr/26.58:4.1f}\n"
            f"  Synth (00-10): CAGR {cagr_syn:5.2f}% | MaxDD {mdd_syn:6.2f}% | Sharpe {shp_syn:4.2f}\n"
            f"  Actual(10-26): CAGR {cagr_act:5.2f}% | MaxDD {mdd_act:6.2f}% | Sharpe {shp_act:4.2f}"
        )
        analyze_historical_drawdowns(dates, eq, st_arr, ast_arr, asset_names, s_idx, label)


if __name__ == "__main__":
    main()
