"""
Exact True Path-Level Market Bootstrap, Unseen Crash Stress & Anti-Overfit Architecture Test
============================================================================================
Uses `recompute_features_exact_numba` (verified to <1e-12 discrepancy against pandas
`precompute_signal_features`) to test:
  1. How the existing strategies perform under TRUE Path-Level Market Bootstrap (where raw
     asset returns are block-resampled, price trajectories are reconstructed, and all
     moving averages, 252d VR, 15d RVol, 50d Donchian, and DEF momentum are recomputed
     from scratch on the stitched market path).
  2. How structural, non-overfitted improvements perform across:
     - Historical Full 26.6y (2000-2026), Synthetic Era (2000-2010), Actual Era (2010-2026)
     - True Path-Level Market Bootstrap (250 paths, L=20)
     - Unseen Parametric Crash Generator (250 paths: Flash Crashes from Bull Peaks,
       Grinding Low-Vol Sawtooth Bears, Stagflation Dual Stock/Bond Shocks)
     - Leave-One-Crisis-Out (LOCO) across 6 major historical drawdowns.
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
from src.verify_true_path_bootstrap import recompute_features_exact_numba
from src.discover_anti_overfit_breakthrough import (
    generate_true_path_bootstrap_market_numba,
    generate_adversarial_unseen_market_numba,
)
from src.diagnose_crash_overfitting_and_better_models import analyze_historical_drawdowns


@njit
def simulate_anti_overfit_structural_numba(
    start_idx: int,
    rvol: np.ndarray,
    vr: np.ndarray,
    spy_dist: np.ndarray,
    spy_50d_dist: np.ndarray,
    qqq_50d_dist: np.ndarray,
    qqq_200d_dist: np.ndarray,
    credit_chg: np.ndarray,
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
    # Anti-Overfit Structural Upgrades
    fix_donchian_bypass: bool,      # 1. Prevent re-entering TQQQ 3 days after Donchian exit without bounce/timeout or while still at Donchian low
    gate_bull_buf_by_sma50: bool,   # 2. Only grant bull_rvol_buf when QQQ is ALSO above 50d SMA (prevents top-of-bull crash delay!)
    use_fast_crash_breaker: bool,   # 3. Fast crash circuit breaker: if QQQ drops > -3.5% below 50d SMA AND VR > 1.25 (catches flash crashes from high above 200d SMA)
    use_qld_caution_gear: bool,     # 4. Step down to 2x QLD (instead of 3x TQQQ) when QQQ < -1.5% below 50d SMA or RVol > 22%
    use_def_stop_loss: bool,        # 5. If rerank_def_days==0 (Pure Block), still rotate out of a DEF asset if it loses its trend (def_pick_idx changes to BIL or another leader after min_hold_def)
):
    n = len(rvol)
    state_arr = np.zeros(n, dtype=np.int32)
    asset_arr = np.zeros(n, dtype=np.int32)

    r0 = rvol[start_idx]
    v0 = vr[start_idx]
    s0 = spy_dist[start_idx]
    q50_0 = qqq_50d_dist[start_idx]
    d0 = is_donchian_low[start_idx]

    bull_ok0 = (s0 > bull_spy_thr) and ((not gate_bull_buf_by_sma50) or (q50_0 > 0.0))
    eff_exit_rvol0 = exit_rvol + (bull_rvol_buf if bull_ok0 else 0.0)

    if (r0 > eff_exit_rvol0) or (v0 > exit_vr) or (s0 < exit_spy) or d0:
        curr_state = 0
        curr_asset = def_pick_idx[start_idx]
        via_donchian = d0
    else:
        curr_state = 1
        curr_asset = 0
        via_donchian = False

    days_in = 0
    days_in_asset = 0
    state_arr[start_idx] = curr_state
    asset_arr[start_idx] = curr_asset
    n_transitions = 0

    for i in range(start_idx + 1, n):
        days_in += 1
        days_in_asset += 1
        ri = rvol[i]
        vi = vr[i]
        si = spy_dist[i]
        s50 = spy_50d_dist[i]
        q50 = qqq_50d_dist[i]
        q200 = qqq_200d_dist[i]
        di = is_donchian_low[i]
        bi = bounce_pct_actual[i] >= recovery_bounce_pct

        new_state = curr_state
        if curr_state == 1:
            if days_in >= min_hold_tqqq:
                bull_ok = (si > bull_spy_thr) and ((not gate_bull_buf_by_sma50) or (q50 > 0.0))
                eff_exit_rvol = exit_rvol + (bull_rvol_buf if bull_ok else 0.0)

                # Fast crash circuit breaker for crashes starting high above the 200d SMA:
                # If QQQ breaks > -4.0% below its 50d SMA AND SPY breaks > -3.0% below its 50d SMA with expanding vol (VR > 1.25 & RVol > 20%)
                fast_crash = use_fast_crash_breaker and (q50 < -4.0) and (s50 < -3.0) and (vi > 1.25) and (ri > 20.0)

                vol_trend_trig = (ri > eff_exit_rvol) or (vi > exit_vr) or (si < exit_spy) or fast_crash
                if vol_trend_trig or di:
                    new_state = 0
                    via_donchian = di and (not vol_trend_trig)
        else:
            if days_in >= min_hold_def and days_in_asset >= min_hold_def:
                core_ok = (ri < entry_rvol) and (vi < entry_vr) and (si > entry_spy)
                if use_fast_crash_breaker:
                    # Do not re-enter while fast_crash condition is still active
                    core_ok = core_ok and not ((q50 < -4.0) and (s50 < -3.0) and (vi > 1.20))

                if via_donchian:
                    rec_ok = bi or (days_in >= recovery_timeout_days)
                    if fix_donchian_bypass:
                        # Must actually satisfy rec_ok (bounce or timeout) AND not be at a fresh 50d Donchian low!
                        ok = (not di) and rec_ok and (si > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15)
                    else:
                        ok = core_ok or (rec_ok and (si > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15))
                else:
                    ok = core_ok and (not (fix_donchian_bypass and di))

                if ok:
                    new_state = 1
                    via_donchian = False

        if new_state != curr_state:
            n_transitions += 1
            curr_state = new_state
            days_in = 0
            days_in_asset = 0
            if curr_state == 1:
                if use_qld_caution_gear and ((q50 < -2.0) or (ri > 22.0 and q50 < 0.0)):
                    curr_asset = 1  # Start in 2x QLD during intermediate pullback/elevated vol
                else:
                    curr_asset = 0  # 3x TQQQ
            else:
                curr_asset = def_pick_idx[i]
        else:
            if curr_state == 1 and use_qld_caution_gear and days_in_asset >= min_hold_tqqq:
                want_ast = 1 if ((q50 < -2.0) or (ri > 22.0 and q50 < 0.0)) else 0
                if want_ast != curr_asset:
                    curr_asset = want_ast
                    days_in_asset = 0
            elif curr_state == 0 and days_in_asset >= min_hold_def:
                if rerank_def_days > 0 and (days_in_asset % rerank_def_days == 0):
                    if def_pick_idx[i] != curr_asset:
                        curr_asset = def_pick_idx[i]
                        days_in_asset = 0
                elif use_def_stop_loss and def_pick_idx[i] == 6 and curr_asset != 6:
                    # If all defensive risk assets fail the 3-gate trend screen (pick becomes BIL cash), exit dying DEF asset to BIL
                    curr_asset = 6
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
    def_63_21, _ = compute_defensive_picks(
        px_c, mom_long_days=63, mom_short_days=21, ext_sma_window=50, ext_max_pct=15.0, rank_by="mom_long"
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

    # Define models to compare on Historical, True Path-Level Market Bootstrap, and Unseen Adversarial Crashes
    models = [
        # (Name, use_60_20, args_tuple)
        ("1. Low-DD Baseline", False, (24.0, 1.35, -2.5, 99.0, 0.0, 22.0, 1.30, -2.5, 4.0, 25, 2, 3, 0, False, False, False, False, False)),
        ("2. Max-Ret Baseline", False, (25.0, 1.45, -3.0, 99.0, 0.0, 22.0, 1.30, -3.0, 4.0, 25, 2, 3, 0, False, False, False, False, False)),
        ("3. Weekly Rot Baseline", True, (36.0, 1.45, -3.5, 99.0, 0.0, 24.0, 1.25, -1.0, 3.0, 25, 1, 4, 5, False, False, False, False, False)),
        ("4. Bull-Buf Wk Baseline", True, (33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, False, False, False, False, False)),
        ("5. Structural A: Bull-Buf + Donch/SMA50/Shock Fix", True, (30.0, 1.38, -2.5, 4.0, 6.0, 22.0, 1.28, -2.5, 3.0, 25, 1, 3, 5, True, True, True, False, True)),
        ("6. Structural B: 3-Gear (TQQQ/QLD/DEF) + Shock Fix", True, (30.0, 1.38, -2.5, 4.0, 6.0, 22.0, 1.28, -2.5, 3.0, 25, 1, 3, 5, True, True, True, True, True)),
        ("7. Structural C: Tight 25% Vol + 3-Gear + Shock Fix", True, (25.0, 1.35, -2.5, 4.0, 5.0, 22.0, 1.25, -2.5, 3.0, 25, 2, 3, 5, True, True, True, True, True)),
        ("8. Structural D: Pure No-BullBuf + 3-Gear + Wk DEF", True, (26.0, 1.38, -2.5, 99.0, 0.0, 22.0, 1.28, -2.5, 3.0, 25, 2, 3, 5, True, True, True, True, True)),
    ]

    print("=" * 120)
    print(f"{'Model':48s} | {'Full CAGR':9s} | {'Full DD':8s} | {'Calmar':6s} | {'Syn 00-10 CAGR/DD':18s} | {'Act 10-26 CAGR/DD':18s}")
    print("-" * 120)
    for name, use_60, args in models:
        picks = dp_60 if use_60 else dp_63
        eq, st_a, ast_a, ntr = simulate_anti_overfit_structural_numba(
            s_idx, rv, vr, sp_d, sp50_d, q50_d, q200_d, cr_c, don_l, bnc_p, picks, close_mat, px_o_7, *args
        )
        _, cagr, mdd, shp, _, cal = compute_metrics_numba(eq, ntr)
        _, c_syn, m_syn, _, _, _ = compute_metrics_numba(eq[:cutoff_idx + 1], 0)
        _, c_act, m_act, _, _, _ = compute_metrics_numba(eq[cutoff_idx:] / eq[cutoff_idx], 0)
        print(
            f"{name:48s} | {cagr:8.2f}% | {mdd:7.2f}% | {cal:6.2f} | {c_syn:6.2f}% / {m_syn:6.2f}% | {c_act:6.2f}% / {m_act:6.2f}%"
        )

    # Now run 200 True Path-Level Market Bootstrap paths (with exact 252d VR recomputation)
    # and 200 Unseen Adversarial Crash paths
    n = len(px_c_11)
    cc_ret_mat = np.zeros((n, 11), dtype=np.float64)
    co_ret_mat = np.zeros((n, 7), dtype=np.float64)
    for t in range(1, n):
        cc_ret_mat[t] = px_c_11[t] / px_c_11[t - 1] - 1.0
        co_ret_mat[t] = px_o_7[t] / px_c_11[t - 1, :7] - 1.0

    n_paths = 200
    path_cagr = {m[0]: np.zeros(n_paths) for m in models}
    path_mdd = {m[0]: np.zeros(n_paths) for m in models}
    adv_cagr = {m[0]: np.zeros(n_paths) for m in models}
    adv_mdd = {m[0]: np.zeros(n_paths) for m in models}

    for p_i in range(n_paths):
        syn_c, syn_o = generate_true_path_bootstrap_market_numba(cc_ret_mat, co_ret_mat, 20, 2000 + p_i)
        (
            rv_s, vr_s, sp_s, sp50_s, q50_s, q200_s, cr_s, don_s, bnc_s, rsi_s, fs_s, dp63_s, dp60_s
        ) = recompute_features_exact_numba(
            syn_c[:, 7], syn_c[:, 8], syn_c[:, 9], syn_c[:, 10],
            syn_c[:, 2], syn_c[:, 3], syn_c[:, 4], syn_c[:, 5], 50
        )
        c_mat_s = syn_c[:, :7]
        for name, use_60, args in models:
            picks = dp60_s if use_60 else dp63_s
            eq_s, _, _, ntr_s = simulate_anti_overfit_structural_numba(
                s_idx, rv_s, vr_s, sp_s, sp50_s, q50_s, q200_s, cr_s, don_s, bnc_s, picks, c_mat_s, syn_o, *args
            )
            _, c_val, m_val, _, _, _ = compute_metrics_numba(eq_s, ntr_s)
            path_cagr[name][p_i] = c_val
            path_mdd[name][p_i] = m_val

        adv_c, adv_o = generate_adversarial_unseen_market_numba(3000, 7000 + p_i)
        (
            rv_a, vr_a, sp_a, sp50_a, q50_a, q200_a, cr_a, don_a, bnc_a, rsi_a2, fs_a, dp63_a, dp60_a
        ) = recompute_features_exact_numba(
            adv_c[:, 7], adv_c[:, 8], adv_c[:, 9], adv_c[:, 10],
            adv_c[:, 2], adv_c[:, 3], adv_c[:, 4], adv_c[:, 5], 50
        )
        c_mat_a = adv_c[:, :7]
        for name, use_60, args in models:
            picks = dp60_a if use_60 else dp63_a
            eq_a, _, _, ntr_a = simulate_anti_overfit_structural_numba(
                270, rv_a, vr_a, sp_a, sp50_a, q50_a, q200_a, cr_a, don_a, bnc_a, picks, c_mat_a, adv_o, *args
            )
            _, c_val2, m_val2, _, _, _ = compute_metrics_numba(eq_a, ntr_a)
            adv_cagr[name][p_i] = c_val2
            adv_mdd[name][p_i] = m_val2

    print("\n" + "=" * 120)
    print(f"{'Model':48s} | {'True Path Boot P50 / P5 CAGR':28s} | {'True Path Med / P95 DD':22s} | {'Unseen Adv Crash Med CAGR / DD':30s}")
    print("-" * 120)
    for name, _, _ in models:
        pc = path_cagr[name]
        pm = path_mdd[name]
        ac = adv_cagr[name]
        am = adv_mdd[name]
        print(
            f"{name:48s} | {np.median(pc):6.2f}% / {np.percentile(pc, 5):6.2f}%          | "
            f"{np.median(pm):6.2f}% / {np.percentile(pm, 5):6.2f}%    | "
            f"{np.median(ac):+6.2f}% / {np.median(am):6.2f}%"
        )


if __name__ == "__main__":
    main()
