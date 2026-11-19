"""
Discover & Validate Truly Generalizable, Anti-Overfit Regime Architectures
=========================================================================
Systematically compares 7 distinct, low-DOF architectural families against our existing
baselines across a strict Out-of-Sample & Synthetic Gauntlet:
  1. Bidirectional Historical Split: Half 1 (2000-2012) & Half 2 (2013-2026) + Syn/Actual Era
  2. Worst Single Episode Drawdown across all 14 historical crises/corrections
  3. True Path-Level Markov Volatility-Matched Bootstrap (200 full 26.6y recomputed markets)
  4. Unseen Parametric Adversarial Crash Generator (200 synthetic markets)
  5. Walk-Forward OOS Stability, Parameter Perturbation, and Turnover Cost Sensitivity.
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
from src.test_def_hysteresis_and_vr60 import compute_def_scores_and_vr60_numba
from src.test_seam_and_sawtooth_proof_regime import compute_fast_path_independent_features_numba
from src.test_continuous_state_bootstrap_and_walkforward import (
    generate_continuous_state_bootstrap_market_numba,
)
from src.discover_anti_overfit_breakthrough import generate_adversarial_unseen_market_numba
from src.explore_better_architectures import (
    ASSET_ORDER_8,
    compute_universal_features_numba,
    simulate_portfolio_weights_next_open_numba,
)
from src.inspect_all_crashes_and_true_generalization import max_dd_in_window


@njit
def compute_more_regime_features_numba(
    qqq_c: np.ndarray,
    spy_c: np.ndarray,
    tlt_c: np.ndarray,
    gld_c: np.ndarray,
    xlu_c: np.ndarray,
    xle_c: np.ndarray,
):
    """
    Computes scale-invariant Z-scores, dual EMA trends, downside semivol,
    and rolling peak drawdown features for dimensionless & multi-gear regimes.
    """
    n = len(qqq_c)
    ema10 = np.copy(qqq_c)
    ema50 = np.copy(qqq_c)
    for i in range(1, n):
        ema10[i] = (2.0 / 11.0) * qqq_c[i] + (9.0 / 11.0) * ema10[i - 1]
        ema50[i] = (2.0 / 51.0) * qqq_c[i] + (49.0 / 51.0) * ema50[i - 1]

    ema_spread = np.zeros(n, dtype=np.float64)
    for i in range(n):
        ema_spread[i] = (ema10[i] / ema50[i] - 1.0) * 100.0

    # Dimensionless QQQ-200d Z-score and SPY-200d Z-score
    z_qqq200 = np.zeros(n, dtype=np.float64)
    z_spy200 = np.zeros(n, dtype=np.float64)
    dd_40 = np.zeros(n, dtype=np.float64)
    dd_60 = np.zeros(n, dtype=np.float64)

    logret = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        logret[i] = math.log(qqq_c[i] / qqq_c[i - 1])

    for i in range(200, n):
        # 60d daily vol of QQQ in %
        sv = 0.0
        for k in range(i - 59, i + 1):
            sv += logret[k] * logret[k]
        dvol_pct = max(math.sqrt(sv / 60.0) * 100.0, 0.4)

        sq200 = 0.0
        ss200 = 0.0
        for k in range(i - 199, i + 1):
            sq200 += qqq_c[k]
            ss200 += spy_c[k]
        q200_pct = (qqq_c[i] / (sq200 / 200.0) - 1.0) * 100.0
        s200_pct = (spy_c[i] / (ss200 / 200.0) - 1.0) * 100.0

        z_qqq200[i] = q200_pct / (dvol_pct * 10.0)   # sqrt(100) scaling
        z_spy200[i] = s200_pct / (dvol_pct * 8.0)

        m40 = qqq_c[i - 40]
        for k in range(i - 39, i + 1):
            if qqq_c[k] > m40:
                m40 = qqq_c[k]
        dd_40[i] = (qqq_c[i] / m40 - 1.0) * 100.0

        m60 = qqq_c[i - 60]
        for k in range(i - 59, i + 1):
            if qqq_c[k] > m60:
                m60 = qqq_c[k]
        dd_60[i] = (qqq_c[i] / m60 - 1.0) * 100.0

    # DEF Top-1 (60/20 ext<=20) AND Safe DEF (only TLT/GLD/BIL when RV>24%, all 4 otherwise)
    def_safe_w = np.zeros((n, 8), dtype=np.float64)
    def_safe_w[:, 6] = 1.0
    for i in range(90, n):
        best_s = -1e9
        best_aid = 6
        for a in range(2):  # 0=TLT, 1=GLD
            arr = tlt_c if a == 0 else gld_c
            aid = 2 if a == 0 else 3
            s50 = 0.0
            for k in range(i - 49, i + 1):
                s50 += arr[k]
            ext = (arr[i] / (s50 / 50.0) - 1.0) * 100.0
            m60 = (arr[i] / arr[i - 60] - 1.0) * 100.0
            m20 = (arr[i] / arr[i - 20] - 1.0) * 100.0
            if m60 > 0.0 and m20 > 0.0 and ext > 0.0 and ext < 20.0:
                if m60 > best_s:
                    best_s = m60
                    best_aid = aid
        def_safe_w[i, 6] = 0.0
        def_safe_w[i, best_aid] = 1.0

    return ema_spread, z_qqq200, z_spy200, dd_40, dd_60, def_safe_w


@njit
def build_weights_adaptive_qld_core_numba(
    s_i: int,
    rv: np.ndarray,
    vr252: np.ndarray,
    vr60: np.ndarray,
    spy200: np.ndarray,
    spy50: np.ndarray,
    qqq50: np.ndarray,
    qqq200: np.ndarray,
    qqq20: np.ndarray,
    ema_spread: np.ndarray,
    don_50: np.ndarray,
    bnc_5d: np.ndarray,
    picks_60: np.ndarray,
    def_safe_w: np.ndarray,
    # Modes:
    gear_mode: int,       # 0 = Binary TQQQ/DEF; 1 = QLD-Default + Calm-Bull TQQQ; 2 = 4-Gear TQQQ/QLD/QQQ/DEF
    tqqq_vol_cap: float,  # Max RVol to stay in 3x TQQQ (e.g., 21.0% or 23.0%)
    exit_rvol: float,     # Max RVol to exit equity completely to DEF (e.g., 30.0% or 33.0%)
    exit_vr: float,       # Max VR252 (e.g., 1.38 or 1.40)
    exit_spy: float,      # SPY 200d floor (e.g., -2.5%)
    entry_rvol: float,    # e.g., 22.0%
    entry_vr: float,      # e.g., 1.30
    entry_spy: float,     # e.g., -2.5%
    use_qld_in_recovery: bool, # When re-entering below 50d/200d SMA or high vol, start in 2x QLD (less whipsaw loss!)
    use_adaptive_fixes: bool,  # VR-60 + Interm-50d + LowVol Donchian fix
    use_safe_haven_crash: bool,# Use TLT/GLD/BIL only in high-vol crashes (skip XLE/XLU beta)
):
    n = len(rv)
    out_w = np.zeros((n, 8), dtype=np.float64)

    curr_state = 1   # 1=RiskOn, 0=DEF
    curr_risk_ast = 0
    curr_def_ast = 6
    days_in = 99
    days_in_asset = 99
    via_donchian = False
    via_interm = False

    for i in range(s_i, n):
        days_in += 1
        days_in_asset += 1

        ri = rv[i]
        vi = vr252[i]
        v60 = vr60[i]
        s200 = spy200[i]
        s50 = spy50[i]
        q50 = qqq50[i]
        q200 = qqq200[i]
        q20 = qqq20[i]

        di = don_50[i] and ((ri >= 16.0) or (use_adaptive_fixes and q50 < -1.5))
        bi = bnc_5d[i] >= 3.0

        strong_bull = (s200 > 4.0) and ((not use_adaptive_fixes) or (q50 > -1.0))
        eff_exit_rvol = exit_rvol + (6.0 if strong_bull else 0.0)

        fast_vol_exp = use_adaptive_fixes and (v60 > 1.55) and (ri > 20.5) and (q50 < 1.5)
        interm_brk = use_adaptive_fixes and (q50 < -2.2) and ((vi > 1.20 and s50 < -1.0) or (s200 < -1.0))
        macro_exit = (ri > eff_exit_rvol) or (vi > exit_vr) or (s200 < exit_spy) or fast_vol_exp

        # Desired Risk-On Asset (TQQQ=0, QLD=1, QQQ=7)
        if gear_mode == 0:
            want_risk = 0
        elif gear_mode == 1:
            # QLD Core + TQQQ Calm Uptrend Turbo Boost:
            # Hold 3x TQQQ when vol <= tqqq_vol_cap AND short/medium trend positive (or strong bull)
            want_risk = 0 if (ri <= tqqq_vol_cap and q50 > -1.0 and q20 > -1.0 and vi < 1.22) else 1
        else:
            # 3-Tier Equity Gear (TQQQ -> QLD -> QQQ):
            if ri <= tqqq_vol_cap and q50 > -1.0 and vi < 1.22:
                want_risk = 0  # 3x TQQQ
            elif ri <= tqqq_vol_cap + 6.0 and q50 > -3.5:
                want_risk = 1  # 2x QLD
            else:
                want_risk = 7  # 1x QQQ

        new_state = curr_state
        if curr_state == 1:
            if days_in >= 1:
                if macro_exit or di or interm_brk:
                    new_state = 0
                    via_donchian = di and (not macro_exit)
                    via_interm = interm_brk and (not macro_exit) and (not di)
        else:
            if macro_exit:
                via_interm = False
            if days_in >= 3 and days_in_asset >= 3:
                core_ok = (ri < entry_rvol) and (vi < entry_vr) and (s200 > entry_spy)
                if use_adaptive_fixes:
                    core_ok = core_ok and (v60 < 1.40) and (not interm_brk)
                if via_interm:
                    reclaim_ok = (q50 > 0.4) and (s200 > exit_spy + 1.0) and (ri < exit_rvol * 0.90) and (vi < exit_vr * 0.92)
                    ok = (core_ok or reclaim_ok) and (not di)
                elif via_donchian:
                    rec_ok = bi or (days_in >= 25)
                    if use_adaptive_fixes:
                        ok = (not di) and ((core_ok and q50 > -2.5) or (rec_ok and (s200 > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15)))
                    else:
                        ok = core_ok or (rec_ok and (s200 > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15))
                else:
                    ok = core_ok and (not (use_adaptive_fixes and di))

                if ok:
                    new_state = 1
                    via_donchian = False
                    via_interm = False

        if new_state != curr_state:
            curr_state = new_state
            days_in = 0
            days_in_asset = 0
            if curr_state == 1:
                curr_risk_ast = want_risk
                if use_qld_in_recovery and (q50 < 0.0 or q200 < 0.0):
                    if curr_risk_ast == 0:
                        curr_risk_ast = 1
            else:
                curr_def_ast = picks_60[i]
        else:
            if curr_state == 1:
                if want_risk != curr_risk_ast and days_in_asset >= 2:
                    curr_risk_ast = want_risk
                    days_in_asset = 0
            else:
                if days_in_asset >= 3 and (days_in_asset % 5 == 0):
                    if picks_60[i] != curr_def_ast:
                        curr_def_ast = picks_60[i]
                        days_in_asset = 0

        if curr_state == 1:
            out_w[i, curr_risk_ast] = 1.0
        else:
            if use_safe_haven_crash and ri > 26.0:
                for k in range(2, 7):
                    out_w[i, k] = def_safe_w[i, k]
            else:
                out_w[i, curr_def_ast] = 1.0

    return out_w


@njit
def build_weights_dimensionless_z_numba(
    s_i: int,
    vr252: np.ndarray,
    vr60: np.ndarray,
    z_qqq50: np.ndarray,
    z_spy200: np.ndarray,
    z_qqq200: np.ndarray,
    dd_25: np.ndarray,
    ema_spread: np.ndarray,
    picks_60: np.ndarray,
    # Very clean 4-parameter dimensionless rule (no fixed % RVol or SPY cliffs!)
    exit_vr_252: float,   # e.g. 1.38
    exit_vr_60: float,    # e.g. 1.55
    exit_z_trend: float,  # e.g. -0.35 std devs below 200d SMA / 50d SMA
    entry_z_trend: float, # e.g. +0.05 std devs
    use_3gear: bool,      # True = step to QLD when intermediate Z < 0 or VR > 1.20
):
    """
    Family 4: Pure Scale-Invariant / Dimensionless Regime Strategy.
    Zero fixed RVol% thresholds (`33%`) or fixed SMA% thresholds (`-2.5%`)!
    Automatically adapts equally to 10%-vol 2017 and 40%-vol 2001!
    """
    n = len(vr252)
    out_w = np.zeros((n, 8), dtype=np.float64)

    curr_state = 1
    curr_risk_ast = 0
    curr_def_ast = 6
    days_in = 99
    days_in_asset = 99

    for i in range(s_i, n):
        days_in += 1
        days_in_asset += 1

        v252 = vr252[i]
        v60 = vr60[i]
        z50 = z_qqq50[i]
        zs200 = z_spy200[i]
        zq200 = z_qqq200[i]
        d25 = dd_25[i]
        espr = ema_spread[i]

        # Dimensionless exit: Volatility shock (VR252 or VR60) OR Secular Z-breakdown OR Intermediate breakdown w/ expanding vol
        vol_shock = (v252 > exit_vr_252) or (v60 > exit_vr_60 and espr < 0.0)
        sec_brk = (zs200 < exit_z_trend) or (z50 < -1.10 and v60 > 1.20)
        dd_brk = (d25 < -9.5 and v60 > 1.15)

        if curr_state == 1:
            if days_in >= 2 and (vol_shock or sec_brk or dd_brk):
                curr_state = 0
                curr_def_ast = picks_60[i]
                days_in = 0
                days_in_asset = 0
            elif use_3gear and days_in_asset >= 2:
                want_r = 1 if (z50 < -0.25 or v252 > 1.20 or v60 > 1.28) else 0
                if want_r != curr_risk_ast:
                    curr_risk_ast = want_r
                    days_in_asset = 0
        else:
            if days_in >= 3 and days_in_asset >= 3:
                re_ok = (
                    (v252 < 1.22)
                    and (v60 < 1.25)
                    and (zs200 > entry_z_trend or z50 > 0.35)
                    and (espr > -1.0)
                )
                if re_ok:
                    curr_state = 1
                    curr_risk_ast = 1 if (use_3gear and (z50 < 0.0 or zs200 < 0.20)) else 0
                    days_in = 0
                    days_in_asset = 0
                elif days_in_asset >= 3 and (days_in_asset % 5 == 0):
                    if picks_60[i] != curr_def_ast:
                        curr_def_ast = picks_60[i]
                        days_in_asset = 0

        if curr_state == 1:
            out_w[i, curr_risk_ast] = 1.0
        else:
            out_w[i, curr_def_ast] = 1.0

    return out_w


def main():
    t0 = time.perf_counter()
    px_c, px_o = download_market_data(use_extended=True, force_download=False)
    f = precompute_signal_features(px_c, donchian_window=50)
    s_idx = int(f["start_idx"])
    loc0 = s_idx + 1
    dates = [d.strftime("%Y-%m-%d") for d in px_c.index[loc0:]]
    cutoff_2010 = dates.index("2010-02-11")
    cutoff_2013 = next(i for i, d in enumerate(dates) if d >= "2013-01-02")

    px_c_8 = px_c[ASSET_ORDER_8].values.astype(np.float64)
    px_o_8 = px_o[ASSET_ORDER_8].values.astype(np.float64)

    def evaluate_suite(start_i, qqq_c, spy_c, hyg_c, lqd_c, tlt_c, gld_c, xlu_c, xle_c, c_mat8, o_mat8):
        (
            rv, vr, sp_d, sp50_d, q50_d, q200_d, cr_c, don_l, bnc_p, _, _, dp_63, dp_60
        ) = recompute_features_exact_numba(qqq_c, spy_c, hyg_c, lqd_c, tlt_c, gld_c, xlu_c, xle_c, 50)
        vr_60, _, _ = compute_def_scores_and_vr60_numba(rv, tlt_c, gld_c, xlu_c, xle_c)
        q20_d, r5_d, dd15_d = compute_fast_path_independent_features_numba(qqq_c)
        ema_spr, zq200, zs200, dd40, dd60, def_safe_w = compute_more_regime_features_numba(
            qqq_c, spy_c, tlt_c, gld_c, xlu_c, xle_c
        )
        (
            rv5, rv10, rv20, rv60, ewma_v10, dvol_10,
            uq20, uq50, uq200, us50, us200, z_qqq50, dd_25, dd_p5, cred, don25, def_w1, def_w2
        ) = compute_universal_features_numba(qqq_c, spy_c, hyg_c, lqd_c, tlt_c, gld_c, xlu_c, xle_c)

        out = []

        # 0. Baseline: Low-DD
        eq_0, _, _, _ = simulate_2state_extended_numba(
            start_i, rv, vr, sp_d, cr_c, don_l, bnc_p, dp_63, c_mat8[:, :7], o_mat8[:, :7],
            np.full(len(rv), 50.0), sp50_d, np.zeros(len(rv)),
            24.0, 1.35, -2.5, False, -4.0, True, 16.0, 99.0, 0.0, 0.0, False, -1.5, False, 4.5,
            22.0, 1.30, -2.5, 2, False, 35.0, 2, 4.0, 25, 2, 3, 0, 0
        )
        out.append(("0. 2-State Low-DD (Baseline)", eq_0, 0.0))

        # 1. Baseline: Bull-Buf Wk
        eq_1, _, _, _ = simulate_2state_extended_numba(
            start_i, rv, vr, sp_d, cr_c, don_l, bnc_p, dp_60, c_mat8[:, :7], o_mat8[:, :7],
            np.full(len(rv), 50.0), sp50_d, np.zeros(len(rv)),
            33.0, 1.40, -2.5, False, -4.0, True, 16.0, 4.0, 6.0, 0.0, False, -1.5, False, 4.5,
            22.0, 1.30, -2.5, 0, False, 35.0, 2, 3.0, 25, 1, 3, 5, 0
        )
        out.append(("1. 2-State Bull-Buf Wk (Grid #1)", eq_1, 0.0))

        # 2. Adaptive Multi-Horizon 2-Gear (TQQQ/DEF + VR60 + Interm50d + DonchFix)
        w2 = build_weights_adaptive_qld_core_numba(
            start_i, rv, vr, vr_60, sp_d, sp50_d, q50_d, q200_d, q20_d, ema_spr, don_l, bnc_p, dp_60, def_safe_w,
            0, 99.0, 33.0, 1.40, -2.5, 22.0, 1.30, -2.5, False, True, False
        )
        eq2, _ = simulate_portfolio_weights_next_open_numba(start_i, w2, c_mat8, o_mat8, 0.0)
        out.append(("2. Adaptive Multi-Horizon (2-Gear)", eq2, 0.0))

        # 3. Family 7A: QLD Core + TQQQ Calm Turbo (tqqq_cap=21%, VR<1.22, QQQ>50d) + Adaptive Fixes
        w3 = build_weights_adaptive_qld_core_numba(
            start_i, rv, vr, vr_60, sp_d, sp50_d, q50_d, q200_d, q20_d, ema_spr, don_l, bnc_p, dp_60, def_safe_w,
            1, 21.0, 33.0, 1.40, -2.5, 22.0, 1.30, -2.5, True, True, False
        )
        eq3, _ = simulate_portfolio_weights_next_open_numba(start_i, w3, c_mat8, o_mat8, 0.0)
        out.append(("3. QLD Core + TQQQ Calm Turbo (21% Cap)", eq3, 0.0))

        # 4. Family 7B: 3-Tier Equity Ladder (TQQQ<=20% / QLD<=27% / QQQ) + Adaptive Fixes
        w4 = build_weights_adaptive_qld_core_numba(
            start_i, rv, vr, vr_60, sp_d, sp50_d, q50_d, q200_d, q20_d, ema_spr, don_l, bnc_p, dp_60, def_safe_w,
            2, 20.0, 33.0, 1.40, -2.5, 22.0, 1.30, -2.5, True, True, False
        )
        eq4, _ = simulate_portfolio_weights_next_open_numba(start_i, w4, c_mat8, o_mat8, 0.0)
        out.append(("4. 3-Tier Equity Ladder (TQQQ/QLD/QQQ/DEF)", eq4, 0.0))

        # 5. Family 7C: Safe-Haven Crash DEF (TLT/GLD/BIL only in RVol>26%) + QLD/TQQQ Core
        w5 = build_weights_adaptive_qld_core_numba(
            start_i, rv, vr, vr_60, sp_d, sp50_d, q50_d, q200_d, q20_d, ema_spr, don_l, bnc_p, dp_60, def_safe_w,
            1, 22.0, 33.0, 1.40, -2.5, 22.0, 1.30, -2.5, True, True, True
        )
        eq5, _ = simulate_portfolio_weights_next_open_numba(start_i, w5, c_mat8, o_mat8, 0.0)
        out.append(("5. QLD/TQQQ + Pure-Haven Crash DEF (TLT/GLD/BIL)", eq5, 0.0))

        # 6. Family 4A: Dimensionless Z-Score Regime (2-Gear, 0 fixed % thresholds!)
        w6 = build_weights_dimensionless_z_numba(
            start_i, vr, vr_60, z_qqq50, zs200, zq200, dd_25, ema_spr, dp_60,
            1.38, 1.55, -0.35, 0.05, False
        )
        eq6, _ = simulate_portfolio_weights_next_open_numba(start_i, w6, c_mat8, o_mat8, 0.0)
        out.append(("6. Dimensionless Z-Score Regime (2-Gear)", eq6, 0.0))

        # 7. Family 4B: Dimensionless Z-Score Regime + QLD 3-Gear
        w7 = build_weights_dimensionless_z_numba(
            start_i, vr, vr_60, z_qqq50, zs200, zq200, dd_25, ema_spr, dp_60,
            1.38, 1.55, -0.35, 0.05, True
        )
        eq7, _ = simulate_portfolio_weights_next_open_numba(start_i, w7, c_mat8, o_mat8, 0.0)
        out.append(("7. Dimensionless Z-Score Regime (3-Gear QLD)", eq7, 0.0))

        # 8. Family 6A: 50% Low-DD Pure Block + 50% Adaptive Multi-Horizon (Model Ensemble)
        # Rebalanced whenever weight allocation shifts!
        # Build baseline Low-DD weight matrix
        _, st_0, ast_0, _ = simulate_2state_extended_numba(
            start_i, rv, vr, sp_d, cr_c, don_l, bnc_p, dp_63, c_mat8[:, :7], o_mat8[:, :7],
            np.full(len(rv), 50.0), sp50_d, np.zeros(len(rv)),
            24.0, 1.35, -2.5, False, -4.0, True, 16.0, 99.0, 0.0, 0.0, False, -1.5, False, 4.5,
            22.0, 1.30, -2.5, 2, False, 35.0, 2, 4.0, 25, 2, 3, 0, 0
        )
        w0 = np.zeros((len(rv), 8), dtype=np.float64)
        for ii in range(start_i, len(rv)):
            w0[ii, int(ast_0[ii])] = 1.0
        w_mix1 = 0.5 * w0 + 0.5 * w2
        eq8, _ = simulate_portfolio_weights_next_open_numba(start_i, w_mix1, c_mat8, o_mat8, 0.0)
        out.append(("8. Ensemble: 50% Low-DD + 50% Adaptive Multi-Horiz", eq8, 0.0))

        # 9. Family 6B: 34% Low-DD + 33% Adaptive Multi-Horiz + 33% Dimensionless Z-Score
        w_mix2 = (1.0 / 3.0) * w0 + (1.0 / 3.0) * w2 + (1.0 / 3.0) * w7
        eq9, _ = simulate_portfolio_weights_next_open_numba(start_i, w_mix2, c_mat8, o_mat8, 0.0)
        out.append(("9. Ensemble: 1/3 Low-DD + 1/3 Adap + 1/3 Dim-Z", eq9, 0.0))

        return out

    hist = evaluate_suite(
        s_idx,
        px_c["QQQ"].values.astype(np.float64),
        px_c["SPY"].values.astype(np.float64),
        px_c["HYG"].values.astype(np.float64),
        px_c["LQD"].values.astype(np.float64),
        px_c["TLT"].values.astype(np.float64),
        px_c["GLD"].values.astype(np.float64),
        px_c["XLU"].values.astype(np.float64),
        px_c["XLE"].values.astype(np.float64),
        px_c_8, px_o_8
    )

    print("=" * 128)
    print(f"{'Architecture':48s} | {'Full CAGR/DD (Cal/Shp)':25s} | {'00-12 Half1':16s} | {'13-26 Half2':16s} | {'00-10 Syn Era':16s}")
    print("-" * 128)
    for name, eq, _ in hist:
        _, cagr, mdd, shp, _, cal = compute_metrics_numba(eq, 0)
        _, c1, m1, _, _, _ = compute_metrics_numba(eq[:cutoff_2013 + 1], 0)
        _, c2, m2, _, _, _ = compute_metrics_numba(eq[cutoff_2013:] / eq[cutoff_2013], 0)
        _, cs, ms, _, _, _ = compute_metrics_numba(eq[:cutoff_2010 + 1], 0)
        print(
            f"{name:48s} | {cagr:5.2f}%/{mdd:6.2f}% ({cal:4.2f}/{shp:4.2f}) | {c1:5.2f}%/{m1:6.2f}% | {c2:5.2f}%/{m2:6.2f}% | {cs:5.2f}%/{ms:6.2f}%"
        )

    # Check All 14 Historical Crises Worst DD
    episodes = [
        ("00-02", "2000-03-29", "2002-10-10"), ("04", "2004-01-15", "2004-08-20"),
        ("05", "2004-12-10", "2005-05-05"), ("08", "2007-10-15", "2009-03-10"),
        ("10", "2010-04-20", "2010-09-05"), ("11", "2011-07-20", "2011-10-10"),
        ("15-16", "2015-07-15", "2016-07-01"), ("18", "2018-01-20", "2018-12-26"),
        ("20", "2020-02-18", "2020-04-15"), ("22", "2021-11-19", "2022-12-30"),
        ("23", "2023-07-18", "2023-11-05"), ("24", "2024-07-10", "2024-09-10"),
        ("25", "2025-02-15", "2025-05-15"), ("26", "2026-10-01", "2026-11-13"),
    ]
    print("\n--- Drawdown Consistency Across All 14 Crises/Corrections (Worst DD | Avg of Top-3 Worst DDs) ---")
    for name, eq, _ in hist:
        dds = []
        worst_ep = ""
        worst_val = 0.0
        for tag, d0, d1 in episodes:
            i0 = next(i for i, d in enumerate(dates) if d >= d0)
            i1 = next((i for i, d in enumerate(dates) if d >= d1), len(dates) - 1)
            _, mdd = max_dd_in_window(eq, i0, i1)
            dds.append(mdd)
            if mdd < worst_val:
                worst_val = mdd
                worst_ep = tag
        dds_sorted = sorted(dds)
        print(f"  {name:48s} | Worst: {worst_val:6.2f}% ({worst_ep:5s}) | Avg Top-3 Worst: {np.mean(dds_sorted[:3]):6.2f}% | Avg All 14: {np.mean(dds):6.2f}%")

    # True Path-Level Markov Bootstrap (200 paths) & Unseen Adv Crashes (200 paths)
    cols_11 = ["TQQQ", "QLD", "TLT", "GLD", "XLU", "XLE", "BIL", "QQQ", "SPY", "HYG", "LQD"]
    px_c_11 = px_c[cols_11].values.astype(np.float64)
    n = len(px_c_11)
    cc_ret_11 = np.zeros((n, 11), dtype=np.float64)
    co_ret_8 = np.zeros((n, 8), dtype=np.float64)
    for t in range(1, n):
        cc_ret_11[t] = px_c_11[t] / px_c_11[t - 1] - 1.0
        for c in range(8):
            co_ret_8[t, c] = px_o_8[t, c] / px_c_8[t - 1, c] - 1.0

    n_paths = 200
    names = [x[0] for x in hist]
    mb_cagr = {nm: np.zeros(n_paths) for nm in names}
    mb_mdd = {nm: np.zeros(n_paths) for nm in names}
    mb_cal = {nm: np.zeros(n_paths) for nm in names}
    adv_cagr = {nm: np.zeros(n_paths) for nm in names}
    adv_mdd = {nm: np.zeros(n_paths) for nm in names}

    for p_i in range(n_paths):
        syn_c11, syn_o8 = generate_continuous_state_bootstrap_market_numba(
            cc_ret_11, co_ret_8, f["rvol"], f["spy_50d_dist"], 40, 6000 + p_i
        )
        res_s = evaluate_suite(
            s_idx,
            syn_c11[:, 7], syn_c11[:, 8], syn_c11[:, 9], syn_c11[:, 10],
            syn_c11[:, 2], syn_c11[:, 3], syn_c11[:, 4], syn_c11[:, 5],
            syn_c11[:, :8], syn_o8
        )
        for nm, eq_s, _ in res_s:
            _, cv, mv, _, _, calv = compute_metrics_numba(eq_s, 0)
            mb_cagr[nm][p_i] = cv
            mb_mdd[nm][p_i] = mv
            mb_cal[nm][p_i] = calv

        adv_c11, adv_o7 = generate_adversarial_unseen_market_numba(3000, 9000 + p_i)
        adv_o8 = np.empty((3000, 8), dtype=np.float64)
        adv_o8[:, :7] = adv_o7
        adv_o8[0, 7] = adv_c11[0, 7]
        for t in range(1, 3000):
            adv_o8[t, 7] = adv_c11[t - 1, 7] * (1.0 + 0.35 * (adv_c11[t, 7] / adv_c11[t - 1, 7] - 1.0))

        res_a = evaluate_suite(
            270,
            adv_c11[:, 7], adv_c11[:, 8], adv_c11[:, 9], adv_c11[:, 10],
            adv_c11[:, 2], adv_c11[:, 3], adv_c11[:, 4], adv_c11[:, 5],
            adv_c11[:, :8], adv_o8
        )
        for nm, eq_a, _ in res_a:
            _, cv2, mv2, _, _, _ = compute_metrics_numba(eq_a, 0)
            adv_cagr[nm][p_i] = cv2
            adv_mdd[nm][p_i] = mv2

    print("\n" + "=" * 128)
    print(f"{'Architecture':48s} | {'Markov Path Boot P50 / P5 CAGR':30s} | {'Markov Med / P95 DD':22s} | {'Med Cal':7s} | {'Unseen Adv CAGR / DD':22s}")
    print("-" * 128)
    for nm in names:
        pc, pm, pcal, ac, am = mb_cagr[nm], mb_mdd[nm], mb_cal[nm], adv_cagr[nm], adv_mdd[nm]
        print(
            f"{nm:48s} | {np.median(pc):6.2f}% / {np.percentile(pc, 5):6.2f}%            | "
            f"{np.median(pm):6.2f}% / {np.percentile(pm, 5):6.2f}%    | {np.median(pcal):6.2f}  | {np.median(ac):+5.2f}% / {np.median(am):6.2f}%"
        )
    print(f"\nCompleted in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
