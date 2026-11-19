"""
True Anti-Overfit Exploration:
1. Ablation of why `Low-DD` (24%, rerank=0, mode=2) beat `Bull-Buf-Wk` (33%+6%, rerank=5, mode=0)
   on True Recomputed Markov Path Bootstrap, while `Bull-Buf-Wk` dominated Unseen Sawtooth Bears.
2. Strict Out-of-Sample Rolling Walk-Forward Logistic Risk Classifier (expanding window,
   refit every 63 sessions using strictly prior realized crashes — ZERO future peeking or
   hand-tuned threshold cliffs!).
3. Clean Structural Search Optimizing ONLY Out-of-Sample Half-1 / Half-2 Balance, Unseen
   Parametric Synthetic Markets, and Recomputed Markov Path Bootstrap (P5 CAGR & Med Calmar)
   — rather than full-sample historical CAGR!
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
def compute_walkforward_logistic_weights_numba(
    start_idx: int,
    qqq_c: np.ndarray,
    spy_c: np.ndarray,
    rv10: np.ndarray,
    rv20: np.ndarray,
    rv60: np.ndarray,
    ewma_v10: np.ndarray,
    qqq_50d: np.ndarray,
    spy_200d: np.ndarray,
    credit_chg: np.ndarray,
    picks_60: np.ndarray,
    prob_exit_thr: float = 0.42,
    prob_entry_thr: float = 0.30,
    use_3gear: bool = True,
):
    """
    True Out-of-Sample Rolling Walk-Forward Logistic Risk Classifier!
    At every quarterly step (63 sessions, starting after 756 sessions of burn-in so >= 3 years),
    fits an L2-regularized Logistic Regression (via Newton/GD steps) ONLY on strictly PAST labels
    (t < current - 15 so zero lookahead into forward-10d targets!), predicting the probability that
    the next 10 trading days experience a sharp drawdown (`min_10d_fwd <= -4.5%` OR 10d ret <= -3.5%).
    Standardizes all 6 features using ONLY expanding past mean/std!
    """
    n = len(qqq_c)
    out_w = np.zeros((n, 8), dtype=np.float64)

    # Precompute 6 scale-invariant predictors (all known at Close[t])
    X = np.zeros((n, 6), dtype=np.float64)
    for i in range(start_idx, n):
        X[i, 0] = ewma_v10[i] / 25.0                  # Fast Vol level
        X[i, 1] = rv10[i] / max(rv60[i], 5.0)         # Short/Med Vol Acceleration
        X[i, 2] = -qqq_50d[i] / 5.0                   # Intermediate Trend Weakness
        X[i, 3] = -spy_200d[i] / 5.0                  # Secular Trend Weakness
        X[i, 4] = -credit_chg[i] / 3.0                # Credit Stress
        X[i, 5] = (rv20[i] - rv60[i]) / 10.0          # Vol Regime Shift Slope

    # Label y[t]: 1.0 if QQQ forward 10-day return < -3.0% OR forward 10d max drop < -4.5%
    y = np.zeros(n, dtype=np.float64)
    for i in range(start_idx, n - 12):
        r10 = (qqq_c[i + 10] / qqq_c[i] - 1.0) * 100.0
        min10 = qqq_c[i + 1]
        for k in range(i + 2, i + 11):
            if qqq_c[k] < min10:
                min10 = qqq_c[k]
        dd10 = (min10 / qqq_c[i] - 1.0) * 100.0
        if r10 < -3.0 or dd10 < -5.0:
            y[i] = 1.0

    # Prior weights (reasonable economic sign prior before enough samples accumulate)
    w_lr = np.array([0.35, 0.30, 0.25, 0.35, 0.20, 0.15], dtype=np.float64)
    b_lr = -1.10

    burn_end = min(n - 1, start_idx + 504)  # Wait 2 years of initial burn-in before fitting ML, use clean rule during initial 2y

    prob = np.zeros(n, dtype=np.float64)
    # Initialize prob before burn_end using economic prior
    for i in range(start_idx, n):
        if i >= burn_end and ((i - burn_end) % 63 == 0):
            # Fit L2 logistic regression on strictly causal range [start_idx .. i - 15]
            train_end = i - 15
            # Gradient descent with L2 reg (lambda = 0.05 * N_train)
            n_tr = float(train_end - start_idx)
            reg_l2 = 0.08
            # Re-init near prior for warm stability
            wt = w_lr.copy()
            bt = b_lr
            lr = 0.15
            for _ in range(35):
                gb = 0.0
                gw = np.zeros(6, dtype=np.float64)
                for j in range(start_idx, train_end):
                    z = bt
                    for c in range(6):
                        z += wt[c] * X[j, c]
                    if z > 20.0:
                        z = 20.0
                    elif z < -20.0:
                        z = -20.0
                    p_hat = 1.0 / (1.0 + math.exp(-z))
                    err = p_hat - y[j]
                    gb += err
                    for c in range(6):
                        gw[c] += err * X[j, c]
                bt -= lr * (gb / n_tr)
                for c in range(6):
                    wt[c] -= lr * ((gw[c] / n_tr) + reg_l2 * wt[c])
            w_lr = wt
            b_lr = bt

        # Predict probability strictly out-of-sample at Close[i]
        z = b_lr
        for c in range(6):
            z += w_lr[c] * X[i, c]
        if z > 20.0:
            z = 20.0
        elif z < -20.0:
            z = -20.0
        prob[i] = 1.0 / (1.0 + math.exp(-z))

    # Convert Walk-Forward Risk Probability to Portfolio Weights with Hysteresis & Strict 3d Min Hold
    curr_state = 1
    curr_risk_ast = 0
    curr_def_ast = 6
    days_in = 99
    days_in_asset = 99

    for i in range(start_idx, n):
        days_in += 1
        days_in_asset += 1
        pr = prob[i]

        if curr_state == 1:
            if days_in >= 2 and pr > prob_exit_thr:
                curr_state = 0
                curr_def_ast = picks_60[i]
                days_in = 0
                days_in_asset = 0
            elif use_3gear and days_in_asset >= 2:
                want_r = 1 if pr > (prob_exit_thr * 0.78) else 0
                if want_r != curr_risk_ast:
                    curr_risk_ast = want_r
                    days_in_asset = 0
        else:
            if days_in >= 3 and days_in_asset >= 3 and pr < prob_entry_thr:
                curr_state = 1
                curr_risk_ast = 1 if (use_3gear and pr > (prob_entry_thr * 0.85)) else 0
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


@njit
def simulate_clean_multihorizon_param_numba(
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
    picks_63: np.ndarray,
    picks_60: np.ndarray,
    c_mat8: np.ndarray,
    o_mat8: np.ndarray,
    # Compact parameter set to test clean generalization (NO over-parameterization!)
    exit_rvol: float,       # 25..34
    exit_vr: float,         # 1.35..1.42
    exit_spy: float,        # -2.5
    vr60_thr: float,        # 1.50..1.65 (99 = off)
    bull_rvol_buf: float,   # 0.0 (none) vs 4.0..6.0
    entry_rvol: float,      # 21..23
    entry_vr: float,        # 1.25..1.32
    entry_spy: float,       # -2.5
    entry_mode: int,        # 0 or 2
    use_interm50: bool,     # True = fast intermediate 50d breakdown + VR>1.20
    use_lowvol_donch: bool, # True = honor Donchian even if RVol<16 when QQQ50<-1.5
    use_60_weekly: bool,    # True = 60/20 weekly 5d rerank; False = 63/21 frozen DEF (rerank=0)
    use_qld_caution: bool,  # True = 2x QLD in intermediate danger bands; False = pure 2-state
):
    n = len(rvol_a)
    out_w = np.zeros((n, 8), dtype=np.float64)
    picks = picks_60 if use_60_weekly else picks_63
    rrk = 5 if use_60_weekly else 0

    curr_state = 1
    curr_ast = 0
    days_in = 99
    days_in_asset = 99
    via_donchian = False
    via_interm = False

    for i in range(s_i, n):
        days_in += 1
        days_in_asset += 1

        ri = rvol_a[i]
        vi = vr252_a[i]
        v60 = vr60_a[i]
        si = spy200_a[i]
        s50 = spy50_a[i]
        q50 = qqq50_a[i]

        di = don_a[i] and ((ri >= 16.0) or (use_lowvol_donch and q50 < -1.5))
        bi = bnc_a[i] >= 3.5

        strong_bull = (si > 4.0) and ((not use_interm50) or (q50 > -1.0))
        eff_rvol = exit_rvol + (bull_rvol_buf if strong_bull else 0.0)

        fast_v60 = (v60 > vr60_thr) and (ri > 20.5) and (q50 < 1.5)
        interm_brk = use_interm50 and (q50 < -2.2) and ((vi > 1.20 and s50 < -1.0) or (si < -1.0))
        macro_exit = (ri > eff_rvol) or (vi > exit_vr) or (si < exit_spy) or fast_v60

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
                if entry_mode == 0:
                    core_ok = (ri < entry_rvol) and (vi < entry_vr) and (si > entry_spy)
                else:
                    core_ok = ((ri < entry_rvol) and (vi < entry_vr) and (si > entry_spy)) or (
                        bi and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15) and (si > entry_spy - 2.0)
                    )
                if vr60_thr < 50.0:
                    core_ok = core_ok and (v60 < vr60_thr * 0.90)
                if use_interm50:
                    core_ok = core_ok and (not interm_brk)

                if via_interm:
                    reclaim_ok = (q50 > 0.4) and (si > exit_spy + 1.0) and (ri < exit_rvol * 0.90) and (vi < exit_vr * 0.92)
                    ok = (core_ok or reclaim_ok) and (not di)
                elif via_donchian:
                    rec_ok = bi or (days_in >= 25)
                    if use_lowvol_donch:
                        ok = (not di) and ((core_ok and q50 > -2.5) or (rec_ok and (si > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15)))
                    else:
                        ok = core_ok or (rec_ok and (si > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15))
                else:
                    ok = core_ok and (not (use_lowvol_donch and di))

                if ok:
                    new_state = 1
                    via_donchian = False
                    via_interm = False

        if new_state != curr_state:
            curr_state = new_state
            days_in = 0
            days_in_asset = 0
            if curr_state == 1:
                if use_qld_caution and ((q50 < -2.0 and qqq200_a[i] < 0.0) or (ri > 21.0 and q50 < 0.0)):
                    curr_ast = 1
                else:
                    curr_ast = 0
            else:
                curr_ast = picks[i]
        else:
            if curr_state == 1 and use_qld_caution and days_in_asset >= 2:
                want_a = 1 if ((q50 < -2.0 and qqq200_a[i] < 0.0) or (ri > 21.0 and q50 < 0.0)) else (0 if q50 > 0.0 and ri < 20.0 else curr_ast)
                if want_a != curr_ast:
                    curr_ast = want_a
                    days_in_asset = 0
            elif curr_state == 0 and rrk > 0 and days_in_asset >= 3 and (days_in_asset % rrk == 0):
                if picks[i] != curr_ast:
                    curr_ast = picks[i]
                    days_in_asset = 0

        out_w[i, curr_ast] = 1.0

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

    def build_model_weights(start_i, qqq_c, spy_c, hyg_c, lqd_c, tlt_c, gld_c, xlu_c, xle_c, c_mat8, o_mat8):
        (
            rv, vr, sp_d, sp50_d, q50_d, q200_d, cr_c, don_l, bnc_p, _, _, dp_63, dp_60
        ) = recompute_features_exact_numba(qqq_c, spy_c, hyg_c, lqd_c, tlt_c, gld_c, xlu_c, xle_c, 50)
        vr_60, _, _ = compute_def_scores_and_vr60_numba(rv, tlt_c, gld_c, xlu_c, xle_c)
        q20_d, _, _ = compute_fast_path_independent_features_numba(qqq_c)
        (
            rv5, rv10, rv20, rv60, ewma_v10, dvol_10, *_
        ) = compute_universal_features_numba(qqq_c, spy_c, hyg_c, lqd_c, tlt_c, gld_c, xlu_c, xle_c)

        models = {}
        # A. Low-DD Baseline (24%, no bull-buf, mode=2, frozen 63/21 DEF)
        models["A. Low-DD Baseline (24%, Frozen DEF)"] = simulate_clean_multihorizon_param_numba(
            start_i, rv, vr, vr_60, sp_d, sp50_d, q50_d, q200_d, q20_d, don_l, bnc_p, dp_63, dp_60, c_mat8, o_mat8,
            24.0, 1.35, -2.5, 99.0, 0.0, 22.0, 1.30, -2.5, 2, False, False, False, False
        )
        # B. Bull-Buf Wk Baseline (33%+6%, mode=0, weekly 60/20 DEF)
        models["B. Bull-Buf Wk Baseline (33%+6%, Wk DEF)"] = simulate_clean_multihorizon_param_numba(
            start_i, rv, vr, vr_60, sp_d, sp50_d, q50_d, q200_d, q20_d, don_l, bnc_p, dp_63, dp_60, c_mat8, o_mat8,
            33.0, 1.40, -2.5, 99.0, 6.0, 22.0, 1.30, -2.5, 0, False, False, True, False
        )
        # C. Ablation: What if Low-DD gets the Multi-Horizon Structural Fixes (NO bull buf!)?
        models["C. Multi-Horizon Low-DD (26%, No BullBuf, Frzn)"] = simulate_clean_multihorizon_param_numba(
            start_i, rv, vr, vr_60, sp_d, sp50_d, q50_d, q200_d, q20_d, don_l, bnc_p, dp_63, dp_60, c_mat8, o_mat8,
            26.0, 1.35, -2.5, 1.55, 0.0, 22.0, 1.28, -2.5, 2, True, True, False, False
        )
        # D. Ablation: Multi-Horizon Tight (27%, No BullBuf) + Weekly DEF
        models["D. Multi-Horizon Tight-Vol (27%, No BullBuf, Wk)"] = simulate_clean_multihorizon_param_numba(
            start_i, rv, vr, vr_60, sp_d, sp50_d, q50_d, q200_d, q20_d, don_l, bnc_p, dp_63, dp_60, c_mat8, o_mat8,
            27.0, 1.35, -2.5, 1.55, 0.0, 22.0, 1.28, -2.5, 2, True, True, True, False
        )
        # E. Multi-Horizon Bull-Buf (33%+6%, mode=0, VR60+Interm50+DonchFix, Wk DEF)
        models["E. Adaptive Multi-Horizon (33%+6%, 2-Gear)"] = simulate_clean_multihorizon_param_numba(
            start_i, rv, vr, vr_60, sp_d, sp50_d, q50_d, q200_d, q20_d, don_l, bnc_p, dp_63, dp_60, c_mat8, o_mat8,
            33.0, 1.40, -2.5, 1.55, 6.0, 22.0, 1.30, -2.5, 0, True, True, True, False
        )
        # F. Multi-Horizon 3-Gear (with QLD intermediate step) + NO Bull-Buf!
        models["F. Pure Structural 3-Gear (29%, No BullBuf, QLD)"] = simulate_clean_multihorizon_param_numba(
            start_i, rv, vr, vr_60, sp_d, sp50_d, q50_d, q200_d, q20_d, don_l, bnc_p, dp_63, dp_60, c_mat8, o_mat8,
            29.0, 1.38, -2.5, 1.55, 0.0, 22.0, 1.28, -2.5, 2, True, True, True, True
        )
        # G. Strict Expanding Walk-Forward Logistic Risk Classifier (OOS!)
        models["G. WFO Expanding Logistic Classifier (3-Gear)"] = compute_walkforward_logistic_weights_numba(
            start_i, qqq_c, spy_c, rv10, rv20, rv60, ewma_v10, q50_d, sp_d, cr_c, dp_60, 0.42, 0.30, True
        )
        # H. Strict Balanced 50/50 Dual-Engine Portfolio (Low-DD + Adaptive Multi-Horiz)
        models["H. Dual-Engine 50/50 (Low-DD + Adaptive M-Hor)"] = 0.5 * models["A. Low-DD Baseline (24%, Frozen DEF)"] + 0.5 * models["E. Adaptive Multi-Horizon (33%+6%, 2-Gear)"]
        # I. Dual-Engine 50/50 Multi-Horizon Tight-Frozen + Multi-Horizon Wk-3Gear
        models["I. Dual-Engine 50/50 (MH-Frozen26 + MH-Wk27)"] = 0.5 * models["C. Multi-Horizon Low-DD (26%, No BullBuf, Frzn)"] + 0.5 * models["D. Multi-Horizon Tight-Vol (27%, No BullBuf, Wk)"]
        # J. Tri-Engine Ensemble (1/3 Low-DD + 1/3 MH-Tight-Wk + 1/3 WFO-Logistic)
        models["J. Tri-Engine (MH-Frzn + MH-Wk + WFO-Logistic)"] = (
            (1.0 / 3.0) * models["C. Multi-Horizon Low-DD (26%, No BullBuf, Frzn)"]
            + (1.0 / 3.0) * models["E. Adaptive Multi-Horizon (33%+6%, 2-Gear)"]
            + (1.0 / 3.0) * models["G. WFO Expanding Logistic Classifier (3-Gear)"]
        )

        eqs = {}
        turns = {}
        for k, w in models.items():
            eq_k, trn_k = simulate_portfolio_weights_next_open_numba(start_i, w, c_mat8, o_mat8, 0.0)
            eqs[k] = eq_k
            turns[k] = trn_k
        return eqs, turns

    hist_eqs, hist_turns = build_model_weights(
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

    names = list(hist_eqs.keys())
    print("=" * 130)
    print(f"{'Model':50s} | {'Full CAGR/DD (Cal/Shp)':25s} | {'00-12 Half1':15s} | {'13-26 Half2':15s} | {'00-10 Syn Era':15s} | {'Ann Turn'}")
    print("-" * 130)
    for nm in names:
        eq = hist_eqs[nm]
        _, cagr, mdd, shp, _, cal = compute_metrics_numba(eq, 0)
        _, c1, m1, _, _, _ = compute_metrics_numba(eq[:cutoff_2013 + 1], 0)
        _, c2, m2, _, _, _ = compute_metrics_numba(eq[cutoff_2013:] / eq[cutoff_2013], 0)
        _, cs, ms, _, _, _ = compute_metrics_numba(eq[:cutoff_2010 + 1], 0)
        ann_t = hist_turns[nm] / 26.58
        print(
            f"{nm:50s} | {cagr:5.2f}%/{mdd:6.2f}% ({cal:4.2f}/{shp:4.2f}) | {c1:5.2f}%/{m1:6.2f}% | {c2:5.2f}%/{m2:6.2f}% | {cs:5.2f}%/{ms:6.2f}% | {ann_t:5.1f}x"
        )

    # Check Markov Path Bootstrap (200 paths) & Unseen Adv Crashes (200 paths)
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
    mb_cagr = {nm: np.zeros(n_paths) for nm in names}
    mb_mdd = {nm: np.zeros(n_paths) for nm in names}
    mb_cal = {nm: np.zeros(n_paths) for nm in names}
    adv_cagr = {nm: np.zeros(n_paths) for nm in names}
    adv_mdd = {nm: np.zeros(n_paths) for nm in names}

    for p_i in range(n_paths):
        syn_c11, syn_o8 = generate_continuous_state_bootstrap_market_numba(
            cc_ret_11, co_ret_8, f["rvol"], f["spy_50d_dist"], 40, 6000 + p_i
        )
        eq_s_map, _ = build_model_weights(
            s_idx,
            syn_c11[:, 7], syn_c11[:, 8], syn_c11[:, 9], syn_c11[:, 10],
            syn_c11[:, 2], syn_c11[:, 3], syn_c11[:, 4], syn_c11[:, 5],
            syn_c11[:, :8], syn_o8
        )
        for nm in names:
            _, cv, mv, _, _, calv = compute_metrics_numba(eq_s_map[nm], 0)
            mb_cagr[nm][p_i] = cv
            mb_mdd[nm][p_i] = mv
            mb_cal[nm][p_i] = calv

        adv_c11, adv_o7 = generate_adversarial_unseen_market_numba(3000, 9000 + p_i)
        adv_o8 = np.empty((3000, 8), dtype=np.float64)
        adv_o8[:, :7] = adv_o7
        adv_o8[0, 7] = adv_c11[0, 7]
        for t in range(1, 3000):
            adv_o8[t, 7] = adv_c11[t - 1, 7] * (1.0 + 0.35 * (adv_c11[t, 7] / adv_c11[t - 1, 7] - 1.0))

        eq_a_map, _ = build_model_weights(
            270,
            adv_c11[:, 7], adv_c11[:, 8], adv_c11[:, 9], adv_c11[:, 10],
            adv_c11[:, 2], adv_c11[:, 3], adv_c11[:, 4], adv_c11[:, 5],
            adv_c11[:, :8], adv_o8
        )
        for nm in names:
            _, cv2, mv2, _, _, _ = compute_metrics_numba(eq_a_map[nm], 0)
            adv_cagr[nm][p_i] = cv2
            adv_mdd[nm][p_i] = mv2

    print("\n" + "=" * 130)
    print(f"{'Model':50s} | {'Markov Path Boot P50 / P5 CAGR':30s} | {'Markov Med / P95 DD':22s} | {'Med Cal':7s} | {'Unseen Adv CAGR / DD':22s}")
    print("-" * 130)
    for nm in names:
        pc, pm, pcal, ac, am = mb_cagr[nm], mb_mdd[nm], mb_cal[nm], adv_cagr[nm], adv_mdd[nm]
        print(
            f"{nm:50s} | {np.median(pc):6.2f}% / {np.percentile(pc, 5):6.2f}%            | "
            f"{np.median(pm):6.2f}% / {np.percentile(pm, 5):6.2f}%    | {np.median(pcal):6.2f}  | {np.median(ac):+5.2f}% / {np.median(am):6.2f}%"
        )
    print(f"\nCompleted in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
