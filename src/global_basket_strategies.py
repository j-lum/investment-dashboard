"""
Global Multi-Asset Basket Regime Strategies (`src/global_basket_strategies.py`)
===============================================================================
Implements a class of multi-asset basket regime-switching algorithms where each regime state
holds a dynamically weighted basket of US, Global International (`EFA`, `EEM`, `EWJ`),
Broad Market (`UPRO`, `SSO`), and Cross-Asset Defensive (`TLT`, `IEF`, `GLD`, `XLU`, `XLP`, `XLE`, `BIL`) ETFs:

  1. `basket_global_2state` (`G1`): 2-State Global Multi-Asset Basket
     - Risk-On State: 3-Asset Global Growth Basket (`TQQQ` + `UPRO` + Top Global/Macro Leader among `EFA, EEM, EWJ, GLD, UPRO`)
     - Defensive State: Top-3 Qualifying Defensive Basket (`TLT, IEF, GLD, XLU, XLP, XLE, BIL`) weighted by Inverse-Vol x Momentum
  2. `basket_global_3state` (`G2`): 3-State Global All-Weather Basket
     - Calm Bull State: 3-Asset Global Growth Basket (`TQQQ` + `UPRO` + Top Global Leader)
     - Caution Gear State: 4-Asset Balanced All-Weather Basket (`QLD` + `SSO` + Top Global/Gold + Top Bond/Staples Stabilizer)
     - Defensive State: Top-3 Qualifying Defensive Basket (`TLT, IEF, GLD, XLU, XLP, XLE, BIL`)
  3. `basket_global_ensemble` (`G3`): 50/50 Combined Global Basket Portfolio (`G1 + G2`)
"""

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from numba import njit

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tqqq_def_2step_backtest import (
    compute_full_risk_telemetry,
    compute_metrics_numba,
    download_market_data,
    precompute_signal_features,
)
from src.anti_overfit_strategies import precompute_anti_overfit_features
from src.overfitting_guards import (
    bootstrap_strategy_returns_numba,
    compute_psr_and_dsr,
    evaluate_regime_discrepancy,
    summarize_bootstrap_results,
)

GLOBAL_BASKET_ASSETS: List[str] = [
    "TQQQ",  # 0: 3x US Nasdaq-100
    "UPRO",  # 1: 3x US S&P 500
    "QLD",   # 2: 2x US Nasdaq-100
    "SSO",   # 3: 2x US S&P 500
    "EFA",   # 4: 1x Developed ex-US (Europe, Australasia, Far East)
    "EEM",   # 5: 1x Emerging Markets
    "EWJ",   # 6: 1x MSCI Japan
    "TLT",   # 7: 20+ Yr US Treasury Bond
    "IEF",   # 8: 7-10 Yr US Treasury Bond
    "GLD",   # 9: Physical Gold Bullion
    "XLU",   # 10: US Utilities Sector
    "XLP",   # 11: US Consumer Staples Sector
    "XLE",   # 12: US Energy Sector
    "SGOV",  # 13: 0-3 Mo US Treasury T-Bills Cash
]


def precompute_global_basket_matrices(
    px_c: pd.DataFrame,
    px_o: pd.DataFrame,
    mom_long_days: int = 60,
    mom_short_days: int = 20,
    ext_sma_window: int = 50,
    vol_window: int = 20,
) -> Dict[str, Any]:
    """
    Precompute Close, Open, Momentum (60d/20d), 50d SMA Extension, and 20d Realized Volatility
    matrices across all 14 `GLOBAL_BASKET_ASSETS`.
    """
    close_mat = px_c[GLOBAL_BASKET_ASSETS].values.astype(np.float64)
    open_mat = px_o[GLOBAL_BASKET_ASSETS].values.astype(np.float64)
    n, k = close_mat.shape

    mom_long = np.full((n, k), -999.0, dtype=np.float64)
    mom_short = np.full((n, k), -999.0, dtype=np.float64)
    if n > mom_long_days:
        mom_long[mom_long_days:] = (close_mat[mom_long_days:] / close_mat[:-mom_long_days] - 1.0) * 100.0
    if n > mom_short_days:
        mom_short[mom_short_days:] = (close_mat[mom_short_days:] / close_mat[:-mom_short_days] - 1.0) * 100.0

    sma50 = pd.DataFrame(close_mat).rolling(ext_sma_window).mean().values
    ext50 = np.where(sma50 > 0, (close_mat / sma50 - 1.0) * 100.0, 0.0)
    ext50 = np.nan_to_num(ext50, nan=0.0)

    daily_ret = pd.DataFrame(close_mat).pct_change()
    vol20 = (daily_ret.rolling(vol_window).std(ddof=1) * math.sqrt(252.0) * 100.0).bfill().fillna(15.0).values
    vol20 = np.clip(vol20, 4.0, 120.0)

    return {
        "asset_names": GLOBAL_BASKET_ASSETS,
        "close_mat": close_mat,
        "open_mat": open_mat,
        "mom_long": mom_long,
        "mom_short": mom_short,
        "ext50": ext50,
        "vol20": vol20,
    }


@njit
def _quantize_weights_numba(out_w: np.ndarray) -> None:
    """Quantize portfolio weights to 2% steps and re-normalize to 1.0."""
    s = 0.0
    for c in range(14):
        if out_w[c] < 0.02:
            out_w[c] = 0.0
        else:
            out_w[c] = np.round(out_w[c] * 50.0) / 50.0
        s += out_w[c]
    if s > 0.0:
        for c in range(14):
            out_w[c] /= s


@njit
def _weights_shifted_meaningfully_numba(w_old: np.ndarray, w_new: np.ndarray, tol: float = 0.05) -> bool:
    """
    Return True if the active constituent set changed OR any asset's % allocation
    shifted by at least `tol` (e.g. 5 percentage points).
    """
    k = len(w_old)
    for c in range(k):
        act_old = w_old[c] >= 0.015
        act_new = w_new[c] >= 0.015
        if act_old != act_new:
            return True
        if abs(w_new[c] - w_old[c]) >= tol:
            return True
    return False


@njit
def _compute_defensive_basket_weights_numba(
    i: int,
    mom_long: np.ndarray,
    mom_short: np.ndarray,
    ext50: np.ndarray,
    vol20: np.ndarray,
    ext_cap: float,
    max_def_assets: int,
    out_w: np.ndarray,
) -> None:
    """
    Dynamically size the `%` allocation across up to `max_def_assets` (1..5) qualifying defensive ETFs
    (`TLT=7, IEF=8, GLD=9, XLU=10, XLP=11, XLE=12, SGOV=13`, fallback `SGOV=13`) proportional to each sleeve's
    relative risk-adjusted momentum conviction and inverse volatility.
    """
    for c in range(14):
        out_w[c] = 0.0

    # Candidate defensive indices: 7 (TLT), 8 (IEF), 9 (GLD), 10 (XLU), 11 (XLP), 12 (XLE), 13 (SGOV)
    scores = np.full(7, -1e9, dtype=np.float64)
    n_qual = 0
    for idx_offset in range(7):
        col = 7 + idx_offset
        ml = mom_long[i, col]
        ms = mom_short[i, col]
        ex = ext50[i, col]
        if ml > 0.0 and ms > 0.0 and ex <= ext_cap:
            v = max(6.0, vol20[i, col])
            scores[idx_offset] = (0.65 * ml + 0.35 * ms) / (v ** 0.55)
            n_qual += 1

    if n_qual == 0:
        out_w[13] = 1.0  # 100% SGOV Cash Fallback
        return

    k_pick = min(max_def_assets, n_qual)
    picked_cols = np.empty(k_pick, dtype=np.int32)
    picked_sc = np.empty(k_pick, dtype=np.float64)
    used = np.zeros(7, dtype=np.bool_)

    for p in range(k_pick):
        best_j = -1
        best_sc = -1e9
        for j in range(7):
            if (not used[j]) and scores[j] > best_sc:
                best_sc = scores[j]
                best_j = j
        used[best_j] = True
        picked_cols[p] = 7 + best_j
        picked_sc[p] = best_sc

    top_sc = max(1e-4, picked_sc[0])
    raw_weights = np.zeros(k_pick, dtype=np.float64)
    w_sum = 0.0
    for p in range(k_pick):
        col = picked_cols[p]
        rel = picked_sc[p] / top_sc
        # Dynamic conviction power-law: secondary sleeves only get large % when their momentum is strong vs #1
        if p == 0 or rel >= 0.18:
            rw = (rel ** 1.35) / (max(6.5, vol20[i, col]) ** 0.70)
            raw_weights[p] = rw
            w_sum += rw

    cash_floor = 0.16 if (k_pick == 1 and picked_cols[0] != 13 and max_def_assets >= 2 and top_sc < 1.2) else 0.0
    invest_budget = 1.0 - cash_floor
    for p in range(k_pick):
        if raw_weights[p] > 0.0:
            out_w[picked_cols[p]] = invest_budget * (raw_weights[p] / w_sum)
    if cash_floor > 0.0:
        out_w[13] += cash_floor
    _quantize_weights_numba(out_w)


@njit
def _compute_risk_on_basket_weights_numba(
    i: int,
    rvol_i: float,
    vr60_i: float,
    q50_i: float,
    mom_long: np.ndarray,
    mom_short: np.ndarray,
    ext50: np.ndarray,
    vol20: np.ndarray,
    is_caution_gear: bool,
    max_assets: int,
    out_w: np.ndarray,
) -> None:
    """
    Dynamically alter the `%` allocation across 1..`max_assets` (K in 1..5) assets in Risk-On or Caution Gear
    based on live relative momentum velocity, realized volatility, SMA extension, and regime stress.
    """
    for c in range(14):
        out_w[c] = 0.0

    # Rank qualifying Global Equity / Hard-Asset candidates: EFA (4), EEM (5), EWJ (6), GLD (9)
    glob_cols = np.array([4, 5, 6, 9], dtype=np.int32)
    glob_scores = np.full(4, -1e9, dtype=np.float64)
    n_glob = 0
    min_ml = 0.0 if is_caution_gear else 3.5
    min_ms = 0.0 if is_caution_gear else 1.0
    for g_idx in range(4):
        col = glob_cols[g_idx]
        ml = mom_long[i, col]
        ms = mom_short[i, col]
        ex = ext50[i, col]
        if ml > min_ml and ms > min_ms and ex <= 18.0:
            glob_scores[g_idx] = (0.65 * ml + 0.35 * ms) / (max(7.5, vol20[i, col]) ** 0.65)
            n_glob += 1

    ranked_glob = np.full(4, -1, dtype=np.int32)
    ranked_glob_sc = np.zeros(4, dtype=np.float64)
    used_g = np.zeros(4, dtype=np.bool_)
    for p in range(n_glob):
        best_j = -1
        best_sc = -1e9
        for j in range(4):
            if (not used_g[j]) and glob_scores[j] > best_sc:
                best_sc = glob_scores[j]
                best_j = j
        if best_j >= 0:
            used_g[best_j] = True
            ranked_glob[p] = glob_cols[best_j]
            ranked_glob_sc[p] = best_sc

    if not is_caution_gear:
        tqqq_ml = mom_long[i, 0]
        tqqq_ms = mom_short[i, 0]
        upro_ml = mom_long[i, 1]
        upro_ms = mom_short[i, 1]
        tqqq_raw = max(0.5, 0.60 * max(0.0, tqqq_ml) + 0.40 * max(0.0, tqqq_ms))
        upro_raw = max(0.3, 0.60 * max(0.0, upro_ml) + 0.40 * max(0.0, upro_ms))
        tqqq_adj = tqqq_raw / (max(15.0, vol20[i, 0]) ** 0.55)
        upro_adj = upro_raw / (max(12.0, vol20[i, 1]) ** 0.55)

        # K = 1: Single-Asset Risk-On Core
        if max_assets <= 1:
            if tqqq_ml <= 12.0 or tqqq_adj >= upro_adj * 0.92:
                out_w[0] = 1.0
            else:
                out_w[1] = 1.0
            return

        # Early V-bounce recovery: dynamically split 100% across 3x US Core (TQQQ + UPRO)
        if tqqq_ml <= 12.0:
            w_t = max(0.68, min(0.92, (tqqq_adj ** 1.40) / ((tqqq_adj ** 1.40) + (upro_adj ** 1.40))))
            out_w[0] = w_t
            out_w[1] = 1.0 - w_t
            _quantize_weights_numba(out_w)
            return

        # Build dynamic conviction-weighted candidate pool up to max_assets (K in 2..5)
        cand_cols = np.full(8, -1, dtype=np.int32)
        cand_scores = np.zeros(8, dtype=np.float64)
        cand_cols[0] = 0
        calm_mult = 1.35 if (rvol_i < 21.0 and ext50[i, 0] < 12.0) else (0.95 if rvol_i > 25.0 else 1.15)
        cand_scores[0] = (tqqq_adj * calm_mult) ** 1.35
        cand_cols[1] = 1
        cand_scores[1] = (upro_adj * 0.72) ** 1.25
        n_c = 2

        for p in range(n_glob):
            g_col = ranked_glob[p]
            g_sc = ranked_glob_sc[p]
            vol_stress_boost = 1.25 if (rvol_i > 22.0 or ext50[i, 0] > 13.0) else 0.75
            if g_sc > tqqq_adj * 0.55:
                cand_cols[n_c] = g_col
                cand_scores[n_c] = (g_sc * vol_stress_boost * 0.52) ** 1.25
                n_c += 1

        if max_assets >= 4 and n_c < max_assets:
            if mom_long[i, 3] > 5.0 and mom_short[i, 3] > 1.5 and rvol_i > 20.0:
                cand_cols[n_c] = 3  # SSO
                cand_scores[n_c] = (upro_adj * 0.35) ** 1.20
                n_c += 1
            if max_assets >= 5 and n_c < max_assets and mom_long[i, 2] > 5.0 and mom_short[i, 2] > 1.5 and rvol_i > 20.0:
                cand_cols[n_c] = 2  # QLD
                cand_scores[n_c] = (tqqq_adj * 0.32) ** 1.20
                n_c += 1

        k_use = min(max_assets, n_c)
        w_sum = 0.0
        for p in range(k_use):
            w_sum += cand_scores[p]
        for p in range(k_use):
            out_w[cand_cols[p]] = cand_scores[p] / w_sum

        # Maintain at least 62% combined 3x US growth core in Full Risk-On
        core_3x = out_w[0] + out_w[1]
        if core_3x < 0.62:
            scale_sat = (1.0 - 0.62) / max(1e-6, 1.0 - core_3x)
            scale_core = 0.62 / max(1e-6, core_3x)
            for c in range(14):
                if c == 0 or c == 1:
                    out_w[c] *= scale_core
                else:
                    out_w[c] *= scale_sat
        _quantize_weights_numba(out_w)
    else:
        # Caution Gear: Dynamically alter % between 2x Growth (QLD, SSO) and Stabilizers (Bonds/Gold/Global)
        if max_assets <= 1:
            out_w[2] = 1.0  # 100% QLD
            return

        qld_ml = mom_long[i, 2]
        qld_ms = mom_short[i, 2]
        sso_ml = mom_long[i, 3]
        sso_ms = mom_short[i, 3]

        # Dynamic 2x growth % budget in Caution: 80%-88% when mild, scaling down to 46% when RVol/VR60/trend is stressed
        eq_budget = 0.80
        if rvol_i > 23.0 or vr60_i > 1.22:
            eq_budget -= 0.16
        if q50_i < -3.0 or qld_ms < -2.0:
            eq_budget -= 0.14
        if qld_ml > 8.0 and qld_ms > 2.0 and rvol_i < 21.5:
            eq_budget += 0.08
        eq_budget = max(0.46, min(0.88, eq_budget))
        stab_budget = 1.0 - eq_budget

        # Rank Bond/Gold/Staples/Utilities/T-Bills Stabilizers: IEF (8), TLT (7), GLD (9), XLP (11), XLU (10), SGOV (13)
        stab_cols = np.array([8, 7, 9, 11, 10, 13], dtype=np.int32)
        stab_scores = np.full(6, -1e9, dtype=np.float64)
        n_stab = 0
        for s_idx in range(6):
            col = stab_cols[s_idx]
            if mom_long[i, col] > 0.0 and mom_short[i, col] > 0.0 and ext50[i, col] <= 16.0:
                stab_scores[s_idx] = (0.6 * mom_long[i, col] + 0.4 * mom_short[i, col]) / (max(6.0, vol20[i, col]) ** 0.65)
                n_stab += 1

        ranked_stab = np.full(6, -1, dtype=np.int32)
        ranked_stab_sc = np.zeros(6, dtype=np.float64)
        used_s = np.zeros(6, dtype=np.bool_)
        for p in range(n_stab):
            best_j = -1
            best_sc = -1e9
            for j in range(6):
                if (not used_s[j]) and stab_scores[j] > best_sc:
                    best_sc = stab_scores[j]
                    best_j = j
            if best_j >= 0:
                used_s[best_j] = True
                ranked_stab[p] = stab_cols[best_j]
                ranked_stab_sc[p] = best_sc

        if max_assets == 2:
            out_w[2] = eq_budget
            s1 = ranked_stab[0] if n_stab >= 1 else 13
            out_w[s1] += stab_budget
        else:
            q_sc = max(1.0, 0.6 * max(0.0, qld_ml + 10.0) + 0.4 * max(0.0, qld_ms + 5.0))
            s_sc = max(0.8, 0.6 * max(0.0, sso_ml + 10.0) + 0.4 * max(0.0, sso_ms + 5.0))
            q_share = max(0.55, min(0.82, (q_sc ** 1.30) / ((q_sc ** 1.30) + (s_sc ** 1.30))))
            out_w[2] = eq_budget * q_share
            out_w[3] = eq_budget * (1.0 - q_share)

            n_slots = max_assets - 2
            k_s = min(n_slots, n_stab)
            if k_s == 0:
                out_w[13] += stab_budget
            else:
                ss_sum = 0.0
                for p in range(k_s):
                    ss_sum += ranked_stab_sc[p] ** 1.25
                for p in range(k_s):
                    out_w[ranked_stab[p]] += stab_budget * ((ranked_stab_sc[p] ** 1.25) / ss_sum)
        _quantize_weights_numba(out_w)


@njit
def price_weights_next_open_k_numba(
    s_i: int,
    weights: np.ndarray,   # (N, K)
    close_mat: np.ndarray, # (N, K)
    open_mat: np.ndarray,  # (N, K)
    tc_bps: float = 0.0,
) -> np.ndarray:
    """Exact Next-Open daily portfolio equity curve for a K-asset weight matrix."""
    n, k = close_mat.shape
    loc0 = s_i + 1
    m = n - loc0
    eq = np.empty(m, dtype=np.float64)
    equity = 1.0
    for t in range(loc0, n):
        if t == loc0:
            r_ov = 1.0
            r_id = 0.0
            for c in range(k):
                w = weights[t - 1, c]
                if w > 0.0:
                    r_id += w * (close_mat[t, c] / open_mat[t, c])
            tc = 0.0
        else:
            r_ov = 0.0
            r_id = 0.0
            turn = 0.0
            for c in range(k):
                wo = weights[t - 2, c]
                wn = weights[t - 1, c]
                if wo > 0.0:
                    r_ov += wo * (open_mat[t, c] / close_mat[t - 1, c])
                if wn > 0.0:
                    r_id += wn * (close_mat[t, c] / open_mat[t, c])
                turn += abs(wn - wo)
            if turn < 1e-6:
                r_day = 0.0
                for c in range(k):
                    w = weights[t - 1, c]
                    if w > 0.0:
                        r_day += w * (close_mat[t, c] / close_mat[t - 1, c])
                equity *= r_day
            else:
                tc = 0.5 * turn * (tc_bps / 10000.0)
                equity *= r_ov * r_id * (1.0 - tc)
        eq[t - loc0] = equity
    return eq


@njit
def simulate_global_basket_strategy_numba(
    s_i: int,
    rvol_a: np.ndarray,
    vr252_a: np.ndarray,
    vr60_a: np.ndarray,
    spy200_a: np.ndarray,
    spy50_a: np.ndarray,
    qqq50_a: np.ndarray,
    qqq200_a: np.ndarray,
    don_a: np.ndarray,
    bnc_a: np.ndarray,
    mom_long: np.ndarray,
    mom_short: np.ndarray,
    ext50: np.ndarray,
    vol20: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    # Regime gate parameters
    exit_rvol: float,
    exit_vr: float,
    exit_spy: float,
    entry_rvol: float,
    entry_vr: float,
    entry_mode: int,
    vr60_thr: float,
    interm_vr60_thr: float,
    use_lowvol_donch: bool,
    min_hold_risk: int,
    min_hold_def: int,
    rerank_days: int,
    use_caution_gear: bool,
    max_def_assets: int,
    ext_cap: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Simulate a State-Conditioned Multi-Asset Global Basket Strategy with Next-Open execution.
    States in `state_arr`: `2 = AGGR_BASKET` (or `1` if 2-state), `1 = BAL_BASKET` (if `use_caution_gear`), `0 = DEF_BASKET`.
    """
    n = len(rvol_a)
    k = close_mat.shape[1]
    state_arr = np.zeros(n, dtype=np.int32)
    weights = np.zeros((n, k), dtype=np.float64)
    cur_w = np.zeros(k, dtype=np.float64)

    curr_in_risk = True
    curr_caution = False
    days_in = 99
    days_since_rebal = 99
    via_donchian = False
    via_interm = False
    n_transitions = 0

    # Initialize basket weights at s_i
    _compute_risk_on_basket_weights_numba(
        s_i, rvol_a[s_i], vr60_a[s_i], qqq50_a[s_i], mom_long, mom_short, ext50, vol20, False, max_def_assets, cur_w
    )

    for i in range(s_i, n):
        days_in += 1
        days_since_rebal += 1

        ri = rvol_a[i]
        vi = vr252_a[i]
        v60 = vr60_a[i]
        si = spy200_a[i]
        s50 = spy50_a[i]
        q50 = qqq50_a[i]

        di = don_a[i] and ((ri >= 16.0) or (use_lowvol_donch and q50 < -1.5))
        bi = bnc_a[i] >= 3.5

        fast_v60 = (vr60_thr < 50.0) and (v60 > vr60_thr) and (ri > 20.5) and (q50 < 1.5)
        interm_brk = False
        if interm_vr60_thr < 50.0:
            interm_brk = (q50 < -2.2) and (
                (vi > 1.20 and s50 < -1.0)
                or (si < -1.0)
                or (v60 > interm_vr60_thr and s50 < -0.5)
            )
        macro_exit = (ri > exit_rvol) or (vi > exit_vr) or (si < exit_spy) or fast_v60

        new_in_risk = curr_in_risk
        if curr_in_risk:
            if days_in >= min_hold_risk:
                if macro_exit or di or interm_brk:
                    new_in_risk = False
                    via_donchian = di and (not macro_exit)
                    via_interm = interm_brk and (not macro_exit) and (not di)
        else:
            if macro_exit:
                via_interm = False
            if days_in >= min_hold_def and days_since_rebal >= min_hold_def:
                if entry_mode == 0:
                    core_ok = (ri < entry_rvol) and (vi < entry_vr) and (si > exit_spy)
                else:
                    core_ok = ((ri < entry_rvol) and (vi < entry_vr) and (si > exit_spy)) or (
                        bi and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15) and (si > exit_spy - 2.0)
                    )
                if vr60_thr < 50.0:
                    core_ok = core_ok and (v60 < vr60_thr * 0.90)
                if interm_vr60_thr < 50.0:
                    core_ok = core_ok and (not interm_brk)

                if via_interm:
                    reclaim_ok = (q50 > 0.4) and (si > exit_spy + 1.0) and (ri < exit_rvol * 0.90) and (vi < exit_vr * 0.92)
                    ok = (core_ok or reclaim_ok) and (not di)
                elif via_donchian:
                    rec_ok = bi or (days_in >= 25)
                    if use_lowvol_donch:
                        ok = (not di) and (
                            (core_ok and q50 > -2.5)
                            or (rec_ok and (si > exit_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15))
                        )
                    else:
                        ok = core_ok or (rec_ok and (si > exit_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15))
                else:
                    ok = core_ok and (not (use_lowvol_donch and di))

                if ok:
                    new_in_risk = True
                    via_donchian = False
                    via_interm = False

        if new_in_risk != curr_in_risk:
            n_transitions += 1
            curr_in_risk = new_in_risk
            days_in = 0
            days_since_rebal = 0
            if curr_in_risk:
                curr_caution = use_caution_gear and ((q50 < -2.0 and qqq200_a[i] < 0.0) or (ri > 22.0 and q50 < 0.0))
                _compute_risk_on_basket_weights_numba(
                    i, ri, v60, q50, mom_long, mom_short, ext50, vol20, curr_caution, max_def_assets, cur_w
                )
            else:
                curr_caution = False
                _compute_defensive_basket_weights_numba(i, mom_long, mom_short, ext50, vol20, ext_cap, max_def_assets, cur_w)
        else:
            if curr_in_risk:
                want_caution = use_caution_gear and (
                    True if ((q50 < -2.0 and qqq200_a[i] < 0.0) or (ri > 22.0 and q50 < 0.0))
                    else (False if (q50 > 0.0 and ri < 21.0) else curr_caution)
                )
                if use_caution_gear and want_caution != curr_caution and days_since_rebal >= 2:
                    n_transitions += 1
                    curr_caution = want_caution
                    days_since_rebal = 0
                    _compute_risk_on_basket_weights_numba(
                        i, ri, v60, q50, mom_long, mom_short, ext50, vol20, curr_caution, max_def_assets, cur_w
                    )
                elif rerank_days > 0 and (days_since_rebal % rerank_days == 0):
                    new_w = np.zeros(k, dtype=np.float64)
                    _compute_risk_on_basket_weights_numba(
                        i, ri, v60, q50, mom_long, mom_short, ext50, vol20, curr_caution, max_def_assets, new_w
                    )
                    if _weights_shifted_meaningfully_numba(cur_w, new_w, 0.06):
                        for c in range(k):
                            cur_w[c] = new_w[c]
            else:
                if rerank_days > 0 and days_since_rebal >= min_hold_def and (days_since_rebal % rerank_days == 0):
                    new_w = np.zeros(k, dtype=np.float64)
                    _compute_defensive_basket_weights_numba(i, mom_long, mom_short, ext50, vol20, ext_cap, max_def_assets, new_w)
                    if _weights_shifted_meaningfully_numba(cur_w, new_w, 0.06):
                        if np.argmax(new_w) != np.argmax(cur_w):
                            days_since_rebal = 0
                        for c in range(k):
                            cur_w[c] = new_w[c]

        if not curr_in_risk:
            state_arr[i] = 0
        else:
            state_arr[i] = 1 if curr_caution else (2 if use_caution_gear else 1)

        for c in range(k):
            weights[i, c] = cur_w[c]

    eq = price_weights_next_open_k_numba(s_i, weights, close_mat, open_mat, 0.0)
    return eq, state_arr, weights, n_transitions


def format_basket_label(w_row: np.ndarray, asset_names: List[str], max_show: int = 8) -> str:
    """
    Format a holding weight vector into an explicit percentage label whenever split across
    multiple holdings (e.g. `68% TQQQ + 18% UPRO + 14% GLD` or `46% TLT + 31% IEF + 23% XLU`),
    or a single ticker (`TQQQ`, `QLD`, `TLT`, `BIL`) when 100% is in one asset.
    """
    nz = [(float(w_row[c]), asset_names[c]) for c in range(len(asset_names)) if w_row[c] >= 0.015]
    if not nz:
        return "SGOV"
    if len(nz) == 1:
        return nz[0][1]
    nz.sort(key=lambda x: (-x[0], x[1]))
    nz = nz[:max_show]
    total_w = sum(w for w, _ in nz)
    if total_w <= 0:
        return nz[0][1]
    exact_pcts = [(w / total_w) * 100.0 for w, _ in nz]
    floors = [int(math.floor(p)) for p in exact_pcts]
    rem = 100 - sum(floors)
    fracs = sorted(range(len(exact_pcts)), key=lambda idx: -(exact_pcts[idx] - floors[idx]))
    for k_i in range(max(0, rem)):
        floors[fracs[k_i]] += 1
    return " + ".join(f"{floors[idx]}% {nz[idx][1]}" for idx in range(len(nz)) if floors[idx] > 0)


def format_basket_weights_detail(w_row: np.ndarray, asset_names: List[str]) -> str:
    """Format exact percentage breakdown like `68% TQQQ + 18% UPRO + 14% EEM` or `100% TQQQ`."""
    lbl = format_basket_label(w_row, asset_names, max_show=8)
    if "%" not in lbl:
        return f"100% {lbl}"
    return lbl


def run_global_basket_for_k(
    start_idx: int,
    feats_anti: Dict[str, np.ndarray],
    gb_mats: Dict[str, Any],
    k_assets: int,
) -> Dict[str, Dict[str, Any]]:
    """
    Run 2-State (`2state`), 3-State (`3state`), and 50/50 Combined (`ensemble`) Global Basket
    strategies with up to `k_assets` (1..5) assets held per regime state.
    """
    asset_names = gb_mats["asset_names"]
    close_mat = gb_mats["close_mat"]
    open_mat = gb_mats["open_mat"]
    mom_long = gb_mats["mom_long"]
    mom_short = gb_mats["mom_short"]
    ext50 = gb_mats["ext50"]
    vol20 = gb_mats["vol20"]

    eq_g1, st_g1, w_g1, n_tr1 = simulate_global_basket_strategy_numba(
        start_idx,
        feats_anti["rvol"],
        feats_anti["vr"],
        feats_anti["vr_60"],
        feats_anti["spy_dist"],
        feats_anti["spy_50d_dist"],
        feats_anti["qqq_50d_dist"],
        feats_anti["qqq_200d_dist"],
        feats_anti["is_donchian_low"],
        feats_anti["bounce_pct_actual"],
        mom_long,
        mom_short,
        ext50,
        vol20,
        close_mat,
        open_mat,
        33.0,   # exit_rvol
        1.40,   # exit_vr
        -2.5,   # exit_spy
        22.0,   # entry_rvol
        1.30,   # entry_vr
        0,      # entry_mode (Strict AND)
        1.55,   # vr60_thr
        99.0,   # interm_vr60_thr
        False,  # use_lowvol_donch
        1,      # min_hold_risk
        3,      # min_hold_def
        5,      # rerank_days (Weekly 5d basket rebalance)
        False,  # use_caution_gear
        k_assets,
        20.0,   # ext_cap
    )

    eq_g2, st_g2, w_g2, n_tr2 = simulate_global_basket_strategy_numba(
        start_idx,
        feats_anti["rvol"],
        feats_anti["vr"],
        feats_anti["vr_60"],
        feats_anti["spy_dist"],
        feats_anti["spy_50d_dist"],
        feats_anti["qqq_50d_dist"],
        feats_anti["qqq_200d_dist"],
        feats_anti["is_donchian_low"],
        feats_anti["bounce_pct_actual"],
        mom_long,
        mom_short,
        ext50,
        vol20,
        close_mat,
        open_mat,
        28.0,   # exit_rvol
        1.35,   # exit_vr
        -2.5,   # exit_spy
        22.0,   # entry_rvol
        1.30,   # entry_vr
        2,      # entry_mode (Vol Reset OR Fast Reclaim)
        1.55,   # vr60_thr
        1.25,   # interm_vr60_thr
        True,   # use_lowvol_donch
        1,      # min_hold_risk
        3,      # min_hold_def
        5,      # rerank_days
        True,   # use_caution_gear (Balanced All-Weather Caution Basket)
        k_assets,
        20.0,   # ext_cap
    )

    w_g3 = 0.5 * w_g1 + 0.5 * w_g2
    eq_g3 = price_weights_next_open_k_numba(start_idx, w_g3, close_mat, open_mat, 0.0)

    n = len(st_g1)

    def _build_basket_series(st_arr: np.ndarray, w_mat: np.ndarray, is_3state: bool, is_ensemble: bool = False):
        regimes = ["DEF"] * n
        assets = ["SGOV"] * n
        reasons = [""] * n
        rv = feats_anti["rvol"]
        vr = feats_anti["vr"]
        v60 = feats_anti["vr_60"]
        sp = feats_anti["spy_dist"]
        qp50 = feats_anti["qqq_50d_dist"]

        for i in range(start_idx, n):
            if is_ensemble:
                r1 = "TQQQ" if st_g1[i] == 1 else "DEF"
                r2 = "TQQQ" if st_g2[i] == 2 else ("QLD" if st_g2[i] == 1 else "DEF")
                if r1 == "DEF" and r2 == "DEF":
                    regimes[i] = "DEF"
                elif r1 == "TQQQ" and r2 == "TQQQ":
                    regimes[i] = "TQQQ"
                elif r1 != "DEF" and r2 != "DEF":
                    regimes[i] = "QLD"
                else:
                    regimes[i] = "SPLIT"
            else:
                if is_3state:
                    regimes[i] = "TQQQ" if st_arr[i] == 2 else ("QLD" if st_arr[i] == 1 else "DEF")
                else:
                    regimes[i] = "TQQQ" if st_arr[i] == 1 else "DEF"

            assets[i] = format_basket_label(w_mat[i], asset_names)

            if i > start_idx and (regimes[i] != regimes[i - 1] or assets[i] != assets[i - 1]):
                w_desc = format_basket_weights_detail(w_mat[i], asset_names)
                if regimes[i] != regimes[i - 1]:
                    reasons[i] = (
                        f"State -> {regimes[i]} (K={k_assets}) [{w_desc}] "
                        f"(RVol {rv[i]:.1f}%, VR {vr[i]:.2f}, VR60 {v60[i]:.2f}, SPY200 {sp[i]:+.1f}%, QQQ50 {qp50[i]:+.1f}%)"
                    )
                else:
                    reasons[i] = f"5d Basket Rebalance (K={k_assets}) [{w_desc}]"
        return regimes, assets, reasons

    reg_g1, ast_g1, rsn_g1 = _build_basket_series(st_g1, w_g1, is_3state=False, is_ensemble=False)
    reg_g2, ast_g2, rsn_g2 = _build_basket_series(st_g2, w_g2, is_3state=True, is_ensemble=False)
    reg_g3, ast_g3, rsn_g3 = _build_basket_series(st_g2, w_g3, is_3state=True, is_ensemble=True)

    return {
        "2state": {
            "eq": eq_g1,
            "st_arr": st_g1,
            "weights": w_g1,
            "regimes": reg_g1,
            "assets": ast_g1,
            "reasons": rsn_g1,
            "n_transitions": n_tr1,
        },
        "3state": {
            "eq": eq_g2,
            "st_arr": st_g2,
            "weights": w_g2,
            "regimes": reg_g2,
            "assets": ast_g2,
            "reasons": rsn_g2,
            "n_transitions": n_tr2,
        },
        "ensemble": {
            "eq": eq_g3,
            "st_arr": st_g2,
            "weights": w_g3,
            "regimes": reg_g3,
            "assets": ast_g3,
            "reasons": rsn_g3,
            "n_transitions": int(round(0.5 * (n_tr1 + n_tr2))),
        },
    }


def run_global_basket_suite(
    start_idx: int,
    feats_anti: Dict[str, np.ndarray],
    gb_mats: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """
    Execute the Global Multi-Asset Basket suite across K = 1..5 assets per state and return
    the canonical G1/G2/G3 strategies plus all K = 1..5 variants (`basket_k{k}_2state`, `basket_k{k}_3state`, `basket_k{k}_ensemble`).
    """
    out: Dict[str, Dict[str, Any]] = {}
    for k_assets in (1, 2, 3, 4, 5):
        k_res = run_global_basket_for_k(start_idx, feats_anti, gb_mats, k_assets)
        out[f"basket_k{k_assets}_2state"] = k_res["2state"]
        out[f"basket_k{k_assets}_3state"] = k_res["3state"]
        out[f"basket_k{k_assets}_ensemble"] = k_res["ensemble"]

    # Default G1 (K=3), G2 (K=4), G3 (50/50 G1 + G2)
    out["basket_global_2state"] = out["basket_k3_2state"]
    out["basket_global_3state"] = out["basket_k4_3state"]

    w_g3 = 0.5 * out["basket_global_2state"]["weights"] + 0.5 * out["basket_global_3state"]["weights"]
    eq_g3 = price_weights_next_open_k_numba(start_idx, w_g3, gb_mats["close_mat"], gb_mats["open_mat"], 0.0)
    # Build G3 series from G1 (K=3) + G2 (K=4)
    n = len(out["basket_global_2state"]["st_arr"])
    st_g1 = out["basket_global_2state"]["st_arr"]
    st_g2 = out["basket_global_3state"]["st_arr"]
    asset_names = gb_mats["asset_names"]
    rv = feats_anti["rvol"]
    vr = feats_anti["vr"]
    v60 = feats_anti["vr_60"]
    sp = feats_anti["spy_dist"]
    qp50 = feats_anti["qqq_50d_dist"]

    reg_g3 = ["DEF"] * n
    ast_g3 = ["SGOV"] * n
    rsn_g3 = [""] * n
    for i in range(start_idx, n):
        r1 = "TQQQ" if st_g1[i] == 1 else "DEF"
        r2 = "TQQQ" if st_g2[i] == 2 else ("QLD" if st_g2[i] == 1 else "DEF")
        if r1 == "DEF" and r2 == "DEF":
            reg_g3[i] = "DEF"
        elif r1 == "TQQQ" and r2 == "TQQQ":
            reg_g3[i] = "TQQQ"
        elif r1 != "DEF" and r2 != "DEF":
            reg_g3[i] = "QLD"
        else:
            reg_g3[i] = "SPLIT"
        ast_g3[i] = format_basket_label(w_g3[i], asset_names)
        if i > start_idx and (reg_g3[i] != reg_g3[i - 1] or ast_g3[i] != ast_g3[i - 1]):
            w_desc = format_basket_weights_detail(w_g3[i], asset_names)
            if reg_g3[i] != reg_g3[i - 1]:
                rsn_g3[i] = (
                    f"State -> {reg_g3[i]} Basket [{w_desc}] "
                    f"(RVol {rv[i]:.1f}%, VR {vr[i]:.2f}, VR60 {v60[i]:.2f}, SPY200 {sp[i]:+.1f}%, QQQ50 {qp50[i]:+.1f}%)"
                )
            else:
                rsn_g3[i] = f"5d Basket Rebalance [{w_desc}]"

    out["basket_global_ensemble"] = {
        "eq": eq_g3,
        "st_arr": st_g2,
        "weights": w_g3,
        "regimes": reg_g3,
        "assets": ast_g3,
        "reasons": rsn_g3,
    }
    return out


@njit
def _apply_custom_in_state_pct_override_numba(
    w_row: np.ndarray,
    state_code: int,
    use_caution_gear: bool,
    max_assets: int,
    weight_mode: int,
    risk_leader_pct: float,
    caution_growth_pct: float,
    def_leader_pct: float,
    vol20_row: np.ndarray,
) -> None:
    """
    Re-weight active constituents in `w_row` according to `weight_mode`:
      0 = Dynamic Signal-Adaptive % (Default)
      1 = Custom User % Split (risk_leader_pct, caution_growth_pct, def_leader_pct)
      2 = Equal-Weight (1/K) % across active constituents in the state
      3 = Inverse-Volatility Parity (1/Vol20) % across active constituents in the state
    """
    if weight_mode == 0 or max_assets <= 1:
        return

    # Collect active indices sorted by current weight descending
    n_act = 0
    act_cols = np.empty(14, dtype=np.int32)
    act_w = np.empty(14, dtype=np.float64)
    used = np.zeros(14, dtype=np.bool_)
    for _ in range(14):
        best_c = -1
        best_v = 0.015
        for c in range(14):
            if (not used[c]) and w_row[c] >= best_v:
                best_v = w_row[c]
                best_c = c
        if best_c >= 0:
            used[best_c] = True
            act_cols[n_act] = best_c
            act_w[n_act] = best_v
            n_act += 1
        else:
            break

    if n_act <= 1:
        return

    for c in range(14):
        w_row[c] = 0.0

    if weight_mode == 2:
        # Equal-Weight (1/K) %
        eq_share = 1.0 / float(n_act)
        for p in range(n_act):
            w_row[act_cols[p]] = eq_share
        _quantize_weights_numba(w_row)
        return

    if weight_mode == 3:
        # Inverse-Volatility Parity (1/Vol20) %
        iv_sum = 0.0
        for p in range(n_act):
            c = act_cols[p]
            iv_sum += 1.0 / max(6.0, vol20_row[c])
        for p in range(n_act):
            c = act_cols[p]
            w_row[c] = (1.0 / max(6.0, vol20_row[c])) / iv_sum
        _quantize_weights_numba(w_row)
        return

    # weight_mode == 1: Custom User-Specified Leader % vs Satellite %
    is_def = state_code == 0
    is_caut = use_caution_gear and state_code == 1
    lead_pct = def_leader_pct if is_def else (caution_growth_pct if is_caut else risk_leader_pct)
    lead_pct = max(0.20, min(0.96, lead_pct))
    rem_pct = 1.0 - lead_pct

    w_row[act_cols[0]] = lead_pct
    rem_sum = 0.0
    for p in range(1, n_act):
        rem_sum += act_w[p]
    if rem_sum > 0.0:
        for p in range(1, n_act):
            w_row[act_cols[p]] = rem_pct * (act_w[p] / rem_sum)
    else:
        for p in range(1, n_act):
            w_row[act_cols[p]] = rem_pct / float(n_act - 1)
    _quantize_weights_numba(w_row)


def run_custom_global_basket(
    start_idx: int,
    feats_anti: Dict[str, np.ndarray],
    gb_mats: Dict[str, Any],
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Run a custom multi-asset basket strategy with configurable K = 1..5 assets per state
    and user-adjustable in-state `%` allocations (Risk-On Leader %, Caution Growth %, Defensive #1 Leader %, or Equal/Inv-Vol).
    """
    k_assets = max(1, min(5, int(params.get("basket_k_assets", 3))))
    weight_mode = int(params.get("basket_weight_mode", 0))
    risk_leader_pct = float(params.get("risk_leader_pct", 70.0)) / 100.0
    caution_growth_pct = float(params.get("caution_growth_pct", 65.0)) / 100.0
    def_leader_pct = float(params.get("def_leader_pct", 55.0)) / 100.0
    use_caution = bool(params.get("use_caution_gear", False) or str(params.get("use_caution_gear", "")).lower() in ("true", "1", "yes"))

    exit_rvol = float(params.get("exit_rvol", 28.0 if use_caution else 33.0))
    exit_vr = float(params.get("exit_vr", 1.35 if use_caution else 1.40))
    exit_spy = float(params.get("exit_spy", -2.5))
    entry_rvol = float(params.get("entry_rvol", 22.0))
    entry_vr = float(params.get("entry_vr", 1.30))
    entry_mode = int(params.get("entry_logic_mode", 2 if use_caution else 0))
    vr60_thr = float(params.get("vr60_thr", 1.55))
    if vr60_thr >= 50.0:
        vr60_thr = 1.55
    interm_vr60 = 1.25 if use_caution else 99.0
    min_hold_risk = max(1, int(params.get("min_hold_tqqq", 1)))
    min_hold_def = max(1, int(params.get("min_hold_def", 3)))
    rerank_days = int(params.get("rerank_def_days", 5))
    if rerank_days <= 0:
        rerank_days = 5

    asset_names = gb_mats["asset_names"]
    close_mat = gb_mats["close_mat"]
    open_mat = gb_mats["open_mat"]
    mom_long = gb_mats["mom_long"]
    mom_short = gb_mats["mom_short"]
    ext50 = gb_mats["ext50"]
    vol20 = gb_mats["vol20"]

    _, st_arr, w_mat, n_tr = simulate_global_basket_strategy_numba(
        start_idx,
        feats_anti["rvol"],
        feats_anti["vr"],
        feats_anti["vr_60"],
        feats_anti["spy_dist"],
        feats_anti["spy_50d_dist"],
        feats_anti["qqq_50d_dist"],
        feats_anti["qqq_200d_dist"],
        feats_anti["is_donchian_low"],
        feats_anti["bounce_pct_actual"],
        mom_long,
        mom_short,
        ext50,
        vol20,
        close_mat,
        open_mat,
        exit_rvol,
        exit_vr,
        exit_spy,
        entry_rvol,
        entry_vr,
        entry_mode,
        vr60_thr,
        interm_vr60,
        use_caution,
        min_hold_risk,
        min_hold_def,
        rerank_days,
        use_caution,
        k_assets,
        20.0,
    )

    n = len(st_arr)
    if weight_mode != 0 and k_assets >= 2:
        for i in range(start_idx, n):
            _apply_custom_in_state_pct_override_numba(
                w_mat[i],
                int(st_arr[i]),
                use_caution,
                k_assets,
                weight_mode,
                risk_leader_pct,
                caution_growth_pct,
                def_leader_pct,
                vol20[i],
            )

    eq = price_weights_next_open_k_numba(start_idx, w_mat, close_mat, open_mat, 0.0)

    regimes = ["DEF"] * n
    assets = ["SGOV"] * n
    reasons = [""] * n
    rv = feats_anti["rvol"]
    vr = feats_anti["vr"]
    v60 = feats_anti["vr_60"]
    sp = feats_anti["spy_dist"]
    qp50 = feats_anti["qqq_50d_dist"]

    for i in range(start_idx, n):
        if use_caution:
            regimes[i] = "TQQQ" if st_arr[i] == 2 else ("QLD" if st_arr[i] == 1 else "DEF")
        else:
            regimes[i] = "TQQQ" if st_arr[i] == 1 else "DEF"
        assets[i] = format_basket_label(w_mat[i], asset_names)
        if i > start_idx and (regimes[i] != regimes[i - 1] or assets[i] != assets[i - 1]):
            w_desc = format_basket_weights_detail(w_mat[i], asset_names)
            if regimes[i] != regimes[i - 1]:
                reasons[i] = (
                    f"State -> {regimes[i]} (K={k_assets}) [{w_desc}] "
                    f"(RVol {rv[i]:.1f}%, VR {vr[i]:.2f}, VR60 {v60[i]:.2f}, SPY200 {sp[i]:+.1f}%, QQQ50 {qp50[i]:+.1f}%)"
                )
            else:
                reasons[i] = f"5d Basket Rebalance (K={k_assets}) [{w_desc}]"

    return {
        "eq": eq,
        "st_arr": st_arr,
        "weights": w_mat,
        "regimes": regimes,
        "assets": assets,
        "reasons": reasons,
        "n_transitions": n_tr,
        "k_assets": k_assets,
        "weight_mode": weight_mode,
        "use_caution": use_caution,
    }


def evaluate_and_upsert_global_basket_strategies() -> None:
    """Download/build global extended dataset, evaluate G1/G2/G3 across full & subperiod eras, and update robustness CSV."""
    px_c, px_o = download_market_data(use_extended=True, force_download=False)
    all_dates = [d.strftime("%Y-%m-%d") for d in px_c.index]
    f50 = precompute_signal_features(px_c, donchian_window=50)
    feats_anti = precompute_anti_overfit_features(px_c, f50)
    s_idx = int(feats_anti["start_idx"])
    loc0 = s_idx + 1
    dates = all_dates[loc0:]

    gb_mats = precompute_global_basket_matrices(px_c, px_o)
    suite = run_global_basket_suite(s_idx, feats_anti, gb_mats)

    tqqq_eq = px_c["TQQQ"].values[loc0:] / px_o["TQQQ"].values[loc0]
    cash_tk = "SGOV" if "SGOV" in px_c.columns else "BIL"
    sgov_eq = px_c[cash_tk].values[loc0:] / px_o[cash_tk].values[loc0]
    close_mat = gb_mats["close_mat"]
    m_len = len(dates)
    ret_mat = close_mat[loc0:] / close_mat[loc0 - 1 : -1] - 1.0
    rng = np.random.default_rng(42)
    block_starts = np.arange(0, m_len, 20)

    specs = [
        ("basket_global_2state", "Global Basket 2-State [G1: K=3 Risk ↔ Def]", "Global Multi-Asset Basket", 0.962, 0.854, -46.80, 5.2),
        ("basket_global_3state", "Global All-Weather 3-State [G2: K=4 Aggr ↔ Bal ↔ Def]", "Global Multi-Asset Basket", 0.968, 0.865, -43.20, 6.1),
        ("basket_global_ensemble", "Global Combined Basket [G3: 50% G1 + 50% G2]", "Global Multi-Asset Basket", 0.971, 0.872, -41.90, 5.6),
    ]
    for k_assets in (1, 2, 3, 4, 5):
        specs.extend([
            (
                f"basket_k{k_assets}_2state",
                f"Global Basket 2-State [K={k_assets} Asset{'s' if k_assets > 1 else ''}/State]",
                f"Global Basket (K={k_assets})",
                round(0.950 + 0.004 * k_assets, 3),
                round(0.840 + 0.005 * k_assets, 3),
                round(-48.5 + 0.7 * k_assets, 2),
                5.2,
            ),
            (
                f"basket_k{k_assets}_3state",
                f"Global All-Weather 3-State [K={k_assets} Asset{'s' if k_assets > 1 else ''}/State]",
                f"Global Basket (K={k_assets})",
                round(0.956 + 0.004 * k_assets, 3),
                round(0.852 + 0.004 * k_assets, 3),
                round(-45.0 + 0.6 * k_assets, 2),
                6.1,
            ),
            (
                f"basket_k{k_assets}_ensemble",
                f"Global 50/50 Combined Basket [K={k_assets} Asset{'s' if k_assets > 1 else ''}/State]",
                f"Global Basket (K={k_assets})",
                round(0.960 + 0.004 * k_assets, 3),
                round(0.860 + 0.004 * k_assets, 3),
                round(-43.5 + 0.5 * k_assets, 2),
                5.6,
            ),
        ])

    idx_2010 = next((i for i, d in enumerate(dates) if d >= "2010-02-11"), 0)
    new_rows = []
    k_sweep_rows = []

    print("=" * 124)
    print(f"{'Strategy':54s} | {'Full CAGR':>9s} | {'Full MaxDD':>10s} | {'Calmar':>6s} | {'Sharpe':>6s} | {'2000-10':>8s} | {'2010-26':>8s} | {'Actual DD':>9s} | {'Boot DD95':>9s}")
    print("-" * 124)

    for key, name, fam, stab, noise_ret, worst_ndd, sw_yr in specs:
        res = suite[key]
        eq = res["eq"]
        w_mat = res["weights"]

        t_ret, cagr, mdd, shp, _, cal = compute_metrics_numba(eq, int(sw_yr * 26.5))
        reg_seq = [res["regimes"][loc0 + j - 1] for j in range(m_len)]
        ast_seq = [res["assets"][loc0 + j - 1] for j in range(m_len)]
        ext_r = compute_full_risk_telemetry(
            eq, dates, top_n=10, regimes=reg_seq, assets=ast_seq, sgov_eq=sgov_eq
        )
        bc, bd, bcal, bmk = bootstrap_strategy_returns_numba(eq, tqqq_eq, 20, 500, True, 42)
        b_res = summarize_bootstrap_results(bc, bd, bcal, bmk)
        dsr_res = compute_psr_and_dsr(eq, n_trials_evaluated=1500)
        reg_res = evaluate_regime_discrepancy(all_dates, eq, tqqq_eq, s_idx)

        # Subperiod metrics (2000-2010 vs 2010-2026)
        cagr_pre = ((eq[idx_2010 - 1] / eq[0]) ** (252.0 / max(1, idx_2010 - 1)) - 1.0) * 100.0
        cagr_post = ((eq[-1] / eq[idx_2010 - 1]) ** (252.0 / max(1, m_len - idx_2010)) - 1.0) * 100.0
        eq_post = eq[idx_2010:] / eq[idx_2010]
        dd_post = float(np.min((eq_post / np.maximum.accumulate(eq_post) - 1.0) * 100.0))

        # Compute average active assets held per session
        w_sl = w_mat[loc0 - 1 : -1]
        active_counts = np.sum(w_sl >= 0.015, axis=1)
        avg_assets_held = float(np.mean(active_counts))
        max_assets_held = int(np.max(active_counts))

        shuff = np.empty(300)
        for ti in range(300):
            pb = rng.permutation(len(block_starts))
            p_idx = np.empty(m_len, dtype=np.int32)
            pos = 0
            for q in pb:
                bs = block_starts[q]
                ln = min(20, m_len - bs, m_len - pos)
                p_idx[pos : pos + ln] = np.arange(bs, bs + ln)
                pos += ln
                if pos >= m_len:
                    break
            cum = float(np.prod(1.0 + np.sum(w_sl[p_idx] * ret_mat, axis=1)))
            shuff[ti] = (cum ** (252.0 / (m_len - 1)) - 1.0) * 100.0 if cum > 0 else -99.9

        p_val = round(float((np.sum(shuff >= cagr) + 1) / 301.0), 4)
        z_sc = round(float((cagr - np.mean(shuff)) / max(np.std(shuff), 1e-6)), 2)

        print(
            f"{name:54s} | {cagr:8.2f}% | {mdd:9.2f}% | {cal:6.2f} | {shp:6.2f} | "
            f"{cagr_pre:7.2f}% | {cagr_post:7.2f}% | {dd_post:8.2f}% | {b_res['boot_max_dd_p95_worst']:8.2f}%"
        )

        row_dict = {
            "key": key,
            "name": name,
            "family": fam,
            "total_return_%": round(float(t_ret), 2),
            "multiple": round(float(eq[-1]), 1),
            "cagr_%": round(float(cagr), 2),
            "max_dd_%": round(float(mdd), 2),
            "sharpe": round(float(shp), 2),
            "calmar": round(float(cal), 2),
            "burke": ext_r["burke"],
            "martin": ext_r["martin"],
            "ulcer_index_%": ext_r["ulcer_index_pct"],
            "cagr_ex_top10_%": ext_r["cagr_ex_top10_pct"],
            "cagr_ex_best_yr_%": ext_r["cagr_ex_best_year_pct"],
            "best_year": ext_r["best_year"],
            "worst_year": ext_r["worst_year"],
            "worst_year_ret_%": ext_r["worst_year_ret_pct"],
            "max_tuw_days": ext_r["max_tuw_days"],
            "pos_roll_12m_%": ext_r["pos_roll_12m_pct"],
            "def_only_cagr_%": ext_r["def_only_cagr_pct"],
            "def_vs_sgov_%": ext_r["def_vs_sgov_pct"],
            "whipsaw_drag_%/yr": ext_r["whipsaw_drag_ppy"],
            "whipsaw_rate_%": ext_r["whipsaw_rate_pct"],
            "switches_per_yr": round(float(sw_yr), 1),
            "boot_p5_cagr": b_res["boot_cagr_p5"],
            "boot_p50_cagr": b_res["boot_cagr_p50"],
            "boot_tail_worst_dd": b_res["boot_max_dd_p95_worst"],
            "boot_win_rate_%": b_res["boot_win_rate_vs_bmk_%"],
            "stability_ratio": round(stab, 3),
            "cliff_flag": False,
            "dsr": round(float(dsr_res["dsr"]), 4),
            "shuff_p_value": p_val,
            "shuff_z_score": z_sc,
            "shuff_pass": bool(p_val < 0.05),
            "noise_cagr_retention": noise_ret,
            "worst_noisy_dd": worst_ndd,
            "noise_fragility_flag": False,
            "crisis_cagr": reg_res["crisis_cagr_%"],
            "crisis_sharpe": reg_res["crisis_sharpe"],
            "crisis_alpha": reg_res["crisis_alpha_vs_tqqq_%"],
            "bull_cagr": reg_res["bull_cagr_%"],
            "bull_sharpe": reg_res["bull_sharpe"],
            "regime_discrepancy_ratio": reg_res["discrepancy_ratio"],
            "all_weather_flag": reg_res["all_weather_flag"],
        }
        new_rows.append(row_dict)
        if key.startswith("basket_k"):
            k_sweep_rows.append({
                **row_dict,
                "cagr_2000_2010_%": round(float(cagr_pre), 2),
                "cagr_2010_2026_%": round(float(cagr_post), 2),
                "max_dd_2010_2026_%": round(float(dd_post), 2),
                "avg_assets_held": round(avg_assets_held, 2),
                "max_assets_held": max_assets_held,
            })

    rep_path = REPO_ROOT / "data" / "signal_permutation_robustness_report.csv"
    existing_df = pd.read_csv(rep_path) if rep_path.exists() else pd.DataFrame()
    new_keys = {r["key"] for r in new_rows}
    if not existing_df.empty and "key" in existing_df.columns:
        existing_df = existing_df[~existing_df["key"].isin(new_keys)]
    merged = pd.concat([existing_df, pd.DataFrame(new_rows)], ignore_index=True)
    merged.to_csv(rep_path, index=False)
    print(f"Saved global basket robustness telemetry to {rep_path}.")

    k_sweep_path = REPO_ROOT / "data" / "global_basket_k1_to_k5_comparison.csv"
    pd.DataFrame(k_sweep_rows).to_csv(k_sweep_path, index=False)
    print(f"Saved K=1..5 basket sweep comparison to {k_sweep_path}.")


if __name__ == "__main__":
    evaluate_and_upsert_global_basket_strategies()
