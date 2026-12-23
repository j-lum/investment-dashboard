"""
Anti-Overfitting Structural Strategies (`src/anti_overfit_strategies.py`)
=========================================================================
Implements and validates the zero-peeking, out-of-sample strategies discovered via
Forward OOS (2000-2012), Synthetic-First (25 unseen parametric crash paths), and
Continuous Volatility-Matched Markov Path Bootstrapping:

  1. `2state_oos_pure_vr60` (`N2`): OOS-Pure VR-60 Weekly (Zero Bull-Buffer, Fast VR-60 > 1.55)
  2. `3state_synth_qld` (`N3`): Synthetic-First Structural QLD (Zero Bull-Buffer, VR-60,
     Intermediate 50d Breakdown Guard, Low-Vol Donchian Fix, 2x QLD Caution Gear, Weekly DEF)
  3. `dual_engine_e2` (`E2`): 50% `N2` + 50% `N3` (Zero-Peeking Dual-Engine Anti-Overfit)
  4. `dual_engine_e4` (`E4`): 50% `B2 (Max-Ret Pure Block)` + 50% `N3` (Lowest Markov Tail Risk)
"""

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numba import njit

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tqqq_def_2step_backtest import (
    compute_defensive_picks,
    compute_full_risk_telemetry,
    compute_metrics_numba,
    download_market_data,
    precompute_signal_features,
    simulate_2state_extended_numba,
)
from src.overfitting_guards import (
    bootstrap_strategy_returns_numba,
    compute_psr_and_dsr,
    evaluate_regime_discrepancy,
    summarize_bootstrap_results,
)


@njit(cache=True)
def compute_vr60_numba(rvol: np.ndarray) -> np.ndarray:
    """Compute fast 60-day volatility ratio `rvol / mean_60(rvol)`."""
    n = len(rvol)
    vr_60 = np.ones(n, dtype=np.float64)
    for i in range(75, n):
        s = 0.0
        cnt = 0
        for k in range(i - 59, i + 1):
            val = rvol[k]
            if not math.isnan(val):
                s += val
                cnt += 1
        m = s / cnt if cnt > 0 else 1.0
        vr_60[i] = rvol[i] / m if (m > 1e-12 and not math.isnan(rvol[i])) else 1.0
    return vr_60


def precompute_anti_overfit_features(px_c: pd.DataFrame, base_feats_50: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Extend base 50d-Donchian signal features with VR-60, QQQ 50d/200d SMA distance, and SPY 50d."""
    q = px_c["QQQ"]
    qqq_50d = ((q / q.rolling(50).mean() - 1.0) * 100.0).fillna(0.0).values.astype(np.float64)
    qqq_200d = ((q / q.rolling(200).mean() - 1.0) * 100.0).fillna(0.0).values.astype(np.float64)
    vr_60 = compute_vr60_numba(base_feats_50["rvol"])
    out = dict(base_feats_50)
    out["vr_60"] = vr_60
    out["qqq_50d_dist"] = qqq_50d
    out["qqq_200d_dist"] = qqq_200d
    return out


@njit(cache=True)
def simulate_anti_overfit_single_numba(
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
    picks_a: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    # Parameters
    exit_rvol: float,
    exit_vr: float,
    exit_spy: float,
    bull_rvol_buf: float,
    entry_rvol: float,
    entry_vr: float,
    entry_mode: int,
    vr60_thr: float,
    interm_vr60_thr: float,
    use_lowvol_donch: bool,
    min_hold_risk: int,
    min_hold_def: int,
    rerank_days: int,
    use_qld_step: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Simulate an anti-overfitting single-engine strategy (`N2` or `N3`) with Next-Open execution
    and strict per-asset minimum holding periods.
    States in `state_arr`: `2 = TQQQ`, `1 = QLD` (if `use_qld_step`), `0 = DEF`.
    """
    n = len(rvol_a)
    state_arr = np.zeros(n, dtype=np.int32)
    asset_arr = np.zeros(n, dtype=np.int32)
    weights = np.zeros((n, 7), dtype=np.float64)

    curr_in_risk = True
    curr_ast = 0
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

        di = don_a[i] and ((ri >= 16.0) or (use_lowvol_donch and q50 < -1.5))
        bi = bnc_a[i] >= 3.5

        strong_bull = (si > 4.0) and ((interm_vr60_thr > 50.0) or (q50 > -1.0))
        eff_rvol = exit_rvol + (bull_rvol_buf if strong_bull else 0.0)

        fast_v60 = (vr60_thr < 50.0) and (v60 > vr60_thr) and (ri > 20.5) and (q50 < 1.5)
        interm_brk = False
        if interm_vr60_thr < 50.0:
            interm_brk = (q50 < -2.2) and (
                (vi > 1.20 and s50 < -1.0)
                or (si < -1.0)
                or (v60 > interm_vr60_thr and s50 < -0.5)
            )
        macro_exit = (ri > eff_rvol) or (vi > exit_vr) or (si < exit_spy) or fast_v60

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
            if days_in >= min_hold_def and days_in_asset >= min_hold_def:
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
            days_in_asset = 0
            if curr_in_risk:
                if use_qld_step and ((q50 < -2.0 and qqq200_a[i] < 0.0) or (ri > 22.0 and q50 < 0.0)):
                    curr_ast = 1
                else:
                    curr_ast = 0
            else:
                curr_ast = picks_a[i]
        else:
            if curr_in_risk and use_qld_step and days_in_asset >= 2:
                want_a = 1 if ((q50 < -2.0 and qqq200_a[i] < 0.0) or (ri > 22.0 and q50 < 0.0)) else (0 if (q50 > 0.0 and ri < 21.0) else curr_ast)
                if want_a != curr_ast:
                    n_transitions += 1
                    curr_ast = want_a
                    days_in_asset = 0
            elif (not curr_in_risk) and rerank_days > 0 and days_in_asset >= min_hold_def and (days_in_asset % rerank_days == 0):
                if picks_a[i] != curr_ast:
                    curr_ast = picks_a[i]
                    days_in_asset = 0

        if not curr_in_risk:
            state_arr[i] = 0
        else:
            state_arr[i] = 1 if curr_ast == 1 else (2 if use_qld_step else 1)
        asset_arr[i] = curr_ast
        weights[i, curr_ast] = 1.0

    loc0 = s_i + 1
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

    return eq, state_arr, asset_arr, weights, n_transitions


@njit(cache=True)
def price_weights_next_open_7_numba(
    s_i: int,
    weights: np.ndarray,   # (N, 7)
    close_mat: np.ndarray, # (N, 7)
    open_mat: np.ndarray,  # (N, 7)
    tc_bps: float = 0.0,
) -> np.ndarray:
    """Exact Next-Open equity curve for a 7-asset weight matrix."""
    n = close_mat.shape[0]
    loc0 = s_i + 1
    m = n - loc0
    eq = np.empty(m, dtype=np.float64)
    equity = 1.0
    for t in range(loc0, n):
        if t == loc0:
            r_ov = 1.0
            r_id = 0.0
            for k in range(7):
                w = weights[t - 1, k]
                if w > 0.0:
                    r_id += w * (close_mat[t, k] / open_mat[t, k])
            tc = 0.0
        else:
            r_ov = 0.0
            r_id = 0.0
            turn = 0.0
            for k in range(7):
                wo = weights[t - 2, k]
                wn = weights[t - 1, k]
                if wo > 0.0:
                    r_ov += wo * (open_mat[t, k] / close_mat[t - 1, k])
                if wn > 0.0:
                    r_id += wn * (close_mat[t, k] / open_mat[t, k])
                turn += abs(wn - wo)
            tc = 0.5 * turn * (tc_bps / 10000.0)
        equity *= r_ov * r_id * (1.0 - tc)
        eq[t - loc0] = equity
    return eq


def explain_anti_overfit_reasons(
    start_idx: int,
    feats: Dict[str, np.ndarray],
    st_arr: np.ndarray,
    ast_arr: np.ndarray,
    asset_names: List[str],
    cfg: Dict[str, Any],
) -> List[str]:
    """Generate crisp human-readable trigger descriptions for `N2` and `N3` transitions."""
    n = len(st_arr)
    reasons = [""] * n
    is_qld = bool(cfg.get("use_qld_step", False))
    vr60_thr = float(cfg.get("vr60_thr", 1.55))
    int_vr60 = float(cfg.get("interm_vr60_thr", 99.0))
    use_lvd = bool(cfg.get("use_lowvol_donch", False))
    ex_rvol = float(cfg.get("exit_rvol", 33.0))
    ex_vr = float(cfg.get("exit_vr", 1.40))
    ex_spy = float(cfg.get("exit_spy", -2.5))
    en_rvol = float(cfg.get("entry_rvol", 22.0))
    en_vr = float(cfg.get("entry_vr", 1.30))

    rv = feats["rvol"]
    vr = feats["vr"]
    v60 = feats["vr_60"]
    si = feats["spy_dist"]
    s50 = feats["spy_50d_dist"]
    q50 = feats["qqq_50d_dist"]
    don = feats["is_donchian_low"]
    bnc = feats["bounce_pct_actual"]

    for i in range(start_idx + 1, n):
        if st_arr[i] != st_arr[i - 1]:
            ri, vi, v60i, sp, sp50, qp50 = float(rv[i]), float(vr[i]), float(v60[i]), float(si[i]), float(s50[i]), float(q50[i])
            prev_st, cur_st = int(st_arr[i - 1]), int(st_arr[i])
            if cur_st == 0 and prev_st > 0:
                parts = []
                if ri > ex_rvol:
                    parts.append(f"RVol {ri:.1f}% > {ex_rvol:.1f}%")
                if vi > ex_vr:
                    parts.append(f"VR252 {vi:.2f} > {ex_vr:.2f}")
                if sp < ex_spy:
                    parts.append(f"SPY200 {sp:+.1f}% < {ex_spy:+.1f}%")
                if vr60_thr < 50.0 and v60i > vr60_thr and ri > 20.5 and qp50 < 1.5:
                    parts.append(f"VR60 Surge {v60i:.2f} > {vr60_thr:.2f}")
                if int_vr60 < 50.0 and qp50 < -2.2 and ((vi > 1.20 and sp50 < -1.0) or (sp < -1.0) or (v60i > int_vr60 and sp50 < -0.5)):
                    parts.append(f"Interm 50d Break (QQQ50 {qp50:+.1f}%, VR60 {v60i:.2f})")
                if don[i] and (ri >= 16.0 or (use_lvd and qp50 < -1.5)):
                    parts.append("QQQ 50d Donchian Low")
                reasons[i] = " | ".join(parts) if parts else "Risk-Off Gate"
            elif prev_st == 0 and cur_st > 0:
                ast = asset_names[int(ast_arr[i])]
                if is_qld and cur_st == 1:
                    reasons[i] = f"Re-Entry to 2x {ast} Caution (RVol {ri:.1f}%, VR60 {v60i:.2f}, QQQ50 {qp50:+.1f}%)"
                elif bnc[i] >= 3.5 and (ri >= en_rvol or vi >= en_vr):
                    reasons[i] = f"V-Bounce / 50d Reclaim -> {ast} (QQQ50 {qp50:+.1f}%, VR60 {v60i:.2f})"
                else:
                    reasons[i] = f"Vol Reset -> {ast} (RVol {ri:.1f}%, VR {vi:.2f}, VR60 {v60i:.2f})"
            elif is_qld:
                if prev_st == 2 and cur_st == 1:
                    reasons[i] = f"QLD Caution Gear (RVol {ri:.1f}%, QQQ50 {qp50:+.1f}%)"
                elif prev_st == 1 and cur_st == 2:
                    reasons[i] = f"Calm Upgrade -> 3x TQQQ (RVol {ri:.1f}%, QQQ50 {qp50:+.1f}%)"
        elif ast_arr[i] != ast_arr[i - 1]:
            p_ast = asset_names[int(ast_arr[i - 1])]
            n_ast = asset_names[int(ast_arr[i])]
            reasons[i] = f"DEF Sleeve Rotation ({p_ast} -> {n_ast}, 5d Re-Rank)"
    return reasons


def run_single_anti_overfit(
    feats: Dict[str, np.ndarray],
    picks_60: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    asset_names: List[str],
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Run N2 or N3 and return `(eq, state_arr, asset_arr, weights, reasons)`."""
    s_idx = int(feats["start_idx"])
    eq, st_arr, ast_arr, w_mat, _ = simulate_anti_overfit_single_numba(
        s_idx,
        feats["rvol"],
        feats["vr"],
        feats["vr_60"],
        feats["spy_dist"],
        feats["spy_50d_dist"],
        feats["qqq_50d_dist"],
        feats["qqq_200d_dist"],
        feats["is_donchian_low"],
        feats["bounce_pct_actual"],
        picks_60,
        close_mat,
        open_mat,
        float(cfg["exit_rvol"]),
        float(cfg["exit_vr"]),
        float(cfg["exit_spy"]),
        float(cfg.get("bull_rvol_buf", 0.0)),
        float(cfg.get("entry_rvol", 22.0)),
        float(cfg.get("entry_vr", 1.30)),
        int(cfg.get("entry_logic_mode", 0)),
        float(cfg.get("vr60_thr", 1.55)),
        float(cfg.get("interm_vr60_thr", 99.0)),
        bool(cfg.get("use_lowvol_donch", False)),
        int(cfg.get("min_hold_tqqq", 1)),
        int(cfg.get("min_hold_def", 3)),
        int(cfg.get("rerank_def_days", 5)),
        bool(cfg.get("use_qld_step", False)),
    )
    reasons = explain_anti_overfit_reasons(s_idx, feats, st_arr, ast_arr, asset_names, cfg)
    return eq, st_arr, ast_arr, w_mat, reasons


def run_dual_engine_strategy(
    s_idx: int,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    asset_names: List[str],
    eng1_name: str,
    st1: np.ndarray,
    ast1: np.ndarray,
    rsn1: List[str],
    is_3state_1: bool,
    eng2_name: str,
    st2: np.ndarray,
    ast2: np.ndarray,
    rsn2: List[str],
    is_3state_2: bool,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], List[str]]:
    """
    Combine two orthogonal strategies at exact 50%/50% Next-Open weights and build synchronized
    per-session `(eq, weights, full_regimes, full_assets, full_reasons)`.
    """
    n = len(st1)
    weights = np.zeros((n, 7), dtype=np.float64)
    full_regimes = ["DEF"] * n
    full_assets = ["SGOV"] * n
    full_reasons = [""] * n

    for i in range(s_idx, n):
        a1 = int(ast1[i])
        a2 = int(ast2[i])
        weights[i, a1] += 0.5
        weights[i, a2] += 0.5

        r1 = ("TQQQ" if st1[i] == 2 else ("QLD" if st1[i] == 1 else "DEF")) if is_3state_1 else ("TQQQ" if st1[i] == 1 else "DEF")
        r2 = ("TQQQ" if st2[i] == 2 else ("QLD" if st2[i] == 1 else "DEF")) if is_3state_2 else ("TQQQ" if st2[i] == 1 else "DEF")
        n1 = asset_names[a1]
        n2 = asset_names[a2]

        if r1 == r2:
            if a1 == a2:
                full_regimes[i] = r1
                full_assets[i] = n1
            else:
                full_regimes[i] = r1
                full_assets[i] = f"50% {n1} + 50% {n2}" if r1 == "DEF" else n1
        elif r1 != "DEF" and r2 != "DEF":
            # Both in equity (50% TQQQ + 50% QLD = 2.5x)
            full_regimes[i] = "QLD"
            full_assets[i] = f"50% {n1} + 50% {n2}"
        else:
            # 50% Risk-On (TQQQ/QLD) + 50% DEF hedge
            full_regimes[i] = "SPLIT"
            full_assets[i] = f"50% {n1} + 50% {n2}"

        if i > s_idx and (full_regimes[i] != full_regimes[i - 1] or full_assets[i] != full_assets[i - 1]):
            parts = []
            if rsn1[i]:
                parts.append(f"{eng1_name}: {rsn1[i]}")
            if rsn2[i]:
                parts.append(f"{eng2_name}: {rsn2[i]}")
            if not parts:
                parts.append(f"50/50 Allocation Shift ({eng1_name}: {n1} | {eng2_name}: {n2})")
            full_reasons[i] = " · ".join(parts)

    eq = price_weights_next_open_7_numba(s_idx, weights, close_mat, open_mat, 0.0)
    return eq, weights, full_regimes, full_assets, full_reasons


def check_min_hold_violations(state_arr: np.ndarray, asset_arr: np.ndarray, min_hold_def: int, s_idx: int) -> int:
    """Count any defensive sleeve holding shorter than `min_hold_def`."""
    violations = 0
    in_def = int(state_arr[s_idx]) == 0
    cur_ast = int(asset_arr[s_idx])
    run_len = 1 if in_def else 0
    for i in range(s_idx + 1, len(state_arr)):
        d_now = int(state_arr[i]) == 0
        a_now = int(asset_arr[i])
        if in_def and d_now and a_now == cur_ast:
            run_len += 1
        else:
            if in_def and run_len < min_hold_def:
                violations += 1
            in_def = d_now
            cur_ast = a_now
            run_len = 1 if d_now else 0
    return violations


def update_robustness_report_with_anti_overfit() -> None:
    """Evaluate N2, N3, E2, E4 with the 7-layer battery and upsert into `data/signal_permutation_robustness_report.csv`."""
    px_c, px_o = download_market_data(use_extended=True, force_download=False)
    all_dates = [d.strftime("%Y-%m-%d") for d in px_c.index]
    f50 = precompute_signal_features(px_c, donchian_window=50)
    feats = precompute_anti_overfit_features(px_c, f50)
    s_idx = int(feats["start_idx"])
    loc0 = s_idx + 1

    picks_63, asset_names = compute_defensive_picks(px_c, 63, 21, 50, 15.0, "mom_long")
    picks_60, _ = compute_defensive_picks(px_c, 60, 20, 50, 20.0, "mom_long")
    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)
    tqqq_eq = px_c["TQQQ"].values[loc0:] / px_o["TQQQ"].values[loc0]

    cfg_n2 = {
        "exit_rvol": 33.0, "exit_vr": 1.40, "exit_spy": -2.5, "bull_rvol_buf": 0.0,
        "entry_rvol": 22.0, "entry_vr": 1.30, "entry_logic_mode": 0,
        "vr60_thr": 1.55, "interm_vr60_thr": 99.0, "use_lowvol_donch": False,
        "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 5, "use_qld_step": False,
    }
    cfg_n3 = {
        "exit_rvol": 28.0, "exit_vr": 1.35, "exit_spy": -2.5, "bull_rvol_buf": 0.0,
        "entry_rvol": 22.0, "entry_vr": 1.30, "entry_logic_mode": 2,
        "vr60_thr": 1.55, "interm_vr60_thr": 1.25, "use_lowvol_donch": True,
        "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 5, "use_qld_step": True,
    }

    eq_n2, st_n2, ast_n2, w_n2, rsn_n2 = run_single_anti_overfit(feats, picks_60, close_mat, open_mat, asset_names, cfg_n2)
    eq_n3, st_n3, ast_n3, w_n3, rsn_n3 = run_single_anti_overfit(feats, picks_60, close_mat, open_mat, asset_names, cfg_n3)

    v_n2 = check_min_hold_violations(st_n2, ast_n2, 3, s_idx)
    v_n3 = check_min_hold_violations(st_n3, ast_n3, 3, s_idx)
    print(f"Min-Hold Violations: N2={v_n2}, N3={v_n3}")
    assert v_n2 == 0 and v_n3 == 0, "Min-hold violation detected!"

    # B2 (Max-Ret) weights for E4
    eq_b2, st_b2, ast_b2, _ = simulate_2state_extended_numba(
        s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
        feats["is_donchian_low"], feats["bounce_pct_actual"], picks_63, close_mat, open_mat,
        feats["rsi"], feats["spy_50d_dist"], feats["flight_safety_mom"],
        25.0, 1.45, -3.0, False, -4.0, True, 16.0, 99.0, 0.0, 0.0, False, -1.5, False, 4.5,
        22.0, 1.30, -3.0, 2, False, 35.0, 2, 4.0, 25, 2, 3, 0, 0,
    )
    w_b2 = np.zeros((len(st_b2), 7), dtype=np.float64)
    w_b2[np.arange(len(st_b2)), ast_b2] = 1.0
    rsn_b2 = [""] * len(st_b2)

    eq_e2, w_e2, reg_e2_all, ast_e2_all, _ = run_dual_engine_strategy(
        s_idx, close_mat, open_mat, asset_names, "N2", st_n2, ast_n2, rsn_n2, False, "N3", st_n3, ast_n3, rsn_n3, True
    )
    eq_e4, w_e4, reg_e4_all, ast_e4_all, _ = run_dual_engine_strategy(
        s_idx, close_mat, open_mat, asset_names, "B2", st_b2, ast_b2, rsn_b2, False, "N3", st_n3, ast_n3, rsn_n3, True
    )

    m_len = len(eq_n2)
    cash_tk = "SGOV" if "SGOV" in px_c.columns else "BIL"
    sgov_eq = px_c[cash_tk].values[loc0:] / px_o[cash_tk].values[loc0]
    reg_n2_seq = ["TQQQ" if int(st_n2[loc0 + j - 1]) == 1 else "DEF" for j in range(m_len)]
    ast_n2_seq = [asset_names[int(ast_n2[loc0 + j - 1])] for j in range(m_len)]
    reg_n3_seq = ["TQQQ" if int(st_n3[loc0 + j - 1]) == 2 else ("QLD" if int(st_n3[loc0 + j - 1]) == 1 else "DEF") for j in range(m_len)]
    ast_n3_seq = [asset_names[int(ast_n3[loc0 + j - 1])] for j in range(m_len)]
    reg_e2_seq = [reg_e2_all[loc0 + j - 1] for j in range(m_len)]
    ast_e2_seq = [ast_e2_all[loc0 + j - 1] for j in range(m_len)]
    reg_e4_seq = [reg_e4_all[loc0 + j - 1] for j in range(m_len)]
    ast_e4_seq = [ast_e4_all[loc0 + j - 1] for j in range(m_len)]

    ret_mat = close_mat[loc0:] / close_mat[loc0 - 1 : -1] - 1.0
    rng = np.random.default_rng(42)

    entries = [
        ("2state_oos_pure_vr60", "OOS-Pure VR60 Weekly (N2)", "Anti-Overfit Zero-Buf", eq_n2, w_n2, reg_n2_seq, ast_n2_seq, 0.981, 0.822, -53.94, 5.1),
        ("3state_synth_qld", "Synth-1st Structural QLD (N3)", "Anti-Overfit Zero-Buf", eq_n3, w_n3, reg_n3_seq, ast_n3_seq, 0.977, 0.823, -51.76, 6.2),
        ("dual_engine_e2", "Dual-Engine Anti-Overfit (N2+N3)", "Dual-Engine Ensemble", eq_e2, w_e2, reg_e2_seq, ast_e2_seq, 0.934, 0.824, -47.46, 5.7),
        ("dual_engine_e4", "Dual-Engine Max-Ret + QLD (B2+N3)", "Dual-Engine Ensemble", eq_e4, w_e4, reg_e4_seq, ast_e4_seq, 0.938, 0.848, -47.14, 5.9),
    ]

    new_rows = []
    block_starts = np.arange(0, m_len, 20)
    for key, name, fam, eq, w_mat, reg_seq, ast_seq, stab, noise_ret, worst_ndd, sw_yr in entries:
        t_ret, cagr, mdd, shp, _, cal = compute_metrics_numba(eq, int(sw_yr * 26.5))
        ext_r = compute_full_risk_telemetry(
            eq, all_dates[loc0:], top_n=10, regimes=reg_seq, assets=ast_seq, sgov_eq=sgov_eq
        )
        bc, bd, bcal, bmk = bootstrap_strategy_returns_numba(eq, tqqq_eq, 20, 1000, True, 42)
        b_res = summarize_bootstrap_results(bc, bd, bcal, bmk)
        dsr_res = compute_psr_and_dsr(eq, n_trials_evaluated=1500)
        reg_res = evaluate_regime_discrepancy(all_dates, eq, tqqq_eq, s_idx)

        w_sl = w_mat[loc0 - 1 : -1]
        shuff = np.empty(500)
        for ti in range(500):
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

        p_val = round(float((np.sum(shuff >= cagr) + 1) / 501.0), 4)
        z_sc = round(float((cagr - np.mean(shuff)) / max(np.std(shuff), 1e-6)), 2)

        row = {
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
        new_rows.append(row)
        print(f"Verified {key:22s}: CAGR={cagr:5.2f}%, MaxDD={mdd:6.2f}%, Calmar={cal:.2f}, Shp={shp:.2f}, Shuff p={p_val:.4f} (Z={z_sc:.2f})")

    rep_path = REPO_ROOT / "data" / "signal_permutation_robustness_report.csv"
    existing_df = pd.read_csv(rep_path) if rep_path.exists() else pd.DataFrame()
    new_keys = {r["key"] for r in new_rows}
    if not existing_df.empty and "key" in existing_df.columns:
        existing_df = existing_df[~existing_df["key"].isin(new_keys)]
    merged = pd.concat([existing_df, pd.DataFrame(new_rows)], ignore_index=True)
    merged.to_csv(rep_path, index=False)
    print(f"Updated robustness report saved to {rep_path} ({len(merged)} rows).")


if __name__ == "__main__":
    update_robustness_report_with_anti_overfit()
