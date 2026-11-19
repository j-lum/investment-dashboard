"""
Anti-Overfitting & Model Robustness Suite (`src/overfitting_guards.py`)
========================================================================
Implements five complementary methods to test and prevent backtest overfitting:
1. Block Bootstrap & Politis-Romano Stationary Bootstrap (Return Block Rearrangement).
2. Combinatorial Purged Cross-Validation (CPCV) & Probability of Backtest Overfitting (PBO).
3. Rolling / Anchored Walk-Forward Optimization (WFO) with OOS equity stitching.
4. Parameter Neighbourhood Plateau & Signal Noise Perturbation checks.
5. Deflated Sharpe Ratio (DSR) & Probabilistic Sharpe Ratio (PSR) for multiple testing bias.
"""

import math
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

from numba import njit
import numpy as np
import pandas as pd
from scipy.stats import norm

from src.tqqq_def_2step_backtest import (
    ANNUALIZE,
    compute_metrics_numba,
    simulate_2state_numba,
    simulate_2state_extended_numba,
)


# ---------------------------------------------------------------------------
# 1. Block Bootstrap & Stationary Bootstrap Indices & Return Resampling
# ---------------------------------------------------------------------------
@njit(cache=True)
def moving_block_bootstrap_indices_numba(
    n: int, block_len: int, n_paths: int, seed: int = 42
) -> np.ndarray:
    """Generate n_paths synthetic chronological sequences via Circular Moving Block Bootstrap."""
    np.random.seed(seed)
    out = np.empty((n_paths, n), dtype=np.int32)
    n_blocks = (n + block_len - 1) // block_len

    for p in range(n_paths):
        idx = 0
        for _ in range(n_blocks):
            start = np.random.randint(0, n)
            for b in range(block_len):
                if idx < n:
                    out[p, idx] = (start + b) % n
                    idx += 1
                else:
                    break
    return out


@njit(cache=True)
def stationary_bootstrap_indices_numba(
    n: int, mean_block_len: float, n_paths: int, seed: int = 42
) -> np.ndarray:
    """Politis & Romano (1994) Stationary Bootstrap with geometric block lengths."""
    np.random.seed(seed)
    out = np.empty((n_paths, n), dtype=np.int32)
    p_geom = 1.0 / mean_block_len

    for p in range(n_paths):
        curr = np.random.randint(0, n)
        for t in range(n):
            out[p, t] = curr
            if np.random.random() < p_geom:
                curr = np.random.randint(0, n)
            else:
                curr = (curr + 1) % n
    return out


@njit(cache=True)
def bootstrap_strategy_returns_numba(
    eq: np.ndarray,
    bmk_eq: np.ndarray,
    block_len: int = 20,
    n_paths: int = 1000,
    stationary: bool = True,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Rearrange contiguous blocks of realized daily strategy returns and benchmark returns.
    Returns:
      - boot_cagrs: (n_paths,)
      - boot_max_dds: (n_paths,)
      - boot_calmars: (n_paths,)
      - boot_bmk_cagrs: (n_paths,)
    """
    m = len(eq)
    n = m - 1
    if n <= 1:
        empty = np.zeros(n_paths, dtype=np.float64)
        return empty, empty, empty, empty

    strat_rets = np.empty(n, dtype=np.float64)
    bmk_rets = np.empty(n, dtype=np.float64)
    for i in range(n):
        strat_rets[i] = eq[i + 1] / eq[i] - 1.0
        bmk_rets[i] = bmk_eq[i + 1] / bmk_eq[i] - 1.0

    if stationary:
        indices = stationary_bootstrap_indices_numba(n, float(block_len), n_paths, seed)
    else:
        indices = moving_block_bootstrap_indices_numba(n, block_len, n_paths, seed)

    boot_cagrs = np.empty(n_paths, dtype=np.float64)
    boot_max_dds = np.empty(n_paths, dtype=np.float64)
    boot_calmars = np.empty(n_paths, dtype=np.float64)
    boot_bmk_cagrs = np.empty(n_paths, dtype=np.float64)

    ann_factor = 252.0 / n

    for p in range(n_paths):
        cum_eq = 1.0
        peak = 1.0
        mdd = 0.0

        cum_bmk = 1.0
        for t in range(n):
            k = indices[p, t]
            cum_eq *= 1.0 + strat_rets[k]
            cum_bmk *= 1.0 + bmk_rets[k]

            if cum_eq > peak:
                peak = cum_eq
            dd = (cum_eq / peak - 1.0) * 100.0
            if dd < mdd:
                mdd = dd

        cagr = (cum_eq ** ann_factor - 1.0) * 100.0 if cum_eq > 0.0 else -99.9
        bmk_cagr = (cum_bmk ** ann_factor - 1.0) * 100.0 if cum_bmk > 0.0 else -99.9

        boot_cagrs[p] = cagr
        boot_max_dds[p] = mdd
        boot_calmars[p] = cagr / abs(mdd) if mdd < -1e-6 else 0.0
        boot_bmk_cagrs[p] = bmk_cagr

    return boot_cagrs, boot_max_dds, boot_calmars, boot_bmk_cagrs


def summarize_bootstrap_results(
    boot_cagrs: np.ndarray,
    boot_max_dds: np.ndarray,
    boot_calmars: np.ndarray,
    boot_bmk_cagrs: np.ndarray,
) -> Dict[str, float]:
    """Compute summary percentiles and win rate vs benchmark from bootstrap paths."""
    win_mask = boot_cagrs > boot_bmk_cagrs
    return {
        "boot_cagr_p5": round(float(np.percentile(boot_cagrs, 5)), 2),
        "boot_cagr_p50": round(float(np.percentile(boot_cagrs, 50)), 2),
        "boot_cagr_p95": round(float(np.percentile(boot_cagrs, 95)), 2),
        "boot_max_dd_p50": round(float(np.percentile(boot_max_dds, 50)), 2),
        "boot_max_dd_p95_worst": round(float(np.percentile(boot_max_dds, 5)), 2),
        "boot_calmar_p50": round(float(np.percentile(boot_calmars, 50)), 2),
        "boot_win_rate_vs_bmk_%": round(float(np.mean(win_mask) * 100.0), 2),
        "boot_tail_risk_flag": bool(np.percentile(boot_max_dds, 5) < -42.0),
    }


# ---------------------------------------------------------------------------
# 2. Parameter Plateau & Neighbourhood Stability
# ---------------------------------------------------------------------------
def evaluate_parameter_stability(
    feats: Dict[str, np.ndarray],
    def_picks: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    params: Dict[str, Any],
) -> Dict[str, float]:
    """
    Evaluates a local grid stencil around the candidate parameter set
    (delta on exit_rvol, exit_vr, exit_spy, entry_rvol, entry_vr, entry_spy, execution_mode)
    to detect parameter cliffs vs stable plateaus.
    """
    s_idx = int(feats["start_idx"])
    base_calmar = 0.0

    deltas = [
        {"desc": "center", "dx_rv": 0.0, "dx_vr": 0.0, "dx_sp": 0.0, "dn_rv": 0.0, "dn_vr": 0.0, "dn_sp": 0.0, "exec": 0},
        {"desc": "ex_rv_up", "dx_rv": 2.0, "dx_vr": 0.0, "dx_sp": 0.0, "dn_rv": 0.0, "dn_vr": 0.0, "dn_sp": 0.0, "exec": 0},
        {"desc": "ex_rv_dn", "dx_rv": -2.0, "dx_vr": 0.0, "dx_sp": 0.0, "dn_rv": 0.0, "dn_vr": 0.0, "dn_sp": 0.0, "exec": 0},
        {"desc": "ex_vr_up", "dx_rv": 0.0, "dx_vr": 0.05, "dx_sp": 0.0, "dn_rv": 0.0, "dn_vr": 0.0, "dn_sp": 0.0, "exec": 0},
        {"desc": "ex_vr_dn", "dx_rv": 0.0, "dx_vr": -0.05, "dx_sp": 0.0, "dn_rv": 0.0, "dn_vr": 0.0, "dn_sp": 0.0, "exec": 0},
        {"desc": "en_rv_up", "dx_rv": 0.0, "dx_vr": 0.0, "dx_sp": 0.0, "dn_rv": 2.0, "dn_vr": 0.0, "dn_sp": 0.0, "exec": 0},
        {"desc": "en_rv_dn", "dx_rv": 0.0, "dx_vr": 0.0, "dx_sp": 0.0, "dn_rv": -2.0, "dn_vr": 0.0, "dn_sp": 0.0, "exec": 0},
        {"desc": "en_sp_dn", "dx_rv": 0.0, "dx_vr": 0.0, "dx_sp": 0.0, "dn_rv": 0.0, "dn_vr": 0.0, "dn_sp": -0.5, "exec": 0},
        {"desc": "exec_close", "dx_rv": 0.0, "dx_vr": 0.0, "dx_sp": 0.0, "dn_rv": 0.0, "dn_vr": 0.0, "dn_sp": 0.0, "exec": 1},
    ]

    calmars = []
    cagrs = []
    mdds = []

    for d in deltas:
        ex_rv = float(params["exit_rvol"]) + d["dx_rv"]
        ex_vr = float(params["exit_vr"]) + d["dx_vr"]
        ex_sp = float(params["exit_spy"]) + d["dx_sp"]
        en_rv = min(ex_rv - 1.0, float(params["entry_rvol"]) + d["dn_rv"])
        en_vr = min(ex_vr - 0.05, float(params["entry_vr"]) + d["dn_vr"])
        en_sp = float(params["entry_spy"]) + d["dn_sp"]

        eq, _, _, ntr = simulate_2state_numba(
            s_idx,
            feats["rvol"],
            feats["vr"],
            feats["spy_dist"],
            feats["credit_chg"],
            feats["is_donchian_low"],
            feats["bounce_pct_actual"],
            def_picks,
            close_mat,
            open_mat,
            ex_rv,
            ex_vr,
            ex_sp,
            bool(params.get("use_credit_exit", params.get("use_credit", False))),
            float(params.get("exit_credit", -4.0)),
            bool(params.get("use_donchian_exit", params.get("use_donchian", True))),
            float(params.get("donchian_rvol_ge", 16.0)),
            float(params.get("bull_spy_thr", 99.0)),
            float(params.get("bull_rvol_buf", 0.0)),
            float(params.get("bull_vr_buf", 0.0)),
            en_rv,
            en_vr,
            en_sp,
            int(params.get("entry_logic_mode", params.get("entry_mode", 2))),
            int(params.get("donchian_rec_mode", 2)),
            float(params.get("recovery_bounce_pct", params.get("bounce_pct", 4.0))),
            int(params.get("recovery_timeout_days", params.get("timeout_days", 25))),
            int(params.get("min_hold_tqqq", 2)),
            int(params.get("min_hold_def", 3)),
            int(params.get("rerank_def_days", 0)),
            int(d["exec"]),
        )
        t_ret, cagr, mdd, shp, srt, cal = compute_metrics_numba(eq, ntr)
        if d["desc"] == "center":
            base_calmar = cal
        calmars.append(cal)
        cagrs.append(cagr)
        mdds.append(mdd)

    mean_neighbour_calmar = float(np.mean(calmars[1:]))
    min_neighbour_calmar = float(np.min(calmars[1:]))
    stability_ratio = (
        mean_neighbour_calmar / max(base_calmar, 1e-6) if base_calmar > 0 else 0.0
    )
    is_cliff = stability_ratio < 0.70 or (min_neighbour_calmar < 0.50 * base_calmar)

    return {
        "stability_ratio": round(stability_ratio, 3),
        "mean_neighbour_calmar": round(mean_neighbour_calmar, 2),
        "min_neighbour_calmar": round(min_neighbour_calmar, 2),
        "worst_neighbour_mdd": round(float(np.min(mdds)), 2),
        "worst_neighbour_cagr": round(float(np.min(cagrs)), 2),
        "param_cliff_flag": is_cliff,
    }


# ---------------------------------------------------------------------------
# 3. Combinatorial Purged Cross-Validation (CPCV) & PBO
# ---------------------------------------------------------------------------
def run_cpcv_and_pbo(
    feats: Dict[str, np.ndarray],
    def_picks: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    candidate_configs: List[Dict[str, Any]],
    n_blocks: int = 6,
    purge_days: int = 5,
) -> Dict[str, Any]:
    """
    Bailey & Lopez de Prado (2014) Combinatorial Purged Cross-Validation:
    Splits the evaluation timeline into n_blocks contiguous blocks.
    Forms all C(n_blocks, n_blocks//2) combinations. For each combination,
    picks the best in-sample strategy and measures its out-of-sample rank.
    """
    s_idx = int(feats["start_idx"])
    n_total = len(feats["rvol"])
    eval_len = n_total - (s_idx + 1)
    if eval_len < n_blocks * 50 or len(candidate_configs) < 2:
        return {"pbo": 0.0, "oos_rank_median": 0.5, "degradation_ratio": 1.0}

    block_size = eval_len // n_blocks
    blocks = []
    for b in range(n_blocks):
        b_start = s_idx + 1 + b * block_size
        b_end = s_idx + 1 + (b + 1) * block_size if b < n_blocks - 1 else n_total
        eff_start = b_start + (purge_days if b > 0 else 0)
        blocks.append((eff_start, b_end))

    k_strats = len(candidate_configs)
    perf_matrix = np.zeros((k_strats, n_blocks), dtype=np.float64)

    for i, cfg in enumerate(candidate_configs):
        eq, _, _, _ = simulate_2state_numba(
            s_idx,
            feats["rvol"],
            feats["vr"],
            feats["spy_dist"],
            feats["credit_chg"],
            feats["is_donchian_low"],
            feats["bounce_pct_actual"],
            def_picks,
            close_mat,
            open_mat,
            float(cfg["exit_rvol"]),
            float(cfg["exit_vr"]),
            float(cfg["exit_spy"]),
            bool(cfg.get("use_credit_exit", cfg.get("use_credit", False))),
            float(cfg.get("exit_credit", -4.0)),
            bool(cfg.get("use_donchian_exit", cfg.get("use_donchian", True))),
            float(cfg.get("donchian_rvol_ge", 16.0)),
            float(cfg.get("bull_spy_thr", 99.0)),
            float(cfg.get("bull_rvol_buf", 0.0)),
            float(cfg.get("bull_vr_buf", 0.0)),
            float(cfg["entry_rvol"]),
            float(cfg["entry_vr"]),
            float(cfg["entry_spy"]),
            int(cfg.get("entry_logic_mode", cfg.get("entry_mode", 2))),
            int(cfg.get("donchian_rec_mode", 2)),
            float(cfg.get("recovery_bounce_pct", cfg.get("bounce_pct", 4.0))),
            int(cfg.get("recovery_timeout_days", cfg.get("timeout_days", 25))),
            int(cfg.get("min_hold_tqqq", 2)),
            int(cfg.get("min_hold_def", 3)),
            int(cfg.get("rerank_def_days", 0)),
            0,
        )
        for b in range(n_blocks):
            e_s, e_e = blocks[b]
            rel_s = e_s - (s_idx + 1)
            rel_e = e_e - (s_idx + 1)
            sub_eq = eq[rel_s:rel_e]
            if len(sub_eq) > 1:
                ret = sub_eq[-1] / sub_eq[0] - 1.0
                perf_matrix[i, b] = ret

    r = n_blocks // 2
    comb_list = list(combinations(range(n_blocks), r))
    logits = []
    ranks = []
    is_returns = []
    oos_returns = []

    for train_indices in comb_list:
        test_indices = [idx for idx in range(n_blocks) if idx not in train_indices]
        is_perf = perf_matrix[:, train_indices].mean(axis=1)
        oos_perf = perf_matrix[:, test_indices].mean(axis=1)

        best_is_idx = int(np.argmax(is_perf))
        oos_rank = float(np.sum(oos_perf < oos_perf[best_is_idx])) / (k_strats - 1.0)
        ranks.append(oos_rank)
        is_returns.append(is_perf[best_is_idx])
        oos_returns.append(oos_perf[best_is_idx])

        w = max(1e-4, min(1.0 - 1e-4, oos_rank))
        logits.append(math.log(w / (1.0 - w)))

    pbo = float(np.mean(np.array(logits) < 0.0))
    med_rank = float(np.median(ranks))
    is_mean = float(np.mean(is_returns))
    oos_mean = float(np.mean(oos_returns))
    degradation = oos_mean / max(is_mean, 1e-6)

    return {
        "pbo": round(pbo, 3),
        "oos_rank_median": round(med_rank, 3),
        "is_mean_return": round(is_mean * 100.0, 2),
        "oos_mean_return": round(oos_mean * 100.0, 2),
        "degradation_ratio": round(degradation, 3),
        "n_partitions_tested": len(comb_list),
    }


# ---------------------------------------------------------------------------
# 4. Walk-Forward Optimization (WFO) & Out-of-Sample Stitching
# ---------------------------------------------------------------------------
def run_walk_forward_validation(
    px_c: pd.DataFrame,
    px_o: pd.DataFrame,
    feats: Dict[str, np.ndarray],
    def_picks: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    candidate_configs: List[Dict[str, Any]],
    train_years: int = 3,
    test_years: int = 1,
    anchored: bool = True,
) -> Dict[str, Any]:
    """
    Simulates live multi-year deployment:
    Optimizes candidate parameters on Train fold, tests strictly out-of-sample
    on the subsequent Test fold, and chains OOS equity curves together.
    """
    dates = px_c.index
    s_idx = int(feats["start_idx"])
    eval_dates = dates[s_idx + 1 :]
    years = (eval_dates[-1] - eval_dates[0]).days / 365.25

    if years < (train_years + test_years) or len(candidate_configs) == 0:
        return {
            "wfe_cagr_ratio": 1.0,
            "mean_is_cagr_%": 0.0,
            "stitched_oos_cagr_%": 0.0,
            "stitched_oos_total_ret_%": 0.0,
            "n_folds": 0,
            "folds": [],
        }

    folds = []
    cur_year = eval_dates[0].year + train_years
    end_year = eval_dates[-1].year

    oos_daily_rets = []
    is_cagrs = []
    oos_cagrs = []

    while cur_year <= end_year:
        train_start = eval_dates[0] if anchored else eval_dates[0] + pd.DateOffset(years=cur_year - train_years - eval_dates[0].year)
        train_end = pd.Timestamp(f"{cur_year}-01-01")
        test_end = pd.Timestamp(f"{min(cur_year + test_years, end_year + 1)}-01-01")

        train_mask = (eval_dates >= train_start) & (eval_dates < train_end)
        test_mask = (eval_dates >= train_end) & (eval_dates < test_end)

        if not np.any(train_mask) or not np.any(test_mask):
            cur_year += test_years
            continue

        train_indices = np.where(train_mask)[0]
        test_indices = np.where(test_mask)[0]

        best_cfg = candidate_configs[0]
        best_score = -1e9
        best_is_cagr = 0.0

        for cfg in candidate_configs:
            eq, _, _, ntr = simulate_2state_numba(
                s_idx,
                feats["rvol"],
                feats["vr"],
                feats["spy_dist"],
                feats["credit_chg"],
                feats["is_donchian_low"],
                feats["bounce_pct_actual"],
                def_picks,
                close_mat,
                open_mat,
                float(cfg["exit_rvol"]),
                float(cfg["exit_vr"]),
                float(cfg["exit_spy"]),
                bool(cfg.get("use_credit_exit", cfg.get("use_credit", False))),
                float(cfg.get("exit_credit", -4.0)),
                bool(cfg.get("use_donchian_exit", cfg.get("use_donchian", True))),
                float(cfg.get("donchian_rvol_ge", 16.0)),
                float(cfg.get("bull_spy_thr", 99.0)),
                float(cfg.get("bull_rvol_buf", 0.0)),
                float(cfg.get("bull_vr_buf", 0.0)),
                float(cfg["entry_rvol"]),
                float(cfg["entry_vr"]),
                float(cfg["entry_spy"]),
                int(cfg.get("entry_logic_mode", cfg.get("entry_mode", 2))),
                int(cfg.get("donchian_rec_mode", 2)),
                float(cfg.get("recovery_bounce_pct", cfg.get("bounce_pct", 4.0))),
                int(cfg.get("recovery_timeout_days", cfg.get("timeout_days", 25))),
                int(cfg.get("min_hold_tqqq", 2)),
                int(cfg.get("min_hold_def", 3)),
                int(cfg.get("rerank_def_days", 0)),
                0,
            )
            sub_eq_train = eq[train_indices]
            if len(sub_eq_train) > 1:
                t_ret, cagr, mdd, shp, srt, cal = compute_metrics_numba(sub_eq_train, ntr)
                score = cagr + 50.0 * cal
                if score > best_score:
                    best_score = score
                    best_cfg = cfg
                    best_is_cagr = cagr

        eq_win, _, _, ntr_win = simulate_2state_numba(
            s_idx,
            feats["rvol"],
            feats["vr"],
            feats["spy_dist"],
            feats["credit_chg"],
            feats["is_donchian_low"],
            feats["bounce_pct_actual"],
            def_picks,
            close_mat,
            open_mat,
            float(best_cfg["exit_rvol"]),
            float(best_cfg["exit_vr"]),
            float(best_cfg["exit_spy"]),
            bool(best_cfg.get("use_credit_exit", best_cfg.get("use_credit", False))),
            float(best_cfg.get("exit_credit", -4.0)),
            bool(best_cfg.get("use_donchian_exit", best_cfg.get("use_donchian", True))),
            float(best_cfg.get("donchian_rvol_ge", 16.0)),
            float(best_cfg.get("bull_spy_thr", 99.0)),
            float(best_cfg.get("bull_rvol_buf", 0.0)),
            float(best_cfg.get("bull_vr_buf", 0.0)),
            float(best_cfg["entry_rvol"]),
            float(best_cfg["entry_vr"]),
            float(best_cfg["entry_spy"]),
            int(best_cfg.get("entry_logic_mode", best_cfg.get("entry_mode", 2))),
            int(best_cfg.get("donchian_rec_mode", 2)),
            float(best_cfg.get("recovery_bounce_pct", best_cfg.get("bounce_pct", 4.0))),
            int(best_cfg.get("recovery_timeout_days", best_cfg.get("timeout_days", 25))),
            int(best_cfg.get("min_hold_tqqq", 2)),
            int(best_cfg.get("min_hold_def", 3)),
            int(best_cfg.get("rerank_def_days", 0)),
            0,
        )
        sub_eq_test = eq_win[test_indices]
        test_ret = sub_eq_test[-1] / sub_eq_test[0] - 1.0
        test_cagr = ((sub_eq_test[-1] / sub_eq_test[0]) ** (252.0 / len(test_indices)) - 1.0) * 100.0
        is_cagrs.append(best_is_cagr)
        oos_cagrs.append(test_cagr)

        for d in range(1, len(sub_eq_test)):
            oos_daily_rets.append(sub_eq_test[d] / sub_eq_test[d - 1] - 1.0)

        folds.append({
            "train_window": f"{train_start.date()} -> {train_end.date()}",
            "test_window": f"{train_end.date()} -> {test_end.date()}",
            "selected_exit_rvol": best_cfg["exit_rvol"],
            "selected_entry_rvol": best_cfg["entry_rvol"],
            "is_cagr_%": round(best_is_cagr, 2),
            "oos_cagr_%": round(test_cagr, 2),
            "oos_total_ret_%": round(test_ret * 100.0, 2),
        })
        cur_year += test_years

    if len(oos_daily_rets) > 0:
        stitched_eq = np.cumprod(1.0 + np.array(oos_daily_rets))
        total_oos_ret = (stitched_eq[-1] - 1.0) * 100.0
        oos_cagr_stitched = (stitched_eq[-1] ** (252.0 / len(oos_daily_rets)) - 1.0) * 100.0
        wfe_cagr = oos_cagr_stitched / max(float(np.mean(is_cagrs)), 1e-6)
    else:
        oos_cagr_stitched = 0.0
        total_oos_ret = 0.0
        wfe_cagr = 1.0

    return {
        "wfe_cagr_ratio": round(float(wfe_cagr), 3),
        "mean_is_cagr_%": round(float(np.mean(is_cagrs)), 2) if is_cagrs else 0.0,
        "stitched_oos_cagr_%": round(float(oos_cagr_stitched), 2),
        "stitched_oos_total_ret_%": round(float(total_oos_ret), 2),
        "n_folds": len(folds),
        "folds": folds,
    }


# ---------------------------------------------------------------------------
# 5. Deflated Sharpe Ratio (DSR) & Probabilistic Sharpe Ratio (PSR)
# ---------------------------------------------------------------------------
def compute_psr_and_dsr(
    eq: np.ndarray,
    n_trials_evaluated: int = 1500,
    trial_sharpe_std: float = 0.50,
    benchmark_sr: float = 0.0,
) -> Dict[str, float]:
    """
    Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) & Probabilistic Sharpe Ratio (PSR):
    Adjusts observed Sharpe ratio for skewness, kurtosis, sample length,
    and multiple-testing selection bias across K independent trials.
    """
    m = len(eq)
    if m <= 10:
        return {"sharpe": 0.0, "psr": 0.5, "dsr": 0.5, "sr_hurdle": 0.0}

    rets = eq[1:] / eq[:-1] - 1.0
    mean_r = float(np.mean(rets))
    std_r = float(np.std(rets))
    if std_r <= 1e-12:
        return {"sharpe": 0.0, "psr": 0.5, "dsr": 0.5, "sr_hurdle": 0.0}

    sr_ann = (mean_r / std_r) * math.sqrt(ANNUALIZE)
    sr_daily = mean_r / std_r

    z = (rets - mean_r) / std_r
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))

    var_sr = (1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * (sr_daily ** 2)) / (m - 1.0)
    se_sr = math.sqrt(max(1e-12, var_sr)) * math.sqrt(ANNUALIZE)

    z_psr = (sr_ann - benchmark_sr) / se_sr
    psr = float(norm.cdf(z_psr))

    k = max(1, n_trials_evaluated)
    euler = 0.5772156649
    if k > 1:
        z_k1 = norm.ppf(1.0 - 1.0 / k)
        z_k2 = norm.ppf(1.0 - 1.0 / (k * math.e))
        sr_hurdle = float(trial_sharpe_std * ((1.0 - euler) * z_k1 + euler * z_k2))
    else:
        sr_hurdle = 0.0

    z_dsr = (sr_ann - sr_hurdle) / se_sr
    dsr = float(norm.cdf(z_dsr))

    return {
        "sharpe": round(sr_ann, 2),
        "skewness": round(skew, 3),
        "kurtosis": round(kurt, 3),
        "psr": round(psr, 4),
        "dsr": round(dsr, 4),
        "sr_hurdle": round(sr_hurdle, 2),
        "n_trials": k,
    }


# ---------------------------------------------------------------------------
# 6. Target Shuffling / Monte Carlo Permutation Test (Aronson 2006)
# ---------------------------------------------------------------------------
def target_shuffling_permutation_test(
    feats: Dict[str, np.ndarray],
    def_picks: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    params: Dict[str, Any],
    n_permutations: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Monte Carlo Permutation / Target Shuffling Test (David Aronson 2006).
    Evaluates whether strategy alpha is derived from genuine predictive signal
    vs curve-fitting random market patterns.
    Shuffles return blocks across time, re-runs simulation, and derives
    empirical p-value: P(Null Sharpe >= Actual Sharpe).
    """
    np.random.seed(seed)
    s_idx = int(feats["start_idx"])
    n = len(feats["rvol"])

    is_ext = ("use_rsi_entry" in params) or ("use_spy50_exit" in params) or ("use_flight_safety_exit" in params)
    if is_ext and "rsi" in feats:
        eq_real, _, ast_real, ntr_real = simulate_2state_extended_numba(
            s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
            feats["is_donchian_low"], feats["bounce_pct_actual"], def_picks, close_mat, open_mat,
            feats.get("rsi", np.zeros(n)), feats.get("spy_50d_dist", np.zeros(n)), feats.get("flight_safety_mom", np.zeros(n)),
            float(params["exit_rvol"]), float(params["exit_vr"]), float(params["exit_spy"]),
            bool(params.get("use_credit_exit", False)), float(params.get("exit_credit", -4.0)),
            bool(params.get("use_donchian_exit", True)), float(params.get("donchian_rvol_ge", 16.0)),
            float(params.get("bull_spy_thr", 99.0)), float(params.get("bull_rvol_buf", 0.0)), float(params.get("bull_vr_buf", 0.0)),
            bool(params.get("use_spy50_exit", False)), float(params.get("exit_spy50", -1.5)),
            bool(params.get("use_flight_safety_exit", False)), float(params.get("exit_flight_safety", 5.0)),
            float(params["entry_rvol"]), float(params["entry_vr"]), float(params["entry_spy"]),
            int(params.get("entry_logic_mode", 2)), bool(params.get("use_rsi_entry", False)), float(params.get("entry_rsi_min", 35.0)),
            int(params.get("donchian_rec_mode", 2)), float(params.get("recovery_bounce_pct", 4.0)), int(params.get("recovery_timeout_days", 25)),
            int(params.get("min_hold_tqqq", 2)), int(params.get("min_hold_def", 3)), int(params.get("rerank_def_days", 0)), 0
        )
    else:
        eq_real, _, ast_real, ntr_real = simulate_2state_numba(
            s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
            feats["is_donchian_low"], feats["bounce_pct_actual"], def_picks, close_mat, open_mat,
            float(params["exit_rvol"]), float(params["exit_vr"]), float(params["exit_spy"]),
            bool(params.get("use_credit_exit", False)), float(params.get("exit_credit", -4.0)),
            bool(params.get("use_donchian_exit", True)), float(params.get("donchian_rvol_ge", 16.0)),
            float(params.get("bull_spy_thr", 99.0)), float(params.get("bull_rvol_buf", 0.0)), float(params.get("bull_vr_buf", 0.0)),
            float(params["entry_rvol"]), float(params["entry_vr"]), float(params["entry_spy"]),
            int(params.get("entry_logic_mode", 2)), int(params.get("donchian_rec_mode", 2)),
            float(params.get("recovery_bounce_pct", 4.0)), int(params.get("recovery_timeout_days", 25)),
            int(params.get("min_hold_tqqq", 2)), int(params.get("min_hold_def", 3)), int(params.get("rerank_def_days", 0)), 0
        )

    _, real_cagr, real_mdd, real_sharpe, _, real_calmar = compute_metrics_numba(eq_real, ntr_real)

    # Precompute daily close-to-close return matrix for each asset column over the evaluation sample
    loc0 = s_idx + 1
    m = len(eq_real)
    asset_daily_rets = (close_mat[loc0 + 1 : n] / close_mat[loc0 : n - 1]) - 1.0  # shape (m - 1, n_assets)
    held_assets = ast_real[loc0 : n - 1]  # asset index held during each session t in loc0+1..n-1

    null_sharpes = np.empty(n_permutations, dtype=np.float64)
    null_cagrs = np.empty(n_permutations, dtype=np.float64)

    block_size = 20
    n_len = len(held_assets)
    n_blocks = (n_len + block_size - 1) // block_size
    ann_factor = 252.0 / max(1, n_len)
    time_idx = np.arange(n_len)

    for p in range(n_permutations):
        perm_blocks = np.random.permutation(n_blocks)
        shuff_ast = np.empty(n_len, dtype=np.int32)
        pos = 0
        for b in perm_blocks:
            b_s = b * block_size
            b_e = min(n_len, (b + 1) * block_size)
            seg_len = b_e - b_s
            if pos + seg_len > n_len:
                seg_len = n_len - pos
            shuff_ast[pos : pos + seg_len] = held_assets[b_s : b_s + seg_len]
            pos += seg_len
            if pos >= n_len:
                break

        shuffled_arr = asset_daily_rets[time_idx, shuff_ast]
        mean_shuff = float(np.mean(shuffled_arr))
        std_shuff = float(np.std(shuffled_arr))
        null_sharpes[p] = (mean_shuff / max(1e-12, std_shuff)) * math.sqrt(ANNUALIZE)
        cum_end = float(np.prod(1.0 + shuffled_arr))
        null_cagrs[p] = (cum_end ** ann_factor - 1.0) * 100.0 if cum_end > 0 else -99.9

    p_val_sharpe = float(np.sum(null_sharpes >= real_sharpe) + 1.0) / (n_permutations + 1.0)
    p_val_cagr = float(np.sum(null_cagrs >= real_cagr) + 1.0) / (n_permutations + 1.0)
    mean_null_sharpe = float(np.mean(null_sharpes))
    std_null_sharpe = float(np.std(null_sharpes))
    z_score = (real_sharpe - mean_null_sharpe) / max(1e-6, std_null_sharpe)

    is_significant = (p_val_sharpe < 0.05) and (z_score > 1.96)

    return {
        "p_value_sharpe": round(p_val_sharpe, 4),
        "p_value_cagr": round(p_val_cagr, 4),
        "z_score": round(z_score, 2),
        "mean_null_sharpe": round(mean_null_sharpe, 2),
        "real_sharpe": round(real_sharpe, 2),
        "real_cagr": round(real_cagr, 2),
        "target_shuffling_pass": is_significant,
        "n_permutations": n_permutations,
    }


# ---------------------------------------------------------------------------
# 7. Signal Noise & Execution Slippage Stress Test
# ---------------------------------------------------------------------------
def noise_injection_stress_test(
    feats: Dict[str, np.ndarray],
    def_picks: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    params: Dict[str, Any],
    signal_noise_pct: float = 0.05,
    slippage_bps: float = 10.0,
    n_runs: int = 50,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Stress-tests candidate strategy under realistic market imperfections:
    1. Signal noise: Adds Gaussian perturbation to RVol, VR, SPY distance, and RSI.
    2. Execution slippage: Deducts slippage_bps per regime transition.
    Checks whether performance gracefully degrades vs falling off a cliff.
    """
    np.random.seed(seed)
    s_idx = int(feats["start_idx"])
    n = len(feats["rvol"])

    is_ext = ("use_rsi_entry" in params) or ("use_spy50_exit" in params) or ("use_flight_safety_exit" in params)

    if is_ext and "rsi" in feats:
        base_eq, _, _, base_ntr = simulate_2state_extended_numba(
            s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
            feats["is_donchian_low"], feats["bounce_pct_actual"], def_picks, close_mat, open_mat,
            feats.get("rsi", np.zeros(n)), feats.get("spy_50d_dist", np.zeros(n)), feats.get("flight_safety_mom", np.zeros(n)),
            float(params["exit_rvol"]), float(params["exit_vr"]), float(params["exit_spy"]),
            bool(params.get("use_credit_exit", False)), float(params.get("exit_credit", -4.0)),
            bool(params.get("use_donchian_exit", True)), float(params.get("donchian_rvol_ge", 16.0)),
            float(params.get("bull_spy_thr", 99.0)), float(params.get("bull_rvol_buf", 0.0)), float(params.get("bull_vr_buf", 0.0)),
            bool(params.get("use_spy50_exit", False)), float(params.get("exit_spy50", -1.5)),
            bool(params.get("use_flight_safety_exit", False)), float(params.get("exit_flight_safety", 5.0)),
            float(params["entry_rvol"]), float(params["entry_vr"]), float(params["entry_spy"]),
            int(params.get("entry_logic_mode", 2)), bool(params.get("use_rsi_entry", False)), float(params.get("entry_rsi_min", 35.0)),
            int(params.get("donchian_rec_mode", 2)), float(params.get("recovery_bounce_pct", 4.0)), int(params.get("recovery_timeout_days", 25)),
            int(params.get("min_hold_tqqq", 2)), int(params.get("min_hold_def", 3)), int(params.get("rerank_def_days", 0)), 0
        )
    else:
        base_eq, _, _, base_ntr = simulate_2state_numba(
            s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
            feats["is_donchian_low"], feats["bounce_pct_actual"], def_picks, close_mat, open_mat,
            float(params["exit_rvol"]), float(params["exit_vr"]), float(params["exit_spy"]),
            bool(params.get("use_credit_exit", False)), float(params.get("exit_credit", -4.0)),
            bool(params.get("use_donchian_exit", True)), float(params.get("donchian_rvol_ge", 16.0)),
            float(params.get("bull_spy_thr", 99.0)), float(params.get("bull_rvol_buf", 0.0)), float(params.get("bull_vr_buf", 0.0)),
            float(params["entry_rvol"]), float(params["entry_vr"]), float(params["entry_spy"]),
            int(params.get("entry_logic_mode", 2)), int(params.get("donchian_rec_mode", 2)),
            float(params.get("recovery_bounce_pct", 4.0)), int(params.get("recovery_timeout_days", 25)),
            int(params.get("min_hold_tqqq", 2)), int(params.get("min_hold_def", 3)), int(params.get("rerank_def_days", 0)), 0
        )

    _, base_cagr, base_mdd, base_sharpe, _, base_calmar = compute_metrics_numba(base_eq, base_ntr)

    noisy_cagrs = np.empty(n_runs, dtype=np.float64)
    noisy_sharpes = np.empty(n_runs, dtype=np.float64)
    noisy_mdds = np.empty(n_runs, dtype=np.float64)
    slip_penalty = slippage_bps / 10000.0

    for run in range(n_runs):
        noise_rvol = feats["rvol"] * (1.0 + np.random.normal(0.0, signal_noise_pct, n))
        noise_vr = feats["vr"] * (1.0 + np.random.normal(0.0, signal_noise_pct, n))
        noise_spy = feats["spy_dist"] + np.random.normal(0.0, signal_noise_pct * 2.0, n)

        if is_ext and "rsi" in feats:
            noise_rsi = np.clip(feats["rsi"] + np.random.normal(0.0, signal_noise_pct * 5.0, n), 0.0, 100.0)
            eq_run, _, _, ntr_run = simulate_2state_extended_numba(
                s_idx, noise_rvol, noise_vr, noise_spy, feats["credit_chg"],
                feats["is_donchian_low"], feats["bounce_pct_actual"], def_picks, close_mat, open_mat,
                noise_rsi, feats.get("spy_50d_dist", np.zeros(n)), feats.get("flight_safety_mom", np.zeros(n)),
                float(params["exit_rvol"]), float(params["exit_vr"]), float(params["exit_spy"]),
                bool(params.get("use_credit_exit", False)), float(params.get("exit_credit", -4.0)),
                bool(params.get("use_donchian_exit", True)), float(params.get("donchian_rvol_ge", 16.0)),
                float(params.get("bull_spy_thr", 99.0)), float(params.get("bull_rvol_buf", 0.0)), float(params.get("bull_vr_buf", 0.0)),
                bool(params.get("use_spy50_exit", False)), float(params.get("exit_spy50", -1.5)),
                bool(params.get("use_flight_safety_exit", False)), float(params.get("exit_flight_safety", 5.0)),
                float(params["entry_rvol"]), float(params["entry_vr"]), float(params["entry_spy"]),
                int(params.get("entry_logic_mode", 2)), bool(params.get("use_rsi_entry", False)), float(params.get("entry_rsi_min", 35.0)),
                int(params.get("donchian_rec_mode", 2)), float(params.get("recovery_bounce_pct", 4.0)), int(params.get("recovery_timeout_days", 25)),
                int(params.get("min_hold_tqqq", 2)), int(params.get("min_hold_def", 3)), int(params.get("rerank_def_days", 0)), 0
            )
        else:
            eq_run, _, _, ntr_run = simulate_2state_numba(
                s_idx, noise_rvol, noise_vr, noise_spy, feats["credit_chg"],
                feats["is_donchian_low"], feats["bounce_pct_actual"], def_picks, close_mat, open_mat,
                float(params["exit_rvol"]), float(params["exit_vr"]), float(params["exit_spy"]),
                bool(params.get("use_credit_exit", False)), float(params.get("exit_credit", -4.0)),
                bool(params.get("use_donchian_exit", True)), float(params.get("donchian_rvol_ge", 16.0)),
                float(params.get("bull_spy_thr", 99.0)), float(params.get("bull_rvol_buf", 0.0)), float(params.get("bull_vr_buf", 0.0)),
                float(params["entry_rvol"]), float(params["entry_vr"]), float(params["entry_spy"]),
                int(params.get("entry_logic_mode", 2)), int(params.get("donchian_rec_mode", 2)),
                float(params.get("recovery_bounce_pct", 4.0)), int(params.get("recovery_timeout_days", 25)),
                int(params.get("min_hold_tqqq", 2)), int(params.get("min_hold_def", 3)), int(params.get("rerank_def_days", 0)), 0
            )

        if ntr_run > 0:
            slip_mult = (1.0 - slip_penalty) ** (ntr_run / max(1, len(eq_run)))
            eq_run = eq_run * np.cumprod(np.full(len(eq_run), slip_mult))

        _, cagr_n, mdd_n, shp_n, _, _ = compute_metrics_numba(eq_run, ntr_run)
        noisy_cagrs[run] = cagr_n
        noisy_sharpes[run] = shp_n
        noisy_mdds[run] = mdd_n

    mean_noisy_cagr = float(np.mean(noisy_cagrs))
    mean_noisy_sharpe = float(np.mean(noisy_sharpes))
    worst_noisy_cagr = float(np.min(noisy_cagrs))
    worst_noisy_mdd = float(np.min(noisy_mdds))

    retention_cagr = mean_noisy_cagr / max(1e-6, base_cagr) if base_cagr > 0 else 0.0
    retention_sharpe = mean_noisy_sharpe / max(1e-6, base_sharpe) if base_sharpe > 0 else 0.0
    is_fragile = (retention_cagr < 0.70) or (retention_sharpe < 0.65) or (worst_noisy_mdd < -70.0)

    return {
        "base_cagr": round(base_cagr, 2),
        "mean_noisy_cagr": round(mean_noisy_cagr, 2),
        "worst_noisy_cagr": round(worst_noisy_cagr, 2),
        "base_sharpe": round(base_sharpe, 2),
        "mean_noisy_sharpe": round(mean_noisy_sharpe, 2),
        "cagr_retention_ratio": round(retention_cagr, 3),
        "sharpe_retention_ratio": round(retention_sharpe, 3),
        "worst_noisy_mdd": round(worst_noisy_mdd, 2),
        "noise_fragility_flag": is_fragile,
        "n_noise_runs": n_runs,
    }


# ---------------------------------------------------------------------------
# 8. Crisis vs Secular Bull Regime Invariance & Discrepancy Index
# ---------------------------------------------------------------------------
def evaluate_regime_discrepancy(
    dates: Any,
    eq: np.ndarray,
    bmk_eq: np.ndarray,
    s_idx: int,
) -> Dict[str, Any]:
    """
    Evaluates strategy invariance across contrasting macro regimes:
    - Crisis Regimes: Dot-Com (2000-02), GFC (2007-09), COVID (2020), Bear (2022).
    - Secular Bull Regimes: 2003-07, 2010-19, 2023-26.
    Returns Sharpe, CAGR, MaxDD, and Alpha in each regime, along with Discrepancy Index.
    """
    eval_dates = [str(d)[:10] for d in dates[s_idx + 1 :]]
    n = len(eval_dates)
    if n != len(eq):
        m = min(n, len(eq))
        eval_dates = eval_dates[:m]
        eq = eq[:m]
        bmk_eq = bmk_eq[:m]
        n = m

    crisis_intervals = [
        ("2000-03-29", "2002-12-31"),  # Dot-Com Crash
        ("2007-10-01", "2009-03-31"),  # GFC
        ("2020-02-15", "2020-04-30"),  # COVID Crash
        ("2021-12-01", "2022-12-31"),  # Rate Shock Bear
    ]

    is_crisis = np.zeros(n, dtype=np.bool_)
    for i, d in enumerate(eval_dates):
        for c_start, c_end in crisis_intervals:
            if c_start <= d <= c_end:
                is_crisis[i] = True
                break

    crisis_indices = np.where(is_crisis)[0]
    bull_indices = np.where(~is_crisis)[0]

    def _calc_sub_metrics(indices: np.ndarray):
        if len(indices) < 20:
            return {"cagr": 0.0, "sharpe": 0.0, "max_dd": 0.0, "alpha": 0.0}
        sub_rets = []
        sub_bmk_rets = []
        for idx in indices:
            if idx > 0:
                sub_rets.append(eq[idx] / eq[idx - 1] - 1.0)
                sub_bmk_rets.append(bmk_eq[idx] / bmk_eq[idx - 1] - 1.0)
        sub_rets = np.array(sub_rets, dtype=np.float64)
        sub_bmk_rets = np.array(sub_bmk_rets, dtype=np.float64)

        cum_strat = float(np.prod(1.0 + sub_rets))
        cum_bmk = float(np.prod(1.0 + sub_bmk_rets))
        years = len(sub_rets) / 252.0
        cagr = (cum_strat ** (1.0 / max(0.1, years)) - 1.0) * 100.0 if cum_strat > 0 else -99.9
        bmk_cagr = (cum_bmk ** (1.0 / max(0.1, years)) - 1.0) * 100.0 if cum_bmk > 0 else -99.9

        mean_r = float(np.mean(sub_rets))
        std_r = float(np.std(sub_rets))
        sharpe = (mean_r / max(1e-12, std_r)) * math.sqrt(252.0)

        cum_path = np.cumprod(1.0 + sub_rets)
        peak = 1.0
        mdd = 0.0
        for p in cum_path:
            if p > peak:
                peak = p
            dd = (p / peak - 1.0) * 100.0
            if dd < mdd:
                mdd = dd

        return {
            "cagr": round(float(cagr), 2),
            "sharpe": round(float(sharpe), 2),
            "max_dd": round(float(mdd), 2),
            "alpha": round(float(cagr - bmk_cagr), 2),
        }

    crisis_res = _calc_sub_metrics(crisis_indices)
    bull_res = _calc_sub_metrics(bull_indices)

    max_sh = max(abs(crisis_res["sharpe"]), abs(bull_res["sharpe"]), 1e-6)
    discrepancy_ratio = abs(bull_res["sharpe"] - crisis_res["sharpe"]) / max_sh
    is_all_weather = (crisis_res["alpha"] > 0.0) and (bull_res["sharpe"] >= 0.70)

    return {
        "crisis_cagr_%": crisis_res["cagr"],
        "crisis_sharpe": crisis_res["sharpe"],
        "crisis_max_dd_%": crisis_res["max_dd"],
        "crisis_alpha_vs_tqqq_%": crisis_res["alpha"],
        "bull_cagr_%": bull_res["cagr"],
        "bull_sharpe": bull_res["sharpe"],
        "bull_max_dd_%": bull_res["max_dd"],
        "bull_alpha_vs_tqqq_%": bull_res["alpha"],
        "discrepancy_ratio": round(discrepancy_ratio, 3),
        "all_weather_flag": is_all_weather,
        "n_crisis_sessions": len(crisis_indices),
        "n_bull_sessions": len(bull_indices),
    }
