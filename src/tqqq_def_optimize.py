"""
Optimization & Library Comparison Runner for the 2-State (TQQQ <-> DEF) Strategy
with Full Anti-Overfitting & Model Robustness Validation
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import optuna
import vectorbt as vbt
from backtesting import Backtest, Strategy

from src.tqqq_def_2step_backtest import (
    ALL_TICKERS,
    ANNUALIZE,
    CASH_TICKER,
    DEFENSIVE_SLEEVE,
    RISK_ON_2X,
    RISK_ON_3X,
    SIGNAL_EQUITY,
    compute_defensive_picks,
    compute_metrics_numba,
    download_market_data,
    precompute_signal_features,
    simulate_2state_numba,
    simulate_3state_baseline_numba,
)
from src.overfitting_guards import (
    bootstrap_strategy_returns_numba,
    compute_psr_and_dsr,
    evaluate_parameter_stability,
    run_cpcv_and_pbo,
    run_walk_forward_validation,
    summarize_bootstrap_results,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def evaluate_named_presets(
    feats: dict,
    def_picks_default: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    years: float,
) -> pd.DataFrame:
    """Evaluate intuitive 2-state rule archetypes before optimization."""
    s_idx = feats["start_idx"]
    rvol = feats["rvol"]
    vr = feats["vr"]
    spy_d = feats["spy_dist"]
    cred = feats["credit_chg"]
    donch = feats["is_donchian_low"]
    bnc = feats["bounce_pct_actual"]

    rows = []

    # 1. 3-State Benchmarks
    for name, ms in [("3-State Original (1-step)", False), ("3-State Variant (multi-step)", True)]:
        eq, ntr = simulate_3state_baseline_numba(
            s_idx, rvol, vr, spy_d, cred, donch, bnc, def_picks_default, close_mat, open_mat, multi_step=ms, execution_mode=0
        )
        t_ret, cagr, mdd, shp, srt, cal = compute_metrics_numba(eq, ntr)
        rows.append({
            "Strategy": name, "States": "3 (TQQQ/QLD/DEF)",
            "Total_Return_%": t_ret, "CAGR_%": cagr, "Max_DD_%": mdd,
            "Sharpe": shp, "Sortino": srt, "Calmar": cal,
            "Transitions": ntr, "Trades_per_Yr": ntr / years,
        })

    # 2. 2-State Rule Archetypes (unoptimized baselines)
    presets = [
        ("2-State: Tight Exit (T2Q) + Tight Entry (Q2T)",
         18.0, 1.25, -3.0, False, -4.0, False, 20.0, 99.0, 0.0, 0.0, 14.0, 0.90, 3.0, 0, 1, 3.0, 20, 0),
        ("2-State: Tight Exit (T2Q) + Loose Entry (D2Q)",
         18.0, 1.25, -3.0, True, -4.0, True, 20.0, 99.0, 0.0, 0.0, 25.0, 1.10, -1.5, 0, 1, 3.0, 20, 0),
        ("2-State: Loose Exit (Q2D) + Tight Entry (Q2T)",
         36.0, 1.40, -3.0, True, -4.0, True, 20.0, 99.0, 0.0, 0.0, 14.0, 0.90, 3.0, 0, 1, 3.0, 20, 0),
        ("2-State: Loose Exit (Q2D) + Loose Entry (D2Q)",
         36.0, 1.40, -3.0, True, -4.0, True, 20.0, 99.0, 0.0, 0.0, 25.0, 1.10, -1.5, 0, 1, 3.0, 20, 0),
        ("2-State: Midpoint Thresholds (RVol 26/20, VR 1.32/1.0)",
         26.0, 1.32, -3.0, True, -4.0, True, 20.0, 99.0, 0.0, 0.0, 20.0, 1.00, 0.0, 0, 1, 3.0, 20, 0),
        ("2-State: Loose Exit + OR-Vol Entry ((RVol<24|VR<1.05)&SPY>-1.5)",
         34.0, 1.40, -3.0, True, -4.0, True, 20.0, 99.0, 0.0, 0.0, 24.0, 1.05, -1.5, 1, 1, 3.0, 20, 0),
        ("2-State: Bull-Trend Buffer + Fast V-Bounce Re-Entry",
         28.0, 1.35, -3.0, True, -4.0, True, 20.0, 3.0, 8.0, 0.10, 25.0, 1.10, -1.5, 2, 1, 3.0, 20, 0),
    ]

    for p in presets:
        (name, ex_rv, ex_vr, ex_sp, u_cr, ex_cr, u_dc, dc_rv,
         b_sp, b_rv, b_vr, en_rv, en_vr, en_sp, en_m, dc_m, b_pct, t_out, rrk) = p
        eq, _, _, ntr = simulate_2state_numba(
            s_idx, rvol, vr, spy_d, cred, donch, bnc, def_picks_default, close_mat, open_mat,
            ex_rv, ex_vr, ex_sp, u_cr, ex_cr, u_dc, dc_rv,
            b_sp, b_rv, b_vr, en_rv, en_vr, en_sp, en_m,
            dc_m, b_pct, t_out, 1, 1, rrk, 0
        )
        t_ret, cagr, mdd, shp, srt, cal = compute_metrics_numba(eq, ntr)
        rows.append({
            "Strategy": name, "States": "2 (TQQQ/DEF)",
            "Total_Return_%": t_ret, "CAGR_%": cagr, "Max_DD_%": mdd,
            "Sharpe": shp, "Sortino": srt, "Calmar": cal,
            "Transitions": ntr, "Trades_per_Yr": ntr / years,
        })

    return pd.DataFrame(rows)


def run_grid_search(
    feats: dict,
    def_picks_map: dict,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    years: float,
) -> pd.DataFrame:
    """High-speed Numba grid sweep over 2-state (TQQQ <-> DEF) rules and thresholds."""
    s_idx = feats["start_idx"]
    rvol, vr, spy_d, cred, donch, bnc = (
        feats["rvol"], feats["vr"], feats["spy_dist"],
        feats["credit_chg"], feats["is_donchian_low"], feats["bounce_pct_actual"]
    )

    exit_rvols = [20.0, 24.0, 28.0, 32.0, 36.0, 40.0]
    exit_vrs = [1.25, 1.35, 1.40, 1.50, 1.60]
    exit_spys = [-4.0, -3.0, -2.0]
    entry_rvols = [16.0, 20.0, 24.0, 27.0, 30.0]
    entry_vrs = [0.95, 1.05, 1.10, 1.18, 1.25]
    entry_spys = [-2.5, -1.5, 0.0, 1.5]
    entry_modes = [0, 1, 2]        # 0=ALL, 1=OR_VOL_AND_TREND, 2=ALL_OR_FAST_BOUNCE
    rerank_opts = [0, 5, 21]       # 0=Block hold, 5=Weekly DEF rotation, 21=Monthly DEF rotation
    def_key = "90_30_15" if "90_30_15" in def_picks_map else list(def_picks_map.keys())[0]
    def_picks = def_picks_map[def_key]

    results = []
    t0 = time.perf_counter()
    count = 0

    for ex_rv in exit_rvols:
        for ex_vr in exit_vrs:
            for ex_sp in exit_spys:
                for en_rv in entry_rvols:
                    if en_rv >= ex_rv:
                        continue
                    for en_vr in entry_vrs:
                        if en_vr >= ex_vr:
                            continue
                        for en_sp in entry_spys:
                            if en_sp < ex_sp:
                                continue
                            for en_m in entry_modes:
                                for rrk in rerank_opts:
                                    count += 1
                                    eq, _, _, ntr = simulate_2state_numba(
                                        s_idx, rvol, vr, spy_d, cred, donch, bnc, def_picks, close_mat, open_mat,
                                        ex_rv, ex_vr, ex_sp, True, -4.0, True, 20.0,
                                        99.0, 0.0, 0.0, en_rv, en_vr, en_sp, en_m,
                                        1, 3.0, 20, 1, 1, rrk, 0
                                    )
                                    t_ret, cagr, mdd, shp, srt, cal = compute_metrics_numba(eq, ntr)
                                    results.append((
                                        ex_rv, ex_vr, ex_sp, en_rv, en_vr, en_sp, en_m, rrk,
                                        t_ret, cagr, mdd, shp, srt, cal, ntr, ntr / years
                                    ))

    elapsed = time.perf_counter() - t0
    print(f"[Grid Search] Evaluated {count:,} 2-state parameter combinations in {elapsed:.2f}s ({count / max(elapsed, 1e-6):,.0f} backtests/sec)")
    cols = [
        "exit_rvol", "exit_vr", "exit_spy", "entry_rvol", "entry_vr", "entry_spy",
        "entry_mode", "rerank_def_days",
        "Total_Return_%", "CAGR_%", "Max_DD_%", "Sharpe", "Sortino", "Calmar",
        "Transitions", "Trades_per_Yr"
    ]
    return pd.DataFrame(results, columns=cols)


def run_optuna_optimization(
    feats_map: dict,
    def_picks_map: dict,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    years: float,
    n_trials: int = 1500,
    max_dd_limit: float = -35.0,
    robust_objective: bool = True,
) -> Tuple[optuna.Study, pd.DataFrame]:
    """Bayesian TPE optimization via Optuna with anti-overfitting plateau and stability rewards."""
    trial_records = []

    def objective(trial: optuna.Trial) -> float:
        donch_win = trial.suggest_categorical("donchian_window", [20, 30, 40, 50])
        feats = feats_map[donch_win]
        s_idx = feats["start_idx"]

        def_key = trial.suggest_categorical("def_sleeve_cfg", list(def_picks_map.keys()))
        def_picks = def_picks_map[def_key]

        exit_rvol = trial.suggest_float("exit_rvol", 18.0, 42.0, step=1.0)
        exit_vr = trial.suggest_float("exit_vr", 1.20, 1.65, step=0.05)
        exit_spy = trial.suggest_float("exit_spy", -5.0, -1.0, step=0.5)

        use_credit = trial.suggest_categorical("use_credit", [True, False])
        exit_credit = trial.suggest_float("exit_credit", -5.0, -2.5, step=0.5) if use_credit else -4.0

        use_donchian = trial.suggest_categorical("use_donchian", [True, False])
        donch_rvol_ge = trial.suggest_float("donch_rvol_ge", 16.0, 26.0, step=2.0) if use_donchian else 20.0

        use_bull_buf = trial.suggest_categorical("use_bull_buf", [True, False])
        bull_spy_thr = trial.suggest_float("bull_spy_thr", 2.0, 6.0, step=1.0) if use_bull_buf else 99.0
        bull_rvol_buf = trial.suggest_float("bull_rvol_buf", 0.0, 10.0, step=2.0) if use_bull_buf else 0.0
        bull_vr_buf = trial.suggest_float("bull_vr_buf", 0.0, 0.20, step=0.05) if use_bull_buf else 0.0

        entry_rvol = trial.suggest_float("entry_rvol", 14.0, min(32.0, exit_rvol - 1.0), step=1.0)
        entry_vr = trial.suggest_float("entry_vr", 0.85, min(1.35, exit_vr - 0.05), step=0.05)
        entry_spy = trial.suggest_float("entry_spy", max(-3.5, exit_spy), 3.0, step=0.5)

        entry_mode = trial.suggest_categorical("entry_mode", [0, 1, 2])
        donch_rec_mode = trial.suggest_categorical("donch_rec_mode", [0, 1, 2])
        bounce_pct = trial.suggest_float("bounce_pct", 2.0, 4.5, step=0.5)
        timeout_days = trial.suggest_int("timeout_days", 10, 25, step=5)
        min_hold_tqqq = trial.suggest_int("min_hold_tqqq", 1, 3)
        min_hold_def = trial.suggest_int("min_hold_def", 1, 5)
        rerank_def = trial.suggest_categorical("rerank_def_days", [0, 5, 10, 21])

        eq, _, _, ntr = simulate_2state_numba(
            s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
            feats["is_donchian_low"], feats["bounce_pct_actual"], def_picks, close_mat, open_mat,
            exit_rvol, exit_vr, exit_spy, use_credit, exit_credit, use_donchian, donch_rvol_ge,
            bull_spy_thr, bull_rvol_buf, bull_vr_buf, entry_rvol, entry_vr, entry_spy, entry_mode,
            donch_rec_mode, bounce_pct, timeout_days, min_hold_tqqq, min_hold_def, rerank_def, 0
        )
        t_ret, cagr, mdd, shp, srt, cal = compute_metrics_numba(eq, ntr)

        mid = len(eq) // 2
        cagr_h1 = ((eq[mid] / eq[0]) ** (252.0 / mid) - 1.0) * 100.0 if mid > 0 else 0.0
        cagr_h2 = ((eq[-1] / eq[mid]) ** (252.0 / max(1, len(eq) - 1 - mid)) - 1.0) * 100.0

        trial_records.append({
            **trial.params,
            "Total_Return_%": t_ret, "CAGR_%": cagr, "Max_DD_%": mdd,
            "Sharpe": shp, "Sortino": srt, "Calmar": cal,
            "CAGR_H1_%": cagr_h1, "CAGR_H2_%": cagr_h2,
            "Transitions": ntr, "Trades_per_Yr": ntr / years,
        })

        if mdd < max_dd_limit or ntr < 10:
            return -1e6 + t_ret

        if robust_objective:
            min_subperiod_cagr = min(cagr_h1, cagr_h2)
            if min_subperiod_cagr < 0.0:
                return -5e5 + t_ret
            return t_ret + 150.0 * cal + 50.0 * min_subperiod_cagr
        return t_ret

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    return study, pd.DataFrame(trial_records)


def evaluate_robustness_report(
    candidates_df: pd.DataFrame,
    feats_map: dict,
    def_picks_map: dict,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    tqqq_eq: np.ndarray,
    n_top: int = 10,
) -> pd.DataFrame:
    """Evaluate Block Bootstrap, Parameter Stability, DSR/PSR, and WFO on top strategies."""
    report_rows = []
    top_candidates = candidates_df.head(n_top).to_dict("records")

    for i, row in enumerate(top_candidates):
        d_win = int(row.get("donchian_window", 40))
        feats = feats_map[d_win]
        s_idx = feats["start_idx"]
        def_key = row.get("def_sleeve_cfg", "90_30_15" if "90_30_15" in def_picks_map else list(def_picks_map.keys())[0])
        def_picks = def_picks_map[def_key]

        eq, _, _, ntr = simulate_2state_numba(
            s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
            feats["is_donchian_low"], feats["bounce_pct_actual"], def_picks, close_mat, open_mat,
            float(row["exit_rvol"]), float(row["exit_vr"]), float(row["exit_spy"]),
            bool(row.get("use_credit", True)), float(row.get("exit_credit", -4.0)),
            bool(row.get("use_donchian", True)), float(row.get("donchian_rvol_ge", 20.0)),
            float(row.get("bull_spy_thr", 99.0)), float(row.get("bull_rvol_buf", 0.0)), float(row.get("bull_vr_buf", 0.0)),
            float(row["entry_rvol"]), float(row["entry_vr"]), float(row["entry_spy"]),
            int(row.get("entry_mode", 0)), int(row.get("donchian_rec_mode", 1)),
            float(row.get("bounce_pct", 3.0)), int(row.get("timeout_days", 20)),
            int(row.get("min_hold_tqqq", 1)), int(row.get("min_hold_def", 1)),
            int(row.get("rerank_def_days", 0)), 0
        )
        t_ret, cagr, mdd, shp, srt, cal = compute_metrics_numba(eq, ntr)

        boot_c, boot_d, boot_cal, boot_bmk = bootstrap_strategy_returns_numba(
            eq, tqqq_eq, block_len=20, n_paths=1000, stationary=True, seed=42
        )
        b_stats = summarize_bootstrap_results(boot_c, boot_d, boot_cal, boot_bmk)
        p_stab = evaluate_parameter_stability(feats, def_picks, close_mat, open_mat, row)
        dsr_res = compute_psr_and_dsr(eq, n_trials_evaluated=1500)

        report_rows.append({
            "Rank": i + 1,
            "Exit_RVol": row["exit_rvol"],
            "Exit_VR": row["exit_vr"],
            "Entry_RVol": row["entry_rvol"],
            "Entry_VR": row["entry_vr"],
            "Rerank_DEF": row.get("rerank_def_days", 0),
            "InSample_Return_%": round(t_ret, 2),
            "InSample_MaxDD_%": round(mdd, 2),
            "InSample_Calmar": round(cal, 2),
            "InSample_Sharpe": round(shp, 2),
            "Boot_P5_CAGR_%": b_stats["boot_cagr_p5"],
            "Boot_P50_CAGR_%": b_stats["boot_cagr_p50"],
            "Boot_P95_MaxDD_%": b_stats["boot_max_dd_p95_worst"],
            "Boot_WinRate_vs_TQQQ_%": b_stats["boot_win_rate_vs_bmk_%"],
            "Stability_Ratio": p_stab["stability_ratio"],
            "Param_Cliff_Flag": p_stab["param_cliff_flag"],
            "DSR": dsr_res["dsr"],
            "PSR": dsr_res["psr"],
        })

    return pd.DataFrame(report_rows)


def verify_with_vectorbt_and_backtesting_py(
    px_c: pd.DataFrame,
    px_o: pd.DataFrame,
    feats: dict,
    def_picks: np.ndarray,
    asset_names: list,
    best_params: dict,
) -> dict:
    """Cross-validate the top strategy using VectorBT and backtesting.py."""
    s_idx = feats["start_idx"]
    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)

    eq_numba, state_arr, asset_arr, ntr = simulate_2state_numba(
        s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
        feats["is_donchian_low"], feats["bounce_pct_actual"], def_picks, close_mat, open_mat,
        best_params["exit_rvol"], best_params["exit_vr"], best_params["exit_spy"],
        best_params.get("use_credit", True), best_params.get("exit_credit", -4.0),
        best_params.get("use_donchian", True), best_params.get("donch_rvol_ge", 20.0),
        best_params.get("bull_spy_thr", 99.0), best_params.get("bull_rvol_buf", 0.0), best_params.get("bull_vr_buf", 0.0),
        best_params["entry_rvol"], best_params["entry_vr"], best_params["entry_spy"],
        best_params.get("entry_mode", 0), best_params.get("donch_rec_mode", 1),
        best_params.get("bounce_pct", 3.0), best_params.get("timeout_days", 20),
        best_params.get("min_hold_tqqq", 1), best_params.get("min_hold_def", 1),
        best_params.get("rerank_def_days", 0), 0
    )

    idx_slice = px_c.index[s_idx + 1:]
    weights = pd.DataFrame(0.0, index=idx_slice, columns=asset_names)
    for k, dt in enumerate(idx_slice):
        held_col = asset_names[asset_arr[s_idx + k]]
        weights.loc[dt, held_col] = 1.0

    changed = weights.diff().fillna(weights.iloc[0]) != 0.0
    target_weights = weights.where(changed, np.nan)
    pf_vbt = vbt.Portfolio.from_orders(
        close=px_c[asset_names].loc[idx_slice],
        size=target_weights,
        size_type="targetpercent",
        call_seq="auto",
        group_by=True,
        cash_sharing=True,
        init_cash=10000.0,
        freq="1D",
    )
    vbt_total_ret = float(pf_vbt.total_return() * 100.0)
    vbt_sharpe = float(pf_vbt.sharpe_ratio())
    vbt_max_dd = float(pf_vbt.max_drawdown() * 100.0)

    eq_numba_c2c, _, _, _ = simulate_2state_numba(
        s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
        feats["is_donchian_low"], feats["bounce_pct_actual"], def_picks, close_mat, open_mat,
        best_params["exit_rvol"], best_params["exit_vr"], best_params["exit_spy"],
        best_params.get("use_credit", True), best_params.get("exit_credit", -4.0),
        best_params.get("use_donchian", True), best_params.get("donch_rvol_ge", 20.0),
        best_params.get("bull_spy_thr", 99.0), best_params.get("bull_rvol_buf", 0.0), best_params.get("bull_vr_buf", 0.0),
        best_params["entry_rvol"], best_params["entry_vr"], best_params["entry_spy"],
        best_params.get("entry_mode", 0), best_params.get("donch_rec_mode", 1),
        best_params.get("bounce_pct", 3.0), best_params.get("timeout_days", 20),
        best_params.get("min_hold_tqqq", 1), best_params.get("min_hold_def", 1),
        best_params.get("rerank_def_days", 0), 1
    )

    bt_df = pd.DataFrame(index=px_c.index[s_idx:])
    bt_df["Open"] = px_o[RISK_ON_3X].iloc[s_idx:]
    bt_df["High"] = np.maximum(px_c[RISK_ON_3X].iloc[s_idx:], px_o[RISK_ON_3X].iloc[s_idx:]) * 1.001
    bt_df["Low"] = np.minimum(px_c[RISK_ON_3X].iloc[s_idx:], px_o[RISK_ON_3X].iloc[s_idx:]) * 0.999
    bt_df["Close"] = px_c[RISK_ON_3X].iloc[s_idx:]
    bt_df["Volume"] = 1_000_000
    bt_df["state_target"] = state_arr[s_idx:]

    class TwoStepVerifiedStrategy(Strategy):
        def init(self):
            pass

        def next(self):
            target = self.data.state_target[-1]
            if target == 1 and not self.position:
                self.buy()
            elif target == 0 and self.position:
                self.position.close()

    bt = Backtest(bt_df, TwoStepVerifiedStrategy, cash=100_000, commission=0.0, trade_on_close=False, exclusive_orders=True)
    bt_stats = bt.run()

    return {
        "numba_exact_next_open_return_%": (eq_numba[-1] / eq_numba[0] - 1.0) * 100.0,
        "numba_close_to_close_return_%": (eq_numba_c2c[-1] / eq_numba_c2c[0] - 1.0) * 100.0,
        "vbt_close_to_close_return_%": vbt_total_ret,
        "vbt_sharpe": vbt_sharpe,
        "vbt_max_dd_%": vbt_max_dd,
        "backtesting_py_tqqq_only_return_%": float(bt_stats["Return [%]"]),
        "backtesting_py_tqqq_only_max_dd_%": float(bt_stats["Max. Drawdown [%]"]),
    }


def main():
    parser = argparse.ArgumentParser(description="2-State Strategy Optimization & Robustness Runner")
    parser.add_argument("--extended", action="store_true", help="Use full 1999-2026 extended market data")
    args = parser.parse_args()

    data_desc = "1999-03-10 -> latest (Extended)" if args.extended else "2018-01-01 -> latest"
    print(f"1. Downloading market data ({data_desc})...")
    px_c, px_o = download_market_data(use_extended=args.extended)
    print(f"   Loaded {len(px_c)} sessions ({px_c.index[0].date()} -> {px_c.index[-1].date()})")

    def_picks_map = {}
    for ml, ms, ext in [(90, 30, 15.0), (63, 21, 15.0), (60, 20, 20.0), (90, 20, 18.0)]:
        picks, asset_names = compute_defensive_picks(px_c, ml, ms, 50, ext, "mom_long")
        def_picks_map[f"{ml}_{ms}_{int(ext)}"] = picks

    feats_map = {w: precompute_signal_features(px_c, donchian_window=w) for w in [20, 30, 40, 50]}
    feats_40 = feats_map[40]
    s_idx = feats_40["start_idx"]
    years = (len(px_c) - (s_idx + 1)) / ANNUALIZE

    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)

    tqqq_c = px_c["TQQQ"].values[s_idx + 1:]
    tqqq_eq = tqqq_c / tqqq_c[0]

    print("\n2. Evaluating 3-State Benchmarks vs Unoptimized 2-State Archetypes...")
    presets_df = evaluate_named_presets(feats_40, def_picks_map["90_30_15"], close_mat, open_mat, years)
    print(presets_df.round(2).to_string(index=False))

    print("\n3. Running Numba Grid Search over 2-State Rules & Parameters...")
    grid_df = run_grid_search(feats_40, def_picks_map, close_mat, open_mat, years)
    print("\nTop 5 Grid Search Configurations:")
    print(grid_df.sort_values("Total_Return_%", ascending=False).head(5).round(2).to_string(index=False))

    print("\n4. Running Optuna Bayesian Optimization with Anti-Overfitting Objective...")
    dd_limit = -65.0 if args.extended else -35.0
    study, trials_df = run_optuna_optimization(feats_map, def_picks_map, close_mat, open_mat, years, n_trials=1000, max_dd_limit=dd_limit, robust_objective=True)
    valid_trials = trials_df[trials_df["Max_DD_%"] >= dd_limit].sort_values("Total_Return_%", ascending=False).drop_duplicates(
        subset=["Total_Return_%", "Max_DD_%", "Transitions"]
    )
    if len(valid_trials) == 0:
        valid_trials = trials_df.sort_values("Calmar", ascending=False).drop_duplicates(
            subset=["Total_Return_%", "Max_DD_%", "Transitions"]
        )
    print(f"\nTop 5 Optuna Configurations (Max DD >= {dd_limit}%):")
    print(valid_trials.head(5).round(2).to_string(index=False))

    print("\n5. Running Multi-Method Anti-Overfitting Diagnostics (Block Bootstrap, Stability, DSR)...")
    robust_df = evaluate_robustness_report(valid_trials, feats_map, def_picks_map, close_mat, open_mat, tqqq_eq, n_top=8)
    print("\n=== Robustness Scorecard (Top Strategies) ===")
    print(robust_df.round(2).to_string(index=False))

    print("\n6. Running Combinatorial Purged Cross-Validation (CPCV) & Walk-Forward Validation...")
    top_cfgs = valid_trials.head(6).to_dict("records")
    cpcv_res = run_cpcv_and_pbo(feats_40, def_picks_map["90_30_15"], close_mat, open_mat, top_cfgs, n_blocks=6)
    print(f"   CPCV Probability of Backtest Overfitting (PBO): {cpcv_res['pbo']:.3f} (OOS median rank: {cpcv_res['oos_rank_median']:.3f}, degradation: {cpcv_res['degradation_ratio']:.3f})")

    wfo_res = run_walk_forward_validation(px_c, px_o, feats_40, def_picks_map["90_30_15"], close_mat, open_mat, top_cfgs, train_years=3, test_years=1)
    print(f"   Walk-Forward Efficiency (WFE CAGR): {wfo_res['wfe_cagr_ratio']:.3f} | Stitched OOS CAGR: {wfo_res['stitched_oos_cagr_%']:.2f}% ({wfo_res['n_folds']} folds)")

    os.makedirs("data", exist_ok=True)
    presets_df.to_csv("data/two_step_presets_comparison.csv", index=False)
    grid_df.sort_values("Total_Return_%", ascending=False).head(200).to_csv("data/two_step_grid_top200.csv", index=False)
    valid_trials.head(200).to_csv("data/two_step_optuna_top200.csv", index=False)
    robust_df.to_csv("data/two_step_robustness_report.csv", index=False)
    print("\nSaved all optimization & robustness reports to data/two_step_*.csv")


if __name__ == "__main__":
    main()
