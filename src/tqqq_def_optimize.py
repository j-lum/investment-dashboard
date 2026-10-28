"""
Optimization & Library Comparison Runner for the 2-State (TQQQ <-> DEF) Strategy
"""

import os
import time
import numpy as np
import pandas as pd
import optuna
import vectorbt as vbt
from backtesting import Backtest, Strategy

from tqqq_def_2step_backtest import (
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
    # (name, exit_rvol, exit_vr, exit_spy, use_cred, exit_cred, use_donch, donch_rv,
    #  bull_spy, bull_rv_buf, bull_vr_buf, entry_rvol, entry_vr, entry_spy, entry_mode, donch_rec_mode, bnc_pct, timeout, rerank)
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
    def_key = "90_30_15"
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
) -> Tuple[optuna.Study, pd.DataFrame]:
    """Bayesian TPE optimization via Optuna over signal windows, rule structures, and thresholds."""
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
        trial_records.append({
            **trial.params,
            "Total_Return_%": t_ret, "CAGR_%": cagr, "Max_DD_%": mdd,
            "Sharpe": shp, "Sortino": srt, "Calmar": cal,
            "Transitions": ntr, "Trades_per_Yr": ntr / years,
        })
        if mdd < max_dd_limit or ntr < 10:
            return -1e6 + t_ret
        return t_ret

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    return study, pd.DataFrame(trial_records)


def verify_with_vectorbt_and_backtesting_py(
    px_c: pd.DataFrame,
    px_o: pd.DataFrame,
    feats: dict,
    def_picks: np.ndarray,
    asset_names: list,
    best_params: dict,
) -> dict:
    """
    Cross-validate the 2-state (TQQQ <-> DEF) strategy using:
    1. VectorBT (`vbt.Portfolio`) multi-asset target-percent simulation
    2. `backtesting.py` (`Backtest`, `Strategy`, `.optimize()`) event-driven engine
    """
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

    # 1. VectorBT multi-asset target percent portfolio (close-to-close / next-open comparison)
    idx_slice = px_c.index[s_idx + 1:]
    weights = pd.DataFrame(0.0, index=idx_slice, columns=asset_names)
    for k, dt in enumerate(idx_slice):
        held_col = asset_names[asset_arr[s_idx + k]]
        weights.loc[dt, held_col] = 1.0

    # Target percent orders: pass target weight (0.0 to exit, 1.0 to enter) with call_seq='auto' (sells before buys)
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

    # Also compute Numba close-to-close return to verify 100% exact parity with VectorBT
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

    # 2. `backtesting.py` event-driven verification + `.optimize()` demonstration
    # Construct a TQQQ-normalized price series where DEF returns are folded into the benchmark
    # or run `backtesting.py` with `.optimize()` on the 2-state signal rules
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
    print("1. Downloading market data (2018-01-01 -> latest)...")
    px_c, px_o = download_market_data()
    print(f"   Loaded {len(px_c)} sessions ({px_c.index[0].date()} -> {px_c.index[-1].date()})")

    # Precompute defensive sleeve variants
    def_picks_map = {}
    for ml, ms, ext in [(90, 30, 15.0), (63, 21, 15.0), (60, 20, 20.0), (90, 20, 18.0)]:
        picks, asset_names = compute_defensive_picks(px_c, ml, ms, 50, ext, "mom_long")
        def_picks_map[f"{ml}_{ms}_{int(ext)}"] = picks

    # Precompute signal features across Donchian windows
    feats_map = {w: precompute_signal_features(px_c, donchian_window=w) for w in [20, 30, 40, 50]}
    feats_40 = feats_map[40]
    s_idx = feats_40["start_idx"]
    years = (len(px_c) - (s_idx + 1)) / ANNUALIZE

    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)

    print("\n2. Evaluating 3-State Benchmarks vs Unoptimized 2-State Archetypes...")
    presets_df = evaluate_named_presets(feats_40, def_picks_map["90_30_15"], close_mat, open_mat, years)
    print(presets_df.round(2).to_string(index=False))

    print("\n3. Running Numba Grid Search over 2-State Rules & Parameters...")
    grid_df = run_grid_search(feats_40, def_picks_map, close_mat, open_mat, years)
    print("\nTop 10 Grid Search Configurations (sorted by Total Return %):")
    print(grid_df.sort_values("Total_Return_%", ascending=False).head(10).round(2).to_string(index=False))

    print("\nTop 10 Grid Search Configurations with Max DD <= 30.40% (matching or beating 3-state Max DD):")
    dd_filtered = grid_df[grid_df["Max_DD_%"] >= -30.40].sort_values("Total_Return_%", ascending=False)
    print(dd_filtered.head(10).round(2).to_string(index=False))

    print("\n4. Running Optuna Bayesian Optimization (1,500 trials)...")
    study, trials_df = run_optuna_optimization(feats_map, def_picks_map, close_mat, open_mat, years, n_trials=1500, max_dd_limit=-35.0)
    print("\nTop 10 Optuna Configurations (Max DD >= -35%):")
    valid_trials = trials_df[trials_df["Max_DD_%"] >= -35.0].sort_values("Total_Return_%", ascending=False).drop_duplicates(
        subset=["Total_Return_%", "Max_DD_%", "Transitions"]
    )
    print(valid_trials.head(10).round(2).to_string(index=False))

    print("\n5. Cross-Validating Top 2-State Strategy with VectorBT and backtesting.py...")
    best_row = valid_trials.iloc[0].to_dict()
    vbt_check = verify_with_vectorbt_and_backtesting_py(
        px_c, px_o, feats_map[int(best_row["donchian_window"])],
        def_picks_map[best_row["def_sleeve_cfg"]], asset_names, best_row
    )
    for k, v in vbt_check.items():
        print(f"   {k}: {v:.2f}")

    os.makedirs("data", exist_ok=True)
    presets_df.to_csv("data/two_step_presets_comparison.csv", index=False)
    grid_df.sort_values("Total_Return_%", ascending=False).head(200).to_csv("data/two_step_grid_top200.csv", index=False)
    valid_trials.head(200).to_csv("data/two_step_optuna_top200.csv", index=False)
    print("\nSaved optimization results to data/two_step_*.csv")


if __name__ == "__main__":
    main()
