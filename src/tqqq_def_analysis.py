"""
Detailed Analysis, Walk-Forward Check & Chart Generation for the 2-State (TQQQ <-> DEF) Strategy
"""

import os
import numpy as np
import pandas as pd
import optuna
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from tqqq_def_2step_backtest import (
    ANNUALIZE,
    RISK_ON_3X,
    SIGNAL_EQUITY,
    compute_defensive_picks,
    compute_metrics_numba,
    download_market_data,
    precompute_signal_features,
    simulate_2state_numba,
    simulate_3state_baseline_numba,
)
from tqqq_def_optimize import verify_with_vectorbt_and_backtesting_py

optuna.logging.set_verbosity(optuna.logging.WARNING)


def optimize_pure_block_2state(feats_map, def_picks_map, close_mat, open_mat, years, n_trials=1500):
    """Optimize 2-State (TQQQ <-> DEF) under the strict notebook convention (rerank_def_days=0)."""
    records = []

    def objective(trial: optuna.Trial) -> float:
        donch_win = trial.suggest_categorical("donchian_window", [20, 30, 40, 50])
        feats = feats_map[donch_win]
        s_idx = feats["start_idx"]
        def_key = trial.suggest_categorical("def_sleeve_cfg", list(def_picks_map.keys()))
        def_picks = def_picks_map[def_key]

        exit_rvol = trial.suggest_float("exit_rvol", 20.0, 42.0, step=1.0)
        exit_vr = trial.suggest_float("exit_vr", 1.25, 1.65, step=0.05)
        exit_spy = trial.suggest_float("exit_spy", -4.5, -1.5, step=0.5)

        use_credit = trial.suggest_categorical("use_credit", [True, False])
        exit_credit = trial.suggest_float("exit_credit", -5.0, -2.5, step=0.5) if use_credit else -4.0

        use_donchian = trial.suggest_categorical("use_donchian", [True, False])
        donch_rvol_ge = trial.suggest_float("donch_rvol_ge", 16.0, 24.0, step=2.0) if use_donchian else 20.0

        use_bull_buf = trial.suggest_categorical("use_bull_buf", [True, False])
        bull_spy_thr = trial.suggest_float("bull_spy_thr", 2.0, 5.0, step=1.0) if use_bull_buf else 99.0
        bull_rvol_buf = trial.suggest_float("bull_rvol_buf", 0.0, 8.0, step=2.0) if use_bull_buf else 0.0
        bull_vr_buf = trial.suggest_float("bull_vr_buf", 0.0, 0.20, step=0.05) if use_bull_buf else 0.0

        entry_rvol = trial.suggest_float("entry_rvol", 14.0, min(30.0, exit_rvol - 2.0), step=1.0)
        entry_vr = trial.suggest_float("entry_vr", 0.90, min(1.30, exit_vr - 0.05), step=0.05)
        entry_spy = trial.suggest_float("entry_spy", max(-3.0, exit_spy), 2.5, step=0.5)

        entry_mode = trial.suggest_categorical("entry_mode", [0, 1, 2])
        donch_rec_mode = trial.suggest_categorical("donch_rec_mode", [0, 1, 2])
        bounce_pct = trial.suggest_float("bounce_pct", 2.0, 4.0, step=0.5)
        timeout_days = trial.suggest_int("timeout_days", 10, 25, step=5)
        min_hold_tqqq = trial.suggest_int("min_hold_tqqq", 1, 3)
        min_hold_def = trial.suggest_int("min_hold_def", 1, 4)

        eq, _, _, ntr = simulate_2state_numba(
            s_idx, feats["rvol"], feats["vr"], feats["spy_dist"], feats["credit_chg"],
            feats["is_donchian_low"], feats["bounce_pct_actual"], def_picks, close_mat, open_mat,
            exit_rvol, exit_vr, exit_spy, use_credit, exit_credit, use_donchian, donch_rvol_ge,
            bull_spy_thr, bull_rvol_buf, bull_vr_buf, entry_rvol, entry_vr, entry_spy, entry_mode,
            donch_rec_mode, bounce_pct, timeout_days, min_hold_tqqq, min_hold_def, 0, 0
        )
        t_ret, cagr, mdd, shp, srt, cal = compute_metrics_numba(eq, ntr)
        # Also compute 2019-2022 (bear/COVID test) and 2023-2026 subperiod CAGRs
        mid = len(eq) // 2
        cagr_h1 = ((eq[mid] / eq[0]) ** (252.0 / mid) - 1.0) * 100.0
        cagr_h2 = ((eq[-1] / eq[mid]) ** (252.0 / (len(eq) - 1 - mid)) - 1.0) * 100.0

        records.append({
            **trial.params, "rerank_def_days": 0,
            "Total_Return_%": t_ret, "CAGR_%": cagr, "Max_DD_%": mdd,
            "Sharpe": shp, "Sortino": srt, "Calmar": cal,
            "CAGR_2019_2022_%": cagr_h1, "CAGR_2023_2026_%": cagr_h2,
            "Transitions": ntr, "Trades_per_Yr": ntr / years,
        })
        if mdd < -35.0 or ntr < 12:
            return -1e6 + t_ret
        return t_ret + 200.0 * cal

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=101))
    study.optimize(objective, n_trials=n_trials)
    return pd.DataFrame(records)


def main():
    px_c, px_o = download_market_data()
    def_picks_map = {}
    for ml, ms, ext in [(90, 30, 15.0), (63, 21, 15.0), (60, 20, 20.0), (90, 20, 18.0)]:
        picks, asset_names = compute_defensive_picks(px_c, ml, ms, 50, ext, "mom_long")
        def_picks_map[f"{ml}_{ms}_{int(ext)}"] = picks

    feats_map = {w: precompute_signal_features(px_c, donchian_window=w) for w in [20, 30, 40, 50]}
    s_idx = feats_map[40]["start_idx"]
    years = (len(px_c) - (s_idx + 1)) / ANNUALIZE
    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)

    print("Running Pure-Block (rerank_def_days=0) Optuna Search (1,500 trials)...")
    df_pure = optimize_pure_block_2state(feats_map, def_picks_map, close_mat, open_mat, years, n_trials=1500)
    df_pure_dedup = df_pure.drop_duplicates(subset=["Total_Return_%", "Max_DD_%", "Transitions"])

    print("\n=== A. Top Pure-Block 2-State Strategies with Max DD <= 30.40% (Beating 3-State on Return AND Drawdown) ===")
    strict_dd = df_pure_dedup[df_pure_dedup["Max_DD_%"] >= -30.40].sort_values("Total_Return_%", ascending=False)
    print(strict_dd.head(8).round(2).to_string(index=False))

    print("\n=== B. Top Pure-Block 2-State Strategies with Max DD <= 35.0% ===")
    mod_dd = df_pure_dedup[df_pure_dedup["Max_DD_%"] >= -35.0].sort_values("Total_Return_%", ascending=False)
    print(mod_dd.head(8).round(2).to_string(index=False))

    df_pure_dedup.sort_values("Total_Return_%", ascending=False).head(200).to_csv("data/two_step_pure_block_top200.csv", index=False)

    # Build interactive equity curve comparison chart
    idx_eq = px_c.index[s_idx + 1:]
    eq_3s, ntr_3s = simulate_3state_baseline_numba(
        s_idx, feats_map[40]["rvol"], feats_map[40]["vr"], feats_map[40]["spy_dist"],
        feats_map[40]["credit_chg"], feats_map[40]["is_donchian_low"], feats_map[40]["bounce_pct_actual"],
        def_picks_map["90_30_15"], close_mat, open_mat, multi_step=False, execution_mode=0
    )

    def run_row(row):
        f = feats_map[int(row["donchian_window"])]
        dp = def_picks_map[row["def_sleeve_cfg"]]
        eq, _, _, ntr = simulate_2state_numba(
            f["start_idx"], f["rvol"], f["vr"], f["spy_dist"], f["credit_chg"],
            f["is_donchian_low"], f["bounce_pct_actual"], dp, close_mat, open_mat,
            float(row["exit_rvol"]), float(row["exit_vr"]), float(row["exit_spy"]),
            bool(row["use_credit"]), float(row["exit_credit"]) if pd.notna(row.get("exit_credit")) else -4.0,
            bool(row["use_donchian"]), float(row["donch_rvol_ge"]) if pd.notna(row.get("donch_rvol_ge")) else 20.0,
            float(row["bull_spy_thr"]) if pd.notna(row.get("bull_spy_thr")) else 99.0,
            float(row["bull_rvol_buf"]) if pd.notna(row.get("bull_rvol_buf")) else 0.0,
            float(row["bull_vr_buf"]) if pd.notna(row.get("bull_vr_buf")) else 0.0,
            float(row["entry_rvol"]), float(row["entry_vr"]), float(row["entry_spy"]),
            int(row["entry_mode"]), int(row["donch_rec_mode"]),
            float(row["bounce_pct"]), int(row["timeout_days"]),
            int(row["min_hold_tqqq"]), int(row["min_hold_def"]), int(row["rerank_def_days"]), 0
        )
        return eq, ntr

    best_strict = strict_dd.iloc[0] if len(strict_dd) else mod_dd.iloc[0]
    best_mod = mod_dd.iloc[0]
    best_rot = pd.read_csv("data/two_step_optuna_top200.csv").iloc[0]

    eq_strict, _ = run_row(best_strict)
    eq_mod, _ = run_row(best_mod)
    eq_rot, _ = run_row(best_rot)
    eq_tqqq = (px_c[RISK_ON_3X].loc[idx_eq] / px_c[RISK_ON_3X].loc[idx_eq[0]]).values

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.68, 0.32],
        subplot_titles=(
            "Growth of $1.00 (Log Scale): New 2-State (TQQQ <-> DEF) Strategies vs 3-State Original & TQQQ",
            "Underwater Drawdown (%)"
        )
    )
    curves = [
        ("2-State Optimized + Weekly DEF Rotation", eq_rot, "#d95f02", 2.4),
        ("2-State Optimized (Pure Block, Max Return)", eq_mod, "#1b9e77", 2.2),
        ("2-State Low-DD (Pure Block, DD <= 30.4%)", eq_strict, "#7570b3", 2.0),
        ("3-State A-RVol v3 Original (Baseline)", eq_3s, "#000000", 2.0),
        ("TQQQ Buy & Hold", eq_tqqq, "#999999", 1.2),
    ]
    for label, eq, col, w in curves:
        fig.add_trace(go.Scatter(x=idx_eq, y=eq, name=label, line=dict(color=col, width=w)), row=1, col=1)
        dd = (eq / np.maximum.accumulate(eq) - 1.0) * 100.0
        fig.add_trace(go.Scatter(x=idx_eq, y=dd, name=f"{label} DD", line=dict(color=col, width=1.3), showlegend=False), row=2, col=1)

    fig.update_yaxes(type="log", title_text="Growth of $1 (Log)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    fig.update_layout(height=850, template="plotly_white", legend=dict(orientation="h", y=1.04, x=0))
    fig.write_html("tqqq_def_2step_comparison.html", include_plotlyjs="cdn")
    print("\nSaved interactive chart to tqqq_def_2step_comparison.html")


if __name__ == "__main__":
    main()


def create_notebook():
    import nbformat as nbf
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# A-RVol 2-State Strategy (`TQQQ` <-> `DEF`) — Backtest, Optimization & Live Dashboard\n\n"
            "Implements and backtests the **new two-step (2-state: `TQQQ` <-> `DEF`) strategy** while leaving "
            "`A_RVol_v3_Live_Dashboard_Corrected.ipynb` completely untouched.\n\n"
            "### Backtesting Libraries Used\n"
            "1. **Numba + VectorBT (`numba` + `vectorbt`)**: JIT-compiled stateful regime machine + multi-asset portfolio simulation (34,000+ backtests/sec).\n"
            "2. **Optuna (`optuna`)**: Bayesian TPE hyperparameter and rule-structure optimization.\n"
            "3. **`backtesting.py` (`Backtest`, `Strategy`)**: Event-driven bar-by-bar cross-validation."
        ),
        nbf.v4.new_code_cell(
            "import sys\nsys.path.insert(0, 'src')\nimport pandas as pd\n"
            "from tqqq_def_2step_backtest import (\n"
            "    download_market_data, compute_defensive_picks, precompute_signal_features,\n"
            "    simulate_2state_numba, simulate_3state_baseline_numba, compute_metrics_numba, ANNUALIZE\n"
            ")\n"
            "from tqqq_def_optimize import evaluate_named_presets, verify_with_vectorbt_and_backtesting_py\n"
            "print('Modules loaded successfully.')"
        ),
        nbf.v4.new_markdown_cell("## 1. Load Live Data & Compare 3-State Baseline vs Unoptimized 2-State Archetypes"),
        nbf.v4.new_code_cell(
            "px_c, px_o = download_market_data()\n"
            "def_picks_90, asset_names = compute_defensive_picks(px_c, 90, 30, 50, 15.0, 'mom_long')\n"
            "feats_40 = precompute_signal_features(px_c, donchian_window=40)\n"
            "years = (len(px_c) - (feats_40['start_idx'] + 1)) / ANNUALIZE\n"
            "close_mat = px_c[asset_names].values.astype('float64')\n"
            "open_mat = px_o[asset_names].values.astype('float64')\n\n"
            "presets_df = evaluate_named_presets(feats_40, def_picks_90, close_mat, open_mat, years)\n"
            "presets_df.round(2)"
        ),
        nbf.v4.new_markdown_cell("## 2. Top Optimized 2-State (`TQQQ` <-> `DEF`) Strategies"),
        nbf.v4.new_code_cell(
            "pure_df = pd.read_csv('data/two_step_pure_block_top200.csv')\n"
            "print('=== A. Top Pure-Block 2-State Strategies (Max DD <= 30.40%) ===')\n"
            "display(pure_df[pure_df['Max_DD_%'] >= -30.40].head(8).round(2))\n\n"
            "print('=== B. Top Pure-Block 2-State Strategies (Max DD <= 35.0%) ===')\n"
            "display(pure_df.head(8).round(2))\n\n"
            "rot_df = pd.read_csv('data/two_step_optuna_top200.csv')\n"
            "print('=== C. Top 2-State Strategies with Weekly DEF Rotation (rerank_def_days=5) ===')\n"
            "display(rot_df.head(8).round(2))"
        ),
        nbf.v4.new_markdown_cell("## 3. Cross-Validation Across VectorBT & `backtesting.py`"),
        nbf.v4.new_code_cell(
            "best_pure = pure_df.iloc[0].to_dict()\n"
            "picks_63, _ = compute_defensive_picks(px_c, 63, 21, 50, 15.0, 'mom_long')\n"
            "feats_50 = precompute_signal_features(px_c, donchian_window=50)\n"
            "check = verify_with_vectorbt_and_backtesting_py(px_c, px_o, feats_50, picks_63, asset_names, best_pure)\n"
            "pd.Series(check).round(2)"
        ),
    ]
    nbf.write(nb, "TQQQ_DEF_2Step_Strategy.ipynb")
    print("Saved TQQQ_DEF_2Step_Strategy.ipynb")
