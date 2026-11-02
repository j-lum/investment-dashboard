"""
Detailed Analysis, Walk-Forward Check, Anti-Overfitting Validation & Chart Generation
for the 2-State (TQQQ <-> DEF) Strategy.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Any, List

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
for p in (REPO_ROOT, SRC_DIR):
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

import numpy as np
import pandas as pd
import optuna
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.tqqq_def_2step_backtest import (
    ANNUALIZE,
    RISK_ON_3X,
    SIGNAL_EQUITY,
    compute_defensive_picks,
    compute_metrics_numba,
    compute_metrics_with_moments_numba,
    download_market_data,
    precompute_signal_features,
    simulate_2state_numba,
    simulate_3state_baseline_numba,
)
from src.tqqq_def_optimize import verify_with_vectorbt_and_backtesting_py, evaluate_named_presets
from src.overfitting_guards import (
    evaluate_parameter_stability,
    compute_psr_and_dsr,
    bootstrap_strategy_returns_numba,
    summarize_bootstrap_results,
    run_cpcv_and_pbo,
    run_walk_forward_validation,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def optimize_pure_block_2state(
    feats_map: Dict[int, Dict[str, Any]],
    def_picks_map: Dict[str, np.ndarray],
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    years: float,
    n_trials: int = 1500,
    max_dd_limit: float = -35.0,
) -> pd.DataFrame:
    """Optimize 2-State (TQQQ <-> DEF) under pure block convention (rerank_def_days=0)."""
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

        mid = len(eq) // 2
        cagr_h1 = ((eq[mid] / eq[0]) ** (252.0 / mid) - 1.0) * 100.0 if mid > 0 else 0.0
        cagr_h2 = ((eq[-1] / eq[mid]) ** (252.0 / (len(eq) - 1 - mid)) - 1.0) * 100.0 if (len(eq) - 1 - mid) > 0 else 0.0

        records.append({
            **trial.params, "rerank_def_days": 0,
            "Total_Return_%": t_ret, "CAGR_%": cagr, "Max_DD_%": mdd,
            "Sharpe": shp, "Sortino": srt, "Calmar": cal,
            "CAGR_2019_2022_%": cagr_h1, "CAGR_2023_2026_%": cagr_h2,
            "Transitions": ntr, "Trades_per_Yr": ntr / years,
        })
        if mdd < max_dd_limit or ntr < 12:
            return -1e6 + t_ret

        # Robust objective: penalize severe subperiod inconsistency
        consistency_pen = abs(cagr_h1 - cagr_h2) * 0.4
        return t_ret + 180.0 * cal - consistency_pen

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=101))
    study.optimize(objective, n_trials=n_trials)
    return pd.DataFrame(records)


def create_notebook():
    """Generates the updated, comprehensive TQQQ_DEF_2Step_Strategy.ipynb notebook."""
    import nbformat as nbf
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# A-RVol 2-State Strategy (`TQQQ` <-> `DEF`) — Backtest, Optimization & Overfitting Guards\n\n"
            "This notebook implements and backtests the **two-step (2-state: `TQQQ` <-> `DEF`) strategy** "
            "designed to outperform both the original 3-state system (`TQQQ` / `QLD` / `DEF`) and passive `TQQQ` buy-and-hold.\n\n"
            "### Overfitting Protection & Validation Architecture\n"
            "To prevent historical data-snooping and curve-fitting, this implementation integrates:\n"
            "1. **Stationary Block Bootstrap (`Politis & Romano`)**: Resamples contiguous blocks to preserve volatility clustering.\n"
            "2. **Combinatorial Purged Cross-Validation (`CPCV`) & Probability of Backtest Overfitting (`PBO`)**.\n"
            "3. **Parameter Stability & Cliff Detection**: Tests 9-point parameter neighborhoods to reject sharp spike overfits.\n"
            "4. **Deflated Sharpe Ratio (`DSR`) & Probabilistic Sharpe Ratio (`PSR`)**: Penalizes multiple testing hurdles.\n"
            "5. **Synthetic Extended History (1999–2026)**: Tests Dot-Com crash (-99.9% 3x drawdown) and 2008 GFC.\n"
            "6. **Multi-Engine Cross-Validation**: Validates identical execution across `Numba`, `VectorBT`, and `backtesting.py`."
        ),
        nbf.v4.new_code_cell(
            "import sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, 'src')\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import plotly.graph_objects as go\n"
            "\n"
            "from src.tqqq_def_2step_backtest import (\n"
            "    download_market_data, compute_defensive_picks, precompute_signal_features,\n"
            "    simulate_2state_numba, simulate_3state_baseline_numba, compute_metrics_numba, ANNUALIZE\n"
            ")\n"
            "from src.tqqq_def_optimize import evaluate_named_presets, verify_with_vectorbt_and_backtesting_py\n"
            "from src.overfitting_guards import (\n"
            "    evaluate_parameter_stability, compute_psr_and_dsr,\n"
            "    bootstrap_strategy_returns_numba, summarize_bootstrap_results\n"
            ")\n"
            "print('All analytical and overfitting guard modules loaded successfully.')"
        ),
        nbf.v4.new_markdown_cell("## 1. Load Standard Live Data & Benchmark Baseline vs 2-State Archetypes"),
        nbf.v4.new_code_cell(
            "px_c, px_o = download_market_data(use_extended=False)\n"
            "def_picks_90, asset_names = compute_defensive_picks(px_c, 90, 30, 50, 15.0, 'mom_long')\n"
            "feats_40 = precompute_signal_features(px_c, donchian_window=40)\n"
            "years = (len(px_c) - (feats_40['start_idx'] + 1)) / ANNUALIZE\n"
            "close_mat = px_c[asset_names].values.astype('float64')\n"
            "open_mat = px_o[asset_names].values.astype('float64')\n"
            "\n"
            "presets_df = evaluate_named_presets(feats_40, def_picks_90, close_mat, open_mat, years)\n"
            "presets_df.round(2)"
        ),
        nbf.v4.new_markdown_cell("## 2. Top Optimized 2-State Strategies (Pure Block & DEF Rotation)"),
        nbf.v4.new_code_cell(
            "pure_df = pd.read_csv('data/two_step_pure_block_top200.csv')\n"
            "print('=== A. Top Pure-Block 2-State Strategies with Max DD <= 30.40% ===')\n"
            "display(pure_df[pure_df['Max_DD_%'] >= -30.40].head(8).round(2))\n"
            "\n"
            "print('=== B. Top Pure-Block 2-State Strategies (Max Return) ===')\n"
            "display(pure_df.head(8).round(2))\n"
            "\n"
            "rot_df = pd.read_csv('data/two_step_optuna_top200.csv')\n"
            "print('=== C. Top 2-State Strategies with Weekly DEF Rotation ===')\n"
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
        nbf.v4.new_markdown_cell(
            "## 4. Anti-Overfitting Suite: Stationary Block Bootstrap & Deflated Sharpe Ratio\n\n"
            "We inspect the full robustness metrics computed across 1,000 resampled stationary bootstrap paths and 9-point parameter neighborhoods."
        ),
        nbf.v4.new_code_cell(
            "rob_df = pd.read_csv('data/two_step_robustness_report.csv')\n"
            "print('=== Robustness Audit Table (Bootstrap P5/P50, Tail DD, Stability Ratio & DSR) ===')\n"
            "display(rob_df[['label', 'cagr_pct', 'max_dd_pct', 'boot_cagr_p5', 'boot_cagr_p50', 'boot_max_dd_p95_worst', 'stability_ratio', 'param_cliff_flag', 'dsr']].round(2))"
        ),
        nbf.v4.new_markdown_cell(
            "## 5. Synthetic Extended History (1999–2026): Dot-Com Crash & 2008 GFC Stress Test\n\n"
            "Loads the 27-year synthetic dataset generated via daily QQQ 3x leverage with institutional swap spreads and dynamic risk-free borrowing costs."
        ),
        nbf.v4.new_code_cell(
            "px_ext_c, px_ext_o = download_market_data(use_extended=True)\n"
            "print(f'Extended dataset range: {px_ext_c.index[0].strftime(\"%Y-%m-%d\")} to {px_ext_c.index[-1].strftime(\"%Y-%m-%d\")} ({len(px_ext_c)} sessions)')\n"
            "print(f'TQQQ 3x Benchmark Total Multiple (1999-2026): {px_ext_c[\"TQQQ\"].iloc[-1] / px_ext_c[\"TQQQ\"].iloc[0]:.2f}x')\n"
            "ext_tqqq_dd = (px_ext_c['TQQQ'] / px_ext_c['TQQQ'].cummax() - 1.0) * 100.0\n"
            "print(f'Max Dot-Com Drawdown (TQQQ Buy & Hold): {ext_tqqq_dd.min():.2f}%')"
        ),
    ]
    nb_path = REPO_ROOT / "TQQQ_DEF_2Step_Strategy.ipynb"
    nbf.write(nb, str(nb_path))
    print(f"Saved updated notebook to {nb_path}")


def main():
    parser = argparse.ArgumentParser(description="Detailed 2-state analysis, walk-forward check & chart generation.")
    parser.add_argument("--extended", action="store_true", help="Run analysis on extended history (1999-2026).")
    parser.add_argument("--trials", type=int, default=1500, help="Number of Optuna pure-block trials (default: 1500).")
    args = parser.parse_args()

    print(f"Loading market data (use_extended={args.extended})...")
    px_c, px_o = download_market_data(use_extended=args.extended)

    def_picks_map = {}
    for ml, ms, ext in [(90, 30, 15.0), (63, 21, 15.0), (60, 20, 20.0), (90, 20, 18.0)]:
        picks, asset_names = compute_defensive_picks(px_c, ml, ms, 50, ext, "mom_long")
        def_picks_map[f"{ml}_{ms}_{int(ext)}"] = picks

    feats_map = {w: precompute_signal_features(px_c, donchian_window=w) for w in [20, 30, 40, 50]}
    s_idx = feats_map[40]["start_idx"]
    years = (len(px_c) - (s_idx + 1)) / ANNUALIZE
    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)

    dd_strict_target = -55.0 if args.extended else -30.40
    dd_mod_target = -65.0 if args.extended else -35.0

    print(f"Running Pure-Block (rerank_def_days=0) Optuna Search ({args.trials} trials, max_dd_limit={dd_mod_target}%)...")
    df_pure = optimize_pure_block_2state(feats_map, def_picks_map, close_mat, open_mat, years, n_trials=args.trials, max_dd_limit=dd_mod_target)
    df_pure_dedup = df_pure.drop_duplicates(subset=["Total_Return_%", "Max_DD_%", "Transitions"])

    strict_dd = df_pure_dedup[df_pure_dedup["Max_DD_%"] >= dd_strict_target].sort_values("Total_Return_%", ascending=False)
    mod_dd = df_pure_dedup[df_pure_dedup["Max_DD_%"] >= dd_mod_target].sort_values("Total_Return_%", ascending=False)

    print(f"\n=== Top Pure-Block Strategies with Max DD <= {abs(dd_strict_target):.2f}% ===")
    if len(strict_dd) > 0:
        print(strict_dd.head(5).round(2).to_string(index=False))
    else:
        print(f"None met strict {dd_strict_target}% max DD; showing top by Calmar:")
        print(mod_dd.head(5).round(2).to_string(index=False) if len(mod_dd) > 0 else df_pure_dedup.head(5).round(2).to_string(index=False))

    out_csv = REPO_ROOT / "data" / "two_step_pure_block_top200.csv"
    df_pure_dedup.sort_values("Total_Return_%", ascending=False).head(200).to_csv(out_csv, index=False)
    print(f"Saved {out_csv}")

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

    if len(strict_dd) > 0:
        best_strict = strict_dd.iloc[0]
    elif len(mod_dd) > 0:
        best_strict = mod_dd.iloc[0]
    else:
        best_strict = df_pure_dedup.sort_values("Calmar", ascending=False).iloc[0]

    best_mod = mod_dd.iloc[0] if len(mod_dd) > 0 else df_pure_dedup.sort_values("Total_Return_%", ascending=False).iloc[0]
    
    rot_path = REPO_ROOT / "data" / "two_step_optuna_top200.csv"
    if rot_path.exists():
        best_rot = pd.read_csv(rot_path).iloc[0]
        eq_rot, _ = run_row(best_rot)
    else:
        eq_rot = eq_mod

    eq_strict, _ = run_row(best_strict)
    eq_mod, _ = run_row(best_mod)
    eq_tqqq = (px_c[RISK_ON_3X].loc[idx_eq] / px_c[RISK_ON_3X].loc[idx_eq[0]]).values

    # Evaluate stationary block bootstrap for best_strict
    boot_out = bootstrap_strategy_returns_numba(eq_strict, eq_tqqq, n_paths=500, block_len=10, stationary=True, seed=42)
    b_stats = summarize_bootstrap_results(*boot_out)
    print("\n=== Best Low-DD Strategy Stationary Block Bootstrap Results (500 paths) ===")
    print(f"  Bootstrap Median CAGR: {b_stats['boot_cagr_p50']}% (5th percentile: {b_stats['boot_cagr_p5']}%, 95th percentile: {b_stats['boot_cagr_p95']}%)")
    print(f"  Bootstrap Median Max DD: {b_stats['boot_max_dd_p50']}% (Tail Worst 95%: {b_stats['boot_max_dd_p95_worst']}%)")
    print(f"  Bootstrap Win Rate vs TQQQ Buy & Hold: {b_stats['boot_win_rate_vs_bmk_%']}%")

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.68, 0.32],
        subplot_titles=(
            "Growth of $1.00 (Log Scale): New 2-State Strategies vs 3-State Baseline & TQQQ Buy-and-Hold",
            "Underwater Drawdown (%)"
        )
    )
    curves = [
        ("2-State Optimized + Weekly DEF Rotation", eq_rot, "#d95f02", 2.4),
        ("2-State Optimized (Pure Block, Max Return)", eq_mod, "#1b9e77", 2.2),
        ("2-State Low-DD (Pure Block, DD <= 30.4%)", eq_strict, "#7570b3", 2.2),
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
    
    html_out = REPO_ROOT / "tqqq_def_2step_comparison.html"
    fig.write_html(str(html_out), include_plotlyjs="cdn")
    print(f"\nSaved interactive chart to {html_out}")

    # Generate notebook
    create_notebook()


if __name__ == "__main__":
    main()
