"""
Unit & Invariant Tests for Anti-Overfitting and Synthetic Data Modules
"""

import math
import unittest
import numpy as np
import pandas as pd

from src.overfitting_guards import (
    bootstrap_strategy_returns_numba,
    compute_psr_and_dsr,
    evaluate_parameter_stability,
    evaluate_regime_discrepancy,
    moving_block_bootstrap_indices_numba,
    noise_injection_stress_test,
    run_cpcv_and_pbo,
    stationary_bootstrap_indices_numba,
    summarize_bootstrap_results,
    target_shuffling_permutation_test,
)
from src.synthetic_generator import generate_synthetic_levered, stitch_real_and_synthetic
from src.tqqq_def_2step_backtest import (
    compute_best_year_exclusion_cagr,
    compute_def_and_whipsaw_telemetry,
    compute_extended_risk_metrics_numba,
    compute_full_risk_telemetry,
    compute_metrics_numba,
    compute_tuw_and_roll12m_numba,
    precompute_signal_features,
    simulate_2state_extended_numba,
)


class TestSyntheticGenerator(unittest.TestCase):
    def test_synthetic_levered_basic_properties(self):
        dates = pd.date_range("2020-01-01", periods=100, freq="B")
        underlying = pd.Series(100.0 * (1.01 ** np.arange(100)), index=dates)
        rf = pd.Series(0.04, index=dates)

        df = generate_synthetic_levered(
            underlying,
            leverage=3.0,
            expense_ratio=0.0095,
            price_col="close",
            risk_free_rate_series=rf,
            swap_spread=0.0054,
        )
        self.assertEqual(len(df), 100)
        self.assertIn("Synthetic_Price", df.columns)
        self.assertIn("Synthetic_Open", df.columns)
        self.assertFalse(df["Synthetic_Price"].isna().any())

        r1 = df["Simulated_Return"].iloc[1]
        self.assertAlmostEqual(r1, 0.03 - ((2.0 * 0.0454 + 0.0095) / 252.0), places=5)

    def test_stitch_real_and_synthetic(self):
        dates_syn = pd.date_range("2010-01-01", periods=50, freq="B")
        dates_real = pd.date_range("2010-02-01", periods=50, freq="B")

        syn_df = pd.DataFrame(
            {"Synthetic_Price": np.linspace(10, 20, len(dates_syn))},
            index=dates_syn,
        )
        real_df = pd.Series(np.linspace(50, 100, len(dates_real)), index=dates_real)

        stitched = stitch_real_and_synthetic(syn_df, real_df, syn_col="Synthetic_Price")
        self.assertIn("Price", stitched.columns)
        self.assertIn("Is_Synthetic", stitched.columns)
        overlap_dt = dates_real[0]
        self.assertAlmostEqual(stitched.loc[overlap_dt, "Price"], 50.0, places=4)
        self.assertFalse(stitched.loc[overlap_dt, "Is_Synthetic"])


class TestOverfittingGuards(unittest.TestCase):
    def test_moving_block_bootstrap_preserves_length(self):
        n = 200
        block_len = 20
        n_paths = 50
        indices = moving_block_bootstrap_indices_numba(n, block_len, n_paths, seed=123)
        self.assertEqual(indices.shape, (n_paths, n))
        self.assertTrue(np.all(indices >= 0))
        self.assertTrue(np.all(indices < n))

        consec_diffs = (indices[0, 1:block_len] - indices[0, :block_len - 1]) % n
        np.testing.assert_array_equal(consec_diffs, np.ones(block_len - 1, dtype=np.int32))

    def test_stationary_bootstrap_indices(self):
        n = 250
        mean_block = 15.0
        n_paths = 25
        indices = stationary_bootstrap_indices_numba(n, mean_block, n_paths, seed=99)
        self.assertEqual(indices.shape, (n_paths, n))
        self.assertTrue(np.all(indices >= 0))
        self.assertTrue(np.all(indices < n))

    def test_bootstrap_strategy_returns(self):
        np.random.seed(42)
        strat_rets = np.random.normal(0.001, 0.015, 252)
        bmk_rets = np.random.normal(0.0005, 0.010, 252)

        eq = np.cumprod(1.0 + strat_rets)
        bmk_eq = np.cumprod(1.0 + bmk_rets)

        cagrs, mdds, calmars, bmk_cagrs = bootstrap_strategy_returns_numba(
            eq, bmk_eq, block_len=20, n_paths=200, stationary=True, seed=42
        )
        self.assertEqual(len(cagrs), 200)
        self.assertEqual(len(mdds), 200)
        self.assertTrue(np.all(mdds <= 0.0))

        summary = summarize_bootstrap_results(cagrs, mdds, calmars, bmk_cagrs)
        self.assertIn("boot_cagr_p5", summary)
        self.assertIn("boot_cagr_p50", summary)
        self.assertIn("boot_max_dd_p95_worst", summary)
        self.assertIn("boot_win_rate_vs_bmk_%", summary)
        self.assertTrue(summary["boot_cagr_p95"] >= summary["boot_cagr_p5"])

    def test_psr_and_dsr_properties(self):
        np.random.seed(42)
        rets = np.random.normal(0.001, 0.01, 500)
        eq = np.cumprod(1.0 + rets)

        res_1trial = compute_psr_and_dsr(eq, n_trials_evaluated=1, trial_sharpe_std=0.5)
        res_1000trials = compute_psr_and_dsr(eq, n_trials_evaluated=1000, trial_sharpe_std=0.5)

        self.assertTrue(res_1trial["dsr"] >= res_1000trials["dsr"])
        self.assertTrue(res_1000trials["sr_hurdle"] > res_1trial["sr_hurdle"])
        self.assertGreaterEqual(res_1trial["psr"], 0.5)
        self.assertIsInstance(res_1000trials["sr_hurdle"], float)

    def test_parameter_stability_and_cpcv(self):
        n = 300
        np.random.seed(42)
        feats = {
            "start_idx": 10,
            "rvol": np.random.uniform(10.0, 30.0, n),
            "vr": np.random.uniform(0.8, 1.5, n),
            "spy_dist": np.random.uniform(-5.0, 5.0, n),
            "credit_chg": np.random.uniform(-6.0, 2.0, n),
            "is_donchian_low": np.zeros(n, dtype=np.bool_),
            "bounce_pct_actual": np.random.uniform(0.0, 6.0, n),
        }
        picks = np.zeros(n, dtype=np.int32)
        c_mat = np.random.uniform(10, 50, (n, 7))
        o_mat = c_mat * np.random.uniform(0.99, 1.01, (n, 7))

        cfg = {
            "exit_rvol": 24.0, "exit_vr": 1.35, "exit_spy": -2.5,
            "entry_rvol": 20.0, "entry_vr": 1.20, "entry_spy": -2.0,
            "entry_logic_mode": 0, "donchian_rec_mode": 0,
            "recovery_bounce_pct": 3.0, "recovery_timeout_days": 20,
            "min_hold_tqqq": 1, "min_hold_def": 1, "rerank_def_days": 0,
        }
        stab = evaluate_parameter_stability(feats, picks, c_mat, o_mat, cfg)
        self.assertIn("stability_ratio", stab)
        self.assertIn("param_cliff_flag", stab)

        cpcv = run_cpcv_and_pbo(feats, picks, c_mat, o_mat, [cfg, {**cfg, "exit_rvol": 28.0}], n_blocks=4)
        self.assertIn("pbo", cpcv)
        self.assertTrue(0.0 <= cpcv["pbo"] <= 1.0)

    def test_target_shuffling_and_noise_stress(self):
        n = 300
        np.random.seed(42)
        feats = {
            "start_idx": 10,
            "rvol": np.random.uniform(10.0, 30.0, n),
            "vr": np.random.uniform(0.8, 1.5, n),
            "spy_dist": np.random.uniform(-5.0, 5.0, n),
            "credit_chg": np.random.uniform(-6.0, 2.0, n),
            "is_donchian_low": np.zeros(n, dtype=np.bool_),
            "bounce_pct_actual": np.random.uniform(0.0, 6.0, n),
            "rsi": np.random.uniform(30.0, 70.0, n),
            "spy_50d_dist": np.random.uniform(-4.0, 4.0, n),
            "flight_safety_mom": np.random.uniform(-3.0, 3.0, n),
        }
        picks = np.zeros(n, dtype=np.int32)
        c_mat = np.random.uniform(10, 50, (n, 7))
        o_mat = c_mat * np.random.uniform(0.99, 1.01, (n, 7))

        cfg = {
            "exit_rvol": 24.0, "exit_vr": 1.35, "exit_spy": -2.5,
            "entry_rvol": 20.0, "entry_vr": 1.20, "entry_spy": -2.0,
            "entry_logic_mode": 0, "donchian_rec_mode": 0,
            "recovery_bounce_pct": 3.0, "recovery_timeout_days": 20,
            "min_hold_tqqq": 1, "min_hold_def": 1, "rerank_def_days": 0,
            "use_rsi_entry": True, "entry_rsi_min": 35.0,
            "use_spy50_exit": True, "exit_spy50": -1.5,
        }

        # Target shuffling
        shuff_res = target_shuffling_permutation_test(feats, picks, c_mat, o_mat, cfg, n_permutations=20, seed=123)
        self.assertIn("p_value_sharpe", shuff_res)
        self.assertIn("z_score", shuff_res)
        self.assertIn("target_shuffling_pass", shuff_res)

        # Noise stress test
        noise_res = noise_injection_stress_test(feats, picks, c_mat, o_mat, cfg, signal_noise_pct=0.05, slippage_bps=10.0, n_runs=5, seed=123)
        self.assertIn("cagr_retention_ratio", noise_res)
        self.assertIn("sharpe_retention_ratio", noise_res)
        self.assertIn("noise_fragility_flag", noise_res)

    def test_regime_discrepancy(self):
        dates = pd.date_range("2000-01-01", periods=1000, freq="B")
        np.random.seed(42)
        eq = np.cumprod(1.0 + np.random.normal(0.0008, 0.015, len(dates)))
        bmk = np.cumprod(1.0 + np.random.normal(0.0004, 0.020, len(dates)))

        res = evaluate_regime_discrepancy(dates, eq, bmk, s_idx=0)
        self.assertIn("crisis_cagr_%", res)
        self.assertIn("bull_cagr_%", res)
        self.assertIn("discrepancy_ratio", res)
        self.assertIn("all_weather_flag", res)

    def test_new_signals_and_extended_simulation(self):
        dates = pd.date_range("2020-01-01", periods=300, freq="B")
        tickers = ["QQQ", "SPY", "HYG", "LQD", "TLT", "GLD", "XLU", "XLE", "TQQQ", "QLD", "BIL"]
        df = pd.DataFrame(
            np.random.uniform(50, 150, (len(dates), len(tickers))),
            index=dates,
            columns=tickers,
        )
        feats = precompute_signal_features(df)
        self.assertIn("rsi", feats)
        self.assertIn("spy_50d_dist", feats)
        self.assertIn("spy_trend_ratio", feats)
        self.assertIn("flight_safety_mom", feats)
        self.assertIn("macd_hist", feats)

        # Ensure valid RSI boundaries
        self.assertTrue(np.all(feats["rsi"] >= 0.0))
        self.assertTrue(np.all(feats["rsi"] <= 100.0))


class TestExtendedRiskMetrics(unittest.TestCase):
    def test_burke_and_martin_exact_math(self):
        # Construct equity curve with 3 distinct drawdown episodes:
        # Episode 1: 100 -> 80 (-20%) -> 120 (recovered)
        # Episode 2: 120 -> 108 (-10%) -> 150 (recovered)
        # Episode 3: 150 -> 135 (-10%, unrecovered at end)
        eq = np.array([100.0, 90.0, 80.0, 100.0, 120.0, 108.0, 150.0, 135.0], dtype=np.float64)
        burke, martin, ui_pct, ex_top2 = compute_extended_risk_metrics_numba(eq, top_n=2)

        m = len(eq)
        cagr_dec = (eq[-1] / eq[0]) ** (252.0 / (m - 1)) - 1.0
        cagr_pct = cagr_dec * 100.0

        # Exact Burke denominator: sqrt(0.20^2 + 0.10^2 + 0.10^2)
        expected_burke = cagr_dec / math.sqrt(0.20**2 + 0.10**2 + 0.10**2)
        self.assertAlmostEqual(burke, expected_burke, places=6)

        # Exact Ulcer Index & Martin Ratio
        peaks = np.maximum.accumulate(eq)
        dds_pct = (peaks - eq) / peaks * 100.0
        expected_ui = math.sqrt(float(np.mean(dds_pct**2)))
        expected_martin = cagr_pct / expected_ui
        self.assertAlmostEqual(ui_pct, expected_ui, places=6)
        self.assertAlmostEqual(martin, expected_martin, places=6)

        # Exact Top-2 positive day exclusion
        rets = eq[1:] / eq[:-1] - 1.0
        sorted_r = np.sort(rets)
        kept = sorted_r[:-2]  # both largest returns are positive (+25%, +38.89%)
        expected_ex_top2 = (float(np.prod(1.0 + kept)) ** (252.0 / (m - 1)) - 1.0) * 100.0
        self.assertAlmostEqual(ex_top2, expected_ex_top2, places=6)
        self.assertLess(ex_top2, cagr_pct)

    def test_top_n_exclusion_does_not_drop_negative_days(self):
        # Monotonically declining curve: all daily returns are negative
        eq = np.array([100.0, 95.0, 90.0, 85.0, 80.0, 75.0], dtype=np.float64)
        _, _, _, ex_top3 = compute_extended_risk_metrics_numba(eq, top_n=3)
        _, headline_cagr, _, _, _, _ = compute_metrics_numba(eq, 0)
        self.assertAlmostEqual(ex_top3, headline_cagr, places=6)

    def test_best_year_exclusion_cagr_and_single_year_guard(self):
        # 3 calendar years (252 trading days each):
        # 2021: +10%, 2022: +100% (best year), 2023: +21%
        r21 = (1.10 ** (1.0 / 252.0)) - 1.0
        r22 = (2.00 ** (1.0 / 252.0)) - 1.0
        r23 = (1.21 ** (1.0 / 252.0)) - 1.0
        rets = np.concatenate([
            np.full(252, r21),
            np.full(252, r22),
            np.full(252, r23),
        ])
        eq = np.concatenate([[1.0], np.cumprod(1.0 + rets)])
        dates = (
            ["2020-12-31"]
            + [f"2021-01-{(i % 28) + 1:02d}" for i in range(252)]
            + [f"2022-01-{(i % 28) + 1:02d}" for i in range(252)]
            + [f"2023-01-{(i % 28) + 1:02d}" for i in range(252)]
        )

        res = compute_best_year_exclusion_cagr(eq, dates)
        self.assertEqual(res["best_year"], "2022")
        self.assertAlmostEqual(res["best_year_ret_pct"], 100.0, places=1)
        # Remaining 2 years: 1.10 * 1.21 = 1.331 over 504 days => geometric mean = sqrt(1.331) - 1 = 15.369%
        expected_cagr = ((1.10 * 1.21) ** 0.5 - 1.0) * 100.0
        self.assertAlmostEqual(res["cagr_ex_best_year"], expected_cagr, places=1)

        # Single-year curve must return None
        single_res = compute_best_year_exclusion_cagr(eq[:200], dates[:200])
        self.assertIsNone(single_res["cagr_ex_best_year"])
        self.assertIsNone(single_res["best_year"])

    def test_full_risk_telemetry_monotonic_exclusions(self):
        rng = np.random.default_rng(7)
        rets = rng.normal(0.0020, 0.010, 756)
        rets[50] = 0.12
        rets[200] = 0.10
        rets[400] = 0.09
        eq = np.concatenate([[1.0], np.cumprod(1.0 + rets)])
        dates = [f"{2020 + i // 252}-06-15" for i in range(len(eq))]
        tel = compute_full_risk_telemetry(eq, dates, top_n=10)
        _, headline_cagr, _, _, _, _ = compute_metrics_numba(eq, 0)

        self.assertGreater(tel["burke"], 0.0)
        self.assertGreater(tel["martin"], 0.0)
        self.assertGreater(tel["ulcer_index_pct"], 0.0)
        self.assertLessEqual(tel["cagr_ex_top20_pct"], tel["cagr_ex_top10_pct"])
        self.assertLessEqual(tel["cagr_ex_top10_pct"], tel["cagr_ex_top5_pct"])
        self.assertLessEqual(tel["cagr_ex_top5_pct"], round(headline_cagr, 2))
        self.assertIsNotNone(tel["cagr_ex_best_year_pct"])
        self.assertIn(tel["best_year"], {"2020", "2021", "2022", "2023"})

    def test_tuw_rolling12m_and_worst_year(self):
        # Episode 1 underwater: 3 days (indices 1,2,3 < 100), recovered at index 4 (105)
        # Episode 2 underwater (tail): 5 days (indices 5..9 < 105)
        short_eq = np.array([100.0, 98.0, 95.0, 99.0, 105.0, 104.0, 102.0, 101.0, 103.0, 104.5], dtype=np.float64)
        tuw, pos_r12, worst_r12 = compute_tuw_and_roll12m_numba(short_eq)
        self.assertEqual(tuw, 5)
        self.assertTrue(math.isnan(pos_r12))
        self.assertTrue(math.isnan(worst_r12))

        # 2 calendar years (252d each): 2022 loses -20%, 2023 gains +50%, plus a 2-day 2021 stub losing -30%
        r22 = (0.80 ** (1.0 / 252.0)) - 1.0
        r23 = (1.50 ** (1.0 / 252.0)) - 1.0
        rets = np.concatenate([[-0.15, -0.18], np.full(252, r22), np.full(252, r23)])
        eq = np.concatenate([[1.0], np.cumprod(1.0 + rets)])
        dates = (
            ["2021-12-29", "2021-12-30", "2021-12-31"]
            + [f"2022-06-{(i % 28) + 1:02d}" for i in range(252)]
            + [f"2023-06-{(i % 28) + 1:02d}" for i in range(252)]
        )
        by = compute_best_year_exclusion_cagr(eq, dates)
        # Stub year 2021 (only 2 days < 20) must be ignored in favor of full year 2022 (-20%)
        self.assertEqual(by["worst_year"], "2022")
        self.assertAlmostEqual(by["worst_year_ret_pct"], -20.0, places=1)

        _, pos_12, worst_12 = compute_tuw_and_roll12m_numba(eq)
        self.assertGreater(pos_12, 0.0)
        self.assertLess(pos_12, 100.0)
        self.assertLess(worst_12, -19.0)

    def test_def_only_cagr_and_whipsaw_drag(self):
        # Build 30-day curve with 4 blocks (plus basket %-weight drift inside Block 3):
        # Block 1 (idx 0..9, 10d, TQQQ): +10% (winning short block -> NOT whipsaw)
        # Block 2 (idx 10..14, 5d, DEF·XLU): -5% total; idx 10 is transition-in day from TQQQ, idx 11..14 are 4 pure DEF days
        # Block 3 (idx 15..26, 12d, DEF·55% TLT + 45% IEF drifting to 50% TLT + 50% IEF): -4% total (same tickers -> 1 block of 12d > 10d -> NOT whipsaw!)
        # Block 4 (idx 27..29, 3d, TQQQ, still open at end): -3% (open tail block -> NOT whipsaw)
        regimes = ["TQQQ"] * 10 + ["DEF"] * 5 + ["DEF"] * 12 + ["TQQQ"] * 3
        assets = (
            ["TQQQ"] * 10
            + ["XLU"] * 5
            + ["55% TLT + 45% IEF"] * 6
            + ["50% TLT + 50% IEF"] * 6
            + ["TQQQ"] * 3
        )

        rets = np.zeros(29, dtype=np.float64)
        # idx 1..9 (9 returns in Block 1): +10%
        rets[0:9] = (1.10 ** (1.0 / 9.0)) - 1.0
        # idx 10..14 (5 returns in Block 2, DEF): -5%
        r_b2 = (0.95 ** (1.0 / 5.0)) - 1.0
        rets[9:14] = r_b2
        # idx 15..26 (12 returns in Block 3, DEF): -4%
        rets[14:26] = (0.96 ** (1.0 / 12.0)) - 1.0
        # idx 27..29 (3 returns in Block 4, open tail): -3%
        rets[26:29] = (0.97 ** (1.0 / 3.0)) - 1.0

        eq = np.concatenate([[1.0], np.cumprod(1.0 + rets)])
        # SGOV earns +4%/yr steady across all days
        r_sgov = (1.04 ** (1.0 / 252.0)) - 1.0
        sgov_eq = np.concatenate([[1.0], np.cumprod(1.0 + np.full(29, r_sgov))])

        dw = compute_def_and_whipsaw_telemetry(eq, regimes=regimes, assets=assets, sgov_eq=sgov_eq)
        # 16 pure DEF days (idx 11..26: 4 days of Block 2 + 12 days of Block 3, excluding transition-in idx 10)
        self.assertEqual(dw["def_active_days"], 16)
        pure_def_factor = ((1.0 + r_b2) ** 4) * 0.96
        expected_def_cagr = ((pure_def_factor ** (252.0 / 16.0)) - 1.0) * 100.0
        self.assertAlmostEqual(dw["def_only_cagr_pct"], round(expected_def_cagr, 2), places=2)
        self.assertAlmostEqual(dw["def_vs_sgov_pct"], round(expected_def_cagr - 4.0, 2), places=1)

        # Weight drift inside Block 3 stays 1 block (12d), so still 1 whipsaw out of 3 completed blocks (33.3%)
        self.assertEqual(dw["whipsaw_count"], 1)
        self.assertAlmostEqual(dw["whipsaw_rate_pct"], 33.3, places=1)
        expected_drag = ((0.95 ** (252.0 / 29.0)) - 1.0) * 100.0
        self.assertAlmostEqual(dw["whipsaw_drag_ppy"], round(expected_drag, 2), places=2)


if __name__ == "__main__":
    unittest.main()
