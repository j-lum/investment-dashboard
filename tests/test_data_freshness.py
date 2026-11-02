import unittest
import pandas as pd
from pathlib import Path
from src.tqqq_def_2step_backtest import (
    check_market_data_freshness,
    get_latest_market_session,
    download_market_data,
    ALL_TICKERS,
)

class TestMarketDataFreshness(unittest.TestCase):
    def test_get_latest_market_session(self):
        latest = get_latest_market_session("QQQ")
        if latest is not None:
            self.assertRegex(latest, r"^\d{4}-\d{2}-\d{2}$")

    def test_check_freshness_structure(self):
        status = check_market_data_freshness(use_extended=True)
        self.assertIn("is_up_to_date", status)
        self.assertIn("cached_last_date", status)
        self.assertIn("latest_market_date", status)
        self.assertIn("probe_ok", status)
        self.assertIn("reason", status)

    def test_download_market_data_loads_clean_matrices(self):
        px_c, px_o = download_market_data(use_extended=True)
        self.assertIsInstance(px_c, pd.DataFrame)
        self.assertIsInstance(px_o, pd.DataFrame)
        self.assertIsInstance(px_c.index, pd.DatetimeIndex)
        self.assertIn("TQQQ", px_c.columns)
        self.assertIn("QQQ", px_c.columns)
        self.assertIn("SPY", px_c.columns)
        self.assertGreater(len(px_c), 6500)
        self.assertEqual(len(px_c), len(px_o))

    def test_dashboard_engine_next_signal(self):
        from src.dashboard_data import DashboardEngine
        engine = DashboardEngine(use_extended=True)
        self.assertGreater(len(engine.base_payload["strategies"]), 0)
        strat = engine.base_payload["strategies"][0]
        self.assertIn("next_signal", strat)
        next_sig = strat["next_signal"]
        self.assertIn("has_change", next_sig)
        self.assertIn("current_regime", next_sig)
        self.assertIn("next_regime", next_sig)
        self.assertIn("current_asset", next_sig)
        self.assertIn("next_asset", next_sig)
        self.assertIn("trigger_reason", next_sig)

if __name__ == "__main__":
    unittest.main()
