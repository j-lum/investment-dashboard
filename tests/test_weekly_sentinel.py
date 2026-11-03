import unittest
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from check_weekly_signal import run_sentinel, compute_block_stats


class TestWeeklySentinel(unittest.TestCase):
    def test_compute_block_stats(self):
        blocks = [
            {"return_pct": 10.0, "regime": "TQQQ"},
            {"return_pct": -5.0, "regime": "TQQQ"},
            {"return_pct": 20.0, "regime": "DEF"},
        ]
        stats = compute_block_stats(blocks)
        self.assertEqual(stats["count"], 3)
        self.assertEqual(stats["wins"], 2)
        self.assertEqual(stats["losses"], 1)
        self.assertAlmostEqual(stats["win_rate"], 66.7, places=1)
        self.assertAlmostEqual(stats["avg_win"], 15.0, places=2)
        self.assertAlmostEqual(stats["avg_loss"], -5.0, places=2)
        self.assertAlmostEqual(stats["payoff"], 3.0, places=2)

    def test_sentinel_execution(self):
        # Run sentinel with save_status=False
        code = run_sentinel(force_refresh=False, json_only=True, save_status=False)
        self.assertIn(code, [0, 2])


if __name__ == "__main__":
    unittest.main()
