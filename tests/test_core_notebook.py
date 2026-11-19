import unittest
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "Core_Strategies_Weekly_Rotation.ipynb"


class TestCoreNotebook(unittest.TestCase):
    def test_notebook_exists_and_valid_json(self):
        self.assertTrue(NOTEBOOK_PATH.exists(), f"Notebook not found at {NOTEBOOK_PATH}")
        with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertIn("cells", nb)
        self.assertGreater(len(nb["cells"]), 5)

    def test_standalone_colab_ready(self):
        with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
            nb = json.load(f)
        code_sources = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        self.assertNotIn("from src", code_sources, "Notebook must not import from local src/ package")
        self.assertNotIn("import src", code_sources, "Notebook must not import local src/ package")
        self.assertNotIn("from dashboard_data", code_sources, "Notebook must not depend on dashboard_data.py")
        self.assertNotIn("from tqqq_def_2step_backtest", code_sources, "Notebook must not depend on tqqq_def_2step_backtest.py")

    def test_default_weekly_rotation(self):
        with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
            nb = json.load(f)
        code_sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        has_weekly_rot = any('ACTIVE_STRATEGY_KEY = "2state_weekly_rot"' in s for s in code_sources)
        self.assertTrue(has_weekly_rot, "Notebook must default to 2state_weekly_rot")

    def test_final_cell_outputs(self):
        with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
            nb = json.load(f)
        final_cell = nb["cells"][-1]
        self.assertEqual(final_cell["cell_type"], "code")
        self.assertIn("outputs", final_cell)
        output_text = "".join(
            out.get("text", "") if isinstance(out.get("text", ""), str) else "".join(out.get("text", []))
            for out in final_cell["outputs"]
        )
        self.assertIn("1. WHAT TRADES TO DO NEXT", output_text)
        self.assertIn("2. HOW PROFITABLE THIS BLOCK WAS COMPARED TO HOLDING SGOV, QQQ, TQQQ, AND OTHER STRATEGIES", output_text)
        self.assertIn("SGOV", output_text)
        self.assertIn("QQQ", output_text)
        self.assertIn("TQQQ", output_text)


if __name__ == "__main__":
    unittest.main()
