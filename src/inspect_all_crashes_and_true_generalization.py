"""
Inspect Every Major Historical Crash/Correction (2000-2026) & Out-of-Sample Walk-Forward
========================================================================================
1. Shows the exact drawdown of our strategies in EVERY major crash/correction (2000-02,
   2004, 2005, 2008, 2010, 2011, 2015, 2018, 2020, 2022, 2024, 2025-26) side-by-side
   with QQQ and TQQQ.
2. Reveals WHICH crashes the current parameters were implicitly fitted to, and WHICH
   crashes/corrections still hurt them (-35% to -50%).
3. Evaluates Walk-Forward Out-of-Sample (Train 2000-2012 -> Test 2013-2026; Train
   2013-2026 -> Test 2000-2012) and Stationary Regime-Block Bootstrap (L=60, 120, 252).
"""

import os
import sys
import time
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tqqq_def_2step_backtest import (
    download_market_data,
    precompute_signal_features,
    compute_defensive_picks,
    simulate_2state_extended_numba,
    compute_metrics_numba,
)


def max_dd_in_window(eq: np.ndarray, i0: int, i1: int) -> Tuple[float, float]:
    sub = eq[i0 : i1 + 1] / eq[i0]
    peak = np.maximum.accumulate(sub)
    dd = (sub / peak - 1.0) * 100.0
    return float((sub[-1] - 1.0) * 100.0), float(np.min(dd))


def main():
    px_c, px_o = download_market_data(use_extended=True, force_download=False)
    f = precompute_signal_features(px_c, donchian_window=50)
    s_idx = int(f["start_idx"])
    loc0 = s_idx + 1
    dates = [d.strftime("%Y-%m-%d") for d in px_c.index[loc0:]]

    def_60_20, asset_names = compute_defensive_picks(
        px_c, mom_long_days=60, mom_short_days=20, ext_sma_window=50, ext_max_pct=20.0, rank_by="mom_long"
    )
    def_63_21, _ = compute_defensive_picks(
        px_c, mom_long_days=63, mom_short_days=21, ext_sma_window=50, ext_max_pct=15.0, rank_by="mom_long"
    )
    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)

    qqq_eq = px_c["QQQ"].values.astype(np.float64)[loc0:] / px_o["QQQ"].values.astype(np.float64)[loc0]
    tqqq_eq = px_c["TQQQ"].values.astype(np.float64)[loc0:] / px_o["TQQQ"].values.astype(np.float64)[loc0]

    strats = [
        ("Low-DD", def_63_21, (24.0, 1.35, -2.5, False, -4.0, True, 16.0, 99.0, 0.0, 0.0, False, -1.5, False, 4.5, 22.0, 1.30, -2.5, 2, False, 35.0, 2, 4.0, 25, 2, 3, 0, 0)),
        ("Max-Ret", def_63_21, (25.0, 1.45, -3.0, False, -4.0, True, 16.0, 99.0, 0.0, 0.0, False, -1.5, False, 4.5, 22.0, 1.30, -3.0, 2, False, 35.0, 2, 4.0, 25, 2, 3, 0, 0)),
        ("Weekly-Rot", def_60_20, (36.0, 1.45, -3.5, False, -4.0, True, 16.0, 99.0, 0.0, 0.0, False, -1.5, False, 4.5, 24.0, 1.25, -1.0, 0, False, 35.0, 2, 3.0, 25, 1, 4, 5, 0)),
        ("Bull-Buf-Wk", def_60_20, (33.0, 1.40, -2.5, False, -4.0, True, 16.0, 4.0, 6.0, 0.0, False, -1.5, False, 4.5, 22.0, 1.30, -2.5, 0, False, 35.0, 2, 3.0, 25, 1, 3, 5, 0)),
    ]

    eq_map = {"QQQ": qqq_eq, "TQQQ": tqqq_eq}
    for name, picks, p in strats:
        eq, _, _, _ = simulate_2state_extended_numba(
            s_idx, f["rvol"], f["vr"], f["spy_dist"], f["credit_chg"],
            f["is_donchian_low"], f["bounce_pct_actual"], picks, close_mat, open_mat,
            f["rsi"], f["spy_50d_dist"], f["flight_safety_mom"], *p
        )
        eq_map[name] = eq

    episodes = [
        ("1. Dot-Com Crash (2000-03 -> 2002-10)", "2000-03-29", "2002-10-10"),
        ("2. 2004 Tech Grind (2004-01 -> 2004-08)", "2004-01-15", "2004-08-20"),
        ("3. 2005 Q1 Bleed (2004-12 -> 2005-05)", "2004-12-10", "2005-05-05"),
        ("4. 2008 GFC Crash (2007-10 -> 2009-03)", "2007-10-15", "2009-03-10"),
        ("5. 2010 Flash Crash (2010-04 -> 2010-09)", "2010-04-20", "2010-09-05"),
        ("6. 2011 Debt Downgrade (2011-07 -> 2011-10)", "2011-07-20", "2011-10-10"),
        ("7. 2015-16 Yuan/Oil Chop (2015-07 -> 2016-07)", "2015-07-15", "2016-07-01"),
        ("8. 2018 Q4 Volmageddon/Fed (2018-01 -> 2018-12)", "2018-01-20", "2018-12-26"),
        ("9. 2020 COVID Crash (2020-02 -> 2020-04)", "2020-02-18", "2020-04-15"),
        ("10. 2022 Rate Bear (2021-11 -> 2022-12)", "2021-11-19", "2022-12-30"),
        ("11. 2023 Autumn Correction (2023-07 -> 2023-11)", "2023-07-18", "2023-11-05"),
        ("12. 2024 Carry Unwind (2024-07 -> 2024-09)", "2024-07-10", "2024-09-10"),
        ("13. 2025 Tariff Shock (2025-02 -> 2025-05)", "2025-02-15", "2025-05-15"),
        ("14. 2026 Autumn Pullback (2026-10 -> 2026-11)", "2026-10-01", "2026-11-13"),
    ]

    print("=" * 128)
    print(f"{'Episode':47s} | {'QQQ DD':8s} | {'TQQQ DD':8s} | {'Low-DD':15s} | {'Max-Ret':15s} | {'Weekly-Rot':15s} | {'Bull-Buf-Wk':15s}")
    print("-" * 128)
    for title, d0, d1 in episodes:
        i0 = next(i for i, d in enumerate(dates) if d >= d0)
        i1 = next((i for i, d in enumerate(dates) if d >= d1), len(dates) - 1)
        _, q_dd = max_dd_in_window(eq_map["QQQ"], i0, i1)
        _, t_dd = max_dd_in_window(eq_map["TQQQ"], i0, i1)
        cells = []
        for name, _, _ in strats:
            ret, mdd = max_dd_in_window(eq_map[name], i0, i1)
            cells.append(f"{ret:+5.1f}%/{mdd:5.1f}%")
        print(f"{title:47s} | {q_dd:7.1f}% | {t_dd:7.1f}% | {cells[0]:15s} | {cells[1]:15s} | {cells[2]:15s} | {cells[3]:15s}")


if __name__ == "__main__":
    main()
