"""
Inspect Daily Telemetry in Jan-Apr 2005 (-37.2%) and Oct-Nov 2026 (-35.55%)
"""
import os
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tqqq_def_2step_backtest import download_market_data, precompute_signal_features
from src.test_def_hysteresis_and_vr60 import compute_def_scores_and_vr60_numba

px_c, px_o = download_market_data(use_extended=True, force_download=False)
f = precompute_signal_features(px_c, donchian_window=50)
dates = [d.strftime("%Y-%m-%d") for d in px_c.index]
qqq_s = px_c["QQQ"]
qqq_50d = ((qqq_s / qqq_s.rolling(50).mean() - 1.0) * 100.0).fillna(0.0).values
qqq_200d = ((qqq_s / qqq_s.rolling(200).mean() - 1.0) * 100.0).fillna(0.0).values
vr_60, _, _ = compute_def_scores_and_vr60_numba(
    f["rvol"],
    px_c["TLT"].values.astype(np.float64),
    px_c["GLD"].values.astype(np.float64),
    px_c["XLU"].values.astype(np.float64),
    px_c["XLE"].values.astype(np.float64),
)

print("=== Jan 2005 Breakdown ===")
for i, d in enumerate(dates):
    if "2004-12-28" <= d <= "2005-02-05":
        print(f"{d} | QQQ {px_c['QQQ'].iloc[i]:6.2f} | RVol={f['rvol'][i]:5.2f}% | VR252={f['vr'][i]:4.2f} | VR60={vr_60[i]:4.2f} | SPY200={f['spy_dist'][i]:+5.2f}% | SPY50={f['spy_50d_dist'][i]:+5.2f}% | QQQ50={qqq_50d[i]:+5.2f}% | QQQ200={qqq_200d[i]:+5.2f}% | Don50={f['is_donchian_low'][i]}")

print("\n=== Oct-Nov 2026 Breakdown ===")
for i, d in enumerate(dates):
    if "2026-10-05" <= d <= "2026-11-13":
        print(f"{d} | QQQ {px_c['QQQ'].iloc[i]:6.2f} | RVol={f['rvol'][i]:5.2f}% | VR252={f['vr'][i]:4.2f} | VR60={vr_60[i]:4.2f} | SPY200={f['spy_dist'][i]:+5.2f}% | SPY50={f['spy_50d_dist'][i]:+5.2f}% | QQQ50={qqq_50d[i]:+5.2f}% | QQQ200={qqq_200d[i]:+5.2f}% | Don50={f['is_donchian_low'][i]}")
