"""
Inspect Daily Telemetry in May-Aug 2010 & Test Clean Multi-Era / Out-of-Sample Generalization
"""
import os
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tqqq_def_2step_backtest import download_market_data, precompute_signal_features, compute_defensive_picks

px_c, px_o = download_market_data(use_extended=True, force_download=False)
f = precompute_signal_features(px_c, donchian_window=50)
s_idx = int(f["start_idx"])
loc0 = s_idx + 1
dates = [d.strftime("%Y-%m-%d") for d in px_c.index]
qqq_s = px_c["QQQ"]
qqq_50d = ((qqq_s / qqq_s.rolling(50).mean() - 1.0) * 100.0).fillna(0.0).values
def_60_20, names = compute_defensive_picks(px_c, 60, 20, 50, 20.0)
def_63_21, _ = compute_defensive_picks(px_c, 63, 21, 50, 15.0)
def_90_30, _ = compute_defensive_picks(px_c, 90, 30, 50, 15.0)

for i, d in enumerate(dates):
    if "2010-04-23" <= d <= "2010-05-12":
        q_ret = (px_c["QQQ"].iloc[i] / px_c["QQQ"].iloc[i-1] - 1)*100
        t_ret = (px_c["TQQQ"].iloc[i] / px_c["TQQQ"].iloc[i-1] - 1)*100
        print(f"{d} | QQQ {q_ret:+5.2f}% | TQQQ {t_ret:+6.2f}% | RVol={f['rvol'][i]:5.2f}% | VR={f['vr'][i]:4.2f} | SPY200={f['spy_dist'][i]:+5.2f}% | SPY50={f['spy_50d_dist'][i]:+5.2f}% | QQQ50={qqq_50d[i]:+5.2f}% | Don50={f['is_donchian_low'][i]}")
