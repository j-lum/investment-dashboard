"""
Inspect what causes the -65% drawdown inside Markov Path Bootstrap (seed=6000..6004)
"""
import os
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tqqq_def_2step_backtest import download_market_data, precompute_signal_features, compute_defensive_picks
from src.verify_true_path_bootstrap import recompute_features_exact_numba
from src.test_def_hysteresis_and_vr60 import compute_def_scores_and_vr60_numba
from src.test_seam_and_sawtooth_proof_regime import (
    compute_fast_path_independent_features_numba,
    simulate_seam_proof_regime_numba,
)
from src.test_continuous_state_bootstrap_and_walkforward import generate_continuous_state_bootstrap_market_numba

px_c, px_o = download_market_data(use_extended=True, force_download=False)
f = precompute_signal_features(px_c, donchian_window=50)
s_idx = int(f["start_idx"])
_, asset_names = compute_defensive_picks(px_c, 60, 20, 50, 20.0)
cols_11 = asset_names + ["QQQ", "SPY", "HYG", "LQD"]
px_c_11 = px_c[cols_11].values.astype(np.float64)
px_o_7 = px_o[asset_names].values.astype(np.float64)
n = len(px_c_11)
cc_ret_mat = np.zeros((n, 11), dtype=np.float64)
co_ret_mat = np.zeros((n, 7), dtype=np.float64)
for t in range(1, n):
    cc_ret_mat[t] = px_c_11[t] / px_c_11[t - 1] - 1.0
    co_ret_mat[t] = px_o_7[t] / px_c_11[t - 1, :7] - 1.0

rv, vr, sp_d, sp50_d, q50_d, q200_d, cr_c, don_l, bnc_p, rsi_a, fs_m, dp_63, dp_60 = recompute_features_exact_numba(
    px_c_11[:, 7], px_c_11[:, 8], px_c_11[:, 9], px_c_11[:, 10],
    px_c_11[:, 2], px_c_11[:, 3], px_c_11[:, 4], px_c_11[:, 5], 50
)

args = (33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, 1.55, True, True, False, False, True)

for seed in range(6000, 6005):
    syn_c, syn_o = generate_continuous_state_bootstrap_market_numba(cc_ret_mat, co_ret_mat, rv, sp50_d, 40, seed)
    rv_s, vr_s, sp_s, sp50_s, q50_s, q200_s, cr_s, don_s, bnc_s, rsi_s, fs_s, dp63_s, dp60_s = recompute_features_exact_numba(
        syn_c[:, 7], syn_c[:, 8], syn_c[:, 9], syn_c[:, 10],
        syn_c[:, 2], syn_c[:, 3], syn_c[:, 4], syn_c[:, 5], 50
    )
    vr60_s, _, _ = compute_def_scores_and_vr60_numba(rv_s, syn_c[:, 2], syn_c[:, 3], syn_c[:, 4], syn_c[:, 5])
    q20_s, r5_s, dd15_s = compute_fast_path_independent_features_numba(syn_c[:, 7])
    eq_s, st_s, ast_s, _ = simulate_seam_proof_regime_numba(
        s_idx, rv_s, vr_s, vr60_s, sp_s, sp50_s, q50_s, q200_s, q20_s, r5_s, dd15_s, don_s, bnc_s, dp60_s, syn_c[:, :7], syn_o, *args
    )
    peak = np.maximum.accumulate(eq_s)
    dd = (eq_s / peak - 1.0) * 100.0
    trough_j = int(np.argmin(dd))
    peak_j = int(np.argmax(eq_s[:trough_j + 1]))
    loc0 = s_idx + 1
    st_slice = st_s[loc0 + peak_j : loc0 + trough_j + 1]
    ast_slice = ast_s[loc0 + peak_j : loc0 + trough_j + 1]
    vals, counts = np.unique(ast_slice, return_counts=True)
    dom_ast = asset_names[vals[np.argmax(counts)]]
    q_dd = (syn_c[loc0 + trough_j, 7] / syn_c[loc0 + peak_j, 7] - 1.0) * 100.0
    print(
        f"Seed {seed}: MaxDD={dd[trough_j]:.2f}% | Peak idx {peak_j} -> Trough {trough_j} ({trough_j - peak_j}d) | "
        f"Risk-On: {np.mean(st_slice > 0)*100:.1f}% | Dom Asset: {dom_ast} | QQQ chg in window: {q_dd:+.1f}% | "
        f"SPY200 min/med: {np.min(sp_s[loc0+peak_j:loc0+trough_j+1]):.1f}% / {np.median(sp_s[loc0+peak_j:loc0+trough_j+1]):.1f}% | "
        f"RVol med/max: {np.median(rv_s[loc0+peak_j:loc0+trough_j+1]):.1f}% / {np.max(rv_s[loc0+peak_j:loc0+trough_j+1]):.1f}%"
    )
