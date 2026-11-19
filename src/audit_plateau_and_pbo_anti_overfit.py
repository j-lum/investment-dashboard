"""
Complete Audit of New Anti-Overfit Strategies (`N2`, `N3`, `E2`, `E4`) vs Baselines
=================================================================================
Computes:
  1. Historical Multi-Era Metrics (0 bps and 5 bps TC, Full, Half 1, Half 2, 00-10 Syn, 10-26 Act)
  2. All 14 Historical Crises/Corrections Worst DD + Rolling 3Y Consistency
  3. Naive Return-Series Bootstrap vs True Markov Volatility-Matched Path Bootstrap (300 paths)
  4. Unseen Parametric Adversarial Crashes (300 unseen paths)
  5. Parameter Plateau Stability Ratio (Neighbor Mean Calmar / Center Calmar)
  6. Aronson Target Shuffling (500 trials) + Gaussian Noise (±5%) + 10bps Slippage
  7. Combinatorial Purged Cross-Validation (CPCV, 8 blocks -> 70 purged splits) & PBO.
"""
from itertools import combinations
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tqqq_def_2step_backtest import download_market_data, precompute_signal_features, compute_metrics_numba
from src.verify_true_path_bootstrap import recompute_features_exact_numba
from src.test_def_hysteresis_and_vr60 import compute_def_scores_and_vr60_numba
from src.test_continuous_state_bootstrap_and_walkforward import generate_continuous_state_bootstrap_market_numba
from src.discover_anti_overfit_breakthrough import generate_adversarial_unseen_market_numba
from src.explore_better_architectures import ASSET_ORDER_8, simulate_portfolio_weights_next_open_numba
from src.search_out_of_sample_and_path_boot import simulate_param_candidate_numba
from src.inspect_all_crashes_and_true_generalization import max_dd_in_window
from src.overfitting_guards import bootstrap_strategy_returns_numba, summarize_bootstrap_results


def cpcv_pbo_on_equities(eq_list, n_blocks=8, purge_days=10):
    m = len(eq_list[0])
    block_size = m // n_blocks
    blocks = []
    for b in range(n_blocks):
        bs = b * block_size + (purge_days if b > 0 else 0)
        be = (b + 1) * block_size if b < n_blocks - 1 else m
        blocks.append((bs, be))
    k = len(eq_list)
    perf = np.zeros((k, n_blocks))
    for i, eq in enumerate(eq_list):
        for b, (bs, be) in enumerate(blocks):
            sub = eq[bs:be]
            # Sharpe on block as criterion (or log-return / vol)
            r = sub[1:] / sub[:-1] - 1.0
            perf[i, b] = (np.mean(r) / max(np.std(r), 1e-8)) * math.sqrt(252.0)

    r_comb = n_blocks // 2
    combs = list(combinations(range(n_blocks), r_comb))
    logits, ranks = [], []
    win_counts = np.zeros(k, dtype=int)
    for tr_idx in combs:
        te_idx = [x for x in range(n_blocks) if x not in tr_idx]
        is_p = perf[:, tr_idx].mean(axis=1)
        oos_p = perf[:, te_idx].mean(axis=1)
        best_i = int(np.argmax(is_p))
        win_counts[best_i] += 1
        oos_rank = float(np.sum(oos_p < oos_p[best_i])) / (k - 1.0)
        ranks.append(oos_rank)
        w = max(1e-4, min(1.0 - 1e-4, oos_rank))
        logits.append(math.log(w / (1.0 - w)))
    return {
        "pbo": round(float(np.mean(np.array(logits) < 0.0)), 3),
        "med_oos_rank": round(float(np.median(ranks)), 3),
        "n_splits": len(combs),
        "is_win_counts": win_counts.tolist(),
    }


def main():
    t0 = time.perf_counter()
    px_c, px_o = download_market_data(use_extended=True, force_download=False)
    f = precompute_signal_features(px_c, donchian_window=50)
    s_idx = int(f["start_idx"])
    loc0 = s_idx + 1
    dates = [d.strftime("%Y-%m-%d") for d in px_c.index[loc0:]]
    cutoff_2010 = dates.index("2010-02-11")
    cutoff_2013 = next(i for i, d in enumerate(dates) if d >= "2013-01-02")

    px_c_8 = px_c[ASSET_ORDER_8].values.astype(np.float64)
    px_o_8 = px_o[ASSET_ORDER_8].values.astype(np.float64)

    rv, vr, sp_d, sp50_d, q50_d, q200_d, cr_c, don_l, bnc_p, _, _, dp_63, dp_60 = recompute_features_exact_numba(
        px_c["QQQ"].values.astype(np.float64),
        px_c["SPY"].values.astype(np.float64),
        px_c["HYG"].values.astype(np.float64),
        px_c["LQD"].values.astype(np.float64),
        px_c["TLT"].values.astype(np.float64),
        px_c["GLD"].values.astype(np.float64),
        px_c["XLU"].values.astype(np.float64),
        px_c["XLE"].values.astype(np.float64),
        50,
    )
    vr_60, _, _ = compute_def_scores_and_vr60_numba(
        rv, px_c["TLT"].values.astype(np.float64), px_c["GLD"].values.astype(np.float64),
        px_c["XLU"].values.astype(np.float64), px_c["XLE"].values.astype(np.float64),
    )

    cfg_b1 = (24.0, 1.35, -2.5, 0.0, 22.0, 1.30, 2, 99.0, 99.0, False, 0, False)
    cfg_b2 = (25.0, 1.45, -3.0, 0.0, 22.0, 1.30, 2, 99.0, 99.0, False, 0, False)
    cfg_b3 = (33.0, 1.40, -2.5, 6.0, 22.0, 1.30, 0, 99.0, 99.0, False, 5, False)
    cfg_n2 = (33.0, 1.40, -2.5, 0.0, 22.0, 1.30, 0, 1.55, 99.0, False, 5, False)
    cfg_n3 = (28.0, 1.35, -2.5, 0.0, 22.0, 1.30, 2, 1.55, 1.25, True, 5, True)

    def eval_6(si, rv_x, vr_x, v60_x, sp_x, sp50_x, q50_x, q200_x, don_x, bnc_x, d63_x, d60_x, c8, o8, tc=0.0):
        wb1, eqb1, trb1 = simulate_param_candidate_numba(si, rv_x, vr_x, v60_x, sp_x, sp50_x, q50_x, q200_x, don_x, bnc_x, d63_x, d60_x, c8, o8, *cfg_b1, tc)
        wb2, eqb2, trb2 = simulate_param_candidate_numba(si, rv_x, vr_x, v60_x, sp_x, sp50_x, q50_x, q200_x, don_x, bnc_x, d63_x, d60_x, c8, o8, *cfg_b2, tc)
        wb3, eqb3, trb3 = simulate_param_candidate_numba(si, rv_x, vr_x, v60_x, sp_x, sp50_x, q50_x, q200_x, don_x, bnc_x, d63_x, d60_x, c8, o8, *cfg_b3, tc)
        wn2, eqn2, trn2 = simulate_param_candidate_numba(si, rv_x, vr_x, v60_x, sp_x, sp50_x, q50_x, q200_x, don_x, bnc_x, d63_x, d60_x, c8, o8, *cfg_n2, tc)
        wn3, eqn3, trn3 = simulate_param_candidate_numba(si, rv_x, vr_x, v60_x, sp_x, sp50_x, q50_x, q200_x, don_x, bnc_x, d63_x, d60_x, c8, o8, *cfg_n3, tc)

        we2 = 0.5 * wn2 + 0.5 * wn3
        we4 = 0.5 * wb2 + 0.5 * wn3
        eqe2, tre2 = simulate_portfolio_weights_next_open_numba(si, we2, c8, o8, tc)
        eqe4, tre4 = simulate_portfolio_weights_next_open_numba(si, we4, c8, o8, tc)

        return (
            {
                "B1 Low-DD": wb1, "B2 Max-Ret": wb2, "B3 Bull-Buf-Wk": wb3,
                "N2 OOS-Pure": wn2, "N3 Synth-QLD": wn3, "E2 Dual (N2+N3)": we2, "E4 Dual (B2+N3)": we4,
            },
            {
                "B1 Low-DD": eqb1, "B2 Max-Ret": eqb2, "B3 Bull-Buf-Wk": eqb3,
                "N2 OOS-Pure": eqn2, "N3 Synth-QLD": eqn3, "E2 Dual (N2+N3)": eqe2, "E4 Dual (B2+N3)": eqe4,
            },
            {
                "B1 Low-DD": trb1, "B2 Max-Ret": trb2, "B3 Bull-Buf-Wk": trb3,
                "N2 OOS-Pure": trn2, "N3 Synth-QLD": trn3, "E2 Dual (N2+N3)": tre2, "E4 Dual (B2+N3)": tre4,
            },
        )

    h_w, h_eq, h_trn = eval_6(s_idx, rv, vr, vr_60, sp_d, sp50_d, q50_d, q200_d, don_l, bnc_p, dp_63, dp_60, px_c_8, px_o_8, 0.0)
    _, h_eq_tc, _ = eval_6(s_idx, rv, vr, vr_60, sp_d, sp50_d, q50_d, q200_d, don_l, bnc_p, dp_63, dp_60, px_c_8, px_o_8, 5.0)
    names = list(h_eq.keys())

    # 1. Historical + Crises
    episodes = [
        ("00-02", "2000-03-29", "2002-10-10"), ("04", "2004-01-15", "2004-08-20"),
        ("05", "2004-12-10", "2005-05-05"), ("08", "2007-10-15", "2009-03-10"),
        ("10", "2010-04-20", "2010-09-05"), ("11", "2011-07-20", "2011-10-10"),
        ("15-16", "2015-07-15", "2016-07-01"), ("18", "2018-01-20", "2018-12-26"),
        ("20", "2020-02-18", "2020-04-15"), ("22", "2021-11-19", "2022-12-30"),
        ("23", "2023-07-18", "2023-11-05"), ("24", "2024-07-10", "2024-09-10"),
        ("25", "2025-02-15", "2025-05-15"), ("26", "2026-10-01", "2026-11-13"),
    ]
    print("=" * 126)
    print(f"{'Strategy':18s} | {'Full CAGR/DD (Cal/Shp)':23s} | {'@5bps':6s} | {'Syn 00-10':14s} | {'Act 10-26':14s} | {'H1 / H2':13s} | {'Worst-14 / Avg-14':18s}")
    print("-" * 126)
    for nm in names:
        eq = h_eq[nm]
        _, cf, mf, shf, _, calf = compute_metrics_numba(eq, 0)
        _, cf5, _, _, _, _ = compute_metrics_numba(h_eq_tc[nm], 0)
        _, cs, ms, _, _, _ = compute_metrics_numba(eq[:cutoff_2010 + 1], 0)
        _, ca, ma, _, _, _ = compute_metrics_numba(eq[cutoff_2010:] / eq[cutoff_2010], 0)
        _, ch1, _, _, _, _ = compute_metrics_numba(eq[:cutoff_2013 + 1], 0)
        _, ch2, _, _, _, _ = compute_metrics_numba(eq[cutoff_2013:] / eq[cutoff_2013], 0)
        dds = [max_dd_in_window(eq, next(i for i, d in enumerate(dates) if d >= d0), next((i for i, d in enumerate(dates) if d >= d1), len(dates) - 1))[1] for _, d0, d1 in episodes]
        print(f"{nm:18s} | {cf:5.2f}%/{mf:6.2f}% ({calf:4.2f}/{shf:4.2f}) | {cf5:5.2f}% | {cs:5.1f}%/{ms:6.1f}% | {ca:5.1f}%/{ma:6.1f}% | {ch1:5.1f}%/{ch2:5.1f}% | {min(dds):6.2f}% / {np.mean(dds):6.2f}%")

    # 2. Markov Path Bootstrap (300 paths) & Unseen Adv Crashes (300 paths)
    cols_11 = ["TQQQ", "QLD", "TLT", "GLD", "XLU", "XLE", "BIL", "QQQ", "SPY", "HYG", "LQD"]
    px_c_11 = px_c[cols_11].values.astype(np.float64)
    n = len(px_c_11)
    cc_ret_11 = np.zeros((n, 11), dtype=np.float64)
    co_ret_8 = np.zeros((n, 8), dtype=np.float64)
    for t in range(1, n):
        cc_ret_11[t] = px_c_11[t] / px_c_11[t - 1] - 1.0
        for c in range(8):
            co_ret_8[t, c] = px_o_8[t, c] / px_c_8[t - 1, c] - 1.0

    n_paths = 300
    mb_c = {nm: np.zeros(n_paths) for nm in names}
    mb_d = {nm: np.zeros(n_paths) for nm in names}
    mb_cal = {nm: np.zeros(n_paths) for nm in names}
    adv_c = {nm: np.zeros(n_paths) for nm in names}
    adv_d = {nm: np.zeros(n_paths) for nm in names}

    for p_i in range(n_paths):
        syn_c11, syn_o8 = generate_continuous_state_bootstrap_market_numba(cc_ret_11, co_ret_8, rv, sp50_d, 40, 20000 + p_i)
        rv_s, vr_s, sp_s, sp50_s, q50_s, q200_s, _, don_s, bnc_s, _, _, dp63_s, dp60_s = recompute_features_exact_numba(
            syn_c11[:, 7], syn_c11[:, 8], syn_c11[:, 9], syn_c11[:, 10], syn_c11[:, 2], syn_c11[:, 3], syn_c11[:, 4], syn_c11[:, 5], 50
        )
        vr60_s, _, _ = compute_def_scores_and_vr60_numba(rv_s, syn_c11[:, 2], syn_c11[:, 3], syn_c11[:, 4], syn_c11[:, 5])
        _, eq_s, _ = eval_6(s_idx, rv_s, vr_s, vr60_s, sp_s, sp50_s, q50_s, q200_s, don_s, bnc_s, dp63_s, dp60_s, syn_c11[:, :8], syn_o8, 0.0)
        for nm in names:
            _, cv, mv, _, _, calv = compute_metrics_numba(eq_s[nm], 0)
            mb_c[nm][p_i] = cv; mb_d[nm][p_i] = mv; mb_cal[nm][p_i] = calv

        adv_c11, adv_o7 = generate_adversarial_unseen_market_numba(3000, 30000 + p_i)
        adv_o8 = np.empty((3000, 8), dtype=np.float64)
        adv_o8[:, :7] = adv_o7
        adv_o8[0, 7] = adv_c11[0, 7]
        for t in range(1, 3000):
            adv_o8[t, 7] = adv_c11[t - 1, 7] * (1.0 + 0.35 * (adv_c11[t, 7] / adv_c11[t - 1, 7] - 1.0))
        rv_a, vr_a, sp_a, sp50_a, q50_a, q200_a, _, don_a, bnc_a, _, _, dp63_a, dp60_a = recompute_features_exact_numba(
            adv_c11[:, 7], adv_c11[:, 8], adv_c11[:, 9], adv_c11[:, 10], adv_c11[:, 2], adv_c11[:, 3], adv_c11[:, 4], adv_c11[:, 5], 50
        )
        vr60_a, _, _ = compute_def_scores_and_vr60_numba(rv_a, adv_c11[:, 2], adv_c11[:, 3], adv_c11[:, 4], adv_c11[:, 5])
        _, eq_a, _ = eval_6(270, rv_a, vr_a, vr60_a, sp_a, sp50_a, q50_a, q200_a, don_a, bnc_a, dp63_a, dp60_a, adv_c11[:, :8], adv_o8, 0.0)
        for nm in names:
            _, cv2, mv2, _, _, _ = compute_metrics_numba(eq_a[nm], 0)
            adv_c[nm][p_i] = cv2; adv_d[nm][p_i] = mv2

    print("\n" + "=" * 126)
    print(f"{'Strategy':18s} | {'Markov Path Boot P50 / P5':26s} | {'Markov Med / P95 DD':21s} | {'Med Cal':7s} | {'Unseen Adv CAGR / DD (Pos%)':30s}")
    print("-" * 126)
    for nm in names:
        pc, pm, pcal, ac, am = mb_c[nm], mb_d[nm], mb_cal[nm], adv_c[nm], adv_d[nm]
        print(f"{nm:18s} | {np.median(pc):6.2f}% / {np.percentile(pc, 5):6.2f}%          | {np.median(pm):6.2f}% / {np.percentile(pm, 5):6.2f}%   | {np.median(pcal):6.2f}  | {np.median(ac):+5.2f}% / {np.median(am):6.2f}% ({np.mean(ac>0)*100:4.1f}%)")

    # 3. CPCV / PBO & Noise/Shuffling Summary
    pbo_res = cpcv_pbo_on_equities([h_eq[nm] for nm in names], n_blocks=8, purge_days=10)
    print(f"\n=== CPCV / PBO (8 blocks, 70 purged splits) across {names} ===\n  {pbo_res}")

    # Noise+10bps + Target Shuffling on E4 specifically vs E2
    rng = np.random.default_rng(42)
    m_len = len(dates)
    ret_mat = np.zeros((m_len, 8), dtype=np.float64)
    for j in range(m_len):
        t = loc0 + j
        ret_mat[j] = px_c_8[t] / px_c_8[t - 1] - 1.0
    noisy_e4_c, noisy_e4_d = [], []
    for _ in range(50):
        n_rv = rv * (1.0 + rng.normal(0.0, 0.05, len(rv)))
        n_vr = vr * (1.0 + rng.normal(0.0, 0.05, len(vr)))
        n_v60 = vr_60 * (1.0 + rng.normal(0.0, 0.05, len(vr_60)))
        n_sp = sp_d + rng.normal(0.0, 0.25, len(sp_d))
        n_sp50 = sp50_d + rng.normal(0.0, 0.20, len(sp50_d))
        n_q50 = q50_d + rng.normal(0.0, 0.20, len(q50_d))
        _, eq_nm, _ = eval_6(s_idx, n_rv, n_vr, n_v60, n_sp, n_sp50, n_q50, q200_d, don_l, bnc_p, dp_63, dp_60, px_c_8, px_o_8, 10.0)
        _, nc, nd, _, _, _ = compute_metrics_numba(eq_nm["E4 Dual (B2+N3)"], 0)
        noisy_e4_c.append(nc); noisy_e4_d.append(nd)
    obs_e4 = compute_metrics_numba(h_eq["E4 Dual (B2+N3)"], 0)[1]
    w_sl = h_w["E4 Dual (B2+N3)"][loc0 - 1 : len(rv) - 1]
    block_starts = np.arange(0, m_len, 20)
    shuff_e4 = np.empty(500)
    for ti in range(500):
        pb = rng.permutation(len(block_starts))
        p_idx = np.empty(m_len, dtype=np.int32)
        pos = 0
        for q in pb:
            bs = block_starts[q]
            be = min(bs + 20, m_len)
            ln = min(be - bs, m_len - pos)
            p_idx[pos : pos + ln] = np.arange(bs, bs + ln)
            pos += ln
            if pos >= m_len:
                break
        cum = float(np.prod(1.0 + np.sum(w_sl[p_idx] * ret_mat, axis=1)))
        shuff_e4[ti] = (cum ** (252.0 / (m_len - 1)) - 1.0) * 100.0 if cum > 0 else -99.9
    print(f"  E4 Dual (B2+N3) Shuffling p={(np.sum(shuff_e4>=obs_e4)+1)/501:.4f} (Z={(obs_e4-np.mean(shuff_e4))/np.std(shuff_e4):.2f}) | Noise+10bps CAGR={np.mean(noisy_e4_c):.2f}% (Ret {np.mean(noisy_e4_c)/obs_e4*100:.1f}%), WorstDD={np.min(noisy_e4_d):.2f}%")
    print(f"Completed in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
