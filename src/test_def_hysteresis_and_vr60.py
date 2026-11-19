"""
Test Defensive Rebalancing Hysteresis Margin & Fast Volatility Acceleration (VR-60)
===================================================================================
1. Defensive Rebalancing Hysteresis (`def_switch_margin`):
   When in DEF and already holding a qualifying defensive asset (e.g., TLT or GLD that still
   passes all 3 gates: Mom_60 > 0, Mom_20 > 0, Ext_50 < 20%), only switch to a challenger
   defensive asset if the challenger's 60d momentum exceeds the incumbent's by at least
   `def_switch_margin` (e.g., +4.0% or +5.0%). Eliminates the 2010 GLD <-> TLT ping-pong!
2. Fast Volatility Explosion Guard (`vr_60 = rvol_15 / rvol_60_mean`):
   When a calm bull market (like April 2010, RVol=8.6%) suddenly explodes to RVol=22% in 5 days,
   252-day VR lags because the 1-year baseline still includes the prior year's crisis.
   Checking 60-day VR (`rvol_15 / mean_60(rvol_15) > 1.60` when `rvol_15 > 20%`) catches sudden
   post-calm volatility explosions immediately!
"""

import math
import os
import sys
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
from numba import njit

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tqqq_def_2step_backtest import (
    download_market_data,
    precompute_signal_features,
    compute_defensive_picks,
    compute_metrics_numba,
)
from src.inspect_all_crashes_and_true_generalization import max_dd_in_window
from src.diagnose_crash_overfitting_and_better_models import analyze_historical_drawdowns


@njit
def compute_def_scores_and_vr60_numba(
    rvol: np.ndarray,
    tlt_c: np.ndarray,
    gld_c: np.ndarray,
    xlu_c: np.ndarray,
    xle_c: np.ndarray,
):
    n = len(rvol)
    vr_60 = np.ones(n, dtype=np.float64)
    for i in range(75, n):
        s = 0.0
        for k in range(i - 59, i + 1):
            s += rvol[k]
        m = s / 60.0
        vr_60[i] = rvol[i] / m if m > 1e-12 else 1.0

    # Score matrix for assets 0..6 (only 2=TLT, 3=GLD, 4=XLU, 5=XLE have > -999 when qualifying)
    def_scores = np.full((n, 7), -1e9, dtype=np.float64)
    def_best_idx = np.full(n, 6, dtype=np.int32)

    for i in range(90, n):
        best_s = -1e9
        best_i = 6
        for a in range(4):
            if a == 0:
                arr, aid = tlt_c, 2
            elif a == 1:
                arr, aid = gld_c, 3
            elif a == 2:
                arr, aid = xlu_c, 4
            else:
                arr, aid = xle_c, 5

            s50 = 0.0
            for k in range(i - 49, i + 1):
                s50 += arr[k]
            ext = (arr[i] / (s50 / 50.0) - 1.0) * 100.0
            m60 = (arr[i] / arr[i - 60] - 1.0) * 100.0
            m20 = (arr[i] / arr[i - 20] - 1.0) * 100.0
            if m60 > 0.0 and m20 > 0.0 and ext < 20.0:
                # Only grant incumbent hysteresis protection if the asset is above its 50d SMA (ext > 0.5%)
                def_scores[i, aid] = m60 if ext > 0.5 else 0.01
                if m60 > best_s:
                    best_s = m60
                    best_i = aid
        def_best_idx[i] = best_i

    return vr_60, def_scores, def_best_idx


@njit
def simulate_hysteresis_vr60_numba(
    start_idx: int,
    rvol: np.ndarray,
    vr_252: np.ndarray,
    vr_60: np.ndarray,
    spy_dist: np.ndarray,
    spy_50d_dist: np.ndarray,
    qqq_50d_dist: np.ndarray,
    qqq_200d_dist: np.ndarray,
    is_donchian_low: np.ndarray,
    bounce_pct_actual: np.ndarray,
    def_best_idx: np.ndarray,
    def_scores: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    # Core parameters
    exit_rvol: float,
    exit_vr: float,
    exit_spy: float,
    bull_spy_thr: float,
    bull_rvol_buf: float,
    entry_rvol: float,
    entry_vr: float,
    entry_spy: float,
    recovery_bounce_pct: float,
    recovery_timeout_days: int,
    min_hold_tqqq: int,
    min_hold_def: int,
    rerank_def_days: int,
    # Upgrades
    def_switch_margin: float,   # e.g., 4.0% or 5.0% margin required to switch between two qualifying DEF assets
    exit_vr60: float,           # e.g., 1.60 (when rvol > 20%) to catch sudden post-calm vol explosions like May 4, 2010
    use_interm_guard: bool,
    use_lowvol_donch_fix: bool,
    use_qld_caution: bool,
):
    n = len(rvol)
    state_arr = np.zeros(n, dtype=np.int32)
    asset_arr = np.zeros(n, dtype=np.int32)

    curr_state = 1
    curr_asset = 0
    days_in = 99
    days_in_asset = 99
    via_donchian = False
    via_interm = False
    n_transitions = 0

    for i in range(start_idx, n):
        days_in += 1
        days_in_asset += 1

        ri = rvol[i]
        vi = vr_252[i]
        v60 = vr_60[i]
        si = spy_dist[i]
        s50 = spy_50d_dist[i]
        q50 = qqq_50d_dist[i]
        q200 = qqq_200d_dist[i]

        di = is_donchian_low[i] and ((ri >= 16.0) or (use_lowvol_donch_fix and q50 < -1.5))
        bi = bounce_pct_actual[i] >= recovery_bounce_pct

        strong_bull = (si > bull_spy_thr) and ((not use_interm_guard) or (q50 > -1.0))
        eff_exit_rvol = exit_rvol + (bull_rvol_buf if strong_bull else 0.0)

        # Fast volatility explosion from calm baseline (catches May 4, 2010 before May 6 Flash Crash!)
        fast_vol_explosion = (v60 > exit_vr60) and (ri > 20.5) and (q50 < 1.5)

        interm_break = (
            use_interm_guard
            and (q50 < -2.2)
            and ((vi > 1.20 and s50 < -1.0) or (si < -1.0))
        )

        macro_exit = (ri > eff_exit_rvol) or (vi > exit_vr) or (si < exit_spy) or fast_vol_explosion

        new_state = curr_state
        if curr_state == 1:
            if days_in >= min_hold_tqqq:
                if macro_exit or di or interm_break:
                    new_state = 0
                    via_donchian = di and (not macro_exit)
                    via_interm = interm_break and (not macro_exit) and (not di)
        else:
            if macro_exit:
                via_interm = False
            if days_in >= min_hold_def and days_in_asset >= min_hold_def:
                core_ok = (ri < entry_rvol) and (vi < entry_vr) and (v60 < exit_vr60 * 0.90) and (si > entry_spy)
                if use_interm_guard:
                    core_ok = core_ok and not ((q50 < -2.2) and ((vi > 1.20 and s50 < -1.0) or (si < -1.0)))

                if via_interm:
                    reclaim_ok = (q50 > 0.4) and (si > exit_spy + 1.0) and (ri < exit_rvol * 0.90) and (vi < exit_vr * 0.92)
                    ok = (core_ok or reclaim_ok) and (not di)
                elif via_donchian:
                    rec_ok = bi or (days_in >= recovery_timeout_days)
                    if use_lowvol_donch_fix:
                        ok = (not di) and ((core_ok and q50 > -2.5) or (rec_ok and (si > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15)))
                    else:
                        ok = core_ok or (rec_ok and (si > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15))
                else:
                    ok = core_ok and (not (use_lowvol_donch_fix and di))

                if ok:
                    new_state = 1
                    via_donchian = False
                    via_interm = False

        if new_state != curr_state:
            n_transitions += 1
            curr_state = new_state
            days_in = 0
            days_in_asset = 0
            if curr_state == 1:
                if use_qld_caution and (q50 < -2.0):
                    curr_asset = 1
                else:
                    curr_asset = 0
            else:
                curr_asset = def_best_idx[i]
        else:
            if curr_state == 1 and use_qld_caution and days_in_asset >= min_hold_tqqq:
                want_ast = 1 if (q50 < -2.0) else (0 if q50 > -0.5 else curr_asset)
                if want_ast != curr_asset:
                    curr_asset = want_ast
                    days_in_asset = 0
            elif curr_state == 0 and rerank_def_days > 0 and days_in_asset >= min_hold_def and (days_in_asset % rerank_def_days == 0):
                cand = def_best_idx[i]
                if cand != curr_asset:
                    # Check Defensive Rebalancing Hysteresis:
                    # If currently held asset still qualifies (def_scores[i, curr_asset] > 0), only rotate if
                    # cand is BIL (6) or cand beats curr_asset by >= def_switch_margin!
                    curr_s = def_scores[i, curr_asset]
                    cand_s = def_scores[i, cand]
                    if curr_asset == 6 or curr_s <= 0.0 or cand == 6 or (cand_s > curr_s + def_switch_margin):
                        curr_asset = cand
                        days_in_asset = 0

        state_arr[i] = curr_state
        asset_arr[i] = curr_asset

    loc0 = start_idx + 1
    m = n - loc0
    eq = np.empty(m, dtype=np.float64)
    equity = 1.0
    for i in range(loc0, n):
        an = asset_arr[i - 1]
        ao = asset_arr[i - 2] if i > loc0 else an
        if i == loc0:
            r = close_mat[i, an] / open_mat[i, an]
        else:
            r = (open_mat[i, ao] / close_mat[i - 1, ao]) * (close_mat[i, an] / open_mat[i, an])
        equity *= r
        eq[i - loc0] = equity

    return eq, state_arr, asset_arr, n_transitions


def main():
    px_c, px_o = download_market_data(use_extended=True, force_download=False)
    f = precompute_signal_features(px_c, donchian_window=50)
    s_idx = int(f["start_idx"])
    loc0 = s_idx + 1
    dates = [d.strftime("%Y-%m-%d") for d in px_c.index[loc0:]]
    cutoff_idx = dates.index("2010-02-11")

    _, asset_names = compute_defensive_picks(
        px_c, mom_long_days=60, mom_short_days=20, ext_sma_window=50, ext_max_pct=20.0, rank_by="mom_long"
    )
    close_mat = px_c[asset_names].values.astype(np.float64)
    open_mat = px_o[asset_names].values.astype(np.float64)

    qqq_s = px_c["QQQ"]
    qqq_50d = ((qqq_s / qqq_s.rolling(50).mean() - 1.0) * 100.0).fillna(0.0).values.astype(np.float64)
    qqq_200d = ((qqq_s / qqq_s.rolling(200).mean() - 1.0) * 100.0).fillna(0.0).values.astype(np.float64)

    vr_60, def_scores, def_best_idx = compute_def_scores_and_vr60_numba(
        f["rvol"],
        px_c["TLT"].values.astype(np.float64),
        px_c["GLD"].values.astype(np.float64),
        px_c["XLU"].values.astype(np.float64),
        px_c["XLE"].values.astype(np.float64),
    )

    models = [
        # (Name, ex_rv, ex_vr, ex_sp, b_thr, b_buf, en_rv, en_vr, en_sp, b_pct, tout, mh_t, mh_d, rrk, margin, vr60_thr, int_g, don_f, qld_c)
        ("0. Bull-Buf Wk (Baseline)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, 0.0, 99.0, False, False, False),
        ("1. + Fast VR-60 (1.55) + Interm + Donch (Margin=0)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, 0.0, 1.55, True, True, False),
        ("2. + Fast VR-60 (1.55) + Interm + Donch + QLD (Margin=0)", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, 0.0, 1.55, True, True, True),
        ("3. + Fast VR-60 (1.55) + DEF Margin (3%) + QLD Gear", 33.0, 1.40, -2.5, 4.0, 6.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, 3.0, 1.55, True, True, True),
        ("4. Pure Structural (No Bull-Buf) + VR-60 + QLD (Margin=0)", 33.0, 1.40, -2.5, 99.0, 0.0, 22.0, 1.30, -2.5, 3.0, 25, 1, 3, 5, 0.0, 1.55, True, True, True),
    ]

    print("=" * 126)
    print(f"{'Model':54s} | {'Full CAGR':9s} | {'Full DD':8s} | {'Calmar':6s} | {'Syn 00-10 CAGR/DD':18s} | {'Act 10-26 CAGR/DD':18s}")
    print("-" * 126)
    eq_store = {}
    for m in models:
        name = m[0]
        args = m[1:]
        eq, st_a, ast_a, ntr = simulate_hysteresis_vr60_numba(
            s_idx, f["rvol"], f["vr"], vr_60, f["spy_dist"], f["spy_50d_dist"], qqq_50d, qqq_200d,
            f["is_donchian_low"], f["bounce_pct_actual"], def_best_idx, def_scores, close_mat, open_mat, *args
        )
        eq_store[name] = (eq, st_a, ast_a)
        _, cagr, mdd, shp, _, cal = compute_metrics_numba(eq, ntr)
        _, c_syn, m_syn, _, _, _ = compute_metrics_numba(eq[:cutoff_idx + 1], 0)
        _, c_act, m_act, _, _, _ = compute_metrics_numba(eq[cutoff_idx:] / eq[cutoff_idx], 0)
        print(
            f"{name:54s} | {cagr:8.2f}% | {mdd:7.2f}% | {cal:6.2f} | {c_syn:6.2f}% / {m_syn:6.2f}% | {c_act:6.2f}% / {m_act:6.2f}% (Sw/yr: {ntr/26.58:.1f})"
        )

    episodes = [
        ("1. Dot-Com (00-02)", "2000-03-29", "2002-10-10"),
        ("2. 2004 Tech Grind", "2004-01-15", "2004-08-20"),
        ("3. 2005 Q1 Bleed", "2004-12-10", "2005-05-05"),
        ("4. 2008 GFC Crash", "2007-10-15", "2009-03-10"),
        ("5. 2010 Flash Crash", "2010-04-20", "2010-09-05"),
        ("6. 2011 Debt Downgrade", "2011-07-20", "2011-10-10"),
        ("7. 2015-16 Yuan Chop", "2015-07-15", "2016-07-01"),
        ("8. 2018 Volmageddon", "2018-01-20", "2018-12-26"),
        ("9. 2020 COVID Crash", "2020-02-18", "2020-04-15"),
        ("10. 2022 Rate Bear", "2021-11-19", "2022-12-30"),
        ("11. 2023 Correction", "2023-07-18", "2023-11-05"),
        ("12. 2024 Carry Unwind", "2024-07-10", "2024-09-10"),
        ("13. 2025 Tariff Shock", "2025-02-15", "2025-05-15"),
        ("14. 2026 Pullback", "2026-10-01", "2026-11-13"),
    ]
    print("\n--- All 14 Historical Crashes & Corrections (Return / MaxDD) ---")
    header = f"{'Episode':22s} | " + " | ".join(f"{m[0][:18]:18s}" for m in models)
    print(header)
    print("-" * len(header))
    for title, d0, d1 in episodes:
        i0 = next(i for i, d in enumerate(dates) if d >= d0)
        i1 = next((i for i, d in enumerate(dates) if d >= d1), len(dates) - 1)
        row = []
        for m in models:
            ret, mdd = max_dd_in_window(eq_store[m[0]][0], i0, i1)
            row.append(f"{ret:+5.1f}%/{mdd:5.1f}%")
        print(f"{title:22s} | " + " | ".join(f"{r:18s}" for r in row))

    for m_idx in [1, 2, 3, 4]:
        nm = models[m_idx][0]
        eq_m, st_m, ast_m = eq_store[nm]
        analyze_historical_drawdowns(dates, eq_m, st_m, ast_m, asset_names, s_idx, nm)


if __name__ == "__main__":
    main()
