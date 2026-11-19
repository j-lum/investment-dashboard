#!/usr/bin/env python3
"""
create_core_notebook.py
Builds a 100% standalone, Google Colab-ready `Core_Strategies_Weekly_Rotation.ipynb`
with zero dependencies on local project modules or pre-existing data files.
"""

from pathlib import Path
import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent

cells = [
    # Cell 0: Markdown - Title & Overview
    nbf.v4.new_markdown_cell("""# Quantitative Regime-Switching Strategy Workbench (Standalone Colab Edition)
## Core Strategies Comparison & Live Weekly Rotation Sentinel

This notebook is **100% standalone** and designed to run directly in **Google Colab** or any local Jupyter environment without external project files. It downloads live market data from Yahoo Finance, computes all multi-asset regime signals from scratch, simulates the core strategy suite, and outputs actionable trade instructions.

### Core Strategies Modeled
1. **2-State Weekly DEF Rotation (`2state_weekly_rot`)** — **[Default Strategy]**: Switches between Risk-On 3x (`TQQQ`) and a dynamic Defensive Sleeve (`TLT`, `GLD`, `XLU`, `XLE`, `BIL`), re-ranking every 5 sessions (weekly) to capture the strongest defensive momentum.
2. **2-State Low-DD Pure Block (`2state_low_dd`)**: Low-drawdown archetype holding the entry defensive asset until full regime recovery back to `TQQQ`.
3. **2-State Max-Return Pure Block (`2state_max_ret`)**: Pure-block profile tuned for maximum capital accumulation.
4. **2-State + RSI-14 Recovery Filter (`2state_rsi_filtered`)**: Adds Wilder RSI-14 confirmation on `TQQQ` re-entries.
5. **2-State + Flight-to-Safety Macro (`2state_macro_flight`)**: Adds `TLT/SPY` 10-day momentum surge exit gate.
6. **2-State Multi-Signal All-Weather (`2state_all_weather_multi`)**: Combines RSI-14, SPY 50d SMA, and Flight-to-Safety gates.
7. **3-State Original Baseline (`3state_orig`)**: Incumbent A-RVol v3 1-step regime machine (`TQQQ` ↔ `QLD` ↔ `DEF`).
8. **3-State Multi-Step Baseline (`3state_multi`)**: Direct multi-step jump variant (`TQQQ` ↔ `DEF` allowed on single session).
9. **Passive Benchmarks**: `SGOV` (0-3M Treasury Cash ETF), `BIL` (1-3M T-Bills), `QQQ` (1x Nasdaq-100), and `TQQQ` (3x Nasdaq-100).

### Execution Conventions & Accounting Parity
- **Signal at Close $t$ $\\to$ Execution at Next Open $t+1$ (`next_open`)**: Matches realistic systematic trading where regime triggers evaluated at the 16:00 ET close execute at the 09:30 ET open the next trading day.
- **Exact Block Parity**: Every contiguous holding block compounds to the exact daily portfolio equity curve."""),

    # Cell 1: Code - Standalone Environment Setup & Imports
    nbf.v4.new_code_cell("""import math
import subprocess
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Automatically install yfinance in Google Colab if not already present
try:
    import yfinance as yf
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "yfinance"])
    import yfinance as yf

# High-contrast dark styling
plt.style.use("dark_background")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.facecolor"] = "#0B0F19"
plt.rcParams["figure.facecolor"] = "#0B0F19"
plt.rcParams["grid.color"] = "#1E293B"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.alpha"] = 0.6

warnings.filterwarnings("ignore")

# Universe & Constants
RISK_ON_3X = "TQQQ"
RISK_ON_2X = "QLD"
SIGNAL_EQUITY = "QQQ"
SIGNAL_TREND = "SPY"
CREDIT_HY = "HYG"
CREDIT_IG = "LQD"
DEFENSIVE_SLEEVE = ["TLT", "GLD", "XLU", "XLE"]
CASH_TICKER = "BIL"
SGOV_TICKER = "SGOV"
ALL_TICKERS = [SIGNAL_EQUITY, SIGNAL_TREND, CREDIT_HY, CREDIT_IG] + DEFENSIVE_SLEEVE + [RISK_ON_3X, RISK_ON_2X, CASH_TICKER]

HISTORY_START = "2018-01-01"
ANNUALIZE = 252

print("✓ Standalone Colab environment initialized.")"""),

    # Cell 2: Markdown - Section 1: Live Data Ingestion
    nbf.v4.new_markdown_cell("""## 1. Live Yahoo Finance Data Ingestion & Dividend-Adjusted Pricing

Downloads daily OHLCV market data directly from Yahoo Finance and constructs dividend-adjusted Close and Open series:
$$\\text{Open}_{\\text{adj}, t} = \\text{Open}_{\\text{raw}, t} \\times \\frac{\\text{Adj Close}_t}{\\text{Close}_{\\text{raw}, t}}$$"""),

    # Cell 3: Code - Download Market Data & SGOV Benchmark
    nbf.v4.new_code_cell("""def fetch_standalone_market_data(
    start_date: str = HISTORY_START,
    end_date: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    \"\"\"Download dividend-adjusted Close & Open prices for the strategy universe + SGOV cash benchmark.\"\"\"
    tickers_to_fetch = ALL_TICKERS + [SGOV_TICKER]
    raw = yf.download(
        tickers_to_fetch,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=False,
        actions=False,
        progress=False,
    )
    if raw is None or len(raw) == 0:
        raise RuntimeError("Yahoo Finance returned empty dataset. Check network connection.")

    def _extract(field: str, cols: List[str]) -> pd.DataFrame:
        out = raw[field].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[[field]].copy()
        out = out.reindex(columns=cols)
        out.index = pd.to_datetime(out.index)
        if getattr(out.index, "tz", None) is not None:
            out.index = out.index.tz_localize(None)
        out.index = out.index.normalize()
        return out.sort_index()

    px_adj = _extract("Adj Close", ALL_TICKERS)
    px_raw = _extract("Close", ALL_TICKERS)
    op_raw = _extract("Open", ALL_TICKERS)

    common_idx = px_adj.dropna().index.intersection(px_raw.dropna().index)
    px_adj = px_adj.loc[common_idx]
    px_raw = px_raw.loc[common_idx]
    op_raw = op_raw.loc[common_idx]

    px_open_raw = op_raw.where(op_raw > 0, px_raw)
    px_open_adj = (px_open_raw * (px_adj / px_raw)).where(op_raw > 0, px_adj)

    # Extract SGOV (Adj Close for total-return cash yield parity, with Close fallback)
    sgov_adj_df = _extract("Adj Close", [SGOV_TICKER])
    sgov_close_df = _extract("Close", [SGOV_TICKER])
    sgov_series = sgov_cluster = sgov_close_df[SGOV_TICKER].dropna()
    if len(sgov_adj_df[SGOV_TICKER].dropna()) > 0:
        # Use Close price or Adj Close; Close tracks nav price while BIL/SGOV distributions accrue
        sgov_series = sgov_close_df[SGOV_TICKER].dropna()

    return px_adj, px_open_adj, sgov_series


px_c, px_o, sgov_close = fetch_standalone_market_data(start_date=HISTORY_START)
all_dates = [d.strftime("%Y-%m-%d") for d in px_c.index]

print(f"✓ Market data downloaded: {len(px_c)} sessions ({all_dates[0]} -> {all_dates[-1]}).")
print(f"✓ SGOV series downloaded: {len(sgov_close)} sessions ({sgov_close.index[0].strftime('%Y-%m-%d')} -> {sgov_close.index[-1].strftime('%Y-%m-%d')}).")"""),

    # Cell 4: Markdown - Section 2: Standalone Signal & Simulation Engine
    nbf.v4.new_markdown_cell("""## 2. Standalone Signal Engineering & Stateful Regime Simulation Engine

Defines all signal calculations and stateful regime machines directly in-notebook:
- **Realized Volatility (`RVol`)**: 15-day annualized standard deviation of `QQQ` daily log returns.
- **Volatility Ratio (`VR`)**: Ratio of `RVol` to its 252-day baseline average.
- **Trend Distance (`SPY_dist`)**: Percentage distance of `SPY` from its 200-day simple moving average.
- **Credit Spread Change (`credit_chg`)**: 20-day rate of change in the `HYG / LQD` ratio.
- **Donchian Breakdown & V-Bounce Recovery**: 40d/50d breakdown detection paired with 5-day low bounce confirmation.
- **Momentum-Ranked Defensive Sleeve**: Ranks `TLT`, `GLD`, `XLU`, `XLE` by dual momentum (`mom_long` & `mom_short`) and SMA-50 extension cap, falling back to `BIL` cash when no defensive asset qualifies."""),

    # Cell 5: Code - Signal Engineering, Simulation & Payload Builder Functions
    nbf.v4.new_code_cell("""def compute_defensive_picks(
    px_c: pd.DataFrame,
    mom_long_days: int = 90,
    mom_short_days: int = 30,
    ext_sma_window: int = 50,
    ext_max_pct: float = 15.0,
    rank_by: str = "mom_long",
) -> Tuple[np.ndarray, List[str]]:
    \"\"\"Vectorized daily top defensive asset selection across TLT, GLD, XLU, XLE, falling back to BIL.\"\"\"
    asset_names = [RISK_ON_3X, RISK_ON_2X] + DEFENSIVE_SLEEVE + [CASH_TICKER]
    n = len(px_c)
    def_prices = px_c[DEFENSIVE_SLEEVE].values

    mom_long = np.full_like(def_prices, -999.0)
    mom_short = np.full_like(def_prices, -999.0)
    if n > mom_long_days:
        mom_long[mom_long_days:] = (def_prices[mom_long_days:] / def_prices[:-mom_long_days] - 1.0) * 100.0
    if n > mom_short_days:
        mom_short[mom_short_days:] = (def_prices[mom_short_days:] / def_prices[:-mom_short_days] - 1.0) * 100.0

    sma = pd.DataFrame(def_prices).rolling(ext_sma_window).mean().values
    ext = (def_prices / sma - 1.0) * 100.0

    qualifies = (mom_long > 0.0) & (mom_short > 0.0) & (ext < ext_max_pct) & ~np.isnan(ext)
    if rank_by == "mom_short":
        score = np.where(qualifies, mom_short, -1e9)
    elif rank_by == "blend":
        score = np.where(qualifies, 0.5 * mom_long + 0.5 * mom_short, -1e9)
    else:
        score = np.where(qualifies, mom_long, -1e9)

    best_def_col = np.argmax(score, axis=1)
    any_qual = qualifies.any(axis=1)
    pick_idx = np.where(any_qual, best_def_col + 2, 6).astype(np.int32)
    return pick_idx, asset_names


def precompute_signal_features(
    px_c: pd.DataFrame,
    rvol_window: int = 15,
    vr_baseline_window: int = 252,
    sma_window: int = 200,
    credit_lookback: int = 20,
    donchian_window: int = 40,
    recovery_low_window: int = 5,
) -> Dict[str, np.ndarray]:
    \"\"\"Precompute all volatility, trend, credit, Donchian, RSI, and macro signal arrays.\"\"\"
    q = px_c[SIGNAL_EQUITY]
    spy = px_c[SIGNAL_TREND]

    qqq_logret = np.log(q / q.shift(1))
    rvol = qqq_logret.rolling(rvol_window).std(ddof=1) * math.sqrt(ANNUALIZE) * 100.0
    rvol_base = rvol.rolling(vr_baseline_window).mean()
    vr = rvol / rvol_base

    spy_sma = spy.rolling(sma_window).mean()
    spy_dist = (spy / spy_sma - 1.0) * 100.0

    credit_ratio = px_c[CREDIT_HY] / px_c[CREDIT_IG]
    credit_chg = (credit_ratio / credit_ratio.shift(credit_lookback) - 1.0) * 100.0

    qqq_donchian_low = q.shift(1).rolling(donchian_window).min()
    is_donchian_low = (q <= qqq_donchian_low).values

    qqq_5d_low = q.shift(1).rolling(recovery_low_window).min()
    bounce_pct_actual = ((q / qqq_5d_low - 1.0) * 100.0).values

    # 14-day Wilder RSI on QQQ
    delta = q.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    rsi_14 = 100.0 - (100.0 / (1.0 + rs))

    # SPY 50-day SMA Distance
    spy_sma50 = spy.rolling(50).mean()
    spy_50d_dist = (spy / spy_sma50 - 1.0) * 100.0

    # Flight-to-Safety Macro Signal: TLT vs SPY 10-day Ratio Momentum
    tlt_spy = px_c["TLT"] / (spy + 1e-12)
    flight_safety_mom = (tlt_spy / tlt_spy.shift(10) - 1.0) * 100.0

    valid_mask = (
        rvol.notna()
        & vr.notna()
        & spy_dist.notna()
        & credit_chg.notna()
        & qqq_donchian_low.notna()
        & qqq_5d_low.notna()
        & rsi_14.notna()
        & spy_50d_dist.notna()
    ).values
    start_idx = int(np.argmax(valid_mask))

    return {
        "rvol": rvol.values.astype(np.float64),
        "vr": vr.values.astype(np.float64),
        "spy_dist": spy_dist.values.astype(np.float64),
        "credit_chg": credit_chg.values.astype(np.float64),
        "is_donchian_low": is_donchian_low.astype(np.bool_),
        "bounce_pct_actual": bounce_pct_actual.astype(np.float64),
        "rsi": rsi_14.fillna(50.0).values.astype(np.float64),
        "spy_50d_dist": spy_50d_dist.fillna(0.0).values.astype(np.float64),
        "flight_safety_mom": flight_safety_mom.fillna(0.0).values.astype(np.float64),
        "start_idx": start_idx,
    }


def explain_2state_trigger(
    from_state: int,
    to_state: int,
    ri: float,
    vi: float,
    si: float,
    ci: float,
    di: bool,
    bi: bool,
    cfg: Dict[str, Any],
    rsi_i: float = 50.0,
    spy50_i: float = 0.0,
    flight_i: float = 0.0,
) -> str:
    \"\"\"Return human-readable trigger reason for a 2-State transition.\"\"\"
    if from_state == 1 and to_state == 0:
        reasons = []
        bull_buf_r = cfg.get("bull_rvol_buf", 0.0) if si > cfg.get("bull_spy_thr", 0.0) else 0.0
        bull_buf_v = cfg.get("bull_vr_buf", 0.0) if si > cfg.get("bull_spy_thr", 0.0) else 0.0
        eff_r = cfg["exit_rvol"] + bull_buf_r
        eff_v = cfg["exit_vr"] + bull_buf_v
        if ri > eff_r:
            reasons.append(f"RVol {ri:.1f}% > {eff_r:.1f}%")
        if vi > eff_v:
            reasons.append(f"VR {vi:.2f} > {eff_v:.2f}")
        if si < cfg["exit_spy"]:
            reasons.append(f"SPY200 {si:+.1f}% < {cfg['exit_spy']:+.1f}%")
        if cfg.get("use_credit_exit", False) and ci < cfg.get("exit_credit", -4.0):
            reasons.append(f"HYG/LQD {ci:+.1f}% < {cfg.get('exit_credit', -4.0):+.1f}%")
        if cfg.get("use_donchian_exit", True) and di:
            reasons.append("QQQ 40d Donchian Low")
        if cfg.get("use_spy50_exit", False) and spy50_i < cfg.get("exit_spy50", -1.5):
            reasons.append(f"SPY50d {spy50_i:+.1f}% < {cfg.get('exit_spy50', -1.5):+.1f}%")
        if cfg.get("use_flight_safety_exit", False) and flight_i > cfg.get("exit_flight_safety", 5.0):
            reasons.append(f"Flight-to-Safety {flight_i:+.1f}% > {cfg.get('exit_flight_safety', 5.0):+.1f}%")
        return " | ".join(reasons) if reasons else "Regime Exit Gate"
    else:
        parts = []
        if bi and (ri >= cfg["entry_rvol"] or vi >= cfg["entry_vr"]):
            parts.append(f"V-Bounce (+{cfg.get('recovery_bounce_pct', 4.0):.1f}% off 5d low) + VR {vi:.2f}")
        else:
            parts.append(f"Vol Reset (RVol {ri:.1f}%, VR {vi:.2f}, SPY {si:+.1f}%)")
        if cfg.get("use_rsi_entry", False):
            parts.append(f"RSI-14 {rsi_i:.1f} >= {cfg.get('entry_rsi_min', 35.0):.1f}")
        return " | ".join(parts)


def simulate_2state_detailed(
    start_idx: int,
    f: Dict[str, np.ndarray],
    def_pick_idx: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    \"\"\"Run 2-State (TQQQ <-> DEF) state machine and next-open portfolio pricing.\"\"\"
    rvol = f["rvol"]
    vr = f["vr"]
    trend_dist = f["spy_dist"]
    credit_chg = f["credit_chg"]
    is_donchian_low = f["is_donchian_low"]
    bounce_pct_actual = f["bounce_pct_actual"]
    rsi = f["rsi"]
    spy_50d_dist = f["spy_50d_dist"]
    flight_safety_mom = f["flight_safety_mom"]

    exit_rvol = float(cfg["exit_rvol"])
    exit_vr = float(cfg["exit_vr"])
    exit_spy = float(cfg["exit_spy"])
    use_credit_exit = bool(cfg.get("use_credit_exit", False))
    exit_credit = float(cfg.get("exit_credit", -4.0))
    use_donchian_exit = bool(cfg.get("use_donchian_exit", True))
    donchian_rvol_ge = float(cfg.get("donchian_rvol_ge", 16.0))
    bull_spy_thr = float(cfg.get("bull_spy_thr", 99.0))
    bull_rvol_buf = float(cfg.get("bull_rvol_buf", 0.0))
    bull_vr_buf = float(cfg.get("bull_vr_buf", 0.0))
    use_spy50_exit = bool(cfg.get("use_spy50_exit", False))
    exit_spy50 = float(cfg.get("exit_spy50", -1.5))
    use_flight_safety_exit = bool(cfg.get("use_flight_safety_exit", False))
    exit_flight_safety = float(cfg.get("exit_flight_safety", 5.0))
    entry_rvol = float(cfg["entry_rvol"])
    entry_vr = float(cfg["entry_vr"])
    entry_spy = float(cfg["entry_spy"])
    entry_logic_mode = int(cfg.get("entry_logic_mode", 2))
    use_rsi_entry = bool(cfg.get("use_rsi_entry", False))
    entry_rsi_min = float(cfg.get("entry_rsi_min", 35.0))
    donchian_rec_mode = int(cfg.get("donchian_rec_mode", 2))
    recovery_bounce_pct = float(cfg.get("recovery_bounce_pct", 4.0))
    recovery_timeout_days = int(cfg.get("recovery_timeout_days", 25))
    min_hold_tqqq = int(cfg.get("min_hold_tqqq", 2))
    min_hold_def = int(cfg.get("min_hold_def", 3))
    rerank_def_days = int(cfg.get("rerank_def_days", 0))

    n = len(rvol)
    state_arr = np.zeros(n, dtype=np.int32)
    asset_arr = np.zeros(n, dtype=np.int32)
    reasons = [""] * n

    r0, v0, s0, c0 = rvol[start_idx], vr[start_idx], trend_dist[start_idx], credit_chg[start_idx]
    d0 = bool(is_donchian_low[start_idx] and (r0 >= donchian_rvol_ge))
    eff_exit_rvol0 = exit_rvol + (bull_rvol_buf if s0 > bull_spy_thr else 0.0)
    eff_exit_vr0 = exit_vr + (bull_vr_buf if s0 > bull_spy_thr else 0.0)

    exit_fired0 = (
        (r0 > eff_exit_rvol0)
        or (v0 > eff_exit_vr0)
        or (s0 < exit_spy)
        or (use_credit_exit and (c0 < exit_credit))
        or (use_donchian_exit and d0)
        or (use_spy50_exit and (spy_50d_dist[start_idx] < exit_spy50))
        or (use_flight_safety_exit and (flight_safety_mom[start_idx] > exit_flight_safety))
    )
    if exit_fired0:
        curr_state = 0
        curr_asset = int(def_pick_idx[start_idx])
        via_donchian = use_donchian_exit and d0
    else:
        curr_state = 1
        curr_asset = 0
        via_donchian = False

    days_in = 0
    state_arr[start_idx] = curr_state
    asset_arr[start_idx] = curr_asset

    for i in range(start_idx + 1, n):
        days_in += 1
        ri, vi, si, ci = float(rvol[i]), float(vr[i]), float(trend_dist[i]), float(credit_chg[i])
        di = bool(is_donchian_low[i] and (ri >= donchian_rvol_ge))
        bi = bool(bounce_pct_actual[i] >= recovery_bounce_pct)

        new_state = curr_state
        if curr_state == 1:
            if days_in >= min_hold_tqqq:
                eff_exit_rvol = exit_rvol + (bull_rvol_buf if si > bull_spy_thr else 0.0)
                eff_exit_vr = exit_vr + (bull_vr_buf if si > bull_spy_thr else 0.0)
                if (
                    (ri > eff_exit_rvol)
                    or (vi > eff_exit_vr)
                    or (si < exit_spy)
                    or (use_credit_exit and (ci < exit_credit))
                    or (use_donchian_exit and di)
                    or (use_spy50_exit and (spy_50d_dist[i] < exit_spy50))
                    or (use_flight_safety_exit and (flight_safety_mom[i] > exit_flight_safety))
                ):
                    new_state = 0
                    via_donchian = use_donchian_exit and di
        else:
            if days_in >= min_hold_def:
                if entry_logic_mode == 0:
                    core_ok = (ri < entry_rvol) and (vi < entry_vr) and (si > entry_spy)
                elif entry_logic_mode == 1:
                    core_ok = ((ri < entry_rvol) or (vi < entry_vr)) and (si > entry_spy)
                else:
                    core_ok = ((ri < entry_rvol) and (vi < entry_vr) and (si > entry_spy)) or (
                        bi and (vi < entry_vr * 1.15) and (si > entry_spy - 2.0)
                    )
                rsi_ok = (not use_rsi_entry) or (rsi[i] >= entry_rsi_min)
                if via_donchian and donchian_rec_mode == 1:
                    rec_ok = bi or (days_in >= recovery_timeout_days)
                    ok = core_ok and rec_ok and rsi_ok
                elif via_donchian and donchian_rec_mode == 2:
                    rec_ok = (bi and (si > entry_spy)) or core_ok
                    ok = rec_ok and rsi_ok
                else:
                    ok = core_ok and rsi_ok
                if ok:
                    new_state = 1
                    via_donchian = False

        if new_state != curr_state:
            prev_state = curr_state
            curr_state = new_state
            days_in = 0
            curr_asset = 0 if curr_state == 1 else int(def_pick_idx[i])
            reasons[i] = explain_2state_trigger(
                prev_state, curr_state, ri, vi, si, ci, di, bi, cfg,
                rsi_i=float(rsi[i]), spy50_i=float(spy_50d_dist[i]), flight_i=float(flight_safety_mom[i])
            )
        else:
            if curr_state == 0 and rerank_def_days > 0 and (days_in % rerank_def_days == 0):
                curr_asset = int(def_pick_idx[i])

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

    return eq, state_arr, asset_arr, reasons


def simulate_3state_detailed(
    start_idx: int,
    feats: Dict[str, np.ndarray],
    def_pick_idx: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    multi_step: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    \"\"\"Run the 3-state A-RVol v3 strategy (TQQQ <-> QLD <-> DEF) and return (eq, state_arr, asset_arr, reasons).\"\"\"
    rvol = feats["rvol"]
    vr = feats["vr"]
    spy_dist = feats["spy_dist"]
    credit_chg = feats["credit_chg"]
    is_donch = feats["is_donchian_low"]
    bounce = feats["bounce_pct_actual"]

    n = len(rvol)
    state_arr = np.zeros(n, dtype=np.int32)
    asset_arr = np.zeros(n, dtype=np.int32)
    reasons = [""] * n

    r0, v0, s0, c0 = rvol[start_idx], vr[start_idx], spy_dist[start_idx], credit_chg[start_idx]
    d0 = bool(is_donch[start_idx] and (r0 >= 20.0))
    if (r0 < 14.0) and (v0 < 0.90) and (s0 > 3.0):
        curr_state, curr_asset = 2, 0
    elif (r0 > 36.0) or (v0 > 1.40) or (s0 < -3.0) or (c0 < -4.0) or d0:
        curr_state, curr_asset = 0, int(def_pick_idx[start_idx])
    else:
        curr_state, curr_asset = 1, 1

    via_donchian = (curr_state == 0) and d0
    days_in = 0
    state_arr[start_idx] = curr_state
    asset_arr[start_idx] = curr_asset

    for i in range(start_idx + 1, n):
        days_in += 1
        ri, vi, si, ci = float(rvol[i]), float(vr[i]), float(spy_dist[i]), float(credit_chg[i])
        di = bool(is_donch[i] and (ri >= 20.0))
        bi = bool(bounce[i] >= 3.0)

        t2q = (ri > 18.0) or (vi > 1.25) or (si < -3.0)
        q2d = (ri > 36.0) or (vi > 1.40) or (si < -3.0) or (ci < -4.0) or di
        q2t = (ri < 14.0) and (vi < 0.90) and (si > 3.0)
        d2q_core = (ri < 25.0) and (vi < 1.10) and (si > -1.5)

        new_state = curr_state
        new_donch = via_donchian
        reason = ""

        if curr_state == 2:
            if t2q:
                new_state = 1
                parts = []
                if ri > 18.0:
                    parts.append(f"RVol {ri:.1f}% > 18%")
                if vi > 1.25:
                    parts.append(f"VR {vi:.2f} > 1.25")
                if si < -3.0:
                    parts.append(f"SPY200 {si:+.1f}% < -3%")
                reason = "De-risk TQQQ->QLD: " + " | ".join(parts)
                if multi_step and q2d:
                    new_state = 0
                    new_donch = di
                    reason = "Direct Jump TQQQ->DEF: Severe Vol/Trend Breach"
        elif curr_state == 1:
            if q2d:
                new_state = 0
                new_donch = di
                parts = []
                if ri > 36.0:
                    parts.append(f"RVol {ri:.1f}% > 36%")
                if vi > 1.40:
                    parts.append(f"VR {vi:.2f} > 1.40")
                if si < -3.0:
                    parts.append(f"SPY200 {si:+.1f}% < -3%")
                if ci < -4.0:
                    parts.append(f"Credit {ci:+.1f}% < -4%")
                if di:
                    parts.append("40d Donchian Low")
                reason = "Exit QLD->DEF: " + " | ".join(parts)
            elif q2t:
                new_state = 2
                reason = f"Promote QLD->TQQQ: Calm Bull (RVol {ri:.1f}%, VR {vi:.2f}, SPY {si:+.1f}%)"
        else:
            rec_ok = (bi or (days_in >= 20)) if via_donchian else True
            if d2q_core and rec_ok:
                new_state = 1
                new_donch = False
                reason = f"Re-enter DEF->QLD: Stabilization (RVol {ri:.1f}%, VR {vi:.2f})"
                if multi_step and q2t:
                    new_state = 2
                    reason = f"Direct Jump DEF->TQQQ: Calm Bull (RVol {ri:.1f}%, VR {vi:.2f})"

        if new_state != curr_state:
            curr_state = new_state
            via_donchian = new_donch
            days_in = 0
            curr_asset = 0 if curr_state == 2 else (1 if curr_state == 1 else int(def_pick_idx[i]))
            reasons[i] = reason

        state_arr[i] = curr_state
        asset_arr[i] = curr_asset

    loc0 = start_idx + 1
    m = n - loc0
    eq = np.empty(m, dtype=np.float64)
    equity = 1.0
    for i in range(loc0, n):
        an = asset_arr[i - 1]
        ao = asset_arr[i - 2] if i > loc0 else an
        r = (close_mat[i, an] / open_mat[i, an]) if i == loc0 else (open_mat[i, ao] / close_mat[i - 1, ao]) * (close_mat[i, an] / open_mat[i, an])
        equity *= r
        eq[i - loc0] = equity

    return eq, state_arr, asset_arr, reasons


def compute_drawdown_series(eq: np.ndarray) -> np.ndarray:
    peaks = np.maximum.accumulate(eq)
    return ((eq / peaks) - 1.0) * 100.0


def compute_metrics(eq: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    \"\"\"Return (total_return_pct, cagr_pct, max_dd_pct, sharpe, sortino, calmar).\"\"\"
    m = len(eq)
    if m <= 1:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    total_ret = (eq[-1] / eq[0] - 1.0) * 100.0
    cagr = ((eq[-1] / eq[0]) ** (252.0 / (m - 1)) - 1.0) * 100.0
    dd = compute_drawdown_series(eq)
    max_dd = float(np.min(dd))
    rets = eq[1:] / eq[:-1] - 1.0
    mean_r = float(np.mean(rets))
    std_r = float(np.std(rets))
    sharpe = (mean_r / std_r) * math.sqrt(252.0) if std_r > 1e-12 else 0.0
    neg_sq = np.where(rets < 0.0, rets * rets, 0.0)
    downside_std = math.sqrt(float(np.mean(neg_sq)))
    sortino = (mean_r / downside_std) * math.sqrt(252.0) if downside_std > 1e-12 else 0.0
    calmar = cagr / abs(max_dd) if max_dd < -1e-9 else 0.0
    return total_ret, cagr, max_dd, sharpe, sortino, calmar


def build_strategy_result(
    key: str,
    label: str,
    short_label: str,
    family: str,
    dates: List[str],
    all_dates: List[str],
    start_idx: int,
    eq: np.ndarray,
    tqqq_eq: np.ndarray,
    state_arr: np.ndarray,
    asset_arr: np.ndarray,
    asset_names: List[str],
    reasons: List[str],
    is_3state: bool = False,
) -> Dict[str, Any]:
    \"\"\"Compile contiguous holding blocks, switch ledger, upcoming signal, and full-horizon KPIs.\"\"\"
    loc0 = start_idx + 1
    m = len(eq)
    dd = compute_drawdown_series(eq)

    regimes: List[str] = []
    assets: List[str] = []
    switches: List[Dict[str, Any]] = []
    blocks: List[Dict[str, Any]] = []

    for j in range(m):
        sig_i = loc0 + j - 1
        st = int(state_arr[sig_i])
        ast = asset_names[int(asset_arr[sig_i])]
        reg = ("TQQQ" if st == 2 else ("QLD" if st == 1 else "DEF")) if is_3state else ("TQQQ" if st == 1 else "DEF")
        regimes.append(reg)
        assets.append(ast)

        if j > 0:
            prev_reg, prev_ast = regimes[j - 1], assets[j - 1]
            if reg != prev_reg or ast != prev_ast:
                switches.append({"is_regime_switch": reg != prev_reg})

    b_start = 0
    for j in range(1, m + 1):
        if j == m or regimes[j] != regimes[b_start] or assets[j] != assets[b_start]:
            b_end = j - 1
            base_eq = float(eq[b_start - 1]) if b_start > 0 else 1.0
            end_eq = float(eq[b_end])
            blk_ret = (end_eq / base_eq - 1.0) * 100.0

            base_tqqq = float(tqqq_eq[b_start - 1]) if b_start > 0 else 1.0
            end_tqqq = float(tqqq_eq[b_end])
            tqqq_ret = (end_tqqq / base_tqqq - 1.0) * 100.0

            sig_i = loc0 + b_start - 1
            trig = reasons[sig_i] if (b_start > 0 and reasons[sig_i]) else ("Initial Regime" if b_start == 0 else f"Hold {assets[b_start]}")
            blocks.append({
                "block_id": len(blocks) + 1,
                "start_idx": b_start,
                "end_idx": b_end,
                "start_date": dates[b_start],
                "end_date": dates[b_end],
                "days": b_end - b_start + 1,
                "regime": regimes[b_start],
                "asset": assets[b_start],
                "return_pct": round(blk_ret, 2),
                "tqqq_return_pct": round(tqqq_ret, 2),
                "alpha_vs_tqqq_pct": round(blk_ret - tqqq_ret, 2),
                "trigger_reason": trig,
            })
            b_start = j

    n_reg_switches = sum(1 for s in switches if s["is_regime_switch"])
    tot_ret, cagr, max_dd, sharpe, sortino, calmar = compute_metrics(eq)
    years = max(0.1, (m - 1) / 252.0)
    tqqq_days = sum(1 for r in regimes if r == "TQQQ")
    qld_days = sum(1 for r in regimes if r == "QLD")
    def_days = sum(1 for r in regimes if r == "DEF")

    latest_sig_i = loc0 + m - 1
    next_signal = {}
    if latest_sig_i < len(state_arr):
        cur_st = int(state_arr[latest_sig_i - 1])
        cur_ast = asset_names[int(asset_arr[latest_sig_i - 1])]
        nxt_st = int(state_arr[latest_sig_i])
        nxt_ast = asset_names[int(asset_arr[latest_sig_i])]
        cur_reg = ("TQQQ" if cur_st == 2 else ("QLD" if cur_st == 1 else "DEF")) if is_3state else ("TQQQ" if cur_st == 1 else "DEF")
        nxt_reg = ("TQQQ" if nxt_st == 2 else ("QLD" if nxt_st == 1 else "DEF")) if is_3state else ("TQQQ" if nxt_st == 1 else "DEF")
        has_change = (cur_reg != nxt_reg) or (cur_ast != nxt_ast)
        trig = reasons[latest_sig_i] if (has_change and reasons[latest_sig_i]) else ""
        if has_change and not trig:
            trig = f"DEF Rotation ({cur_ast} -> {nxt_ast})" if cur_reg == nxt_reg else f"Transition ({cur_reg} -> {nxt_reg})"
        next_signal = {
            "has_change": has_change,
            "current_regime": cur_reg,
            "current_asset": cur_ast,
            "next_regime": nxt_reg,
            "next_asset": nxt_ast,
            "trigger_reason": trig,
        }

    return {
        "key": key,
        "label": label,
        "short_label": short_label,
        "family": family,
        "metrics": {
            "total_return_pct": round(float(tot_ret), 2),
            "final_multiple": round(float(eq[-1]), 2),
            "cagr_pct": round(float(cagr), 2),
            "max_dd_pct": round(float(max_dd), 2),
            "sharpe": round(float(sharpe), 2),
            "sortino": round(float(sortino), 2),
            "calmar": round(float(calmar), 2),
            "transitions_per_yr": round(n_reg_switches / years, 1),
            "pct_tqqq": round(tqqq_days * 100.0 / m, 1),
            "pct_qld": round(qld_days * 100.0 / m, 1),
            "pct_def": round(def_days * 100.0 / m, 1),
        },
        "eq": eq,
        "dd": dd,
        "regimes": regimes,
        "assets": assets,
        "blocks": blocks,
        "next_signal": next_signal,
    }

print("✓ Standalone signal, simulation, and block accounting functions registered.")"""),

    # Cell 6: Markdown - Section 3: Run Core Strategies & KPI Matrix
    nbf.v4.new_markdown_cell("""## 3. Simulate Core Strategies & Comparative KPI Summary

Simulates all 8 core strategies and passive benchmarks (`TQQQ`, `QQQ`, `SGOV`) across the post-warmup market timeline."""),

    # Cell 7: Code - Execute All Strategies & Display KPI Table
    nbf.v4.new_code_cell("""# Precompute signal features & defensive sleeve rankings
feats_40 = precompute_signal_features(px_c, donchian_window=40)
feats_50 = precompute_signal_features(px_c, donchian_window=50)
start_idx = int(feats_40["start_idx"])
loc0 = start_idx + 1
dates = all_dates[loc0:]

def_pick_default, asset_names = compute_defensive_picks(px_c, 90, 30, 50, 15.0, "mom_long")
def_pick_63_21, _ = compute_defensive_picks(px_c, 63, 21, 50, 15.0, "mom_long")
def_pick_60_20, _ = compute_defensive_picks(px_c, 60, 20, 50, 20.0, "mom_long")

close_mat = px_c[asset_names].values.astype(np.float64)
open_mat = px_o[asset_names].values.astype(np.float64)

tqqq_eq = px_c["TQQQ"].values[loc0:] / px_o["TQQQ"].values[loc0]
qqq_eq = px_c["QQQ"].values[loc0:] / px_o["QQQ"].values[loc0]

# Define Core 2-State Strategy Configurations
CORE_2STATE_SPECS = [
    (
        "2state_low_dd",
        "2-State Low-DD Pure Block (TQQQ ↔ DEF)",
        "2-State Low-DD",
        "2-State Pure Block",
        def_pick_63_21,
        {
            "exit_rvol": 24.0, "exit_vr": 1.35, "exit_spy": -2.5,
            "use_credit_exit": False, "exit_credit": -4.0,
            "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
            "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
            "entry_rvol": 22.0, "entry_vr": 1.30, "entry_spy": -2.5,
            "entry_logic_mode": 2, "donchian_rec_mode": 2,
            "recovery_bounce_pct": 4.0, "recovery_timeout_days": 25,
            "min_hold_tqqq": 2, "min_hold_def": 3, "rerank_def_days": 0,
        },
    ),
    (
        "2state_max_ret",
        "2-State Max-Return Pure Block (TQQQ ↔ DEF)",
        "2-State Max-Ret",
        "2-State Pure Block",
        def_pick_63_21,
        {
            "exit_rvol": 25.0, "exit_vr": 1.45, "exit_spy": -3.0,
            "use_credit_exit": False, "exit_credit": -4.0,
            "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
            "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
            "entry_rvol": 22.0, "entry_vr": 1.30, "entry_spy": -3.0,
            "entry_logic_mode": 2, "donchian_rec_mode": 2,
            "recovery_bounce_pct": 4.0, "recovery_timeout_days": 25,
            "min_hold_tqqq": 2, "min_hold_def": 3, "rerank_def_days": 0,
        },
    ),
    (
        "2state_weekly_rot",
        "2-State Weekly DEF Rotation (TQQQ ↔ DEF)",
        "2-State Wk-Rot",
        "2-State Active Sleeve",
        def_pick_60_20,
        {
            "exit_rvol": 36.0, "exit_vr": 1.45, "exit_spy": -3.5,
            "use_credit_exit": False, "exit_credit": -4.0,
            "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
            "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
            "entry_rvol": 24.0, "entry_vr": 1.25, "entry_spy": -1.0,
            "entry_logic_mode": 0, "donchian_rec_mode": 2,
            "recovery_bounce_pct": 3.0, "recovery_timeout_days": 25,
            "min_hold_tqqq": 1, "min_hold_def": 4, "rerank_def_days": 5,
        },
    ),
    (
        "2state_rsi_filtered",
        "2-State + RSI-14 Recovery Filter",
        "2-State + RSI-14",
        "Signal Permutation",
        def_pick_63_21,
        {
            "exit_rvol": 32.0, "exit_vr": 1.40, "exit_spy": -3.0,
            "use_credit_exit": False, "exit_credit": -4.0,
            "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
            "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
            "entry_rvol": 28.0, "entry_vr": 1.25, "entry_spy": -2.0,
            "entry_logic_mode": 2, "donchian_rec_mode": 2,
            "recovery_bounce_pct": 3.5, "recovery_timeout_days": 25,
            "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 21,
            "use_rsi_entry": True, "entry_rsi_min": 36.0,
        },
    ),
    (
        "2state_macro_flight",
        "2-State + Flight-to-Safety Macro",
        "2-State + Macro",
        "Signal Permutation",
        def_pick_63_21,
        {
            "exit_rvol": 34.0, "exit_vr": 1.45, "exit_spy": -3.0,
            "use_credit_exit": False, "exit_credit": -4.0,
            "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
            "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
            "entry_rvol": 30.0, "entry_vr": 1.25, "entry_spy": -2.0,
            "entry_logic_mode": 2, "donchian_rec_mode": 2,
            "recovery_bounce_pct": 4.0, "recovery_timeout_days": 25,
            "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 21,
            "use_flight_safety_exit": True, "exit_flight_safety": 4.5,
        },
    ),
    (
        "2state_all_weather_multi",
        "2-State Multi-Signal All-Weather",
        "2-State All-Weather",
        "Combined Multi-Signal",
        def_pick_63_21,
        {
            "exit_rvol": 33.0, "exit_vr": 1.45, "exit_spy": -3.0,
            "use_credit_exit": False, "exit_credit": -4.0,
            "use_donchian_exit": True, "donchian_rvol_ge": 16.0,
            "bull_spy_thr": 99.0, "bull_rvol_buf": 0.0, "bull_vr_buf": 0.0,
            "entry_rvol": 30.0, "entry_vr": 1.25, "entry_spy": -2.0,
            "entry_logic_mode": 2, "donchian_rec_mode": 2,
            "recovery_bounce_pct": 3.5, "recovery_timeout_days": 25,
            "min_hold_tqqq": 1, "min_hold_def": 3, "rerank_def_days": 21,
            "use_rsi_entry": True, "entry_rsi_min": 36.0,
            "use_spy50_exit": True, "exit_spy50": -2.0,
            "use_flight_safety_exit": True, "exit_flight_safety": 4.5,
        },
    ),
]

strategies: List[Dict[str, Any]] = []
for key, label, short_label, family, pick_arr, cfg in CORE_2STATE_SPECS:
    eq, st_arr, ast_arr, rsn = simulate_2state_detailed(start_idx, feats_50, pick_arr, close_mat, open_mat, cfg)
    strategies.append(
        build_strategy_result(
            key, label, short_label, family, dates, all_dates, start_idx, eq, tqqq_eq, st_arr, ast_arr, asset_names, rsn, is_3state=False
        )
    )

# Simulate 3-State Original & Multi-Step Baselines
for key, label, short_label, multi in [
    ("3state_orig", "3-State Original (TQQQ ↔ QLD ↔ DEF)", "3-State (1-Step)", False),
    ("3state_multi", "3-State Multi-Step (Direct Jump Allowed)", "3-State (Multi)", True),
]:
    eq_3, st_3, ast_3, rsn_3 = simulate_3state_detailed(start_idx, feats_40, def_pick_default, close_mat, open_mat, multi_step=multi)
    strategies.append(
        build_strategy_result(
            key, label, short_label, "3-State Baseline", dates, all_dates, start_idx, eq_3, tqqq_eq, st_3, ast_3, asset_names, rsn_3, is_3state=True
        )
    )

# Build Comparative KPI Table
kpi_rows = []
for s in strategies:
    m = s["metrics"]
    kpi_rows.append({
        "Strategy / Asset": s["label"],
        "Family": s["family"],
        "Total Return": f"{m['total_return_pct']:+,.1f}%",
        "Final Multiple": f"{m['final_multiple']:.2f}x",
        "CAGR": f"{m['cagr_pct']:.2f}%",
        "Max Drawdown": f"{m['max_dd_pct']:.2f}%",
        "Sharpe": f"{m['sharpe']:.2f}",
        "Sortino": f"{m['sortino']:.2f}",
        "Trades/Yr": f"{m['transitions_per_yr']:.1f}",
        "% TQQQ": f"{m['pct_tqqq']:.1f}%",
        "% DEF": f"{m['pct_def']:.1f}%",
    })

for b_label, b_eq, pct_t, pct_d in [
    ("Buy & Hold TQQQ (3x Nasdaq-100)", tqqq_eq, "100.0%", "0.0%"),
    ("Buy & Hold QQQ (1x Nasdaq-100)", qqq_eq, "0.0%", "0.0%"),
]:
    tot_r, cagr_r, mdd_r, sh_r, so_r, _ = compute_metrics(b_eq)
    kpi_rows.append({
        "Strategy / Asset": b_label,
        "Family": "Passive Benchmark",
        "Total Return": f"{tot_r:+,.1f}%",
        "Final Multiple": f"{b_eq[-1]:.2f}x",
        "CAGR": f"{cagr_r:.2f}%",
        "Max Drawdown": f"{mdd_r:.2f}%",
        "Sharpe": f"{sh_r:.2f}",
        "Sortino": f"{so_r:.2f}",
        "Trades/Yr": "0.0",
        "% TQQQ": pct_t,
        "% DEF": pct_d,
    })

kpi_df = pd.DataFrame(kpi_rows)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
print(f"=== Post-Warmup Performance Summary ({dates[0]} to {dates[-1]}, {len(dates)} sessions) ===")
kpi_df"""),

    # Cell 8: Markdown - Section 4: Equity & Drawdown Curves
    nbf.v4.new_markdown_cell("""## 4. Equity Growth & Underwater Drawdown Visualizations

Visualizing the compounding trajectories and downside protection across the core regime-switching strategies vs `TQQQ` and `QQQ`."""),

    # Cell 9: Code - Plot
    nbf.v4.new_code_cell("""fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})

plot_strats = [
    ("2state_weekly_rot", "#F59E0B", 2.2, "-"),
    ("2state_low_dd", "#10B981", 1.8, "-"),
    ("2state_max_ret", "#38BDF8", 1.8, "-"),
    ("3state_orig", "#A78BFA", 1.5, "--"),
    ("3state_multi", "#818CF8", 1.5, ":"),
]

dates_idx = pd.to_datetime(dates)

for key, color, lw, ls in plot_strats:
    st = next(s for s in strategies if s["key"] == key)
    ax1.plot(dates_idx, st["eq"], label=f"{st['short_label']} ({st['metrics']['cagr_pct']:.1f}% CAGR)", color=color, linewidth=lw, linestyle=ls)
    ax2.plot(dates_idx, st["dd"], color=color, linewidth=lw, linestyle=ls)

ax1.plot(dates_idx, tqqq_eq, label="B&H TQQQ (3x)", color="#64748B", linewidth=1.2, alpha=0.7)
ax2.plot(dates_idx, compute_drawdown_series(tqqq_eq), color="#64748B", linewidth=1.0, alpha=0.6)

ax1.plot(dates_idx, qqq_eq, label="B&H QQQ (1x)", color="#475569", linewidth=1.2, alpha=0.7)
ax2.plot(dates_idx, compute_drawdown_series(qqq_eq), color="#475569", linewidth=1.0, alpha=0.6)

ax1.set_yscale("log")
ax1.set_title("Core Regime Strategies vs Benchmarks: Equity Growth (Log Scale)", fontsize=14, fontweight="bold", pad=12, color="#F8FAFC")
ax1.set_ylabel("Portfolio Multiple (Log)", fontsize=11, color="#94A3B8")
ax1.grid(True, which="both")
ax1.legend(loc="upper left", framealpha=0.8, facecolor="#0F172A", edgecolor="#334155", fontsize=9)

ax2.set_title("Underwater Drawdown (%)", fontsize=12, fontweight="bold", pad=8, color="#F8FAFC")
ax2.set_ylabel("Drawdown (%)", fontsize=11, color="#94A3B8")
ax2.set_xlabel("Date", fontsize=11, color="#94A3B8")
ax2.grid(True)
ax2.set_ylim(-90, 5)

plt.tight_layout()
plt.show()"""),

    # Cell 10: Markdown - Section 5: Active Strategy Block Ledger
    nbf.v4.new_markdown_cell("""## 5. Regime Block Ledger & Trade Statistics (Default: Weekly DEF Rotation)

Configures the active strategy (`ACTIVE_STRATEGY_KEY = "2state_weekly_rot"` by default) and audits its historical block win rate and recent transitions."""),

    # Cell 11: Code - Block Stats & Recent Blocks
    nbf.v4.new_code_cell("""# Configure active strategy (Default: 2state_weekly_rot)
ACTIVE_STRATEGY_KEY = "2state_weekly_rot"
active_strat = next(s for s in strategies if s["key"] == ACTIVE_STRATEGY_KEY)

blocks = active_strat["blocks"]
all_blks = [b for b in blocks]
tqqq_blks = [b for b in blocks if b["regime"] == "TQQQ"]
def_blks = [b for b in blocks if b["regime"] == "DEF"]

def calc_win_stats(blist):
    if not blist:
        return {}
    wins = [b for b in blist if b["return_pct"] > 0]
    losses = [b for b in blist if b["return_pct"] <= 0]
    wr = len(wins) / len(blist) * 100.0
    avg_w = np.mean([b["return_pct"] for b in wins]) if wins else 0.0
    avg_l = np.mean([b["return_pct"] for b in losses]) if losses else 0.0
    payoff = abs(avg_w / avg_l) if avg_l != 0 else np.nan
    return {
        "Count": len(blist),
        "Win Rate": f"{wr:.1f}%",
        "Avg Gain": f"+{avg_w:.2f}%",
        "Avg Loss": f"{avg_l:.2f}%",
        "Payoff": f"{payoff:.2f}x",
    }

blk_summary = pd.DataFrame([
    {"Segment": "ALL Blocks", **calc_win_stats(all_blks)},
    {"Segment": "TQQQ Blocks (Risk-On)", **calc_win_stats(tqqq_blks)},
    {"Segment": "DEF Blocks (Defensive)", **calc_win_stats(def_blks)},
]).set_index("Segment")

print(f"=== {active_strat['label']} — Historical Block Performance ===")
display(blk_summary)

print("\\n=== Recent 8 Strategy Blocks ===")
recent_df = pd.DataFrame(blocks[-8:])[[
    "block_id", "regime", "asset", "start_date", "end_date", "days", "return_pct", "tqqq_return_pct", "alpha_vs_tqqq_pct", "trigger_reason"
]].rename(columns={
    "block_id": "ID", "regime": "Regime", "asset": "Asset", "start_date": "Start", "end_date": "End",
    "days": "Days", "return_pct": "Return %", "tqqq_return_pct": "TQQQ %", "alpha_vs_tqqq_pct": "Alpha %", "trigger_reason": "Trigger"
})
display(recent_df)"""),

    # Cell 12: Markdown - Section 6: Final Cell Description
    nbf.v4.new_markdown_cell("""## 6. Live Operational Sentinel & Block Profitability Audit

The final cell outputs strictly:
1. **What trades to do next**
2. **How profitable was this block compared to holding SGOV, QQQ, TQQQ, and other strategies**"""),

    # Cell 13: Code - FINAL CELL
    nbf.v4.new_code_cell("""# ==============================================================================
# FINAL CELL: Live Regime Decision Gate & Block Profitability Audit
# ==============================================================================
# The output of this cell directly reports:
# 1. WHAT TRADES TO DO NEXT
# 2. HOW PROFITABLE THIS BLOCK WAS COMPARED TO HOLDING SGOV, QQQ, TQQQ, AND OTHER STRATEGIES
# ==============================================================================

TARGET_STRATEGY = active_strat
active_blk = TARGET_STRATEGY["blocks"][-1]
sig = TARGET_STRATEGY.get("next_signal") or {}

# 1. WHAT TRADES TO DO NEXT
has_change = sig.get("has_change", False)
cur_reg = sig.get("current_regime", active_blk["regime"])
cur_ast = sig.get("current_asset", active_blk["asset"])
nxt_reg = sig.get("next_regime", cur_reg)
nxt_ast = sig.get("next_asset", cur_ast)

if has_change:
    if cur_reg != nxt_reg:
        directive = f"At next market open, rebalance portfolio: liquidate 100% {cur_ast} and allocate 100% to {nxt_ast}."
    else:
        directive = f"At next market open, rotate defensive sleeve: sell 100% {cur_ast} and allocate 100% to {nxt_ast}."
    status_tag = "[ACTION REQUIRED - REBALANCE/SWITCH]"
    trigger_info = sig.get("trigger_reason") or "Regime gate triggered"
else:
    directive = f"No trades required. Maintain existing 100% allocation in {cur_ast}."
    status_tag = "[HOLD - NO ACTION REQUIRED]"
    trigger_info = active_blk.get("trigger_reason", "Regime criteria maintained")

# 2. HOW PROFITABLE WAS THIS BLOCK COMPARED TO HOLDING SGOV, QQQ, TQQQ, AND OTHER STRATEGIES
s_idx = active_blk["start_idx"]
e_idx = active_blk["end_idx"]
base_idx = s_idx - 1 if s_idx > 0 else 0

d_base = dates[base_idx]
d_start = active_blk["start_date"]
d_end = active_blk["end_date"]
sessions_held = active_blk["days"]

strat_ret = (float(TARGET_STRATEGY["eq"][e_idx]) / float(TARGET_STRATEGY["eq"][base_idx]) - 1.0) * 100.0
tqqq_ret = (float(tqqq_eq[e_idx]) / float(tqqq_eq[base_idx]) - 1.0) * 100.0
qqq_ret = (float(qqq_eq[e_idx]) / float(qqq_eq[base_idx]) - 1.0) * 100.0
bil_ret = (float(px_c["BIL"].loc[d_end]) / float(px_c["BIL"].loc[d_base]) - 1.0) * 100.0

sgov_base = float(sgov_close.loc[:d_base].iloc[-1]) if len(sgov_close.loc[:d_base]) > 0 else float(sgov_close.iloc[0])
sgov_end = float(sgov_close.loc[:d_end].iloc[-1]) if len(sgov_close.loc[:d_end]) > 0 else float(sgov_close.iloc[-1])
sgov_ret = (sgov_end / sgov_base - 1.0) * 100.0

benchmark_items = [
    {"name": "SGOV (0-3M Treasury Cash ETF)", "type": "Benchmark", "asset": "Cash (SGOV)", "return": sgov_ret, "alpha": strat_ret - sgov_ret},
    {"name": "BIL (1-3M T-Bill ETF)", "type": "Benchmark", "asset": "Cash (BIL)", "return": bil_ret, "alpha": strat_ret - bil_ret},
    {"name": "QQQ (1x Nasdaq-100)", "type": "Benchmark", "asset": "QQQ", "return": qqq_ret, "alpha": strat_ret - qqq_ret},
    {"name": "TQQQ (3x Nasdaq-100)", "type": "Benchmark", "asset": "TQQQ", "return": tqqq_ret, "alpha": strat_ret - tqqq_ret},
]

other_strategy_items = []
for s in strategies:
    if s["key"] != TARGET_STRATEGY["key"]:
        other_ret = (float(s["eq"][e_idx]) / float(s["eq"][base_idx]) - 1.0) * 100.0
        other_asset = s["assets"][e_idx]
        other_strategy_items.append({
            "name": s["label"],
            "type": "Strategy",
            "asset": other_asset,
            "return": other_ret,
            "alpha": strat_ret - other_ret,
        })

border_heavy = "=" * 106
border_light = "-" * 106

print(f"\\n{border_heavy}")
print("1. WHAT TRADES TO DO NEXT")
print(border_heavy)
print(f"Strategy         : {TARGET_STRATEGY['label']}")
print(f"Current Holding  : {cur_reg} -> 100% {cur_ast}")
print(f"Upcoming Signal  : {nxt_reg} -> 100% {nxt_ast}")
print(f"Status           : {status_tag}")
print(f"Action Directive : {directive}")
print(f"Execution Target : Target execution window: Next Market Open ({dates[-1]} Close -> Next Open)")
print(f"Trigger Reason   : {trigger_info}")
print(f"Rebalance Review : Weekly DEF Sleeve Re-ranking evaluated every 5 sessions (or on regime switch).")

print(f"\\n{border_heavy}")
print("2. HOW PROFITABLE THIS BLOCK WAS COMPARED TO HOLDING SGOV, QQQ, TQQQ, AND OTHER STRATEGIES")
print(border_heavy)
print(f"Active Block     : Block #{active_blk['block_id']} ({active_blk['regime']} Regime | Holding: 100% {cur_ast})")
print(f"Block Window     : {d_start} -> {d_end} ({sessions_held} trading session{'s' if sessions_held > 1 else ''}, Base Date: {d_base} Close)")
print(f"This Block P&L   : {strat_ret:+.2f}%\\n")

header = f"{'Strategy / Benchmark':<45} {'Type':<10} {'Asset Held':<12} {'Block Return':>13} {'Alpha vs Block':>15}  {'Verdict':<12}"
print(header)
print(border_light)

ret_str = f"{strat_ret:+.2f}%"
print(f"{TARGET_STRATEGY['label'] + ' [ACTIVE]':<45} {'Strategy':<10} {cur_ast:<12} {ret_str:>13} {'---':>15}  {'[ACTIVE]':<12}")
print(border_light)

for item in benchmark_items:
    ret_str = f"{item['return']:+.2f}%"
    alpha_str = f"{item['alpha']:+.2f}%"
    verdict = "[OUTPERFORM]" if item["alpha"] > 0 else ("[TIED]" if abs(item["alpha"]) < 0.005 else "[LAG]")
    print(f"{item['name']:<45} {item['type']:<10} {item['asset']:<12} {ret_str:>13} {alpha_str:>15}  {verdict:<12}")

print(border_light)

for item in other_strategy_items:
    ret_str = f"{item['return']:+.2f}%"
    alpha_str = f"{item['alpha']:+.2f}%"
    verdict = "[OUTPERFORM]" if item["alpha"] > 0 else ("[TIED]" if abs(item["alpha"]) < 0.005 else "[LAG]")
    print(f"{item['name']:<45} {item['type']:<10} {item['asset']:<12} {ret_str:>13} {alpha_str:>15}  {verdict:<12}")

print(border_heavy + "\\n")""")
]

nb = nbf.v4.new_notebook(cells=cells)
output_path = PROJECT_ROOT / "Core_Strategies_Weekly_Rotation.ipynb"
with open(output_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Successfully created standalone Colab notebook {output_path} with {len(cells)} cells.")
