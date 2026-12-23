"""
Two-Step (2-State: TQQQ <-> DEF) Strategy Backtesting & Optimization Suite
==========================================================================
Leaves the existing 3-state strategy (A_RVol_v3_Live_Dashboard_Corrected.ipynb / src/arvol_v3.py)
completely untouched and develops a new 2-state regime strategy that moves directly between
TQQQ (3x Nasdaq-100) and DEF (Defensive Momentum Sleeve: TLT / GLD / XLU / XLE / BIL Cash).

Backtesting Libraries Integrated:
1. Numba + VectorBT (`numba.njit` + `vectorbt`): High-speed JIT-compiled stateful regime simulation
   & multi-asset portfolio analytics across tens of thousands of parameter combinations.
2. Optuna (`optuna`): Bayesian TPE hyperparameter & rule-structure optimization.
3. `backtesting.py` (`backtesting.Backtest`, `Strategy`): Event-driven bar-by-bar cross-validation
   and built-in `.optimize()` grid verification.
"""

import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from numba import njit

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1. Universe & Baseline Constants (matching A-RVol v3 notebook)
# ---------------------------------------------------------------------------
RISK_ON_3X = "TQQQ"
RISK_ON_2X = "QLD"
SIGNAL_EQUITY = "QQQ"
SIGNAL_TREND = "SPY"
CREDIT_HY = "HYG"
CREDIT_IG = "LQD"
DEFENSIVE_SLEEVE = ["TLT", "GLD", "XLU", "XLE"]
CASH_TICKER = "SGOV"
ALL_TICKERS = [SIGNAL_EQUITY, SIGNAL_TREND, CREDIT_HY, CREDIT_IG] + DEFENSIVE_SLEEVE + [RISK_ON_3X, RISK_ON_2X, "BIL", CASH_TICKER]

HISTORY_START = "2018-01-01"
ANNUALIZE = 252


def get_latest_market_session(probe_ticker: str = "QQQ") -> Optional[str]:
    """Fast probe against Yahoo Finance (last 5 days) to check the latest trading session date (YYYY-MM-DD)."""
    try:
        probe = yf.download(probe_ticker, period="5d", interval="1d", auto_adjust=False, actions=False, progress=False)
        if probe is not None and len(probe) > 0:
            idx = probe.index
            if getattr(idx, "tz", None) is not None:
                idx = idx.tz_localize(None)
            return idx[-1].strftime("%Y-%m-%d")
    except Exception as exc:
        print(f"[MarketData] Warning: Yahoo Finance probe failed ({exc})")
    return None


def check_market_data_freshness(use_extended: bool = True) -> Dict[str, Any]:
    """
    Check if the locally cached market data is up to date against the latest Yahoo Finance session.
    Returns status dictionary with 'is_up_to_date', 'cached_last_date', 'latest_market_date', etc.
    """
    data_dir = Path(__file__).resolve().parent.parent / "data"
    close_file = data_dir / ("market_extended_close.csv" if use_extended else "market_standard_close.csv")
    open_file = data_dir / ("market_extended_open.csv" if use_extended else "market_standard_open.csv")

    cached_last_date = None
    if close_file.exists() and open_file.exists():
        try:
            with open(close_file, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
            if len(lines) > 1:
                cached_last_date = lines[-1].split(",")[0].strip()
        except Exception:
            pass

    latest_remote = get_latest_market_session("QQQ")
    if latest_remote is None:
        return {
            "is_up_to_date": cached_last_date is not None,
            "cached_last_date": cached_last_date,
            "latest_market_date": None,
            "probe_ok": False,
            "reason": f"Probe offline; using cached session {cached_last_date}" if cached_last_date else "No cache and probe failed",
        }

    if cached_last_date is None:
        return {
            "is_up_to_date": False,
            "cached_last_date": None,
            "latest_market_date": latest_remote,
            "probe_ok": True,
            "reason": f"No local cache found; latest market session is {latest_remote}",
        }

    is_current = cached_last_date >= latest_remote
    return {
        "is_up_to_date": is_current,
        "cached_last_date": cached_last_date,
        "latest_market_date": latest_remote,
        "probe_ok": True,
        "reason": f"Cache is current through {cached_last_date}" if is_current else f"Cache outdated ({cached_last_date} < {latest_remote})",
    }


def download_market_data(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    use_extended: bool = False,
    force_download: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download or load cached dividend-adjusted Close and Open prices.
    Automatically checks market data freshness on startup and fetches the latest data if stale.
    """
    if start_date is None:
        start_date = "1999-03-10" if use_extended else HISTORY_START

    data_dir = Path(__file__).resolve().parent.parent / "data"
    close_file = data_dir / ("market_extended_close.csv" if use_extended else "market_standard_close.csv")
    open_file = data_dir / ("market_extended_open.csv" if use_extended else "market_standard_open.csv")

    # If cache exists and force_download is not requested, check freshness
    if close_file.exists() and open_file.exists() and not force_download:
        freshness = check_market_data_freshness(use_extended=use_extended)
        cached_last = freshness["cached_last_date"]
        use_cache = False
        if end_date is not None:
            if cached_last and cached_last >= end_date:
                use_cache = True
        elif freshness["is_up_to_date"]:
            use_cache = True

        if use_cache:
            try:
                px_adj = pd.read_csv(close_file, index_col=0, parse_dates=True)
                px_open_adj = pd.read_csv(open_file, index_col=0, parse_dates=True)
                req_global = {"UPRO", "SSO", "EFA", "EEM", "EWJ", "IEF", "XLP", "SGOV"}
                if use_extended and not req_global.issubset(set(px_adj.columns)):
                    print("[MarketData] Expanding cached extended dataset with Global ETFs & SGOV...")
                else:
                    if start_date or end_date:
                        px_adj = px_adj.loc[start_date:end_date]
                        px_open_adj = px_open_adj.loc[start_date:end_date]
                    print(f"[MarketData] Local data is up to date ({freshness['reason']}). Loaded {len(px_adj)} sessions: {px_adj.index[0].strftime('%Y-%m-%d')} -> {px_adj.index[-1].strftime('%Y-%m-%d')}.")
                    return px_adj, px_open_adj
            except Exception as exc:
                print(f"[MarketData] Cache read failed ({exc}), fetching latest data from Yahoo Finance...")

    # Data is missing or outdated -> Pull latest data
    print(f"[MarketData] Data update required. Pulling latest {'extended' if use_extended else 'standard'} market data from Yahoo Finance...")
    if use_extended:
        from src.synthetic_generator import build_extended_market_data
        px_adj, px_open_adj, _ = build_extended_market_data(start_date=start_date or "1999-03-10", end_date=end_date, save_csv=True)
        return px_adj, px_open_adj

    raw = yf.download(ALL_TICKERS, start=start_date, end=end_date, interval="1d", auto_adjust=False, actions=False, progress=False)
    if raw is None or len(raw) == 0:
        if close_file.exists() and open_file.exists():
            print("[MarketData] Warning: yfinance returned no data. Falling back to existing cached data.")
            px_adj = pd.read_csv(close_file, index_col=0, parse_dates=True)
            px_open_adj = pd.read_csv(open_file, index_col=0, parse_dates=True)
            return (px_adj.loc[start_date:end_date], px_open_adj.loc[start_date:end_date]) if (start_date or end_date) else (px_adj, px_open_adj)
        raise RuntimeError("yfinance returned no data and no cache is available.")

    def _extract(field: str) -> pd.DataFrame:
        out = raw[field].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[[field]].copy()
        out = out.reindex(columns=ALL_TICKERS)
        out.index = pd.to_datetime(out.index)
        if getattr(out.index, "tz", None) is not None:
            out.index = out.index.tz_localize(None)
        out.index = out.index.normalize()
        return out.sort_index()

    px_adj = _extract("Adj Close")
    px_raw = _extract("Close")
    op_raw = _extract("Open")

    common_idx = px_adj.dropna().index.intersection(px_raw.dropna().index)
    px_adj, px_raw, op_raw = px_adj.loc[common_idx], px_raw.loc[common_idx], op_raw.loc[common_idx]

    px_open_raw = op_raw.where(op_raw > 0, px_raw)
    px_open_adj = (px_open_raw * (px_adj / px_raw)).where(op_raw > 0, px_adj)

    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        px_adj.to_csv(close_file, float_format="%.10f", index_label="Date")
        px_open_adj.to_csv(open_file, float_format="%.10f", index_label="Date")
    except Exception as e:
        print(f"[MarketData] Warning: failed to save standard cache ({e})")

    return px_adj, px_open_adj


# ---------------------------------------------------------------------------
# 2. Defensive Sleeve Precomputation (with configurable momentum / extension)
# ---------------------------------------------------------------------------
def compute_defensive_picks(
    px_c: pd.DataFrame,
    mom_long_days: int = 90,
    mom_short_days: int = 30,
    ext_sma_window: int = 50,
    ext_max_pct: float = 15.0,
    rank_by: str = "mom_long",
) -> Tuple[np.ndarray, List[str]]:
    """
    Vectorized daily top defensive asset selection across TLT, GLD, XLU, XLE, and SGOV
    (with SGOV both actively ranked as a defensive sleeve and serving as cash fallback).
    Returns:
      - pick_idx: int32 array of length N giving the column index in `asset_names` selected at each session close.
      - asset_names: ['TQQQ', 'QLD', 'TLT', 'GLD', 'XLU', 'XLE', 'SGOV'] (falls back to 'BIL' if 'SGOV' absent)
    """
    cash_col = CASH_TICKER if CASH_TICKER in px_c.columns else "BIL"
    ranked_def = DEFENSIVE_SLEEVE + [cash_col]
    asset_names = [RISK_ON_3X, RISK_ON_2X] + ranked_def
    n = len(px_c)
    def_prices = px_c[ranked_def].values  # shape (n, 5): TLT, GLD, XLU, XLE, SGOV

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

    best_def_col = np.argmax(score, axis=1)  # 0..4 corresponding to TLT, GLD, XLU, XLE, SGOV
    any_qual = qualifies.any(axis=1)

    # Map to asset_names index: TQQQ=0, QLD=1, TLT=2, GLD=3, XLU=4, XLE=5, SGOV=6
    pick_idx = np.where(any_qual, best_def_col + 2, 6).astype(np.int32)
    return pick_idx, asset_names


# ---------------------------------------------------------------------------
# 3. Signal Feature Matrix Precomputation
# ---------------------------------------------------------------------------
def precompute_signal_features(
    px_c: pd.DataFrame,
    rvol_window: int = 15,
    vr_baseline_window: int = 252,
    sma_window: int = 200,
    credit_lookback: int = 20,
    donchian_window: int = 40,
    recovery_low_window: int = 5,
) -> Dict[str, np.ndarray]:
    q = px_c[SIGNAL_EQUITY]
    spy = px_c[SIGNAL_TREND]

    qqq_logret = np.log(q / q.shift(1))
    rvol = qqq_logret.rolling(rvol_window).std(ddof=1) * math.sqrt(ANNUALIZE) * 100.0
    rvol_base = rvol.rolling(vr_baseline_window).mean()
    vr = rvol / rvol_base

    spy_sma = spy.rolling(sma_window).mean()
    spy_dist = (spy / spy_sma - 1.0) * 100.0

    qqq_sma200 = q.rolling(sma_window).mean()
    qqq_dist = (q / qqq_sma200 - 1.0) * 100.0

    credit_ratio = px_c[CREDIT_HY] / px_c[CREDIT_IG]
    credit_chg = (credit_ratio / credit_ratio.shift(credit_lookback) - 1.0) * 100.0

    qqq_donchian_low = q.shift(1).rolling(donchian_window).min()
    is_donchian_low = (q <= qqq_donchian_low).values

    qqq_5d_low = q.shift(1).rolling(recovery_low_window).min()
    bounce_pct_actual = ((q / qqq_5d_low - 1.0) * 100.0).values

    # --- New Advanced Signals ---
    # 1. 14-day Wilder RSI on QQQ
    delta = q.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    rsi_14 = 100.0 - (100.0 / (1.0 + rs))

    # 2. SPY 50-day SMA Distance & Golden/Death Cross Ratio
    spy_sma50 = spy.rolling(50).mean()
    spy_50d_dist = (spy / spy_sma50 - 1.0) * 100.0
    spy_trend_ratio = (spy_sma50 / spy_sma - 1.0) * 100.0

    # 3. Flight-to-Safety Macro Signal: TLT vs SPY 10-day Ratio Momentum
    if "TLT" in px_c.columns:
        tlt_spy = px_c["TLT"] / (spy + 1e-12)
        flight_safety_mom = (tlt_spy / tlt_spy.shift(10) - 1.0) * 100.0
    else:
        flight_safety_mom = pd.Series(0.0, index=px_c.index)

    # 4. Normalized MACD Histogram on QQQ (12, 26, 9)
    ema12 = q.ewm(span=12, adjust=False).mean()
    ema26 = q.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = ((macd_line - macd_sig) / (q + 1e-12)) * 100.0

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
        "qqq_close": q.values.astype(np.float64),
        "rvol": rvol.values.astype(np.float64),
        "vr": vr.values.astype(np.float64),
        "spy_dist": spy_dist.values.astype(np.float64),
        "qqq_dist": qqq_dist.values.astype(np.float64),
        "credit_chg": credit_chg.values.astype(np.float64),
        "is_donchian_low": is_donchian_low.astype(np.bool_),
        "bounce_pct_actual": bounce_pct_actual.astype(np.float64),
        "rsi": rsi_14.fillna(50.0).values.astype(np.float64),
        "spy_50d_dist": spy_50d_dist.fillna(0.0).values.astype(np.float64),
        "spy_trend_ratio": spy_trend_ratio.fillna(0.0).values.astype(np.float64),
        "flight_safety_mom": flight_safety_mom.fillna(0.0).values.astype(np.float64),
        "macd_hist": macd_hist.fillna(0.0).values.astype(np.float64),
        "start_idx": start_idx,
    }


# ---------------------------------------------------------------------------
# 4. Numba JIT-Compiled 2-State (TQQQ <-> DEF) Engine + Next-Open Pricing
# ---------------------------------------------------------------------------
@njit(cache=True)
def simulate_2state_numba(
    start_idx: int,
    rvol: np.ndarray,
    vr: np.ndarray,
    trend_dist: np.ndarray,
    credit_chg: np.ndarray,
    is_donchian_low: np.ndarray,
    bounce_pct_actual: np.ndarray,
    def_pick_idx: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    # --- Exit rules (TQQQ -> DEF) ---
    exit_rvol: float,
    exit_vr: float,
    exit_spy: float,
    use_credit_exit: bool,
    exit_credit: float,
    use_donchian_exit: bool,
    donchian_rvol_ge: float,
    # Trend-conditioned exit buffer: if trend_dist > bull_spy_thr, add bull_rvol_buf to exit_rvol and bull_vr_buf to exit_vr
    bull_spy_thr: float,
    bull_rvol_buf: float,
    bull_vr_buf: float,
    # --- Entry rules (DEF -> TQQQ) ---
    entry_rvol: float,
    entry_vr: float,
    entry_spy: float,
    # entry_logic_mode:
    #   0 = ALL (rvol < entry_rvol AND vr < entry_vr AND trend_dist > entry_spy)
    #   1 = ANY_VOL_AND_TREND ((rvol < entry_rvol OR vr < entry_vr) AND trend_dist > entry_spy)
    #   2 = ALL_OR_FAST_BOUNCE (ALL condition OR (bounce_pct_actual >= bounce_pct AND vr < entry_vr * 1.15 AND trend_dist > entry_spy - 2.0))
    entry_logic_mode: int,
    # --- Donchian recovery rules ---
    # donchian_rec_mode:
    #   0 = ignore Donchian gate on re-entry (core gates only)
    #   1 = require (bounce OR timeout) IN ADDITION TO core gates (notebook default)
    #   2 = allow (bounce AND trend_dist > entry_spy) OR core gates
    donchian_rec_mode: int,
    recovery_bounce_pct: float,
    recovery_timeout_days: int,
    # --- Holding / Rotation rules ---
    min_hold_tqqq: int,
    min_hold_def: int,
    rerank_def_days: int,  # 0 = keep DEF pick from entry date (notebook default); >0 = re-evaluate every K sessions in DEF
    execution_mode: int,   # 0 = next_open, 1 = next_close
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Fast Numba-compiled 2-state (TQQQ <-> DEF) state machine and exact block/daily portfolio pricing.
    States: 0 = TQQQ, 2 = DEF (using 0 for TQQQ in asset_names, and def_pick_idx in 2..6 for DEF).
    Returns:
      - eq: daily equity curve from start_idx + 1 to n - 1
      - state_arr: state at each session (1 = TQQQ, 0 = DEF)
      - asset_arr: asset column index held at each signal close
      - n_transitions: total number of transitions
    """
    n = len(rvol)
    state_arr = np.zeros(n, dtype=np.int32)   # 1 = TQQQ, 0 = DEF
    asset_arr = np.zeros(n, dtype=np.int32)   # index into close_mat columns (0 = TQQQ, 2..6 = DEF pick)

    # Initial state at start_idx
    r0 = rvol[start_idx]
    v0 = vr[start_idx]
    s0 = trend_dist[start_idx]
    c0 = credit_chg[start_idx]
    d0 = is_donchian_low[start_idx] and (r0 >= donchian_rvol_ge)

    eff_exit_rvol0 = exit_rvol + (bull_rvol_buf if s0 > bull_spy_thr else 0.0)
    eff_exit_vr0 = exit_vr + (bull_vr_buf if s0 > bull_spy_thr else 0.0)

    exit_fired0 = (
        (r0 > eff_exit_rvol0)
        or (v0 > eff_exit_vr0)
        or (s0 < exit_spy)
        or (use_credit_exit and (c0 < exit_credit))
        or (use_donchian_exit and d0)
    )
    if exit_fired0:
        curr_state = 0  # DEF
        curr_asset = def_pick_idx[start_idx]
        via_donchian = use_donchian_exit and d0
    else:
        curr_state = 1  # TQQQ
        curr_asset = 0
        via_donchian = False

    days_in = 0
    days_in_asset = 0
    state_arr[start_idx] = curr_state
    asset_arr[start_idx] = curr_asset
    n_transitions = 0

    for i in range(start_idx + 1, n):
        days_in += 1
        days_in_asset += 1
        ri = rvol[i]
        vi = vr[i]
        si = trend_dist[i]
        ci = credit_chg[i]
        di = is_donchian_low[i] and (ri >= donchian_rvol_ge)
        bi = bounce_pct_actual[i] >= recovery_bounce_pct

        new_state = curr_state
        if curr_state == 1:  # Currently in TQQQ
            if days_in >= min_hold_tqqq:
                eff_exit_rvol = exit_rvol + (bull_rvol_buf if si > bull_spy_thr else 0.0)
                eff_exit_vr = exit_vr + (bull_vr_buf if si > bull_spy_thr else 0.0)
                if (
                    (ri > eff_exit_rvol)
                    or (vi > eff_exit_vr)
                    or (si < exit_spy)
                    or (use_credit_exit and (ci < exit_credit))
                    or (use_donchian_exit and di)
                ):
                    new_state = 0  # Move to DEF
                    via_donchian = use_donchian_exit and di
        else:  # Currently in DEF
            if days_in >= min_hold_def and days_in_asset >= min_hold_def:
                if entry_logic_mode == 0:
                    core_ok = (ri < entry_rvol) and (vi < entry_vr) and (si > entry_spy)
                elif entry_logic_mode == 1:
                    core_ok = ((ri < entry_rvol) or (vi < entry_vr)) and (si > entry_spy)
                else:
                    core_ok = ((ri < entry_rvol) and (vi < entry_vr) and (si > entry_spy)) or (
                        bi and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15) and (si > entry_spy - 2.0)
                    )

                if via_donchian and donchian_rec_mode == 1:
                    rec_ok = bi or (days_in >= recovery_timeout_days)
                    ok = core_ok and rec_ok
                elif via_donchian and donchian_rec_mode == 2:
                    rec_ok = bi or (days_in >= recovery_timeout_days)
                    ok = core_ok or (rec_ok and (si > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15))
                else:
                    ok = core_ok

                if ok:
                    new_state = 1  # Move to TQQQ
                    via_donchian = False

        if new_state != curr_state:
            n_transitions += 1
            curr_state = new_state
            days_in = 0
            days_in_asset = 0
            if curr_state == 1:
                curr_asset = 0
            else:
                curr_asset = def_pick_idx[i]
        else:
            if (
                curr_state == 0
                and rerank_def_days > 0
                and days_in_asset >= min_hold_def
                and (days_in_asset % rerank_def_days == 0)
            ):
                if def_pick_idx[i] != curr_asset:
                    curr_asset = def_pick_idx[i]
                    days_in_asset = 0

        state_arr[i] = curr_state
        asset_arr[i] = curr_asset

    # Exact portfolio pricing (matching notebook's `price_history` in Section 12)
    loc0 = start_idx + 1
    m = n - loc0
    eq = np.empty(m, dtype=np.float64)
    equity = 1.0
    for i in range(loc0, n):
        an = asset_arr[i - 1]
        ao = asset_arr[i - 2] if i > loc0 else an
        if execution_mode == 0:  # next_open
            if i == loc0:
                r = close_mat[i, an] / open_mat[i, an]
            else:
                r = (open_mat[i, ao] / close_mat[i - 1, ao]) * (close_mat[i, an] / open_mat[i, an])
        else:  # next_close
            r = 1.0 if i == loc0 else (close_mat[i, ao] / close_mat[i - 1, ao])
        equity *= r
        eq[i - loc0] = equity

    return eq, state_arr, asset_arr, n_transitions


@njit(cache=True)
def simulate_2state_extended_numba(
    start_idx: int,
    rvol: np.ndarray,
    vr: np.ndarray,
    trend_dist: np.ndarray,
    credit_chg: np.ndarray,
    is_donchian_low: np.ndarray,
    bounce_pct_actual: np.ndarray,
    def_pick_idx: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    # --- New signal arrays ---
    rsi: np.ndarray,
    spy_50d_dist: np.ndarray,
    flight_safety_mom: np.ndarray,
    # --- Exit rules (TQQQ -> DEF) ---
    exit_rvol: float,
    exit_vr: float,
    exit_spy: float,
    use_credit_exit: bool,
    exit_credit: float,
    use_donchian_exit: bool,
    donchian_rvol_ge: float,
    bull_spy_thr: float,
    bull_rvol_buf: float,
    bull_vr_buf: float,
    use_spy50_exit: bool,
    exit_spy50: float,
    use_flight_safety_exit: bool,
    exit_flight_safety: float,
    # --- Entry rules (DEF -> TQQQ) ---
    entry_rvol: float,
    entry_vr: float,
    entry_spy: float,
    entry_logic_mode: int,
    use_rsi_entry: bool,
    entry_rsi_min: float,
    # --- Donchian recovery rules ---
    donchian_rec_mode: int,
    recovery_bounce_pct: float,
    recovery_timeout_days: int,
    # --- Holding / Rotation rules ---
    min_hold_tqqq: int,
    min_hold_def: int,
    rerank_def_days: int,
    execution_mode: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Enhanced 2-State (TQQQ <-> DEF) state machine supporting RSI-14 oversold confirmation,
    SPY 50-day trend gate, and flight-to-safety macro acceleration triggers.
    """
    n = len(rvol)
    state_arr = np.zeros(n, dtype=np.int32)
    asset_arr = np.zeros(n, dtype=np.int32)

    r0 = rvol[start_idx]
    v0 = vr[start_idx]
    s0 = trend_dist[start_idx]
    c0 = credit_chg[start_idx]
    d0 = is_donchian_low[start_idx] and (r0 >= donchian_rvol_ge)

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
        curr_state = 0  # DEF
        curr_asset = def_pick_idx[start_idx]
        via_donchian = use_donchian_exit and d0
    else:
        curr_state = 1  # TQQQ
        curr_asset = 0
        via_donchian = False

    days_in = 0
    days_in_asset = 0
    state_arr[start_idx] = curr_state
    asset_arr[start_idx] = curr_asset
    n_transitions = 0

    for i in range(start_idx + 1, n):
        days_in += 1
        days_in_asset += 1
        ri = rvol[i]
        vi = vr[i]
        si = trend_dist[i]
        ci = credit_chg[i]
        di = is_donchian_low[i] and (ri >= donchian_rvol_ge)
        bi = bounce_pct_actual[i] >= recovery_bounce_pct

        new_state = curr_state
        if curr_state == 1:  # Currently in TQQQ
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
                    new_state = 0  # Move to DEF
                    via_donchian = use_donchian_exit and di
        else:  # Currently in DEF
            if days_in >= min_hold_def and days_in_asset >= min_hold_def:
                if entry_logic_mode == 0:
                    core_ok = (ri < entry_rvol) and (vi < entry_vr) and (si > entry_spy)
                elif entry_logic_mode == 1:
                    core_ok = ((ri < entry_rvol) or (vi < entry_vr)) and (si > entry_spy)
                else:
                    core_ok = ((ri < entry_rvol) and (vi < entry_vr) and (si > entry_spy)) or (
                        bi and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15) and (si > entry_spy - 2.0)
                    )

                # Optional RSI recovery gate: avoid entering while selling momentum is in free-fall
                rsi_ok = (not use_rsi_entry) or (rsi[i] >= entry_rsi_min)

                if via_donchian and donchian_rec_mode == 1:
                    rec_ok = bi or (days_in >= recovery_timeout_days)
                    ok = core_ok and rec_ok and rsi_ok
                elif via_donchian and donchian_rec_mode == 2:
                    rec_ok = bi or (days_in >= recovery_timeout_days)
                    ok = (core_ok or (rec_ok and (si > entry_spy) and (ri < entry_rvol * 1.15) and (vi < entry_vr * 1.15))) and rsi_ok
                else:
                    ok = core_ok and rsi_ok

                if ok:
                    new_state = 1  # Move to TQQQ
                    via_donchian = False

        if new_state != curr_state:
            n_transitions += 1
            curr_state = new_state
            days_in = 0
            days_in_asset = 0
            if curr_state == 1:
                curr_asset = 0
            else:
                curr_asset = def_pick_idx[i]
        else:
            if (
                curr_state == 0
                and rerank_def_days > 0
                and days_in_asset >= min_hold_def
                and (days_in_asset % rerank_def_days == 0)
            ):
                if def_pick_idx[i] != curr_asset:
                    curr_asset = def_pick_idx[i]
                    days_in_asset = 0

        state_arr[i] = curr_state
        asset_arr[i] = curr_asset

    # Exact portfolio pricing
    loc0 = start_idx + 1
    m = n - loc0
    eq = np.empty(m, dtype=np.float64)
    equity = 1.0
    for i in range(loc0, n):
        an = asset_arr[i - 1]
        ao = asset_arr[i - 2] if i > loc0 else an
        if execution_mode == 0:
            if i == loc0:
                r = close_mat[i, an] / open_mat[i, an]
            else:
                r = (open_mat[i, ao] / close_mat[i - 1, ao]) * (close_mat[i, an] / open_mat[i, an])
        else:
            r = 1.0 if i == loc0 else (close_mat[i, ao] / close_mat[i - 1, ao])
        equity *= r
        eq[i - loc0] = equity

    return eq, state_arr, asset_arr, n_transitions


@njit(cache=True)
def compute_metrics_numba(eq: np.ndarray, n_transitions: int) -> Tuple[float, float, float, float, float, float]:
    """Return (total_return_pct, cagr_pct, max_dd_pct, sharpe, sortino, calmar)."""
    m = len(eq)
    if m <= 1:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    total_ret = (eq[-1] / eq[0] - 1.0) * 100.0
    cagr = ((eq[-1] / eq[0]) ** (252.0 / (m - 1)) - 1.0) * 100.0

    peak = eq[0]
    max_dd = 0.0
    rets = np.empty(m - 1, dtype=np.float64)
    neg_sq_sum = 0.0
    for i in range(m):
        if eq[i] > peak:
            peak = eq[i]
        dd = (eq[i] / peak - 1.0) * 100.0
        if dd < max_dd:
            max_dd = dd
        if i > 0:
            r = eq[i] / eq[i - 1] - 1.0
            rets[i - 1] = r
            if r < 0.0:
                neg_sq_sum += r * r

    mean_r = np.mean(rets)
    std_r = np.std(rets)
    sharpe = (mean_r / std_r) * math.sqrt(252.0) if std_r > 1e-12 else 0.0
    downside_std = math.sqrt(neg_sq_sum / (m - 1))
    sortino = (mean_r / downside_std) * math.sqrt(252.0) if downside_std > 1e-12 else 0.0
    calmar = cagr / abs(max_dd) if max_dd < -1e-9 else 0.0
    return total_ret, cagr, max_dd, sharpe, sortino, calmar


@njit(cache=True)
def compute_extended_risk_metrics_numba(
    eq: np.ndarray, top_n: int = 10
) -> Tuple[float, float, float, float]:
    """
    Compute drawdown-pain and outlier-robustness backtest metrics:
      1. Burke Ratio (`burke`): `CAGR_dec / sqrt(sum(d_k^2))` across all distinct peak-to-peak
         drawdown episodes `d_k` (decimal depth). Penalizes both depth and frequency of drawdowns.
      2. Martin Ratio / Ulcer Performance Index (`martin`): `CAGR_% / UlcerIndex_%`, where
         `UlcerIndex_% = sqrt(mean(dd_%^2))`. Penalizes depth and duration of drawdowns.
      3. Ulcer Index (`ulcer_index_pct`): root-mean-square percentage underwater drawdown.
      4. Top-N Day Exclusion CAGR (`cagr_ex_top_n_pct`): annualized CAGR over the full time span
         after zeroing out the `top_n` highest single-day positive returns.
    """
    m = len(eq)
    if m <= 1:
        return 0.0, 0.0, 0.0, 0.0

    cagr_dec = (eq[-1] / eq[0]) ** (252.0 / (m - 1)) - 1.0
    cagr_pct = cagr_dec * 100.0

    peak = eq[0]
    ui_sq_sum = 0.0
    burke_sq_sum = 0.0
    in_dd = False
    cur_episode_max_dd = 0.0  # positive decimal

    rets = np.empty(m - 1, dtype=np.float64)
    for i in range(m):
        v = eq[i]
        if v >= peak:
            if in_dd:
                burke_sq_sum += cur_episode_max_dd * cur_episode_max_dd
                in_dd = False
                cur_episode_max_dd = 0.0
            peak = v
            dd_dec = 0.0
        else:
            dd_dec = (peak - v) / peak  # positive decimal
            in_dd = True
            if dd_dec > cur_episode_max_dd:
                cur_episode_max_dd = dd_dec

        dd_pct = dd_dec * 100.0
        ui_sq_sum += dd_pct * dd_pct
        if i > 0:
            rets[i - 1] = eq[i] / eq[i - 1] - 1.0

    if in_dd and cur_episode_max_dd > 0.0:
        burke_sq_sum += cur_episode_max_dd * cur_episode_max_dd

    ulcer_index_pct = math.sqrt(ui_sq_sum / m)
    martin = cagr_pct / ulcer_index_pct if ulcer_index_pct > 1e-9 else 0.0
    burke = cagr_dec / math.sqrt(burke_sq_sum) if burke_sq_sum > 1e-12 else 0.0

    # Top-N best positive daily return exclusion (keep full calendar span (m-1)/252 years)
    k = top_n if top_n > 0 else 0
    if k >= m - 1:
        k = max(0, m - 2)
    sorted_r = np.sort(rets)  # ascending
    # Exclude up to k largest returns (only if strictly positive)
    cutoff_idx = (m - 1) - k
    prod = 1.0
    for j in range(m - 1):
        r_val = sorted_r[j]
        if j >= cutoff_idx and r_val > 0.0:
            continue
        prod *= (1.0 + r_val)
    cagr_ex_top_n = ((prod ** (252.0 / (m - 1))) - 1.0) * 100.0 if prod > 1e-12 else -100.0

    return burke, martin, ulcer_index_pct, cagr_ex_top_n


@njit(cache=True)
def compute_tuw_and_roll12m_numba(eq: np.ndarray) -> Tuple[int, float, float]:
    """
    Compute:
      1. `max_tuw_days`: longest continuous trading-day stretch spent strictly below prior equity peak.
      2. `pos_roll_12m_pct`: % of rolling 252-trading-day windows with positive return (`nan` if `len(eq) <= 252`).
      3. `worst_roll_12m_pct`: worst rolling 252-trading-day return % (`nan` if `len(eq) <= 252`).
    """
    m = len(eq)
    if m <= 1:
        return 0, math.nan, math.nan

    peak = eq[0]
    cur_tuw = 0
    max_tuw = 0
    for i in range(m):
        v = eq[i]
        if v >= peak:
            peak = v
            cur_tuw = 0
        else:
            cur_tuw += 1
            if cur_tuw > max_tuw:
                max_tuw = cur_tuw

    if m > 252:
        n_roll = m - 252
        pos_cnt = 0
        min_r12 = 1e18
        for k in range(n_roll):
            r12 = eq[k + 252] / eq[k] - 1.0
            if r12 > 0.0:
                pos_cnt += 1
            if r12 < min_r12:
                min_r12 = r12
        pos_roll_pct = (pos_cnt / n_roll) * 100.0
        worst_roll_pct = min_r12 * 100.0
    else:
        pos_roll_pct = math.nan
        worst_roll_pct = math.nan

    return max_tuw, pos_roll_pct, worst_roll_pct


def compute_best_year_exclusion_cagr(
    eq: np.ndarray, dates: List[str]
) -> Dict[str, Any]:
    """
    Compute annualized CAGR after removing the single highest-returning calendar year
    from the equity curve (annualizing over the remaining trading days), plus worst calendar year.
    """
    m = len(eq)
    if m <= 2 or not dates or len(dates) != m:
        return {
            "cagr_ex_best_year": None,
            "best_year": None,
            "best_year_ret_pct": None,
            "worst_year": None,
            "worst_year_ret_pct": None,
        }

    rets = eq[1:] / eq[:-1] - 1.0
    years = [str(d)[:4] for d in dates[1:]]

    yr_prod: Dict[str, float] = {}
    yr_cnt: Dict[str, int] = {}
    for r, y in zip(rets, years):
        yr_prod[y] = yr_prod.get(y, 1.0) * (1.0 + float(r))
        yr_cnt[y] = yr_cnt.get(y, 0) + 1

    cand_worst_yrs = [y for y, cnt in yr_cnt.items() if cnt >= 20] or list(yr_prod.keys())
    worst_yr = min(cand_worst_yrs, key=lambda y: yr_prod[y]) if cand_worst_yrs else None
    worst_yr_ret = (yr_prod[worst_yr] - 1.0) * 100.0 if worst_yr is not None else None

    if len(yr_prod) < 2:
        return {
            "cagr_ex_best_year": None,
            "best_year": None,
            "best_year_ret_pct": None,
            "worst_year": worst_yr,
            "worst_year_ret_pct": round(float(worst_yr_ret), 2) if worst_yr_ret is not None else None,
        }

    best_yr = max(yr_prod.keys(), key=lambda y: yr_prod[y])
    best_yr_ret = (yr_prod[best_yr] - 1.0) * 100.0

    rem_prod = 1.0
    rem_days = 0
    for y, p in yr_prod.items():
        if y == best_yr:
            continue
        rem_prod *= p
        rem_days += yr_cnt[y]

    if rem_days < 2 or rem_prod <= 1e-12:
        cagr_ex = -100.0 if rem_days >= 2 else None
    else:
        cagr_ex = ((rem_prod ** (252.0 / rem_days)) - 1.0) * 100.0

    return {
        "cagr_ex_best_year": round(float(cagr_ex), 2) if cagr_ex is not None else None,
        "best_year": best_yr,
        "best_year_ret_pct": round(float(best_yr_ret), 2),
        "worst_year": worst_yr,
        "worst_year_ret_pct": round(float(worst_yr_ret), 2) if worst_yr_ret is not None else None,
    }


def _normalize_holding_tickers(ast_raw: str, fallback_reg: str) -> str:
    """Normalize a holding string by stripping percentage weights and sorting constituent tickers."""
    if not ast_raw:
        return fallback_reg
    tokens: List[str] = []
    for part in str(ast_raw).replace("/", "+").split("+"):
        clean = part.strip()
        if "%" in clean:
            clean = clean.split("%", 1)[1].strip()
        tk = "".join(ch for ch in clean.upper() if ch.isalnum())
        if tk:
            tokens.append(tk)
    return "+".join(sorted(set(tokens))) if tokens else fallback_reg


def compute_def_and_whipsaw_telemetry(
    eq: np.ndarray,
    regimes: Optional[List[str]] = None,
    assets: Optional[List[str]] = None,
    sgov_eq: Optional[np.ndarray] = None,
    max_whipsaw_days: int = 10,
) -> Dict[str, Any]:
    """
    Compute:
      1. `def_only_cagr_pct` & `def_vs_sgov_pct`: annualized return strictly across full pure `DEF`
         sessions (`regimes[i] == 'DEF' and regimes[i-1] == 'DEF'`, excluding pre-open equity overnight
         gap on transition-in morning, while capturing all within-DEF rotations) vs `SGOV` on same days.
      2. `whipsaw_drag_ppy` (`%/yr`), `whipsaw_rate_pct`, `whipsaw_count`: annualized drag and hit rate
         of completed short-lived constituent spells (`days <= max_whipsaw_days`) that exited at a loss
         (normalizing away pure percentage-weight drift on identical basket constituents).
    """
    m = len(eq)
    if m <= 1 or regimes is None or len(regimes) != m:
        return {
            "def_only_cagr_pct": None,
            "def_vs_sgov_pct": None,
            "def_active_days": 0,
            "whipsaw_drag_ppy": 0.0,
            "whipsaw_rate_pct": 0.0,
            "whipsaw_count": 0,
        }

    has_sgov = sgov_eq is not None and len(sgov_eq) == m
    def_prod = 1.0
    sgov_def_prod = 1.0
    def_cnt = 0

    for i in range(1, m):
        if regimes[i] == "DEF" and regimes[i - 1] == "DEF":
            r_s = float(eq[i] / eq[i - 1] - 1.0)
            def_prod *= max(1e-9, 1.0 + r_s)
            def_cnt += 1
            if has_sgov:
                r_g = float(sgov_eq[i] / sgov_eq[i - 1] - 1.0)
                sgov_def_prod *= max(1e-9, 1.0 + r_g)

    if def_cnt >= 5:
        def_cagr = ((def_prod ** (252.0 / def_cnt)) - 1.0) * 100.0 if def_prod > 1e-12 else -100.0
        if has_sgov:
            sgov_cagr = ((sgov_def_prod ** (252.0 / def_cnt)) - 1.0) * 100.0 if sgov_def_prod > 1e-12 else -100.0
            def_vs_sgov = round(float(def_cagr - sgov_cagr), 2)
        else:
            def_vs_sgov = None
        def_cagr_out = round(float(def_cagr), 2)
    else:
        def_cagr_out = None
        def_vs_sgov = None

    raw_assets = assets if (assets is not None and len(assets) == m) else regimes
    norm_seq = [_normalize_holding_tickers(raw_assets[i], regimes[i]) for i in range(m)]
    b_start = 0
    completed_cnt = 0
    whipsaw_cnt = 0
    whipsaw_prod = 1.0

    for j in range(1, m + 1):
        if j == m or regimes[j] != regimes[b_start] or norm_seq[j] != norm_seq[b_start]:
            b_end = j - 1
            if b_end < m - 1:  # completed spell (exited before end of sample)
                days = b_end - b_start + 1
                base_eq = float(eq[b_start - 1]) if b_start > 0 else float(eq[0])
                r_blk = float(eq[b_end] / base_eq - 1.0) if base_eq > 0 else 0.0
                completed_cnt += 1
                if days <= max_whipsaw_days and r_blk < 0.0:
                    whipsaw_cnt += 1
                    whipsaw_prod *= max(1e-9, 1.0 + r_blk)
            b_start = j

    years = max(1.0 / 252.0, (m - 1) / 252.0)
    whipsaw_drag = ((whipsaw_prod ** (1.0 / years)) - 1.0) * 100.0 if whipsaw_cnt > 0 else 0.0
    whipsaw_rate = (whipsaw_cnt / completed_cnt) * 100.0 if completed_cnt > 0 else 0.0

    return {
        "def_only_cagr_pct": def_cagr_out,
        "def_vs_sgov_pct": def_vs_sgov,
        "def_active_days": int(def_cnt),
        "whipsaw_drag_ppy": round(float(whipsaw_drag), 2),
        "whipsaw_rate_pct": round(float(whipsaw_rate), 1),
        "whipsaw_count": int(whipsaw_cnt),
    }


def compute_full_risk_telemetry(
    eq: np.ndarray,
    dates: List[str],
    top_n: int = 10,
    regimes: Optional[List[str]] = None,
    assets: Optional[List[str]] = None,
    sgov_eq: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute Burke, Martin (UPI), Ulcer Index, Top-5/10/20 Day Exclusion CAGR,
    Best-Year Exclusion CAGR, Worst Calendar Year, Max Time Under Water,
    % Positive Rolling 12M, DEF-Only CAGR (vs SGOV), and Whipsaw Drag (<=10d losing blocks).
    """
    eq_arr = np.asarray(eq, dtype=np.float64)
    burke, martin, ui_pct, ex_top_n = compute_extended_risk_metrics_numba(eq_arr, top_n)
    _, _, _, ex_top5 = compute_extended_risk_metrics_numba(eq_arr, 5)
    _, _, _, ex_top10 = compute_extended_risk_metrics_numba(eq_arr, 10)
    _, _, _, ex_top20 = compute_extended_risk_metrics_numba(eq_arr, 20)
    max_tuw, pos_r12, worst_r12 = compute_tuw_and_roll12m_numba(eq_arr)
    by_res = compute_best_year_exclusion_cagr(eq_arr, dates)
    sgov_arr = np.asarray(sgov_eq, dtype=np.float64) if sgov_eq is not None else None
    dw_res = compute_def_and_whipsaw_telemetry(eq_arr, regimes=regimes, assets=assets, sgov_eq=sgov_arr)
    return {
        "burke": round(float(burke), 2),
        "martin": round(float(martin), 2),
        "ulcer_index_pct": round(float(ui_pct), 2),
        "cagr_ex_top5_pct": round(float(ex_top5), 2),
        "cagr_ex_top10_pct": round(float(ex_top10), 2),
        "cagr_ex_top20_pct": round(float(ex_top20), 2),
        "cagr_ex_top_n_pct": round(float(ex_top_n), 2),
        "top_n": int(top_n),
        "cagr_ex_best_year_pct": by_res["cagr_ex_best_year"],
        "best_year": by_res["best_year"],
        "best_year_ret_pct": by_res["best_year_ret_pct"],
        "worst_year": by_res["worst_year"],
        "worst_year_ret_pct": by_res["worst_year_ret_pct"],
        "max_tuw_days": int(max_tuw),
        "max_tuw_months": round(float(max_tuw) / 21.0, 1),
        "pos_roll_12m_pct": round(float(pos_r12), 1) if not math.isnan(pos_r12) else None,
        "worst_roll_12m_pct": round(float(worst_r12), 2) if not math.isnan(worst_r12) else None,
        "def_only_cagr_pct": dw_res["def_only_cagr_pct"],
        "def_vs_sgov_pct": dw_res["def_vs_sgov_pct"],
        "def_active_days": dw_res["def_active_days"],
        "whipsaw_drag_ppy": dw_res["whipsaw_drag_ppy"],
        "whipsaw_rate_pct": dw_res["whipsaw_rate_pct"],
        "whipsaw_count": dw_res["whipsaw_count"],
    }


@njit(cache=True)
def compute_metrics_with_moments_numba(
    eq: np.ndarray, n_transitions: int
) -> Tuple[float, float, float, float, float, float, float, float]:
    """Return (total_return_pct, cagr_pct, max_dd_pct, sharpe, sortino, calmar, skewness, kurtosis)."""
    m = len(eq)
    if m <= 1:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0
    total_ret = (eq[-1] / eq[0] - 1.0) * 100.0
    cagr = ((eq[-1] / eq[0]) ** (252.0 / (m - 1)) - 1.0) * 100.0

    peak = eq[0]
    max_dd = 0.0
    rets = np.empty(m - 1, dtype=np.float64)
    neg_sq_sum = 0.0
    for i in range(m):
        if eq[i] > peak:
            peak = eq[i]
        dd = (eq[i] / peak - 1.0) * 100.0
        if dd < max_dd:
            max_dd = dd
        if i > 0:
            r = eq[i] / eq[i - 1] - 1.0
            rets[i - 1] = r
            if r < 0.0:
                neg_sq_sum += r * r

    mean_r = np.mean(rets)
    std_r = np.std(rets)
    sharpe = (mean_r / std_r) * math.sqrt(252.0) if std_r > 1e-12 else 0.0
    downside_std = math.sqrt(neg_sq_sum / (m - 1))
    sortino = (mean_r / downside_std) * math.sqrt(252.0) if downside_std > 1e-12 else 0.0
    calmar = cagr / abs(max_dd) if max_dd < -1e-9 else 0.0

    z_sum3 = 0.0
    z_sum4 = 0.0
    if std_r > 1e-12:
        for i in range(m - 1):
            zi = (rets[i] - mean_r) / std_r
            z_sum3 += zi * zi * zi
            z_sum4 += zi * zi * zi * zi
        skew = z_sum3 / (m - 1)
        kurt = z_sum4 / (m - 1)
    else:
        skew = 0.0
        kurt = 3.0

    return total_ret, cagr, max_dd, sharpe, sortino, calmar, skew, kurt


# ---------------------------------------------------------------------------
# 5. Baseline 3-State (TQQQ <-> QLD <-> DEF) Replication for Exact Comparison
# ---------------------------------------------------------------------------
@njit(cache=True)
def simulate_3state_baseline_numba(
    start_idx: int,
    rvol: np.ndarray,
    vr: np.ndarray,
    spy_dist: np.ndarray,
    credit_chg: np.ndarray,
    is_donchian_low: np.ndarray,
    bounce_pct_actual: np.ndarray,
    def_pick_idx: np.ndarray,
    close_mat: np.ndarray,
    open_mat: np.ndarray,
    multi_step: bool = False,
    execution_mode: int = 0,
) -> Tuple[np.ndarray, int]:
    """Exact Numba replication of the notebook's 3-state A-RVol v3 strategy."""
    n = len(rvol)
    asset_arr = np.zeros(n, dtype=np.int32)

    r0, v0, s0, c0 = rvol[start_idx], vr[start_idx], spy_dist[start_idx], credit_chg[start_idx]
    d0 = is_donchian_low[start_idx] and (r0 >= 20.0)
    if (r0 < 14.0) and (v0 < 0.90) and (s0 > 3.0):
        curr_state = 2  # TQQQ
        curr_asset = 0
    elif (r0 > 36.0) or (v0 > 1.40) or (s0 < -3.0) or (c0 < -4.0) or d0:
        curr_state = 0  # DEF
        curr_asset = def_pick_idx[start_idx]
    else:
        curr_state = 1  # QLD
        curr_asset = 1

    via_donchian = (curr_state == 0) and d0
    days_in = 0
    asset_arr[start_idx] = curr_asset
    n_transitions = 0

    for i in range(start_idx + 1, n):
        days_in += 1
        ri, vi, si, ci = rvol[i], vr[i], spy_dist[i], credit_chg[i]
        di = is_donchian_low[i] and (ri >= 20.0)
        bi = bounce_pct_actual[i] >= 3.0

        t2q = (ri > 18.0) or (vi > 1.25) or (si < -3.0)
        q2d = (ri > 36.0) or (vi > 1.40) or (si < -3.0) or (ci < -4.0) or di
        q2t = (ri < 14.0) and (vi < 0.90) and (si > 3.0)
        d2q_core = (ri < 25.0) and (vi < 1.10) and (si > -1.5)

        new_state = curr_state
        new_donch = via_donchian
        if curr_state == 2:
            if t2q:
                new_state = 1
                if multi_step and q2d:
                    new_state = 0
                    new_donch = di
        elif curr_state == 1:
            if q2d:
                new_state = 0
                new_donch = di
            elif q2t:
                new_state = 2
        else:
            rec_ok = (bi or (days_in >= 20)) if via_donchian else True
            if d2q_core and rec_ok:
                new_state = 1
                new_donch = False
                if multi_step and q2t:
                    new_state = 2

        if new_state != curr_state:
            n_transitions += 1
            curr_state = new_state
            via_donchian = new_donch
            days_in = 0
            if curr_state == 2:
                curr_asset = 0
            elif curr_state == 1:
                curr_asset = 1
            else:
                curr_asset = def_pick_idx[i]

        asset_arr[i] = curr_asset

    loc0 = start_idx + 1
    m = n - loc0
    eq = np.empty(m, dtype=np.float64)
    equity = 1.0
    for i in range(loc0, n):
        an = asset_arr[i - 1]
        ao = asset_arr[i - 2] if i > loc0 else an
        if execution_mode == 0:
            r = (close_mat[i, an] / open_mat[i, an]) if i == loc0 else (open_mat[i, ao] / close_mat[i - 1, ao]) * (close_mat[i, an] / open_mat[i, an])
        else:
            r = 1.0 if i == loc0 else (close_mat[i, ao] / close_mat[i - 1, ao])
        equity *= r
        eq[i - loc0] = equity

    return eq, n_transitions
