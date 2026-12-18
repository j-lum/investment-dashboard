"""
Synthetic Leveraged ETF & Extended Historical Dataset Generator (`src/synthetic_generator.py`)
==============================================================================================
Synthesizes pre-inception daily Close and Open histories for 3x (`TQQQ`) and 2x (`QLD`)
from `QQQ` using dynamic US Treasury Bill yields (`^IRX`), institutional total-return swap
financing spreads, and ETF expense ratios. Also backwards-stitches pre-inception defensive
and credit sleeve ETFs (`TLT`, `LQD`, `HYG`, `GLD`, `BIL`) back to QQQ's inception (1999-03-10).
"""

from typing import Dict, Optional, Tuple
import os
import numpy as np
import pandas as pd
import yfinance as yf


TRADING_DAYS = 252.0


def generate_synthetic_levered(
    underlying_data: pd.DataFrame,
    leverage: float = 3.0,
    expense_ratio: float = 0.0095,
    borrow_cost_rate: float = 0.03,
    price_col: str = "close",
    risk_free_rate_series: Optional[pd.Series] = None,
    swap_spread: float = 0.0054,
    open_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generate synthetic daily leveraged ETF data (Close and optional Open) from the underlying asset.
    If `risk_free_rate_series` (annualized decimal, e.g. 0.05 for 5%) is supplied, uses dynamic daily
    borrowing rates `(L - 1) * (r_f[t-1] + swap_spread) / 252`; otherwise falls back to `borrow_cost_rate`.
    """
    if isinstance(underlying_data, pd.Series):
        prices = underlying_data.copy()
        opens = prices.copy()
    elif isinstance(underlying_data.columns, pd.MultiIndex):
        prices = (
            underlying_data[price_col].iloc[:, 0]
            if not underlying_data[price_col].empty
            else underlying_data[price_col]
        )
        opens = (
            underlying_data[open_col].iloc[:, 0]
            if (open_col and open_col in underlying_data.columns)
            else prices.copy()
        )
    else:
        prices = underlying_data[price_col].copy()
        opens = (
            underlying_data[open_col].copy()
            if (open_col and open_col in underlying_data.columns)
            else prices.copy()
        )

    df = pd.DataFrame(index=prices.index)
    df["Underlying_Price"] = prices
    df["Underlying_Open"] = opens
    df["Underlying_Return"] = df["Underlying_Price"].pct_change().fillna(0.0)

    daily_expense = expense_ratio / TRADING_DAYS
    borrow_leverage = max(0.0, abs(leverage) - 1.0)

    if risk_free_rate_series is not None:
        rf_aligned = risk_free_rate_series.reindex(df.index).ffill().bfill().fillna(borrow_cost_rate - swap_spread)
        daily_borrow_cost = borrow_leverage * (rf_aligned.shift(1).bfill() + swap_spread) / TRADING_DAYS
        df["Annualized_Borrow_Rate"] = rf_aligned + swap_spread
    else:
        daily_borrow_cost = (borrow_cost_rate * borrow_leverage) / TRADING_DAYS
        df["Annualized_Borrow_Rate"] = borrow_cost_rate

    df["Daily_Total_Drag"] = daily_expense + daily_borrow_cost

    # Daily close-to-close return (clamped at -99% to prevent negative prices on extreme single-day shocks)
    sim_ret = (leverage * df["Underlying_Return"]) - df["Daily_Total_Drag"]
    sim_ret = sim_ret.clip(lower=-0.99)
    sim_ret.iloc[0] = 0.0
    df["Simulated_Return"] = sim_ret
    df["Synthetic_Price"] = 100.0 * (1.0 + df["Simulated_Return"]).cumprod()

    # Overnight close-to-open return anchored to previous session's Close (where daily leverage resets)
    prev_close = df["Underlying_Price"].shift(1)
    c2o_underlying = ((df["Underlying_Open"] / prev_close) - 1.0).fillna(0.0)
    sim_c2o = (leverage * c2o_underlying - 0.30 * df["Daily_Total_Drag"]).clip(lower=-0.95)
    sim_c2o.iloc[0] = 0.0
    df["Simulated_Overnight_Return"] = sim_c2o

    syn_prev_close = df["Synthetic_Price"].shift(1).fillna(df["Synthetic_Price"].iloc[0])
    df["Synthetic_Open"] = syn_prev_close * (1.0 + df["Simulated_Overnight_Return"])
    df.loc[df.index[0], "Synthetic_Open"] = df["Synthetic_Price"].iloc[0] * (
        df["Underlying_Open"].iloc[0] / max(df["Underlying_Price"].iloc[0], 1e-9)
    )
    return df


def stitch_real_and_synthetic(
    synthetic_data: pd.DataFrame,
    real_data: pd.DataFrame,
    syn_col: str = "Synthetic_Price",
    real_col: str = "close",
) -> pd.DataFrame:
    """Combine synthetic and real leveraged historical data seamlessly at the real ETF's inception date."""
    if isinstance(real_data, pd.Series):
        real_prices = real_data.dropna()
    elif isinstance(real_data.columns, pd.MultiIndex):
        real_prices = real_data[real_col].iloc[:, 0].dropna()
    else:
        real_prices = real_data[real_col].dropna()

    start_real_date = real_prices.index.min()
    first_real_price = float(real_prices.iloc[0])

    overlap_idx = synthetic_data.index[synthetic_data.index <= start_real_date]
    if len(overlap_idx) == 0:
        val_at_overlap = float(synthetic_data[syn_col].iloc[-1])
    else:
        val_at_overlap = float(synthetic_data.loc[overlap_idx[-1], syn_col])

    scaling_factor = first_real_price / max(val_at_overlap, 1e-12)
    scaled_synthetic = synthetic_data[syn_col] * scaling_factor

    full_idx = synthetic_data.index.union(real_prices.index).sort_values()
    combined = pd.DataFrame(index=full_idx)
    if "Underlying_Price" in synthetic_data.columns:
        combined["Underlying_Price"] = synthetic_data["Underlying_Price"].reindex(full_idx)
    if "Underlying_Return" in synthetic_data.columns:
        combined["Underlying_Return"] = synthetic_data["Underlying_Return"].reindex(full_idx)
    if "Simulated_Return" in synthetic_data.columns:
        combined["Simulated_Return"] = synthetic_data["Simulated_Return"].reindex(full_idx)
    combined["Synthetic_Price"] = scaled_synthetic.reindex(full_idx)
    combined["Price"] = scaled_synthetic.reindex(full_idx)
    combined.loc[real_prices.index, "Price"] = real_prices

    if "Synthetic_Open" in synthetic_data.columns:
        combined["Synthetic_Open"] = (synthetic_data["Synthetic_Open"] * scaling_factor).reindex(full_idx)
        combined["Open"] = combined["Synthetic_Open"].copy()

    combined["Is_Synthetic"] = True
    combined.loc[real_prices.index, "Is_Synthetic"] = False
    return combined


def evaluate_synthetic_accuracy(
    qqq_close: pd.Series,
    qqq_open: pd.Series,
    real_close: pd.Series,
    real_open: pd.Series,
    irx_rate_decimal: pd.Series,
    leverage: float = 3.0,
    expense_ratio: float = 0.0095,
    swap_spread: float = 0.0054,
) -> Dict[str, float]:
    """
    Evaluate how closely the synthetic leveraged model tracks actual ETF data across its entire real history.
    Returns correlation, daily MAE (bps), mean cumulative divergence (%), and terminal wealth divergence (%).
    """
    common = qqq_close.dropna().index.intersection(real_close.dropna().index)
    if len(common) < 10:
        return {}

    sub_df = pd.DataFrame({"close": qqq_close.loc[common], "open": qqq_open.loc[common]})
    syn_df = generate_synthetic_levered(
        sub_df,
        leverage=leverage,
        expense_ratio=expense_ratio,
        price_col="close",
        open_col="open",
        risk_free_rate_series=irx_rate_decimal.loc[common],
        swap_spread=swap_spread,
    )

    real_c = real_close.loc[common]
    real_o = real_open.loc[common]
    real_ret = real_c.pct_change().dropna()
    syn_ret = syn_df["Simulated_Return"].iloc[1:]

    # Scale synthetic curve to start at real ETF's initial price
    syn_scaled = syn_df["Synthetic_Price"] * (float(real_c.iloc[0]) / float(syn_df["Synthetic_Price"].iloc[0]))
    rel_diff_pct = ((syn_scaled - real_c).abs() / real_c) * 100.0

    # Overnight return comparison
    real_c2o = (real_o / real_c.shift(1) - 1.0).dropna()
    syn_c2o = syn_df["Simulated_Overnight_Return"].iloc[1:]

    corr_c2c = float(np.corrcoef(syn_ret.values, real_ret.values)[0, 1])
    corr_c2o = float(np.corrcoef(syn_c2o.values, real_c2o.values)[0, 1])
    mae_c2c_bps = float((syn_ret - real_ret).abs().mean() * 10000.0)
    mae_c2o_bps = float((syn_c2o - real_c2o).abs().mean() * 10000.0)

    real_cagr = ((float(real_c.iloc[-1]) / float(real_c.iloc[0])) ** (252.0 / (len(common) - 1)) - 1.0) * 100.0
    syn_cagr = ((float(syn_scaled.iloc[-1]) / float(syn_scaled.iloc[0])) ** (252.0 / (len(common) - 1)) - 1.0) * 100.0

    return {
        "overlap_sessions": int(len(common)),
        "overlap_start": str(common[0].date()),
        "overlap_end": str(common[-1].date()),
        "daily_return_corr": round(corr_c2c, 6),
        "overnight_return_corr": round(corr_c2o, 6),
        "daily_return_mae_bps": round(mae_c2c_bps, 2),
        "overnight_return_mae_bps": round(mae_c2o_bps, 2),
        "mean_cumulative_divergence_pct": round(float(rel_diff_pct.mean()), 2),
        "terminal_divergence_pct": round(float(rel_diff_pct.iloc[-1]), 2),
        "real_cagr_pct": round(real_cagr, 2),
        "synthetic_cagr_pct": round(syn_cagr, 2),
    }


def _backstitch_series_with_proxy(
    target_close: pd.Series,
    target_open: pd.Series,
    proxy_close: pd.Series,
    proxy_open: Optional[pd.Series] = None,
) -> Tuple[pd.Series, pd.Series]:
    """
    Backwards-stitch missing pre-inception values of `target_close` and `target_open`
    using the daily returns of `proxy_close` (and `proxy_open`), preserving 100% of real
    target prices from the target's first valid session onward.
    """
    first_valid = target_close.first_valid_index()
    if first_valid is None:
        return proxy_close.copy(), (proxy_open.copy() if proxy_open is not None else proxy_close.copy())

    scale = float(target_close.loc[first_valid]) / max(float(proxy_close.loc[first_valid]), 1e-12)
    stitched_c = target_close.copy()
    pre_mask = stitched_c.index < first_valid
    stitched_c.loc[pre_mask] = proxy_close.loc[pre_mask] * scale
    stitched_c = stitched_c.ffill().bfill()

    stitched_o = target_open.copy()
    if proxy_open is not None:
        oc_ratio = (proxy_open.loc[pre_mask] / proxy_close.loc[pre_mask]).replace([np.inf, -np.inf], 1.0).fillna(1.0)
        oc_ratio = oc_ratio.clip(lower=0.92, upper=1.08)
        stitched_o.loc[pre_mask] = stitched_c.loc[pre_mask] * oc_ratio
    else:
        stitched_o.loc[pre_mask] = stitched_c.loc[pre_mask]
    stitched_o = stitched_o.ffill().bfill()
    return stitched_c, stitched_o


def build_extended_market_data(
    start_date: str = "1999-03-10",
    end_date: Optional[str] = None,
    save_csv: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, float]]]:
    """
    Build the full 11-asset dividend-adjusted Close (`px_adj`) and Open (`px_open_adj`) matrices
    from `1999-03-10` (QQQ inception) to `end_date`:
      - `TQQQ` (pre-2010-02-11) and `QLD` (pre-2006-06-21) synthesized from `QQQ` + dynamic `^IRX` T-Bill yield + swap spread.
      - `TLT` (pre-2002-07-30) back-stitched with `VUSTX` (Vanguard Long-Term Treasury).
      - `LQD` (pre-2002-07-30) back-stitched with `VWESX` (Vanguard Long-Term Investment-Grade).
      - `HYG` (pre-2007-04-11) back-stitched with `VWEHX` (Vanguard High-Yield Corporate).
      - `GLD` (pre-2004-11-18) back-stitched with `GC=F` (Gold Futures, 2000+) and `NEM` (1999-2000).
      - `BIL` (pre-2007-05-30) back-stitched with compounded daily `^IRX` 13-week T-Bill returns.
    Returns `(px_adj, px_open_adj, accuracy_report)`.
    """
    core_tickers = [
        "QQQ", "SPY", "HYG", "LQD", "TLT", "GLD", "XLU", "XLE", "TQQQ", "QLD", "BIL", "SGOV",
        "UPRO", "SSO", "EFA", "EEM", "EWJ", "IEF", "XLP",
    ]
    proxy_tickers = ["^IRX", "VUSTX", "VWESX", "VWEHX", "GC=F", "NEM", "VGTSX", "VEIEX", "VFITX"]
    all_dl = core_tickers + proxy_tickers

    raw = yf.download(all_dl, start=start_date, end=end_date, interval="1d", auto_adjust=False, actions=False, progress=False)
    if raw is None or len(raw) == 0:
        raise RuntimeError("yfinance returned no data for extended history.")

    def _extract(field: str) -> pd.DataFrame:
        out = raw[field].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[[field]].copy()
        out = out.reindex(columns=all_dl)
        out.index = pd.to_datetime(out.index)
        if getattr(out.index, "tz", None) is not None:
            out.index = out.index.tz_localize(None)
        out.index = out.index.normalize()
        return out.sort_index()

    adj = _extract("Adj Close")
    cls = _extract("Close")
    opn = _extract("Open")

    base_idx = adj["QQQ"].dropna().index.intersection(adj["SPY"].dropna().index)
    adj, cls, opn = adj.loc[base_idx], cls.loc[base_idx], opn.loc[base_idx]

    opn_clean = opn.where(opn > 0, cls)
    adj_ratio = (adj / cls).replace([np.inf, -np.inf], 1.0).fillna(1.0)
    opn_adj = (opn_clean * adj_ratio).where(opn > 0, adj)

    irx_dec = (cls["^IRX"].ffill().bfill().fillna(3.0) / 100.0).clip(lower=0.0)

    tqqq_metrics = evaluate_synthetic_accuracy(
        adj["QQQ"], opn_adj["QQQ"], adj["TQQQ"], opn_adj["TQQQ"],
        irx_dec, leverage=3.0, expense_ratio=0.0095, swap_spread=0.0054,
    )
    qld_metrics = evaluate_synthetic_accuracy(
        adj["QQQ"], opn_adj["QQQ"], adj["QLD"], opn_adj["QLD"],
        irx_dec, leverage=2.0, expense_ratio=0.0095, swap_spread=0.0060,
    )

    qqq_df = pd.DataFrame({"close": adj["QQQ"], "open": opn_adj["QQQ"]})
    syn_tqqq = generate_synthetic_levered(
        qqq_df, leverage=3.0, expense_ratio=0.0095, price_col="close", open_col="open",
        risk_free_rate_series=irx_dec, swap_spread=0.0054,
    )
    stitched_tqqq = stitch_real_and_synthetic(syn_tqqq, adj["TQQQ"], syn_col="Synthetic_Price")
    tqqq_real_idx = adj["TQQQ"].dropna().index
    stitched_tqqq.loc[tqqq_real_idx, "Open"] = opn_adj.loc[tqqq_real_idx, "TQQQ"]

    syn_qld = generate_synthetic_levered(
        qqq_df, leverage=2.0, expense_ratio=0.0095, price_col="close", open_col="open",
        risk_free_rate_series=irx_dec, swap_spread=0.0060,
    )
    stitched_qld = stitch_real_and_synthetic(syn_qld, adj["QLD"], syn_col="Synthetic_Price")
    qld_real_idx = adj["QLD"].dropna().index
    stitched_qld.loc[qld_real_idx, "Open"] = opn_adj.loc[qld_real_idx, "QLD"]

    spy_df = pd.DataFrame({"close": adj["SPY"], "open": opn_adj["SPY"]})
    syn_upro = generate_synthetic_levered(
        spy_df, leverage=3.0, expense_ratio=0.0091, price_col="close", open_col="open",
        risk_free_rate_series=irx_dec, swap_spread=0.0054,
    )
    stitched_upro = stitch_real_and_synthetic(syn_upro, adj["UPRO"], syn_col="Synthetic_Price")
    upro_real_idx = adj["UPRO"].dropna().index
    stitched_upro.loc[upro_real_idx, "Open"] = opn_adj.loc[upro_real_idx, "UPRO"]

    syn_sso = generate_synthetic_levered(
        spy_df, leverage=2.0, expense_ratio=0.0089, price_col="close", open_col="open",
        risk_free_rate_series=irx_dec, swap_spread=0.0060,
    )
    stitched_sso = stitch_real_and_synthetic(syn_sso, adj["SSO"], syn_col="Synthetic_Price")
    sso_real_idx = adj["SSO"].dropna().index
    stitched_sso.loc[sso_real_idx, "Open"] = opn_adj.loc[sso_real_idx, "SSO"]

    px_c_out = pd.DataFrame(index=base_idx, columns=core_tickers, dtype=np.float64)
    px_o_out = pd.DataFrame(index=base_idx, columns=core_tickers, dtype=np.float64)

    for t in ["QQQ", "SPY", "XLU", "XLE", "EWJ", "XLP"]:
        px_c_out[t] = adj[t].ffill().bfill()
        px_o_out[t] = opn_adj[t].ffill().bfill()

    px_c_out["TQQQ"] = stitched_tqqq["Price"]
    px_o_out["TQQQ"] = stitched_tqqq["Open"]
    px_c_out["QLD"] = stitched_qld["Price"]
    px_o_out["QLD"] = stitched_qld["Open"]
    px_c_out["UPRO"] = stitched_upro["Price"]
    px_o_out["UPRO"] = stitched_upro["Open"]
    px_c_out["SSO"] = stitched_sso["Price"]
    px_o_out["SSO"] = stitched_sso["Open"]

    for etf, proxy in [
        ("TLT", "VUSTX"),
        ("LQD", "VWESX"),
        ("HYG", "VWEHX"),
        ("EFA", "VGTSX"),
        ("EEM", "VEIEX"),
        ("IEF", "VFITX"),
    ]:
        c_s, o_s = _backstitch_series_with_proxy(
            adj[etf], opn_adj[etf], adj[proxy].ffill().bfill(), None
        )
        px_c_out[etf] = c_s
        px_o_out[etf] = o_s

    nem_ret = adj["NEM"].ffill().bfill().pct_change().fillna(0.0) * 0.45
    nem_proxy = 100.0 * (1.0 + nem_ret).cumprod()
    gold_proxy_c, gold_proxy_o = _backstitch_series_with_proxy(
        adj["GC=F"], opn_adj["GC=F"], nem_proxy, None
    )
    gld_c, gld_o = _backstitch_series_with_proxy(adj["GLD"], opn_adj["GLD"], gold_proxy_c, gold_proxy_o)
    px_c_out["GLD"] = gld_c
    px_o_out["GLD"] = gld_o

    bil_daily_ret = ((irx_dec.shift(1).bfill() - 0.0014).clip(lower=0.0)) / TRADING_DAYS
    bil_proxy = 100.0 * (1.0 + bil_daily_ret).cumprod()
    bil_c, bil_o = _backstitch_series_with_proxy(adj["BIL"], opn_adj["BIL"], bil_proxy, bil_proxy)
    px_c_out["BIL"] = bil_c
    px_o_out["BIL"] = bil_o

    # SGOV (0-3 Mo US Treasury Bond ETF, 0.09% ER, inception 2020-06-01):
    # Pre-2007: ^IRX - 0.09%; 2007-2020: BIL adjusted +5 bps/yr for lower ER; 2020-06-01+: 100% real SGOV
    sgov_irx_ret = ((irx_dec.shift(1).bfill() - 0.0009).clip(lower=0.0)) / TRADING_DAYS
    sgov_irx_proxy = 100.0 * (1.0 + sgov_irx_ret).cumprod()
    real_bil_mask = adj["BIL"].notna()
    bil_ret_adj = adj["BIL"].pct_change().fillna(0.0) + (0.0005 / TRADING_DAYS)
    bil_adj_series = pd.Series(np.nan, index=base_idx, dtype=np.float64)
    if real_bil_mask.any():
        first_bil = adj["BIL"].first_valid_index()
        bil_sub = bil_ret_adj.loc[first_bil:]
        bil_adj_series.loc[first_bil:] = 100.0 * (1.0 + bil_sub).cumprod()
    sgov_bridge_c, _ = _backstitch_series_with_proxy(bil_adj_series, bil_adj_series, sgov_irx_proxy, sgov_irx_proxy)
    sgov_c, sgov_o = _backstitch_series_with_proxy(adj["SGOV"], opn_adj["SGOV"], sgov_bridge_c, sgov_bridge_c)
    px_c_out["SGOV"] = sgov_c
    px_o_out["SGOV"] = sgov_o

    if save_csv:
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
        os.makedirs(data_dir, exist_ok=True)
        stitched_tqqq.to_csv(os.path.join(data_dir, "TQQQ_Extended_History.csv"), index_label="Date")
        px_c_out.to_csv(os.path.join(data_dir, "market_extended_close.csv"), float_format="%.10f", index_label="Date")
        px_o_out.to_csv(os.path.join(data_dir, "market_extended_open.csv"), float_format="%.10f", index_label="Date")

    report = {"TQQQ": tqqq_metrics, "QLD": qld_metrics}
    return px_c_out, px_o_out, report
