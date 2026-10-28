# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Local Python web server (FastAPI / Uvicorn or Flask serving a bespoke HTML/CSS/JS frontend with live parameter re-run API endpoints)

## Users

Quantitative self-directed portfolio operator and systematic trader managing a leveraged NASDAQ-100 regime-switching allocation (`TQQQ`, `QLD`, and a defensive sleeve of `TLT`, `GLD`, `XLU`, `XLE`, or `BIL` cash) from a low-light trading desk after the US market close.

## Product Purpose

Compare the incumbent A-RVol v3 3-state strategy (`TQQQ` ↔ `QLD` ↔ `DEF`, both 1-step and multi-step variants) against the new 2-state (`TQQQ` ↔ `DEF`) strategies and passive benchmarks (`TQQQ`, `QQQ`). The primary job is inspecting exact regime state transitions—when each strategy switches states, which trigger fired, which defensive asset was selected, how long each block lasted, and what each regime spell contributed to cumulative return and drawdown—plus running live custom parameter backtests on demand.

## Positioning

Unlike generic portfolio backtest viewers that show only aggregate equity curves, this workspace models stateful multi-step regime machines (with Donchian breakdown memory, bounce/timeout recovery gates, and momentum-ranked defensive sleeves) and exposes every state transition and divergence window side-by-side at sub-millisecond Numba execution speed.

## Operating Context

Operated on a desktop monitor in a low-light trading environment (typically after the 16:00 ET US close, 04:30–21:30 SGT). Requires immediate visual discrimination between Risk-On 3x (`TQQQ`), Intermediate 2x (`QLD`), and Defensive Sleeve (`DEF`: `TLT`, `GLD`, `XLU`, `XLE`, `BIL`) states across 1,950+ trading sessions without Modifying the original `A_RVol_v3_Live_Dashboard_Corrected.ipynb` notebook.

## Capabilities and Constraints

- Side-by-side comparison of 3-State Original (`+2,419%`), 3-State Multi-Step (`+2,393%`), 2-State Low-DD Pure Block (`+9,006%`, `-29.62%` Max DD), 2-State Max-Return Pure Block (`+14,519%`), 2-State Weekly DEF Rotation (`+17,240%`), and `TQQQ` / `QQQ` buy-and-hold benchmarks.
- Synchronized multi-strategy Regime State Ribbons, interactive Equity & Underwater Drawdown charts with pinned state-switch markers, a Divergence Episode Inspector, and a filterable Block & Transition Ledger.
- Live custom 2-state parameter re-run endpoint backed by the Numba-compiled engine (`src/tqqq_def_2step_backtest.py`).
- Must leave `A_RVol_v3_Live_Dashboard_Corrected.ipynb` and `src/arvol_v3.py` untouched.

## Brand Commitments

Low-light trading desk surface: deep carbon ground, high-legibility tabular numerals, restrained semantic regime colors.

## Evidence on Hand

- Live & historical dividend-adjusted OHLCV data for `QQQ`, `SPY`, `HYG`, `LQD`, `TLT`, `GLD`, `XLU`, `XLE`, `TQQQ`, `QLD`, `BIL` (`2018-01-02` to `2026-10-27`, 2,217 sessions; 1,950 post-warmup sessions from `2019-01-25`).
- Verified Numba + VectorBT + Optuna backtest artifacts in `src/tqqq_def_2step_backtest.py`, `src/tqqq_def_optimize.py`, `src/tqqq_def_analysis.py`, and `data/two_step_*.csv`.

## Product Principles

1. **State transitions are first-class citizens:** Every switch between `TQQQ`, `QLD`, and `DEF` must be immediately legible on the timeline, equity curve, and ledger, never buried in tooltips alone.
2. **Exact accounting parity:** Every block return, execution date (`next_open` vs `next_close`), and divergence episode must chain mathematically to the daily equity curve.
3. **Dense, quiet operational clarity:** High-density tabular numerals, clear hierarchy, and zero decorative chrome so the operator can audit 8+ years of regime switches in seconds.
