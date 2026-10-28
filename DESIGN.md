# DESIGN.md — Regime Switching Strategy Workbench

## Aesthetic Direction & Domain
- **Domain**: Quantitative Strategy Research & Regime Telemetry (`operate` mode)
- **Aesthetic Persona**: Low-light Institutional Execution & Telemetry Desk
- **Core Principle**: High-density tabular precision where every pixel of color encodes either a strategy series or a regime state (`TQQQ` 3x Risk-On, `QLD` 2x Buffer, `DEF` Defensive Sleeve). Structural separation is achieved through `1px` hairlines (`#1E2530`) and tonal surface steps rather than shadows or decorative chrome.

## Color Tokens (Low-Light Trading Desk Surface)
| Token | Hex | Role |
|---|---|---|
| `--bg-canvas` | `#0B0D10` | Primary low-light obsidian ground |
| `--bg-panel` | `#11151B` | Elevated workbench panel & table surface |
| `--bg-elevated` | `#171C24` | Hover, active control, and sticky header fill |
| `--bg-subtle` | `#0E1217` | Alternating ledger row & recessed chart well |
| `--border-hairline` | `#1E2530` | `1px solid` structural grid divider |
| `--border-strong` | `#2E3846` | Active control outline & crosshair cursor guide |
| `--text-primary` | `#E6EDF3` | High-contrast primary ink (`14.8:1` on canvas) |
| `--text-secondary` | `#A7B2C2` | Secondary labels & table metadata (`7.6:1` on canvas) |
| `--text-muted` | `#8E99AB` | Axis ticks & inactive metadata (`5.4:1` on canvas) |
| `--state-tqqq` | `#10B981` | **State 1 — TQQQ (3x Risk-On)** emerald signal |
| `--state-qld` | `#F59E0B` | **State 2 — QLD (2x Buffer)** amber signal |
| `--state-def` | `#38BDF8` | **State 3 / 2-Step — DEF (Defensive Sleeve)** cyan signal |
| `--state-alert` | `#F43F5E` | Drawdown trough / Donchian & Vol-Spike exit callout |
| `--accent-primary` | `#38BDF8` | Interactive focus ring, active preset, and live slider accent |

## Typography & Scannable Hierarchy
- **UI & Prose (`--font-sans`)**: `'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif`
- **Telemetry, Numerals & Tickers (`--font-mono`)**: `'IBM Plex Mono', 'Cascadia Mono', monospace` with mandatory `font-variant-numeric: tabular-nums` on all numeric cells, axes, badges, and dates.
- **Scale**:
  - Workbench Title (`h1`): `21px` (`1.3125rem`), weight `600`, tracking `-0.015em`
  - Panel Header (`h2`): `16px` (`1.0rem`), weight `600`, tracking `-0.01em`
  - Subpanel Header (`h3`): `14px` (`0.875rem`), weight `600`
  - Body / Controls: `14px` (`0.875rem`), line-height `1.45`
  - Table / Telemetry / Badge: `12px` (`0.75rem`), `--font-mono`, `tabular-nums`

## Layout, Spatial Architecture & Signature Move
- **1px Hairline Grid**: Full-viewport workbench shell divided by `1px solid var(--border-hairline)` into a sticky command bar, a collapsible/scrollable left `2-State Parameter Lab` (`290px`), and a primary multi-panel telemetry canvas.
- **Signature Move — Synchronized Multi-Strategy Regime Ribbon Matrix**: Stacked horizontal state timelines for all strategies (`3-State Original`, `3-State Multi-Step`, `2-State Low-DD Pure Block`, `2-State Max-Return Pure Block`, `2-State Weekly DEF Rotation`) directly registered to the equity/drawdown chart's time axis, with vertical crosshair synchronization, exact switch-tick markers, and defensive sleeve sub-labels (`TLT`, `GLD`, `XLU`, `XLE`, `BIL`).

## Craft-Floor Guardrails
- No kickers/eyebrows above section titles; no `01 / 02` numbering; no gradient text; no `>1px` left/right accent borders on cards; no soft drop-shadow ghost cards; no emoji icons (inline crisp SVG only).
