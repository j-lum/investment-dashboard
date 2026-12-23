/* Regime Switching Strategy Workbench — Client Telemetry & Canvas Engine */
(() => {
  "use strict";

  const STATE_COLORS = {
    TQQQ: "#10B981",
    QLD: "#F59E0B",
    DEF: "#38BDF8",
    SPLIT: "#818CF8",
  };

  const DEF_SLEEVE_COLORS = {
    TLT: { base: "#38BDF8", alt: "#0284C7", border: "#7DD3FC", text: "#041C32", name: "20+ Year Treasuries" },
    IEF: { base: "#60A5FA", alt: "#2563EB", border: "#93C5FD", text: "#081C3A", name: "7–10 Year Treasuries" },
    GLD: { base: "#FBBF24", alt: "#D97706", border: "#FDE68A", text: "#3E2602", name: "Gold Trust" },
    XLU: { base: "#2DD4BF", alt: "#0D9488", border: "#99F6E4", text: "#042F2E", name: "Utilities Sector" },
    XLP: { base: "#34D399", alt: "#059669", border: "#A7F3D0", text: "#032B21", name: "Consumer Staples" },
    XLE: { base: "#FB923C", alt: "#EA580C", border: "#FED7AA", text: "#431407", name: "Energy Sector" },
    SGOV: { base: "#5EEAD4", alt: "#0D9488", border: "#99F6E4", text: "#042F2E", name: "0–3 Mo T-Bills Cash (SGOV)" },
    BIL: { base: "#A5B4FC", alt: "#6366F1", border: "#C7D2FE", text: "#1E1B4B", name: "1-3 Mo T-Bills Cash" },
    DEFAULT: { base: "#38BDF8", alt: "#0284C7", border: "#7DD3FC", text: "#041C32", name: "Defensive Sleeve" },
  };

  const SLEEVE_CATALOG = [
    { asset: "TQQQ", regime: "TQQQ", label: "TQQQ", name: "3x US Nasdaq-100 (Risk-On)", color: "#10B981", isDef: false },
    { asset: "UPRO", regime: "TQQQ", label: "UPRO", name: "3x US S&P 500 (Risk-On)", color: "#34D399", isDef: false },
    { asset: "QLD", regime: "QLD", label: "QLD", name: "2x US Nasdaq-100 (Buffer)", color: "#F59E0B", isDef: false },
    { asset: "SSO", regime: "QLD", label: "SSO", name: "2x US S&P 500 (Buffer)", color: "#FBBF24", isDef: false },
    { asset: "EFA", regime: "TQQQ", label: "EFA", name: "1x Developed ex-US (EAFE)", color: "#38BDF8", isDef: false },
    { asset: "EEM", regime: "TQQQ", label: "EEM", name: "1x Emerging Markets", color: "#FB923C", isDef: false },
    { asset: "EWJ", regime: "TQQQ", label: "EWJ", name: "1x MSCI Japan", color: "#F472B6", isDef: false },
    { asset: "TLT", regime: "DEF", label: "DEF·TLT", name: "20+ Yr US Treasury Bond", color: "#38BDF8", isDef: true },
    { asset: "IEF", regime: "DEF", label: "DEF·IEF", name: "7–10 Yr US Treasury Bond", color: "#60A5FA", isDef: true },
    { asset: "GLD", regime: "DEF", label: "DEF·GLD", name: "SPDR Gold Trust", color: "#FBBF24", isDef: true },
    { asset: "XLU", regime: "DEF", label: "DEF·XLU", name: "Utilities Select Sector", color: "#2DD4BF", isDef: true },
    { asset: "XLP", regime: "DEF", label: "DEF·XLP", name: "Consumer Staples Sector", color: "#34D399", isDef: true },
    { asset: "XLE", regime: "DEF", label: "DEF·XLE", name: "Energy Select Sector", color: "#FB923C", isDef: true },
    { asset: "SGOV", regime: "DEF", label: "DEF·SGOV", name: "0–3 Mo T-Bills (SGOV Cash)", color: "#5EEAD4", isDef: true },
    { asset: "BIL", regime: "DEF", label: "DEF·BIL", name: "1–3 Mo T-Bills (Cash)", color: "#A5B4FC", isDef: true },
  ];

  // Plain-English objective, sleeve universe, defense mode, and structure for every strategy
  const STRATEGY_CATALOG_META = {
    sgov_e2_dual: {
      objective: "50/50 ensemble of fast VR-60 2-state and 3-state QLD caution; parks 100% in SGOV T-bills during risk-off with zero defensive churn.",
      riskOn: "TQQQ / QLD",
      defense: "100% SGOV Cash (0d Re-Rank)",
      defenseType: "sgov_cash",
      structure: "ensemble",
    },
    sgov_e4_tail: {
      objective: "Pairs Max-Return Pure Block (50%) with 3-state QLD caution (50%), exiting solely to SGOV cash to eliminate defensive whipsaw.",
      riskOn: "TQQQ / QLD",
      defense: "100% SGOV Cash (0d Re-Rank)",
      defenseType: "sgov_cash",
      structure: "ensemble",
    },
    sgov_n2_vr60: {
      objective: "Clean binary TQQQ ↔ SGOV switch using 60-day volatility surge and 50d Donchian exits; zero bull buffer and zero defensive rotation.",
      riskOn: "100% TQQQ",
      defense: "100% SGOV Cash (0d Re-Rank)",
      defenseType: "sgov_cash",
      structure: "2state",
    },
    sgov_n3_qld: {
      objective: "3-state ladder that steps down to 2x QLD during intermediate pullbacks and holds 100% SGOV cash in full risk-off regimes.",
      riskOn: "TQQQ ↔ 2x QLD",
      defense: "100% SGOV Cash (0d Re-Rank)",
      defenseType: "sgov_cash",
      structure: "3state",
    },
    sgov_global_2state: {
      objective: "Holds a dynamic 3-asset growth basket (TQQQ + UPRO + top global leader) in risk-on, and parks 100% in SGOV cash in risk-off.",
      riskOn: "TQQQ + UPRO + Global #1",
      defense: "100% SGOV Cash (0d Re-Rank)",
      defenseType: "sgov_cash",
      structure: "2state",
    },
    sgov_clean_antichop: {
      objective: "Low-turnover 65/35 TQQQ+UPRO / QLD+SSO ladder with 5d min cash hold and QQQ 50d SMA reclaim guard to curb choppy re-entries.",
      riskOn: "65/35 TQQQ+UPRO / QLD+SSO",
      defense: "100% SGOV Cash (5d Min Hold)",
      defenseType: "sgov_cash",
      structure: "3state",
    },
    basket_global_ensemble: {
      objective: "50/50 blend of G1 (K=3 2-state) and G2 (K=4 3-state) holding multi-asset US/Global growth and inv-vol defensive baskets (with SGOV).",
      riskOn: "TQQQ + UPRO + Global (EFA/EEM/EWJ/GLD)",
      defense: "Top-3/4 Inv-Vol (TLT/IEF/GLD/XLU/XLP/XLE/SGOV · 5d)",
      defenseType: "global_basket",
      structure: "ensemble",
    },
    basket_global_3state: {
      objective: "3-state multi-asset allocator (K=4): 3x US+Global in calm bull, 2x QLD/SSO + stabilizers (incl. SGOV) in caution, inv-vol defensive basket in stress.",
      riskOn: "TQQQ/UPRO + Global · Caution: QLD/SSO + Bonds/SGOV",
      defense: "Top-4 Inv-Vol Basket incl. SGOV (5d Rebalance)",
      defenseType: "global_basket",
      structure: "3state",
    },
    basket_global_2state: {
      objective: "2-state multi-asset basket (K=3) rotating between 3x US+Global growth and a top-3 inverse-volatility defensive sleeve (incl. SGOV).",
      riskOn: "TQQQ + UPRO + Top Global Leader",
      defense: "Top-3 Inv-Vol Basket incl. SGOV (5d Rebalance)",
      defenseType: "global_basket",
      structure: "2state",
    },
    basket_k2_2state: {
      objective: "Concentrated 2-asset-per-state version of G1 pairing TQQQ with UPRO/Global in risk-on and top-2 defensive sleeves (incl. SGOV) in risk-off.",
      riskOn: "TQQQ + UPRO / Global #1 (K=2)",
      defense: "Top-2 Inv-Vol Basket incl. SGOV (5d Rebalance)",
      defenseType: "global_basket",
      structure: "2state",
    },
    basket_k5_3state: {
      objective: "Broad 5-asset-per-state 3-tier global allocator spreading exposure across US 3x/2x, top-3 global leaders, and top-5 defensive sleeves (incl. SGOV).",
      riskOn: "TQQQ + UPRO + Top-3 Global (K=5)",
      defense: "Top-5 Inv-Vol Basket incl. SGOV (5d Rebalance)",
      defenseType: "global_basket",
      structure: "3state",
    },
    basket_k5_ensemble: {
      objective: "50/50 ensemble combining 2-state and 3-state K=5 global baskets for maximum cross-asset breadth across every regime (incl. SGOV).",
      riskOn: "5-Asset Global Growth / Caution Baskets",
      defense: "Top-5 Inv-Vol Basket incl. SGOV (5d Rebalance)",
      defenseType: "global_basket",
      structure: "ensemble",
    },
    dual_engine_e2: {
      objective: "50/50 zero-peeking blend of N2 (VR-60 2-state) and N3 (3-state QLD), rotating weekly into the top defensive sleeve (incl. SGOV).",
      riskOn: "TQQQ / QLD",
      defense: "Top-1 Mom (TLT/GLD/XLU/XLE/SGOV · 5d Re-Rank)",
      defenseType: "rotating_def",
      structure: "ensemble",
    },
    dual_engine_e4: {
      objective: "Tail-risk ensemble pairing B2 Max-Return Pure Block (50%) with N3 Structural QLD (50%) across defensive sleeves (incl. SGOV).",
      riskOn: "TQQQ / QLD",
      defense: "B2 Block + N3 5d Re-Rank (TLT/GLD/XLU/XLE/SGOV)",
      defenseType: "rotating_def",
      structure: "ensemble",
    },
    "2state_oos_pure_vr60": {
      objective: "Zero bull-buffer 2-state strategy using fast 60d vol-ratio surge exit and weekly 5d defensive sleeve momentum rotation (incl. SGOV).",
      riskOn: "100% TQQQ",
      defense: "Top-1 Mom (TLT/GLD/XLU/XLE/SGOV · 5d Re-Rank)",
      defenseType: "rotating_def",
      structure: "2state",
    },
    "3state_synth_qld": {
      objective: "Synthetic-crash validated 3-state engine with 2x QLD caution gear, intermediate 50d breakdown guard, and weekly defensive re-ranking (incl. SGOV).",
      riskOn: "TQQQ ↔ 2x QLD",
      defense: "Top-1 Mom (TLT/GLD/XLU/XLE/SGOV · 5d Re-Rank)",
      defenseType: "rotating_def",
      structure: "3state",
    },
    "2state_low_dd": {
      objective: "Tight volatility ceiling (RVol > 24%) binary switcher that locks one defensive leader (incl. SGOV) per risk-off block (no mid-block rotation).",
      riskOn: "100% TQQQ",
      defense: "Locked Block Leader (TLT/GLD/XLU/XLE/SGOV · 0d)",
      defenseType: "pure_block",
      structure: "2state",
    },
    "2state_max_ret": {
      objective: "Wider vol tolerance (VR > 1.45) binary switcher holding a single defensive pick (incl. SGOV) per risk-off block to stay invested in rallies.",
      riskOn: "100% TQQQ",
      defense: "Locked Block Leader (TLT/GLD/XLU/XLE/SGOV · 0d)",
      defenseType: "pure_block",
      structure: "2state",
    },
    "2state_weekly_rot": {
      objective: "High-RVol threshold (36%) 2-state switcher that re-ranks TLT/GLD/XLU/XLE/SGOV every 5 trading days while in risk-off.",
      riskOn: "100% TQQQ",
      defense: "Top-1 Mom (TLT/GLD/XLU/XLE/SGOV · 5d Re-Rank)",
      defenseType: "rotating_def",
      structure: "2state",
    },
    "2state_bull_buf_weekly": {
      objective: "Adds a +6% RVol buffer during strong SPY uptrends (> +4% above 200d SMA) with weekly 5d defensive sleeve rotation (incl. SGOV).",
      riskOn: "100% TQQQ",
      defense: "Top-1 Mom (TLT/GLD/XLU/XLE/SGOV · 5d Re-Rank)",
      defenseType: "rotating_def",
      structure: "2state",
    },
    "2state_rsi_filtered": {
      objective: "2-state switcher adding an RSI-14 >= 36 recovery floor to block premature TQQQ re-entry during falling knives, with monthly DEF re-rank (incl. SGOV).",
      riskOn: "100% TQQQ",
      defense: "Top-1 Mom (TLT/GLD/XLU/XLE/SGOV · 21d Re-Rank)",
      defenseType: "rotating_def",
      structure: "2state",
    },
    "2state_macro_flight": {
      objective: "Adds a TLT/SPY 10-day flight-to-safety bond-outperformance trigger to exit TQQQ early, with monthly 21d defensive rotation (incl. SGOV).",
      riskOn: "100% TQQQ",
      defense: "Top-1 Mom (TLT/GLD/XLU/XLE/SGOV · 21d Re-Rank)",
      defenseType: "rotating_def",
      structure: "2state",
    },
    "2state_all_weather_multi": {
      objective: "Combines RSI-14 recovery filter, SPY 50d breakdown guard, and TLT/SPY flight-to-safety exit with monthly defensive re-ranking (incl. SGOV).",
      riskOn: "100% TQQQ",
      defense: "Top-1 Mom (TLT/GLD/XLU/XLE/SGOV · 21d Re-Rank)",
      defenseType: "rotating_def",
      structure: "2state",
    },
    "3state_orig": {
      objective: "Original A-RVol v3 baseline stepping one gear at a time (TQQQ ↔ QLD ↔ DEF incl. SGOV) with credit spread and 40d Donchian exits.",
      riskOn: "TQQQ ↔ 2x QLD (1-Step)",
      defense: "Locked Block Leader (90d/30d Mom incl. SGOV · 0d)",
      defenseType: "pure_block",
      structure: "3state",
    },
    "3state_multi": {
      objective: "A-RVol v3 3-state variant allowing direct TQQQ → DEF (incl. SGOV) jumps during severe shocks instead of pausing one day in QLD.",
      riskOn: "TQQQ ↔ 2x QLD (Direct Jump)",
      defense: "Locked Block Leader (90d/30d Mom incl. SGOV · 0d)",
      defenseType: "pure_block",
      structure: "3state",
    },
  };

  function getStrategyMeta(s) {
    if (!s) {
      return { objective: "", riskOn: "—", defense: "—", defenseType: "rotating_def", structure: "2state" };
    }
    if (STRATEGY_CATALOG_META[s.key]) {
      return STRATEGY_CATALOG_META[s.key];
    }
    const fam = String(s.family || "").toLowerCase();
    const p = s.params || {};
    const defAsset = String(p.defensive_asset || "");
    const defenseType = defAsset === "SGOV" || fam.includes("sgov")
      ? "sgov_cash"
      : (fam.includes("basket") ? "global_basket" : (Number(p.rerank_def_days || 0) > 0 ? "rotating_def" : "pure_block"));
    const structure = fam.includes("ensemble") || s.key.includes("ensemble") || s.key.includes("dual")
      ? "ensemble"
      : (s.key.includes("3state") || p.use_qld_step ? "3state" : "2state");
    return {
      objective: s.label || "Custom regime-switching strategy configured in Live Parameter Lab.",
      riskOn: p.risk_basket || (structure === "3state" ? "TQQQ / QLD" : "TQQQ"),
      defense: p.def_basket || (defAsset ? `100% ${defAsset}` : `DEF Sleeve (${p.rerank_def_days || 0}d Re-Rank)`),
      defenseType,
      structure,
    };
  }

  function getStrategyLiveHolding(s) {
    const ns = s && s.next_signal ? s.next_signal : null;
    const lastIdx = s && s.assets ? s.assets.length - 1 : -1;
    const curReg = ns ? ns.current_regime : (lastIdx >= 0 ? s.regimes[lastIdx] : "DEF");
    const curAst = ns ? ns.current_asset : (lastIdx >= 0 ? s.assets[lastIdx] : "—");
    const nxtReg = ns ? ns.next_regime : curReg;
    const nxtAst = ns ? ns.next_asset : curAst;
    const hasChange = Boolean(ns && ns.has_change);
    const triggerReason = ns ? (ns.trigger_reason || "") : "";
    const activeBlock = s && s.blocks && s.blocks.length ? s.blocks[s.blocks.length - 1] : null;
    const legs = parseHoldingConstituents(curAst, curReg);
    const isCashNow = curReg === "DEF" && legs.length === 1 && (legs[0].asset === "SGOV" || legs[0].asset === "BIL");
    const isRiskOnNow = curReg === "TQQQ" || curReg === "QLD" || curReg === "SPLIT";
    const isDefAssetNow = curReg === "DEF" && !isCashNow;
    return {
      curReg,
      curAst,
      nxtReg,
      nxtAst,
      hasChange,
      triggerReason,
      activeBlock,
      legs,
      isCashNow,
      isRiskOnNow,
      isDefAssetNow,
    };
  }

  function parseHoldingConstituents(rawStr, fallbackReg = "DEF") {
    const s = rawStr ? String(rawStr).trim() : "";
    if (!s) {
      const defTicker = fallbackReg === "TQQQ" ? "TQQQ" : (fallbackReg === "QLD" ? "QLD" : "BIL");
      return [{ asset: defTicker, weight: 1.0, pct: 100 }];
    }
    const parts = s.split(/\s*[+/]\s*/).filter(Boolean);
    if (parts.length === 0) {
      return [{ asset: s, weight: 1.0, pct: 100 }];
    }
    const parsed = [];
    let hasExplicitPct = false;
    parts.forEach((part) => {
      const m = part.match(/^(?:(\d+(?:\.\d+)?)%\s*)?([A-Z0-9]+)$/i);
      if (m) {
        const pctVal = m[1] !== undefined ? parseFloat(m[1]) : null;
        if (pctVal !== null) hasExplicitPct = true;
        parsed.push({
          asset: m[2].toUpperCase(),
          pct: pctVal,
        });
      } else {
        const clean = part.replace(/[^A-Z0-9]/gi, "").toUpperCase();
        if (clean) {
          parsed.push({ asset: clean, pct: null });
        }
      }
    });
    if (parsed.length === 0) {
      return [{ asset: s, weight: 1.0, pct: 100 }];
    }
    if (hasExplicitPct) {
      const sumPct = parsed.reduce((acc, item) => acc + (item.pct !== null ? item.pct : 0), 0) || 100.0;
      return parsed.map((item) => {
        const p = item.pct !== null ? item.pct : (100.0 / parsed.length);
        return {
          asset: item.asset,
          pct: Math.round(p),
          weight: p / sumPct,
        };
      });
    }
    const eqW = 1.0 / parsed.length;
    const eqPct = Math.round(100.0 / parsed.length);
    return parsed.map((item) => ({
      asset: item.asset,
      pct: eqPct,
      weight: eqW,
    }));
  }

  function getDefSpec(asset) {
    const legs = parseHoldingConstituents(asset, "DEF");
    const first = legs.length ? legs[0].asset : "";
    return DEF_SLEEVE_COLORS[first] || DEF_SLEEVE_COLORS[asset] || DEF_SLEEVE_COLORS.DEFAULT;
  }

  function getPillMarkup(reg, ast, opts = {}) {
    const rawStr = ast ? String(ast).trim() : "";
    const legs = parseHoldingConstituents(rawStr, reg);
    const isMulti = legs.length > 1;
    const firstLeg = legs.length ? legs[0].asset : "";
    const resolvedAsset = firstLeg || (reg === "TQQQ" ? "TQQQ" : (reg === "QLD" ? "QLD" : "BIL"));
    const isSel = typeof state !== "undefined" && Boolean(
      state.selectedSleeveAsset && (
        state.selectedSleeveAsset === resolvedAsset ||
        legs.some((l) => l.asset === state.selectedSleeveAsset)
      )
    );
    const selCls = isSel ? " sleeve-pill-selected" : "";
    const fullMultiStr = isMulti
      ? legs.map((l) => `${l.pct}% ${l.asset}`).join(" + ")
      : resolvedAsset;
    const compactMultiStr = isMulti
      ? legs.map((l) => `${l.pct}%${l.asset}`).join("+")
      : resolvedAsset;
    const displayMulti = opts.compact ? compactMultiStr : fullMultiStr;
    const commonAttrs = `data-sleeve-asset="${resolvedAsset}" data-sleeve-basket="${fullMultiStr}" data-sleeve-regime="${reg}" title="Holding: ${fullMultiStr} · Click to compare % performance across all active sleeves"`;
    if (reg === "TQQQ") {
      const lbl = isMulti ? displayMulti : resolvedAsset;
      return `<span class="ribbon-live-pill pill-tqqq clickable-sleeve-pill${selCls}" ${commonAttrs}>${lbl}</span>`;
    }
    if (reg === "QLD") {
      const lbl = isMulti ? (opts.compact ? displayMulti : `BAL · ${displayMulti}`) : resolvedAsset;
      return `<span class="ribbon-live-pill pill-qld clickable-sleeve-pill${selCls}" ${commonAttrs}>${lbl}</span>`;
    }
    if (reg === "SPLIT") {
      const lbl = isMulti ? (opts.compact ? displayMulti : `MIX · ${displayMulti}`) : "SPLIT";
      return `<span class="ribbon-live-pill pill-split clickable-sleeve-pill${selCls}" ${commonAttrs}>${lbl}</span>`;
    }
    const spec = getDefSpec(firstLeg || ast);
    const label = isMulti
      ? (opts.compact ? `DEF·${displayMulti}` : `DEF · ${displayMulti}`)
      : `DEF·${resolvedAsset}`;
    return `<span class="ribbon-live-pill pill-def clickable-sleeve-pill${selCls}" ${commonAttrs} style="color:${spec.base};background:${spec.base}18;border:1px solid ${spec.base}45">${label}</span>`;
  }

  const PRESET_CONFIGS = {
    low_dd: {
      exit_rvol: 24.0, exit_vr: 1.35, exit_spy: -2.5, bull_rvol_buf: 0.0, vr60_thr: 99.0, exit_credit: -4.0,
      entry_rvol: 22.0, entry_vr: 1.30, entry_spy: -2.5, entry_logic_mode: 2,
      donchian_rec_mode: 2, recovery_bounce_pct: 4.0, recovery_timeout_days: 25, rerank_def_days: 0, min_hold_tqqq: 2, min_hold_def: 3,
      use_rsi_entry: false, use_spy50_exit: false, use_flight_safety_exit: false,
    },
    max_ret: {
      exit_rvol: 25.0, exit_vr: 1.45, exit_spy: -3.0, bull_rvol_buf: 0.0, vr60_thr: 99.0, exit_credit: -4.0,
      entry_rvol: 22.0, entry_vr: 1.30, entry_spy: -3.0, entry_logic_mode: 2,
      donchian_rec_mode: 2, recovery_bounce_pct: 4.0, recovery_timeout_days: 25, rerank_def_days: 0, min_hold_tqqq: 2, min_hold_def: 3,
      use_rsi_entry: false, use_spy50_exit: false, use_flight_safety_exit: false,
    },
    weekly: {
      exit_rvol: 36.0, exit_vr: 1.45, exit_spy: -3.5, bull_rvol_buf: 0.0, vr60_thr: 99.0, exit_credit: -4.0,
      entry_rvol: 24.0, entry_vr: 1.25, entry_spy: -1.0, entry_logic_mode: 0,
      donchian_rec_mode: 2, recovery_bounce_pct: 3.0, recovery_timeout_days: 25, rerank_def_days: 5, min_hold_tqqq: 1, min_hold_def: 4,
      use_rsi_entry: false, use_spy50_exit: false, use_flight_safety_exit: false,
    },
    bull_buf_weekly: {
      exit_rvol: 33.0, exit_vr: 1.40, exit_spy: -2.5, bull_rvol_buf: 6.0, vr60_thr: 99.0, exit_credit: -4.0,
      entry_rvol: 22.0, entry_vr: 1.30, entry_spy: -2.5, entry_logic_mode: 0,
      donchian_rec_mode: 2, recovery_bounce_pct: 3.0, recovery_timeout_days: 25, rerank_def_days: 5, min_hold_tqqq: 1, min_hold_def: 3,
      use_rsi_entry: false, use_spy50_exit: false, use_flight_safety_exit: false,
    },
    oos_pure: {
      exit_rvol: 33.0, exit_vr: 1.40, exit_spy: -2.5, bull_rvol_buf: 0.0, vr60_thr: 1.55, exit_credit: -4.0,
      entry_rvol: 22.0, entry_vr: 1.30, entry_spy: -2.5, entry_logic_mode: 0,
      donchian_rec_mode: 2, recovery_bounce_pct: 3.0, recovery_timeout_days: 25, rerank_def_days: 5, min_hold_tqqq: 1, min_hold_def: 3,
      use_rsi_entry: false, use_spy50_exit: false, use_flight_safety_exit: false,
    },
    rsi: {
      exit_rvol: 32.0, exit_vr: 1.40, exit_spy: -3.0, bull_rvol_buf: 0.0, vr60_thr: 99.0, exit_credit: -4.0,
      entry_rvol: 28.0, entry_vr: 1.25, entry_spy: -2.0, entry_logic_mode: 2,
      donchian_rec_mode: 2, recovery_bounce_pct: 3.5, recovery_timeout_days: 25, rerank_def_days: 21, min_hold_tqqq: 1, min_hold_def: 3,
      use_rsi_entry: true, entry_rsi_min: 36.0, use_spy50_exit: false, exit_spy50: -1.5, use_flight_safety_exit: false, exit_flight_safety: 4.5,
    },
    macro: {
      exit_rvol: 34.0, exit_vr: 1.45, exit_spy: -3.0, bull_rvol_buf: 0.0, vr60_thr: 99.0, exit_credit: -4.0,
      entry_rvol: 30.0, entry_vr: 1.25, entry_spy: -2.0, entry_logic_mode: 2,
      donchian_rec_mode: 2, recovery_bounce_pct: 4.0, recovery_timeout_days: 25, rerank_def_days: 21, min_hold_tqqq: 1, min_hold_def: 3,
      use_rsi_entry: false, entry_rsi_min: 35.0, use_spy50_exit: false, exit_spy50: -1.5, use_flight_safety_exit: true, exit_flight_safety: 4.5,
    },
    all_weather: {
      exit_rvol: 33.0, exit_vr: 1.45, exit_spy: -3.0, bull_rvol_buf: 0.0, vr60_thr: 99.0, exit_credit: -4.0,
      entry_rvol: 30.0, entry_vr: 1.25, entry_spy: -2.0, entry_logic_mode: 2,
      donchian_rec_mode: 2, recovery_bounce_pct: 3.5, recovery_timeout_days: 25, rerank_def_days: 21, min_hold_tqqq: 1, min_hold_def: 3,
      use_rsi_entry: true, entry_rsi_min: 36.0, use_spy50_exit: true, exit_spy50: -2.0, use_flight_safety_exit: true, exit_flight_safety: 4.5,
    },
  };

  function computeBlockStats(blocks) {
    if (!blocks || blocks.length === 0) {
      return {
        count: 0,
        wins: 0,
        losses: 0,
        winRate: 0,
        lossRate: 0,
        avgWin: 0,
        avgLoss: 0,
        netAvg: 0,
        payoff: 0,
        avgAlpha: 0,
      };
    }
    const count = blocks.length;
    const winBlocks = blocks.filter((b) => b.return_pct > 0);
    const lossBlocks = blocks.filter((b) => b.return_pct <= 0);
    const wins = winBlocks.length;
    const losses = lossBlocks.length;
    const winRate = (wins / count) * 100;
    const lossRate = (losses / count) * 100;

    const sumWin = winBlocks.reduce((acc, b) => acc + b.return_pct, 0);
    const avgWin = wins > 0 ? sumWin / wins : 0;

    const sumLoss = lossBlocks.reduce((acc, b) => acc + b.return_pct, 0);
    const avgLoss = losses > 0 ? sumLoss / losses : 0;

    const sumAll = blocks.reduce((acc, b) => acc + b.return_pct, 0);
    const netAvg = sumAll / count;

    const payoff = avgLoss !== 0 ? Math.abs(avgWin / avgLoss) : (avgWin > 0 ? 99.0 : 0);
    const avgAlpha = blocks.reduce((acc, b) => acc + (b.alpha_vs_tqqq_pct || 0), 0) / count;

    return {
      count,
      wins,
      losses,
      winRate,
      lossRate,
      avgWin,
      avgLoss,
      netAvg,
      payoff,
      avgAlpha,
    };
  }

  function getPeriodRange(key) {
    const dates = state.raw ? state.raw.dates : [];
    const latestDate = dates.length > 0 ? dates[dates.length - 1] : "9999-12-31";
    const ranges = {
      ALL: ["1999-03-10", latestDate],
      DOTCOM: ["2000-01-03", "2002-12-31"],
      GFC: ["2007-07-02", "2009-06-30"],
      SYNTH: ["1999-03-10", "2010-02-10"],
      ACTUAL: ["2010-02-11", latestDate],
      COVID: ["2020-01-02", "2020-09-30"],
      BEAR22: ["2021-11-15", "2023-03-31"],
      POST23: ["2023-01-01", latestDate],
      Y25_26: ["2025-01-01", latestDate],
    };
    return ranges[key] || ranges.ALL;
  }

  const PERIOD_RANGES = new Proxy({}, {
    get: (target, prop) => getPeriodRange(prop)
  });

  function syncRegimeSelectLabels() {
    if (!state.raw || !state.raw.dates) return;
    const dates = state.raw.dates;
    const latestDate = dates[dates.length - 1];
    const sel = document.getElementById("regimePresetSelect");
    if (!sel) return;
    const optActual = sel.querySelector('option[value="ACTUAL"]');
    if (optActual) optActual.textContent = `Actual TQQQ Era (2010 → ${latestDate})`;
    const optAll = sel.querySelector('option[value="ALL"]');
    if (optAll) optAll.textContent = `Full Extended (1999 → ${latestDate})`;
    const optPost23 = sel.querySelector('option[value="POST23"]');
    if (optPost23) optPost23.textContent = `2023 → ${latestDate} Walk-Forward`;
    const optY25 = sel.querySelector('option[value="Y25_26"]');
    if (optY25) optY25.textContent = `2025 → ${latestDate} Tariff Shock`;
  }

  function renderHoldingStateHtml(s, idx) {
    if (!state.raw || !state.raw.dates) return '<td class="state-col-cell">—</td>';
    const dates = state.raw.dates;
    const n = dates.length;
    const targetIdx = Math.max(0, Math.min(n - 1, idx !== null && idx !== undefined ? idx : getActiveCursorIdx()));

    // Handle Benchmark Rows
    if (s && s.isBenchmark) {
      const bmk = s.key;
      const badge = bmk === "TQQQ"
        ? `<span class="ribbon-live-pill pill-tqqq">TQQQ</span>`
        : `<span class="ribbon-live-pill" style="color:#38BDF8;background:#38BDF818;border:1px solid #38BDF845">QQQ</span>`;
      return `
        <td class="state-col-cell">
          <div class="holding-state-wrap" title="Buy & Hold ${bmk} (Passive Unhedged Allocation)">
            <span class="state-change-container">${badge}</span>
          </div>
        </td>
      `;
    }

    if (!s || !s.assets || !s.regimes) return '<td class="state-col-cell">—</td>';

    let hasChange = false;
    let curReg = s.regimes[targetIdx] || "DEF";
    let curAst = s.assets[targetIdx] || "BIL";
    let nxtReg = curReg;
    let nxtAst = curAst;
    let trigger = "";

    if (targetIdx === n - 1) {
      // Latest session: evaluate upcoming signal decided at market close
      if (s.next_signal) {
        hasChange = Boolean(s.next_signal.has_change);
        curReg = s.next_signal.current_regime;
        curAst = s.next_signal.current_asset;
        nxtReg = s.next_signal.next_regime;
        nxtAst = s.next_signal.next_asset;
        trigger = s.next_signal.trigger_reason || "";
      }
    } else {
      // Historical session: evaluate transition into next day targetIdx + 1
      nxtReg = s.regimes[targetIdx + 1];
      nxtAst = s.assets[targetIdx + 1];
      hasChange = (curReg !== nxtReg) || (curAst !== nxtAst);
      if (hasChange && s.switches) {
        const sw = s.switches.find((item) => item.idx === targetIdx + 1);
        if (sw && sw.trigger_reason) {
          trigger = sw.trigger_reason;
        } else {
          trigger = curReg !== nxtReg ? `${curReg} → ${nxtReg}` : `${curAst} → ${nxtAst}`;
        }
      }
    }

    const isLatestBar = targetIdx === n - 1;
    const curBadge = getPillMarkup(curReg, curAst);
    if (!hasChange) {
      const tooltip = isLatestBar
        ? `Current Holding: ${curAst || curReg} · Next Market Open: MAINTAIN HOLDING (no switch triggered)`
        : `Holding ${curAst || curReg} sustained into next session`;
      const nextSub = isLatestBar
        ? `<span class="cell-next-move-tag is-hold">Next: HOLD</span>`
        : "";
      return `
        <td class="state-col-cell">
          <div class="holding-state-wrap holding-cell-stack" title="${tooltip}">
            <span class="state-change-container no-transition">${curBadge}</span>
            ${nextSub}
          </div>
        </td>
      `;
    }

    const nxtBadge = getPillMarkup(nxtReg, nxtAst);
    const trigDisplay = trigger || "Regime transition rule triggered";
    const headerTitle = `${curAst || curReg} → ${nxtAst || nxtReg}`;
    const switchSub = isLatestBar
      ? `<span class="cell-next-move-tag is-switch">SWITCH AT OPEN</span>`
      : `<span class="cell-next-move-tag is-switch">Switched Next Bar</span>`;

    return `
      <td class="state-col-cell">
        <div class="holding-state-wrap holding-cell-stack" title="Trigger: ${trigDisplay}">
          <span class="state-change-container has-transition">
            ${curBadge}
            <span class="state-arrow-icon" aria-hidden="true">→</span>
            ${nxtBadge}
            <span class="state-trigger-badge" title="${trigDisplay}">ⓘ</span>
          </span>
          ${switchSub}
          <div class="state-tooltip-bubble" role="tooltip">
            <div class="state-tooltip-title">
              <span>Transition: ${headerTitle}</span>
            </div>
            <div class="state-tooltip-body">${trigDisplay}</div>
          </div>
        </div>
      </td>
    `;
  }

  function updateHoldingStateCells(idx) {
    if (state.activeTab !== "backtest") return;
    const tbody = document.getElementById("kpiMatrixBody");
    if (!tbody || !state.raw) return;
    const all = getAllLoadedStrategies();
    all.forEach((s) => {
      const row = tbody.querySelector(`tr[data-strat-key="${s.key}"]`);
      if (row) {
        const stateCell = row.querySelector(".state-col-cell");
        if (stateCell) {
          stateCell.outerHTML = renderHoldingStateHtml(s, idx);
        }
      }
    });
  }

  const ROSTER_STORAGE_KEY = "regime_workbench_roster_v1";

  const state = {
    raw: null,
    strategies: [],
    customStrategy: null,
    visibleStratKeys: null,
    visibleBenchmarks: { TQQQ: true, QQQ: true },
    activeTab: window.location.hash === "#telemetry" ? "telemetry" : "backtest",
    matrixScope: "all",
    showMatrixObjectives: true,
    inspectKey: null,
    rosterOpen: false,
    rosterPreset: "all",
    rosterSearch: "",
    rosterDefenseFilter: "all",
    rosterHoldingFilter: "all",
    rosterStructureFilter: "all",
    rosterFamilyFilter: "all",
    rosterSort: "default",
    focusKey: "sgov_e2_dual",
    periodKey: "ACTUAL",
    startIdx: 0,
    endIdx: 0,
    scaleMode: "log",
    showSwitchMarkers: true,
    showDateGrid: true,
    hoverIdx: null,
    pinnedIdx: null,
    dragStartIdx: null,
    dragCurrentIdx: null,
    highlightedWindow: null, // [startIdx, endIdx]
    divAKey: "dual_engine_e2",
    divBKey: "3state_synth_qld",
    ledgerStratKey: "dual_engine_e2",
    ledgerRegimeFilter: "ALL",
    ledgerSearch: "",
    kpiSort: { col: null, dir: "desc" },
    topNExclude: 10,
    showAllDiv: false,
    showAllLedger: false,
    selectedSleeveAsset: null,
    selectedSleeveContext: null,
  };

  function getActiveCursorIdx() {
    if (state.hoverIdx !== null) return state.hoverIdx;
    if (state.pinnedIdx !== null) return Math.min(state.endIdx, Math.max(state.startIdx, state.pinnedIdx));
    return state.endIdx;
  }

  function fmtPct(v, digits = 2, signed = false) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    const s = signed && v > 0 ? "+" : "";
    return `${s}${Number(v).toFixed(digits)}%`;
  }

  function fmtDollar1k(val) {
    if (val === null || val === undefined || Number.isNaN(val)) return "—";
    if (val < 0) return `-$${fmtDollar1k(-val).slice(1)}`;
    if (val >= 1e9) return `$${(val / 1e9).toFixed(2)}B`;
    if (val >= 1e6) return `$${(val / 1e6).toFixed(2)}M`;
    if (val >= 1e4) return `$${(val / 1e3).toFixed(1)}k`;
    return `$${Math.round(val).toLocaleString("en-US")}`;
  }

  function computeWindowMetrics(eqArr, ddArr, regimesArr, sIdx, eIdx) {
    const n = Math.max(1, eIdx - sIdx);
    const startEq = eqArr[sIdx] || 1.0;
    const endEq = eqArr[eIdx] || startEq;
    const multiple = endEq / startEq;
    const total_return_pct = (multiple - 1.0) * 100.0;
    const final_1k = 1000.0 * multiple;

    const years = Math.max(1 / 252, n / 252.0);
    const cagr_pct = (Math.pow(Math.max(1e-6, multiple), 1.0 / years) - 1.0) * 100.0;

    // Window peak-to-trough drawdown, Ulcer Index, Burke episodes, and Max Time Under Water
    let peak = eqArr[sIdx];
    let max_dd = 0.0;
    let uiSqSum = 0.0;
    let burkeSqSum = 0.0;
    let inDd = false;
    let curEpisodeMaxDd = 0.0; // positive decimal
    let curTuw = 0;
    let max_tuw_days = 0;
    const winLen = Math.max(1, eIdx - sIdx + 1);

    for (let i = sIdx; i <= eIdx; i++) {
      const v = eqArr[i];
      let ddDec = 0.0;
      if (v >= peak) {
        if (inDd) {
          burkeSqSum += curEpisodeMaxDd * curEpisodeMaxDd;
          inDd = false;
          curEpisodeMaxDd = 0.0;
        }
        peak = v;
        curTuw = 0;
      } else {
        ddDec = (peak - v) / peak;
        inDd = true;
        if (ddDec > curEpisodeMaxDd) curEpisodeMaxDd = ddDec;
        curTuw++;
        if (curTuw > max_tuw_days) max_tuw_days = curTuw;
      }
      const ddPct = -ddDec * 100.0;
      if (ddPct < max_dd) max_dd = ddPct;
      const ddPctPos = ddDec * 100.0;
      uiSqSum += ddPctPos * ddPctPos;
    }
    if (inDd && curEpisodeMaxDd > 0.0) {
      burkeSqSum += curEpisodeMaxDd * curEpisodeMaxDd;
    }
    const max_tuw_months = max_tuw_days / 21.0;

    // Rolling 252-day (12-month) win rate & worst rolling 12M return
    let pos_roll_12m_pct = null;
    let worst_roll_12m_pct = null;
    if (winLen > 252) {
      const nRoll = winLen - 252;
      let posRollCnt = 0;
      let minR12 = Infinity;
      for (let k = sIdx; k <= eIdx - 252; k++) {
        const r12 = eqArr[k + 252] / eqArr[k] - 1.0;
        if (r12 > 0.0) posRollCnt++;
        if (r12 < minR12) minR12 = r12;
      }
      pos_roll_12m_pct = (posRollCnt / nRoll) * 100.0;
      worst_roll_12m_pct = minR12 * 100.0;
    }

    const ulcer_index_pct = Math.sqrt(uiSqSum / winLen);
    const cagrDec = cagr_pct / 100.0;
    const martin = ulcer_index_pct > 1e-9 ? cagr_pct / ulcer_index_pct : 0.0;
    const burke = burkeSqSum > 1e-12 ? cagrDec / Math.sqrt(burkeSqSum) : 0.0;

    // Daily returns within window for Sharpe, Top-N Day Exclusion CAGR, and Best-Year Exclusion CAGR
    let sumR = 0.0;
    let sumR2 = 0.0;
    let countR = 0;
    const dailyRets = new Array(Math.max(0, eIdx - sIdx));
    const dates = state.raw && state.raw.dates ? state.raw.dates : null;
    const yrProd = new Map();
    const yrCnt = new Map();

    for (let i = sIdx + 1; i <= eIdx; i++) {
      const r = eqArr[i] / eqArr[i - 1] - 1.0;
      sumR += r;
      sumR2 += r * r;
      dailyRets[countR] = r;
      countR++;
      if (dates && dates[i]) {
        const yr = String(dates[i]).slice(0, 4);
        yrProd.set(yr, (yrProd.get(yr) || 1.0) * (1.0 + r));
        yrCnt.set(yr, (yrCnt.get(yr) || 0) + 1);
      }
    }
    let sharpe = 0.0;
    if (countR > 1) {
      const mean = sumR / countR;
      const variance = Math.max(1e-12, (sumR2 - countR * mean * mean) / (countR - 1));
      const std = Math.sqrt(variance);
      sharpe = (mean / std) * Math.sqrt(252);
    }
    const calmar = max_dd < 0 ? cagr_pct / Math.abs(max_dd) : 0.0;

    // Top-N best positive daily return exclusion (keep full calendar span n/252 years)
    const topN = Math.max(0, Number(state.topNExclude) || 10);
    let cagr_ex_top_n = cagr_pct;
    if (countR > 1) {
      const k = Math.min(topN, Math.max(0, countR - 1));
      const sortedR = dailyRets.slice(0, countR).sort((a, b) => a - b);
      const cutoff = countR - k;
      let prodEx = 1.0;
      for (let j = 0; j < countR; j++) {
        const rv = sortedR[j];
        if (j >= cutoff && rv > 0.0) continue;
        prodEx *= (1.0 + rv);
      }
      cagr_ex_top_n = prodEx > 1e-12
        ? (Math.pow(prodEx, 252.0 / countR) - 1.0) * 100.0
        : -100.0;
    }

    // Worst Calendar Year & Best-Year Exclusion CAGR
    let worst_year = null;
    let worst_year_ret_pct = null;
    if (yrProd.size >= 1) {
      let hasFullishYr = false;
      yrCnt.forEach((cnt) => {
        if (cnt >= 20) hasFullishYr = true;
      });
      let worstP = Infinity;
      yrProd.forEach((p, y) => {
        if (hasFullishYr && (yrCnt.get(y) || 0) < 20) return;
        if (p < worstP) {
          worstP = p;
          worst_year = y;
        }
      });
      if (worst_year !== null) {
        worst_year_ret_pct = (worstP - 1.0) * 100.0;
      }
    }

    let cagr_ex_best_year = null;
    let best_year = null;
    let best_year_ret_pct = null;
    if (yrProd.size >= 2) {
      let bestP = -Infinity;
      yrProd.forEach((p, y) => {
        if (p > bestP) {
          bestP = p;
          best_year = y;
        }
      });
      best_year_ret_pct = (bestP - 1.0) * 100.0;
      let remProd = 1.0;
      let remDays = 0;
      yrProd.forEach((p, y) => {
        if (y !== best_year) {
          remProd *= p;
          remDays += yrCnt.get(y) || 0;
        }
      });
      if (remDays >= 2) {
        cagr_ex_best_year = remProd > 1e-12
          ? (Math.pow(remProd, 252.0 / remDays) - 1.0) * 100.0
          : -100.0;
      }
    }

    // Regimes & transitions within window
    let n_transitions = 0;
    let tqqq_days = 0;
    let qld_days = 0;
    let def_days = 0;

    if (regimesArr && regimesArr.length > 0) {
      const assetsArr = arguments[5] || null;
      for (let i = sIdx; i <= eIdx; i++) {
        const reg = regimesArr[i];
        const ast = assetsArr ? assetsArr[i] : "";
        if (reg === "TQQQ") tqqq_days += 1;
        else if (reg === "QLD") {
          const legs = parseHoldingConstituents(ast, "QLD");
          if (legs.length === 2 && legs.some((l) => l.asset === "TQQQ") && legs.some((l) => l.asset === "QLD")) {
            legs.forEach((l) => {
              if (l.asset === "TQQQ") tqqq_days += l.weight;
              else if (l.asset === "QLD") qld_days += l.weight;
              else def_days += l.weight;
            });
          } else {
            qld_days += 1;
          }
        } else if (reg === "SPLIT" && ast) {
          const legs = parseHoldingConstituents(ast, "SPLIT");
          legs.forEach((l) => {
            if (["TQQQ", "UPRO", "EFA", "EEM", "EWJ"].includes(l.asset)) tqqq_days += l.weight;
            else if (["QLD", "SSO"].includes(l.asset)) qld_days += l.weight;
            else def_days += l.weight;
          });
        } else {
          def_days += 1;
        }

        if (i > sIdx && regimesArr[i] !== regimesArr[i - 1]) {
          n_transitions++;
        }
      }
    } else {
      tqqq_days = n + 1;
    }

    // DEF-Only CAGR (vs SGOV) & Whipsaw Drag (completed blocks <=10d exiting at a loss)
    let def_only_cagr_pct = null;
    let def_vs_sgov_pct = null;
    let def_active_days = 0;
    let whipsaw_drag_ppy = 0.0;
    let whipsaw_rate_pct = 0.0;
    let whipsaw_count = 0;

    if (regimesArr && regimesArr.length > 0) {
      const assetsArrForBlocks = arguments[5] || null;
      const normalizeHoldingTickers = (astRaw, fallbackReg) => {
        if (!astRaw) return fallbackReg;
        const parts = String(astRaw).split(/[+/]/);
        const set = new Set();
        for (let p = 0; p < parts.length; p++) {
          let clean = parts[p].trim();
          const pctIdx = clean.indexOf("%");
          if (pctIdx >= 0) clean = clean.slice(pctIdx + 1).trim();
          const tk = clean.toUpperCase().replace(/[^A-Z0-9]/g, "");
          if (tk) set.add(tk);
        }
        return set.size > 0 ? Array.from(set).sort().join("+") : fallbackReg;
      };
      const sgovEq = state.raw && state.raw.sleeve_eq
        ? (state.raw.sleeve_eq.SGOV || state.raw.sleeve_eq.BIL || null)
        : null;
      let defProd = 1.0;
      let sgovDefProd = 1.0;
      for (let i = sIdx + 1; i <= eIdx; i++) {
        if (regimesArr[i] === "DEF" && regimesArr[i - 1] === "DEF") {
          const rs = eqArr[i] / eqArr[i - 1] - 1.0;
          defProd *= Math.max(1e-9, 1.0 + rs);
          def_active_days++;
          if (sgovEq && sgovEq[i] && sgovEq[i - 1]) {
            const rg = sgovEq[i] / sgovEq[i - 1] - 1.0;
            sgovDefProd *= Math.max(1e-9, 1.0 + rg);
          }
        }
      }
      if (def_active_days >= 5) {
        def_only_cagr_pct = defProd > 1e-12
          ? (Math.pow(defProd, 252.0 / def_active_days) - 1.0) * 100.0
          : -100.0;
        if (sgovEq) {
          const sgovCagr = sgovDefProd > 1e-12
            ? (Math.pow(sgovDefProd, 252.0 / def_active_days) - 1.0) * 100.0
            : -100.0;
          def_vs_sgov_pct = def_only_cagr_pct - sgovCagr;
        }
      }

      let bStart = sIdx;
      let bStartNorm = normalizeHoldingTickers(
        assetsArrForBlocks ? assetsArrForBlocks[sIdx] : regimesArr[sIdx],
        regimesArr[sIdx]
      );
      let completedCnt = 0;
      let whipProd = 1.0;
      for (let j = sIdx + 1; j <= eIdx + 1; j++) {
        const curNorm = j <= eIdx
          ? normalizeHoldingTickers(
              assetsArrForBlocks ? assetsArrForBlocks[j] : regimesArr[j],
              regimesArr[j]
            )
          : null;
        if (j > eIdx || regimesArr[j] !== regimesArr[bStart] || curNorm !== bStartNorm) {
          const bEnd = j - 1;
          if (bEnd < eIdx) {
            const bDays = bEnd - bStart + 1;
            const baseEq = bStart > sIdx ? eqArr[bStart - 1] : eqArr[sIdx];
            const rBlk = baseEq > 0 ? eqArr[bEnd] / baseEq - 1.0 : 0.0;
            completedCnt++;
            if (bDays <= 10 && rBlk < 0.0) {
              whipsaw_count++;
              whipProd *= Math.max(1e-9, 1.0 + rBlk);
            }
          }
          bStart = j;
          bStartNorm = curNorm;
        }
      }
      whipsaw_drag_ppy = whipsaw_count > 0
        ? (Math.pow(whipProd, 1.0 / years) - 1.0) * 100.0
        : 0.0;
      whipsaw_rate_pct = completedCnt > 0 ? (whipsaw_count / completedCnt) * 100.0 : 0.0;
    }

    const totalDays = Math.max(1, eIdx - sIdx + 1);
    const pct_tqqq = (tqqq_days / totalDays) * 100.0;
    const pct_qld = (qld_days / totalDays) * 100.0;
    const pct_def = (def_days / totalDays) * 100.0;
    const transitions_per_yr = (n_transitions / years).toFixed(1);

    // Subperiod split for active window
    const midIdx = Math.floor((sIdx + eIdx) / 2);
    const m1 = eqArr[midIdx] / startEq;
    const y1 = Math.max(1 / 252, (midIdx - sIdx) / 252.0);
    const cagr_h1 = (Math.pow(Math.max(1e-6, m1), 1.0 / y1) - 1.0) * 100.0;

    const m2 = endEq / eqArr[midIdx];
    const y2 = Math.max(1 / 252, (eIdx - midIdx) / 252.0);
    const cagr_h2 = (Math.pow(Math.max(1e-6, m2), 1.0 / y2) - 1.0) * 100.0;

    return {
      total_return_pct,
      final_1k,
      cagr_pct,
      max_dd_pct: max_dd,
      sharpe,
      calmar,
      burke,
      martin,
      ulcer_index_pct,
      cagr_ex_top_n,
      top_n: topN,
      cagr_ex_best_year,
      best_year,
      best_year_ret_pct,
      worst_year,
      worst_year_ret_pct,
      max_tuw_days,
      max_tuw_months,
      pos_roll_12m_pct,
      worst_roll_12m_pct,
      def_only_cagr_pct,
      def_vs_sgov_pct,
      def_active_days,
      whipsaw_drag_ppy,
      whipsaw_rate_pct,
      whipsaw_count,
      n_transitions,
      transitions_per_yr,
      pct_tqqq,
      pct_qld,
      pct_def,
      cagr_h1,
      cagr_h2,
    };
  }

  function getAllLoadedStrategies() {
    if (!state.raw) return [];
    const list = [...state.raw.strategies];
    if (state.customStrategy) {
      list.unshift(state.customStrategy);
    }
    return list;
  }

  function getActiveStrategies() {
    const all = getAllLoadedStrategies();
    if (state.visibleStratKeys === null || state.visibleStratKeys === undefined) {
      return all;
    }
    return all.filter(
      (s) => s.key === "2state_custom" || state.visibleStratKeys.has(s.key)
    );
  }

  function getStrategyByKey(key) {
    const active = getActiveStrategies();
    if (active.length === 0) return null;
    return active.find((s) => s.key === key) || active[0];
  }

  function getAnyStrategyByKey(key) {
    const all = getAllLoadedStrategies();
    if (all.length === 0) return null;
    return all.find((s) => s.key === key) || getStrategyByKey(state.focusKey) || all[0];
  }

  function setWorkbenchTab(tabName, opts = {}) {
    const nextTab = tabName === "backtest" ? "backtest" : "telemetry";
    state.activeTab = nextTab;

    const btnTel = document.getElementById("wbTabTelemetry");
    const btnBt = document.getElementById("wbTabBacktest");
    const panelTel = document.getElementById("wbPanelTelemetry");
    const panelBt = document.getElementById("wbPanelBacktest");
    const jumpLabel = document.getElementById("wbQuickSwitchTabLabel");
    const jumpBtn = document.getElementById("wbQuickSwitchTabBtn");

    const isBt = nextTab === "backtest";
    if (btnTel) {
      btnTel.classList.toggle("active", !isBt);
      btnTel.setAttribute("aria-selected", String(!isBt));
      btnTel.setAttribute("tabindex", !isBt ? "0" : "-1");
    }
    if (btnBt) {
      btnBt.classList.toggle("active", isBt);
      btnBt.setAttribute("aria-selected", String(isBt));
      btnBt.setAttribute("tabindex", isBt ? "0" : "-1");
    }
    if (panelTel) {
      if (!isBt) panelTel.removeAttribute("hidden");
      else panelTel.setAttribute("hidden", "");
    }
    if (panelBt) {
      if (isBt) panelBt.removeAttribute("hidden");
      else panelBt.setAttribute("hidden", "");
    }
    if (jumpLabel) {
      jumpLabel.textContent = isBt ? "View Selected on Charts →" : "Select & Compare All →";
    }
    if (jumpBtn) {
      jumpBtn.setAttribute(
        "title",
        isBt
          ? "Open Regime Telemetry & Charts with your selected strategies"
          : "Return to Backtest & Strategy Selector tab"
      );
    }

    if (window.history && window.history.replaceState) {
      const targetHash = isBt ? "#backtest" : "#telemetry";
      if (window.location.hash !== targetHash) {
        window.history.replaceState(null, "", targetHash);
      }
    }

    if (isBt) {
      renderStrategyRoster();
      renderKpiMatrix();
      if (opts.focusSearch) {
        const inp = document.getElementById("rosterSearchInput");
        if (inp) {
          requestAnimationFrame(() => {
            inp.focus();
            inp.select();
          });
        }
      }
    } else {
      requestAnimationFrame(() => {
        renderRibbonLabels();
        renderCursorBlockTable();
        drawRibbons();
        drawMainChart();
      });
    }
  }

  function saveRosterPrefs() {
    try {
      const payload = {
        visibleKeys: state.visibleStratKeys ? Array.from(state.visibleStratKeys) : null,
        benchmarks: state.visibleBenchmarks,
        preset: state.rosterPreset,
      };
      localStorage.setItem(ROSTER_STORAGE_KEY, JSON.stringify(payload));
    } catch (_err) {
      // Ignore storage quota or private browsing errors
    }
  }

  function ensureActiveSelectionsValid() {
    const active = getActiveStrategies();
    const badge = document.getElementById("focusStrategyBadge");
    if (active.length === 0) {
      if (badge) {
        badge.textContent = "Focus Switch Markers: None (Buy & Hold Baseline Mode)";
      }
      return;
    }
    if (!active.some((s) => s.key === state.focusKey)) {
      state.focusKey = active[0].key;
    }
    if (!active.some((s) => s.key === state.ledgerStratKey)) {
      state.ledgerStratKey = state.focusKey;
    }
    if (!active.some((s) => s.key === state.divAKey)) {
      state.divAKey = active[0].key;
    }
    if (!active.some((s) => s.key === state.divBKey)) {
      state.divBKey = (active[1] || active[0]).key;
    }
    const foc = getStrategyByKey(state.focusKey);
    if (badge && foc) {
      badge.textContent = `Focus Switch Markers: ${foc.label}`;
    }
  }

  function refreshDashboardViews() {
    ensureActiveSelectionsValid();
    populateSelectMenus();
    renderStrategyRoster();
    renderKpiMatrix();
    renderRibbonLabels();
    renderCursorBlockTable();
    drawRibbons();
    drawMainChart();
    renderDivergenceInspector();
    renderLedger();
  }

  function initStrategyRoster() {
    const all = getAllLoadedStrategies();
    const knownKeys = new Set(all.map((s) => s.key));
    let loaded = false;
    try {
      const rawPref = localStorage.getItem(ROSTER_STORAGE_KEY);
      if (rawPref) {
        const parsed = JSON.parse(rawPref);
        if (Array.isArray(parsed.visibleKeys)) {
          const valid = parsed.visibleKeys.filter((k) => knownKeys.has(k));
          state.visibleStratKeys = new Set(valid);
          state.rosterPreset = parsed.preset || "custom";
          loaded = true;
        }
        if (parsed.benchmarks && typeof parsed.benchmarks === "object") {
          state.visibleBenchmarks = {
            TQQQ: parsed.benchmarks.TQQQ !== false,
            QQQ: parsed.benchmarks.QQQ !== false,
          };
        }
      }
    } catch (_err) {
      // Ignore corrupt localStorage
    }
    if (!loaded) {
      state.visibleStratKeys = new Set(all.map((s) => s.key));
      state.rosterPreset = "all";
    }
    ensureActiveSelectionsValid();
    renderStrategyRoster();
  }

  function getRosterPresetKeySets(all) {
    return {
      sgov_cash: all.filter((s) => getStrategyMeta(s).defenseType === "sgov_cash").map((s) => s.key),
      all: all.map((s) => s.key),
      global_basket: ["basket_global_ensemble", "basket_global_3state", "basket_global_2state", "dual_engine_e2", "dual_engine_e4"],
      anti_overfit: [
        "sgov_e2_dual", "sgov_e4_tail", "sgov_n2_vr60", "sgov_n3_qld",
        "basket_global_ensemble", "dual_engine_e2", "dual_engine_e4", "2state_oos_pure_vr60", "3state_synth_qld",
      ],
      core: [
        "sgov_e2_dual", "sgov_e4_tail", "sgov_n2_vr60", "sgov_global_2state",
        "basket_global_ensemble", "basket_global_3state", "basket_global_2state",
        "dual_engine_e2", "dual_engine_e4", "2state_max_ret", "2state_weekly_rot",
      ],
      two_state: all.filter((s) => getStrategyMeta(s).structure === "2state").map((s) => s.key),
      three_state: all.filter((s) => getStrategyMeta(s).structure !== "2state").map((s) => s.key),
    };
  }

  function applyRosterPreset(presetKey) {
    const all = state.raw ? state.raw.strategies : [];
    if (presetKey === "tqqq_only") {
      state.visibleStratKeys = new Set();
      state.customStrategy = null;
      const clearBtn = document.getElementById("clearCustomBtn");
      if (clearBtn) clearBtn.hidden = true;
      state.visibleBenchmarks = { TQQQ: true, QQQ: false };
      state.rosterPreset = "tqqq_only";
      saveRosterPrefs();
      refreshDashboardViews();
      return;
    }
    const keySets = getRosterPresetKeySets(all);
    const picked = (keySets[presetKey] || keySets.all).filter((k) => all.some((s) => s.key === k));
    state.visibleStratKeys = new Set(picked.length > 0 ? picked : all.map((s) => s.key));
    if (presetKey === "all") {
      state.visibleBenchmarks = { TQQQ: true, QQQ: true };
    }
    state.rosterPreset = presetKey;
    saveRosterPrefs();
    refreshDashboardViews();
  }

  function escapeHtml(raw) {
    return String(raw == null ? "" : raw)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function getFilteredSortedRosterStrategies() {
    const allBase = getAllLoadedStrategies();
    const q = (state.rosterSearch || "").trim().toLowerCase();
    const defF = state.rosterDefenseFilter || "all";
    const holdF = state.rosterHoldingFilter || "all";
    const strF = state.rosterStructureFilter || "all";
    const famF = state.rosterFamilyFilter || "all";
    const sortBy = state.rosterSort || "default";

    const hasWindow = Boolean(state.raw && state.raw.dates && state.endIdx > state.startIdx);

    const enriched = allBase.map((s, idx) => {
      const meta = getStrategyMeta(s);
      const live = getStrategyLiveHolding(s);
      const winM = hasWindow
        ? computeWindowMetrics(s.eq, s.dd, s.regimes, state.startIdx, state.endIdx, s.assets)
        : null;
      const cagr = winM ? winM.cagr_pct : (s.metrics ? s.metrics.cagr_pct : 0);
      const mdd = winM ? winM.max_dd_pct : (s.metrics ? s.metrics.max_dd_pct : 0);
      const sharpe = winM ? winM.sharpe : (s.metrics ? s.metrics.sharpe : 0);
      const calmar = winM ? winM.calmar : (s.metrics ? s.metrics.calmar : 0);
      const martin = winM ? winM.martin : (s.metrics ? (s.metrics.martin || 0) : 0);
      const burke = winM ? winM.burke : (s.metrics ? (s.metrics.burke || 0) : 0);
      const cagrExBestYr = winM
        ? (winM.cagr_ex_best_year !== null ? winM.cagr_ex_best_year : -Infinity)
        : (s.metrics && s.metrics.cagr_ex_best_year_pct != null ? s.metrics.cagr_ex_best_year_pct : -Infinity);
      const defOnlyCagr = winM
        ? (winM.def_only_cagr_pct !== null ? winM.def_only_cagr_pct : -Infinity)
        : (s.metrics && s.metrics.def_only_cagr_pct != null ? s.metrics.def_only_cagr_pct : -Infinity);
      const whipsawDrag = winM
        ? winM.whipsaw_drag_ppy
        : (s.metrics && s.metrics.whipsaw_drag_ppy != null ? s.metrics.whipsaw_drag_ppy : 0);
      const maxTuw = winM
        ? winM.max_tuw_days
        : (s.metrics && s.metrics.max_tuw_days != null ? s.metrics.max_tuw_days : Infinity);
      const worstYrRet = winM
        ? (winM.worst_year_ret_pct !== null ? winM.worst_year_ret_pct : -Infinity)
        : (s.metrics && s.metrics.worst_year_ret_pct != null ? s.metrics.worst_year_ret_pct : -Infinity);
      const swYr = winM ? parseFloat(winM.transitions_per_yr) : (s.metrics ? s.metrics.transitions_per_yr : 0);
      return { s, idx, meta, live, cagr, mdd, sharpe, calmar, martin, burke, cagrExBestYr, defOnlyCagr, whipsawDrag, maxTuw, worstYrRet, swYr };
    });

    const filtered = enriched.filter(({ s, meta, live }) => {
      if (defF !== "all" && meta.defenseType !== defF) return false;
      if (strF !== "all" && meta.structure !== strF) return false;
      if (famF !== "all" && (s.family || "Strategies") !== famF) return false;
      if (holdF === "cash" && !live.isCashNow) return false;
      if (holdF === "risk_on" && !live.isRiskOnNow) return false;
      if (holdF === "def_asset" && !live.isDefAssetNow) return false;
      if (holdF === "switch_pending" && !live.hasChange) return false;

      if (q) {
        const hay = [
          s.key,
          s.label,
          s.short_label,
          s.family,
          meta.objective,
          meta.riskOn,
          meta.defense,
          meta.defenseType,
          meta.structure,
          live.curReg,
          live.curAst,
          live.nxtReg,
          live.nxtAst,
          live.triggerReason,
          live.hasChange ? "switch pending change trade" : "hold",
          live.isCashNow ? "cash t-bill sgov bil" : "",
        ].join(" ").toLowerCase();
        // Support multi-term search (space-separated AND matching)
        const terms = q.split(/\s+/).filter(Boolean);
        if (!terms.every((t) => hay.includes(t))) return false;
      }
      return true;
    });

    if (sortBy !== "default") {
      filtered.sort((a, b) => {
        if (sortBy === "calmar") return b.calmar - a.calmar;
        if (sortBy === "martin") return b.martin - a.martin;
        if (sortBy === "burke") return b.burke - a.burke;
        if (sortBy === "cagr") return b.cagr - a.cagr;
        if (sortBy === "cagr_ex_best_year") return b.cagrExBestYr - a.cagrExBestYr;
        if (sortBy === "def_only_cagr") return b.defOnlyCagr - a.defOnlyCagr;
        if (sortBy === "whipsaw_drag") return b.whipsawDrag - a.whipsawDrag;
        if (sortBy === "max_tuw") return a.maxTuw - b.maxTuw;
        if (sortBy === "worst_year_ret") return b.worstYrRet - a.worstYrRet;
        if (sortBy === "sharpe") return b.sharpe - a.sharpe;
        if (sortBy === "mdd") return b.mdd - a.mdd; // less negative is shallower
        if (sortBy === "turnover") return a.swYr - b.swYr;
        if (sortBy === "name") return String(a.s.short_label || a.s.label).localeCompare(String(b.s.short_label || b.s.label));
        return a.idx - b.idx;
      });
    }

    return filtered;
  }

  function renderRosterLiveSummary(activeBase) {
    const wrap = document.getElementById("rosterLiveSummary");
    if (!wrap) return;
    if (!activeBase || activeBase.length === 0) {
      wrap.innerHTML = `<span class="roster-sum-chip roster-sum-muted">Baseline Mode: B&amp;H TQQQ</span>`;
      return;
    }

    const holdingBuckets = new Map();
    let pendingCount = 0;
    activeBase.forEach((s) => {
      const live = getStrategyLiveHolding(s);
      if (live.hasChange) pendingCount += 1;
      const key = live.curReg === "DEF"
        ? (live.legs.length === 1 ? live.legs[0].asset : "DEF Basket")
        : (live.curReg === "SPLIT" ? "SPLIT" : live.curReg);
      holdingBuckets.set(key, (holdingBuckets.get(key) || 0) + 1);
    });

    const sortedBuckets = Array.from(holdingBuckets.entries()).sort((a, b) => b[1] - a[1]);
    const chips = sortedBuckets.slice(0, 4).map(([label, cnt]) => {
      let cls = "roster-sum-def";
      if (label === "TQQQ") cls = "roster-sum-tqqq";
      else if (label === "QLD") cls = "roster-sum-qld";
      else if (label === "SGOV" || label === "BIL") cls = "roster-sum-cash";
      else if (label === "SPLIT") cls = "roster-sum-split";
      return `<span class="roster-sum-chip ${cls}" title="${cnt} active ${cnt === 1 ? "strategy" : "strategies"} currently holding ${escapeHtml(label)}">${cnt} ${escapeHtml(label)}</span>`;
    });
    if (sortedBuckets.length > 4) {
      const rest = sortedBuckets.slice(4).reduce((acc, [, cnt]) => acc + cnt, 0);
      chips.push(`<span class="roster-sum-chip roster-sum-muted">+${rest} other</span>`);
    }
    if (pendingCount > 0) {
      chips.push(
        `<button type="button" class="roster-sum-chip roster-sum-alert" id="rosterPendingJumpBtn" title="Click to filter strategies with a trade scheduled at next market open">${pendingCount} Next-Open Switch${pendingCount > 1 ? "es" : ""}</button>`
      );
    }

    wrap.innerHTML = `<span class="roster-sum-label">Holding:</span>${chips.join("")}`;
    const jumpBtn = document.getElementById("rosterPendingJumpBtn");
    if (jumpBtn) {
      jumpBtn.addEventListener("click", () => {
        state.rosterHoldingFilter = "switch_pending";
        state.matrixScope = "all";
        setWorkbenchTab("backtest");
      });
    }
  }

  function renderStrategyRoster() {
    const badge = document.getElementById("rosterActiveBadge");
    const catBadge = document.getElementById("wbCatalogCountBadge");
    const allBase = state.raw ? state.raw.strategies : [];
    const allLoaded = getAllLoadedStrategies();
    const activeBase = allBase.filter((s) => !state.visibleStratKeys || state.visibleStratKeys.has(s.key));
    const activeTotal = activeBase.length + (state.customStrategy ? 1 : 0);
    const nBench = (state.visibleBenchmarks.TQQQ ? 1 : 0) + (state.visibleBenchmarks.QQQ ? 1 : 0);

    if (badge) {
      badge.textContent = `${activeTotal} Plotted · ${nBench}/2 Bench`;
    }
    if (catBadge) {
      catBadge.textContent = `${allLoaded.length} Strategies`;
    }

    const scopeAllBtn = document.getElementById("matrixScopeAllBtn");
    const scopeSelBtn = document.getElementById("matrixScopeSelBtn");
    if (scopeAllBtn) {
      scopeAllBtn.textContent = `All Catalog (${allLoaded.length})`;
      scopeAllBtn.classList.toggle("active", state.matrixScope !== "selected");
    }
    if (scopeSelBtn) {
      scopeSelBtn.textContent = `Selected Only (${activeTotal})`;
      scopeSelBtn.classList.toggle("active", state.matrixScope === "selected");
    }

    const objBtn = document.getElementById("toggleMatrixObjectivesBtn");
    if (objBtn) {
      objBtn.classList.toggle("active", Boolean(state.showMatrixObjectives));
      objBtn.setAttribute("aria-pressed", String(Boolean(state.showMatrixObjectives)));
      objBtn.textContent = state.showMatrixObjectives ? "Objectives: On" : "Objectives: Off";
    }

    renderRosterLiveSummary(activeBase);

    // Update quick preset button labels with accurate live counts
    const keySets = getRosterPresetKeySets(allBase);
    const presetLabels = {
      sgov_cash: `SGOV Cash-Only (${keySets.sgov_cash.length})`,
      core: `Recommended (${keySets.core.filter((k) => allBase.some((s) => s.key === k)).length})`,
      global_basket: `Global Baskets (${keySets.global_basket.filter((k) => allBase.some((s) => s.key === k)).length})`,
      anti_overfit: `Anti-Overfit (${keySets.anti_overfit.filter((k) => allBase.some((s) => s.key === k)).length})`,
      all: `All (${allBase.length})`,
      tqqq_only: "TQQQ Only",
    };
    document.querySelectorAll("[data-roster-preset]").forEach((btn) => {
      const p = btn.getAttribute("data-roster-preset");
      if (presetLabels[p]) btn.textContent = presetLabels[p];
      btn.classList.toggle("active", p === state.rosterPreset);
    });

    // Sync benchmark checkboxes in Band 1
    document.querySelectorAll(".roster-bench-chk").forEach((chk) => {
      const bKey = chk.getAttribute("data-bench-key");
      const isOn = Boolean(state.visibleBenchmarks[bKey]);
      chk.checked = isOn;
      const lbl = chk.closest(".roster-bench-pill");
      if (lbl) lbl.classList.toggle("is-checked", isOn);
    });

    // Sync facet button active states
    document.querySelectorAll("[data-roster-defense]").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-roster-defense") === state.rosterDefenseFilter);
    });
    document.querySelectorAll("[data-roster-holding]").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-roster-holding") === state.rosterHoldingFilter);
    });
    document.querySelectorAll("[data-roster-structure]").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-roster-structure") === state.rosterStructureFilter);
    });

    // Sync search clear button & reset filters button
    const searchClear = document.getElementById("rosterSearchClear");
    if (searchClear) searchClear.hidden = !(state.rosterSearch && state.rosterSearch.length > 0);
    const hasActiveFilters = Boolean(
      (state.rosterSearch && state.rosterSearch.trim()) ||
      state.rosterDefenseFilter !== "all" ||
      state.rosterHoldingFilter !== "all" ||
      state.rosterStructureFilter !== "all" ||
      state.rosterFamilyFilter !== "all" ||
      state.rosterSort !== "default" ||
      state.matrixScope === "selected" ||
      (state.kpiSort && state.kpiSort.col)
    );
    const resetFiltersBtn = document.getElementById("rosterResetFiltersBtn");
    if (resetFiltersBtn) resetFiltersBtn.hidden = !hasActiveFilters;

    // Populate Family select dynamically
    const famSelect = document.getElementById("rosterFamilySelect");
    if (famSelect && allLoaded.length > 0) {
      const famCounts = new Map();
      allLoaded.forEach((s) => {
        const f = s.family || "Strategies";
        famCounts.set(f, (famCounts.get(f) || 0) + 1);
      });
      const currentVal = state.rosterFamilyFilter || "all";
      const opts = [`<option value="all">All Families (${allLoaded.length})</option>`];
      famCounts.forEach((cnt, fam) => {
        opts.push(`<option value="${escapeHtml(fam)}"${fam === currentVal ? " selected" : ""}>${escapeHtml(fam)} (${cnt})</option>`);
      });
      famSelect.innerHTML = opts.join("");
      famSelect.value = famCounts.has(currentVal) ? currentVal : "all";
    }
  }

  function toggleStrategyVisibility(key, shouldShow) {
    const allBase = state.raw ? state.raw.strategies : [];
    if (!state.visibleStratKeys) {
      state.visibleStratKeys = new Set(allBase.map((s) => s.key));
    }
    if (shouldShow) {
      state.visibleStratKeys.add(key);
    } else {
      state.visibleStratKeys.delete(key);
    }
    state.rosterPreset = state.visibleStratKeys.size === 0 && state.visibleBenchmarks.TQQQ && !state.visibleBenchmarks.QQQ
      ? "tqqq_only"
      : (state.visibleStratKeys.size === allBase.length ? "all" : "custom");
    saveRosterPrefs();
    refreshDashboardViews();
  }

  function resetRosterFilters() {
    state.rosterSearch = "";
    state.rosterDefenseFilter = "all";
    state.rosterHoldingFilter = "all";
    state.rosterStructureFilter = "all";
    state.rosterFamilyFilter = "all";
    state.rosterSort = "default";
    state.matrixScope = "all";
    state.kpiSort = { col: null, dir: "desc" };
    const inp = document.getElementById("rosterSearchInput");
    if (inp) inp.value = "";
    const sortSel = document.getElementById("rosterSortSelect");
    if (sortSel) sortSel.value = "default";
    const famSel = document.getElementById("rosterFamilySelect");
    if (famSel) famSel.value = "all";
    renderStrategyRoster();
    renderKpiMatrix();
  }

  function setZoomWindow(sIdx, eIdx, activeDenom = null) {
    if (!state.raw) return;
    const dates = state.raw.dates;
    const n = dates.length;
    let c0 = Math.max(0, Math.min(n - 2, Math.round(sIdx)));
    let c1 = Math.max(c0 + 1, Math.min(n - 1, Math.round(eIdx)));
    state.startIdx = c0;
    state.endIdx = c1;

    const synthCutoff = state.raw.synthetic_cutoff_date || "2010-02-11";
    const hasSynth = dates[c0] < synthCutoff;
    const hasActual = dates[c1] >= synthCutoff;
    let eraTag = "";
    if (hasSynth && hasActual) {
      eraTag = " · Synthetic (1999–10) + Actual (2010–26)";
    } else if (hasSynth) {
      eraTag = " · Synthetic Model Era";
    } else {
      eraTag = " · Actual TQQQ Era";
    }

    const chip = document.getElementById("sampleRangeChip");
    if (chip) {
      chip.textContent = `${dates[c0]} → ${dates[c1]} (${c1 - c0 + 1} sessions)${eraTag} · next_open`;
    }

    const inpStart = document.getElementById("customStartDate");
    const inpEnd = document.getElementById("customEndDate");
    if (inpStart) {
      inpStart.min = dates[0];
      inpStart.max = dates[n - 1];
      inpStart.value = dates[c0];
    }
    if (inpEnd) {
      inpEnd.min = dates[0];
      inpEnd.max = dates[n - 1];
      inpEnd.value = dates[c1];
    }

    document.querySelectorAll("button[data-denom]").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-denom") === activeDenom);
    });

    renderStrategyRoster();
    renderKpiMatrix();
    renderRibbonLabels();
    renderCursorBlockTable();
    drawRibbons();
    drawMainChart();
    renderDivergenceInspector();
    renderLedger();
  }

  function toggleRail(forceCollapsed = null) {
    const body = document.getElementById("workbenchBody");
    if (!body) return;
    const isCollapsed = forceCollapsed !== null
      ? forceCollapsed
      : !body.classList.contains("rail-collapsed");
    body.classList.toggle("rail-collapsed", isCollapsed);

    const topBtn = document.getElementById("topbarLabToggleBtn");
    if (topBtn) {
      topBtn.classList.toggle("active", !isCollapsed);
      const label = document.getElementById("topbarLabToggleLabel");
      if (label) {
        label.textContent = isCollapsed ? "Parameter Lab: Off" : "Parameter Lab: On";
      }
    }

    // Immediately repaint, and repaint again once the 220ms CSS transition finishes
    drawRibbons();
    drawMainChart();
    setTimeout(() => {
      drawRibbons();
      drawMainChart();
    }, 240);
  }

  function applyDenomination(denom) {
    if (!state.raw) return;
    const dates = state.raw.dates;
    const n = dates.length;
    if (denom === "MAX") {
      setZoomWindow(0, n - 1, "MAX");
      return;
    }
    const anchor = state.pinnedIdx !== null ? state.pinnedIdx : state.endIdx;
    const end = Math.max(4, Math.min(n - 1, anchor));
    if (denom === "YTD") {
      const yr = dates[end].slice(0, 4);
      let sIdx = dates.findIndex((d) => d.startsWith(yr));
      if (sIdx < 0 || sIdx >= end) sIdx = Math.max(0, end - 5);
      setZoomWindow(sIdx, end, "YTD");
      return;
    }
    const sessionMap = {
      "1W": 5,
      "1M": 21,
      "3M": 63,
      "6M": 126,
      "1Y": 252,
      "3Y": 756,
      "5Y": 1260,
    };
    const span = sessionMap[denom] || 252;
    const sIdx = Math.max(0, end - span + 1);
    setZoomWindow(sIdx, end, denom);
  }

  function updatePeriodIndices() {
    if (!state.raw) return;
    const dates = state.raw.dates;
    const [d0, d1] = PERIOD_RANGES[state.periodKey] || PERIOD_RANGES.ALL;
    let sIdx = dates.findIndex((d) => d >= d0);
    if (sIdx < 0) sIdx = 0;
    let eIdx = dates.length - 1;
    for (let i = dates.length - 1; i >= sIdx; i--) {
      if (dates[i] <= d1) {
        eIdx = i;
        break;
      }
    }
    setZoomWindow(sIdx, eIdx, state.periodKey === "ALL" ? "MAX" : null);
  }

  const KPI_SORT_DEFAULT_DIR = {
    label: "asc",
    holding_state: "asc",
    switches: "asc",
    total_return: "desc",
    final_1k: "desc",
    cagr: "desc",
    max_dd: "desc",
    win_rate: "desc",
    avg_gain: "desc",
    avg_loss: "desc",
    sharpe: "desc",
    calmar: "desc",
    burke: "desc",
    martin: "desc",
    cagr_ex_top_n: "desc",
    cagr_ex_best_year: "desc",
    def_only_cagr: "desc",
    whipsaw_drag: "desc",
    max_tuw: "asc",
    worst_year_ret: "desc",
    pct_tqqq: "desc",
    cagr_h2: "desc",
    boot_p5: "desc",
    stab_ratio: "desc",
    crisis_alpha: "desc",
  };

  function updateKpiSortHeaderIndicators() {
    document.querySelectorAll("#kpiMatrixTable [data-sort-col]").forEach((el) => {
      const col = el.getAttribute("data-sort-col");
      const ind = el.querySelector(".sort-ind");
      el.classList.remove("sort-asc", "sort-desc");
      if (state.kpiSort && state.kpiSort.col === col) {
        const cls = state.kpiSort.dir === "asc" ? "sort-asc" : "sort-desc";
        el.classList.add(cls);
        if (ind) ind.textContent = state.kpiSort.dir === "asc" ? "▲" : "▼";
      } else if (ind) {
        ind.textContent = "↕";
      }
    });
  }

  function renderKpiMatrix() {
    const tbody = document.getElementById("kpiMatrixBody");
    if (!tbody || !state.raw) return;

    const sIdx = state.startIdx !== null && state.startIdx !== undefined ? state.startIdx : 0;
    const eIdx = state.endIdx !== null && state.endIdx !== undefined ? state.endIdx : state.raw.dates.length - 1;

    // Dynamically update subperiod CAGR header label based on current zoom range
    const subH = document.getElementById("subperiodCagrHeader");
    if (subH) {
      if (sIdx === 0 && eIdx === state.raw.dates.length - 1 && state.raw.subperiod_label) {
        subH.textContent = state.raw.subperiod_label;
      } else {
        const midIdx = Math.floor((sIdx + eIdx) / 2);
        const d0 = state.raw.dates[sIdx] || "";
        const dm = state.raw.dates[midIdx] || "";
        const d1 = state.raw.dates[eIdx] || "";
        const y0 = d0.slice(0, 4);
        const ym = dm.slice(0, 4);
        const y1 = d1.slice(0, 4);
        if (y0 !== ym || ym !== y1) {
          subH.textContent = `${y0}-${ym.slice(2)} / ${ym}-${y1.slice(2)} CAGR`;
        } else {
          subH.textContent = `${d0.slice(5)} / ${d1.slice(5)} CAGR`;
        }
      }
    }

    const renderExtendedMetricCells = (m) => {
      const burkeCls = m.burke >= 0.20 ? "pos-val" : (m.burke < 0 ? "neg-val" : "");
      const martinCls = m.martin >= 2.20 ? "pos-val" : (m.martin < 0 ? "neg-val" : "");
      const exTopNCls = m.cagr_ex_top_n >= 0 ? "pos-val" : "neg-val";
      const exTopNDelta = m.cagr_ex_top_n - m.cagr_pct;
      const exTopNTip = `CAGR excluding top ${m.top_n} positive daily returns: ${fmtPct(m.cagr_ex_top_n, 2)} (Δ vs headline CAGR: ${fmtPct(exTopNDelta, 2, true)})`;

      const hasBestYr = m.cagr_ex_best_year !== null && m.cagr_ex_best_year !== undefined;
      const exBestYrCls = hasBestYr ? (m.cagr_ex_best_year >= 0 ? "pos-val" : "neg-val") : "";
      const exBestYrVal = hasBestYr ? fmtPct(m.cagr_ex_best_year, 1) : "—";
      const exBestYrSub = hasBestYr && m.best_year
        ? `ex ${m.best_year} (${fmtPct(m.best_year_ret_pct, 0, true)})`
        : "≥2 yrs req";
      const exBestYrTip = hasBestYr
        ? `CAGR excluding best calendar year (${m.best_year}: ${fmtPct(m.best_year_ret_pct, 2, true)}): ${fmtPct(m.cagr_ex_best_year, 2)}`
        : "Best-Year Exclusion CAGR requires at least 2 calendar years in the active window";

      const hasDef = m.def_only_cagr_pct !== null && m.def_only_cagr_pct !== undefined;
      const defCls = hasDef
        ? (m.def_vs_sgov_pct !== null && m.def_vs_sgov_pct < -0.5 ? "neg-val" : (m.def_only_cagr_pct >= 0 ? "pos-val" : "neg-val"))
        : "";
      const defVal = hasDef ? fmtPct(m.def_only_cagr_pct, 1, true) : "—";
      const defSub = hasDef && m.def_vs_sgov_pct !== null
        ? `vs SGOV ${fmtPct(m.def_vs_sgov_pct, 1, true)}`
        : (m.def_active_days > 0 ? `${m.def_active_days}d DEF` : "0d DEF");
      const defTip = hasDef
        ? `Defensive-Only CAGR across ${m.def_active_days} pure DEF sessions: ${fmtPct(m.def_only_cagr_pct, 2, true)}${m.def_vs_sgov_pct !== null ? ` (Excess vs SGOV over same days: ${fmtPct(m.def_vs_sgov_pct, 2, true)})` : ""}`
        : "No defensive sleeve sessions in active window";

      const isBench = !hasDef && m.def_active_days === 0 && m.whipsaw_count === 0 && m.n_transitions === 0;
      const whipCls = isBench
        ? ""
        : (m.whipsaw_drag_ppy >= -1.5 ? "pos-val" : (m.whipsaw_drag_ppy >= -3.5 ? "warn-val" : "neg-val"));
      const whipVal = isBench ? "0.0%/yr" : `${fmtPct(m.whipsaw_drag_ppy, 1, true)}/yr`;
      const whipSub = isBench ? "0 blks" : `${m.whipsaw_rate_pct.toFixed(0)}% ≤10d (${m.whipsaw_count})`;
      const whipTip = isBench
        ? "Passive buy-and-hold benchmark (0 switches / 0 whipsaws)"
        : `Annualized geometric drag from ${m.whipsaw_count} losing short-lived blocks (≤10 trading days): ${fmtPct(m.whipsaw_drag_ppy, 2, true)}/yr (${m.whipsaw_rate_pct.toFixed(1)}% of completed blocks)`;

      const tuwCls = m.max_tuw_days <= 378 ? "pos-val" : (m.max_tuw_days > 756 ? "warn-val" : "");
      const tuwVal = m.max_tuw_days >= 21 ? `${m.max_tuw_months.toFixed(1)}m` : `${m.max_tuw_days}d`;
      const tuwSub = `${m.max_tuw_days}d`;
      const tuwTip = `Max Time Under Water: ${m.max_tuw_days} consecutive trading days (~${m.max_tuw_months.toFixed(1)} months) spent below prior equity peak`;

      const hasWorstYr = m.worst_year_ret_pct !== null && m.worst_year_ret_pct !== undefined;
      const worstYrCls = hasWorstYr
        ? (m.worst_year_ret_pct >= 0 ? "pos-val" : (m.worst_year_ret_pct >= -20.0 ? "warn-val" : "neg-val"))
        : "";
      const worstYrVal = hasWorstYr ? fmtPct(m.worst_year_ret_pct, 1, true) : "—";
      const roll12Tag = m.pos_roll_12m_pct !== null && m.pos_roll_12m_pct !== undefined
        ? ` · ${m.pos_roll_12m_pct.toFixed(0)}% 12M+`
        : "";
      const worstYrSub = `${m.worst_year || "—"}${roll12Tag}`;
      const worstYrTip = [
        hasWorstYr ? `Worst Calendar Year: ${m.worst_year} (${fmtPct(m.worst_year_ret_pct, 2, true)})` : "Worst Calendar Year: N/A",
        m.pos_roll_12m_pct !== null ? `Rolling 12-Month (252d) Win Rate: ${m.pos_roll_12m_pct.toFixed(1)}% positive` : "Rolling 12M requires > 252 sessions",
        m.worst_roll_12m_pct !== null ? `Worst Rolling 12-Month Stretch: ${fmtPct(m.worst_roll_12m_pct, 2, true)}` : "",
      ].filter(Boolean).join("\n");

      return `
          <td class="num ${burkeCls}" title="Burke Ratio: CAGR / sqrt(sum of squared distinct drawdown episodes) = ${m.burke.toFixed(2)}">${m.burke.toFixed(2)}</td>
          <td class="num ${martinCls}" title="Martin Ratio (Ulcer Performance Index) = ${m.martin.toFixed(2)} · Ulcer Index = ${m.ulcer_index_pct.toFixed(2)}%">
            ${m.martin.toFixed(2)}
            <div class="sub-block-stat">UI ${m.ulcer_index_pct.toFixed(1)}%</div>
          </td>
          <td class="num ${exTopNCls}" title="${exTopNTip}">
            ${fmtPct(m.cagr_ex_top_n, 1)}
            <div class="sub-block-stat">${fmtPct(exTopNDelta, 1, true)}</div>
          </td>
          <td class="num ${exBestYrCls}" title="${exBestYrTip}">
            ${exBestYrVal}
            <div class="sub-block-stat">${exBestYrSub}</div>
          </td>
          <td class="num ${defCls}" title="${defTip}">
            ${defVal}
            <div class="sub-block-stat">${defSub}</div>
          </td>
          <td class="num ${whipCls}" title="${whipTip}">
            ${whipVal}
            <div class="sub-block-stat">${whipSub}</div>
          </td>
          <td class="num ${tuwCls}" title="${tuwTip}">
            ${tuwVal}
            <div class="sub-block-stat">${tuwSub}</div>
          </td>
          <td class="num ${worstYrCls}" title="${worstYrTip}">
            ${worstYrVal}
            <div class="sub-block-stat">${worstYrSub}</div>
          </td>`;
    };

    const tableEl = document.getElementById("kpiMatrixTable");
    if (tableEl) {
      tableEl.classList.toggle("hide-objectives", !state.showMatrixObjectives);
    }

    const DEF_BADGE_MAP = {
      sgov_cash: { label: "SGOV Cash", cls: "rtag-cash" },
      global_basket: { label: "Global Basket", cls: "rtag-basket" },
      rotating_def: { label: "Rotating DEF", cls: "rtag-rot" },
      pure_block: { label: "Pure Block", cls: "rtag-block" },
    };
    const STR_BADGE_MAP = { "2state": "2-State", "3state": "3-State", ensemble: "Ensemble" };

    const curIdx = getActiveCursorIdx();
    const allLoaded = getAllLoadedStrategies();
    const filteredEntries = getFilteredSortedRosterStrategies();
    const scopedEntries = state.matrixScope === "selected"
      ? filteredEntries.filter(({ s }) => s.key === "2state_custom" || !state.visibleStratKeys || state.visibleStratKeys.has(s.key))
      : filteredEntries;

    const checkedInFiltered = filteredEntries.filter(
      ({ s }) => s.key === "2state_custom" || !state.visibleStratKeys || state.visibleStratKeys.has(s.key)
    ).length;

    const matchCountEl = document.getElementById("rosterMatchCount");
    if (matchCountEl) {
      matchCountEl.textContent = `Showing ${scopedEntries.length} of ${allLoaded.length} (${checkedInFiltered} plotted)`;
    }

    const selectAllChk = document.getElementById("kpiSelectAllChk");
    if (selectAllChk) {
      const selectableShown = scopedEntries.filter(({ s }) => s.key !== "2state_custom");
      const checkedShown = selectableShown.filter(({ s }) => !state.visibleStratKeys || state.visibleStratKeys.has(s.key)).length;
      selectAllChk.checked = selectableShown.length > 0 && checkedShown === selectableShown.length;
      selectAllChk.indeterminate = checkedShown > 0 && checkedShown < selectableShown.length;
    }

    const rowItems = scopedEntries.map(({ s, meta }) => {
      const isChecked = s.key === "2state_custom" || !state.visibleStratKeys || state.visibleStratKeys.has(s.key);
      const inspectTarget = state.inspectKey || state.focusKey;
      const isFocused = s.key === state.focusKey;
      const isInspected = s.key === inspectTarget;
      const defTag = s.key === "2state_custom"
        ? { label: "Custom Lab", cls: "rtag-basket" }
        : (DEF_BADGE_MAP[meta.defenseType] || { label: "DEF", cls: "rtag-rot" });
      const strLabel = STR_BADGE_MAP[meta.structure] || "2-State";
      const m = computeWindowMetrics(s.eq, s.dd, s.regimes, sIdx, eIdx, s.assets);
      const sBlocks = (s.blocks || []).filter((b) => !(b.end_idx < sIdx || b.start_idx > eIdx));
      const bStats = computeBlockStats(sBlocks);
      const tStats = computeBlockStats(sBlocks.filter((b) => b.regime === "TQQQ"));
      const dStats = computeBlockStats(sBlocks.filter((b) => b.regime === "DEF"));
      const winTooltip = `Regime Blocks in Window (${sBlocks.length} blocks):\n• Win Rate: ${bStats.winRate.toFixed(1)}% (${bStats.wins}W / ${bStats.losses}L)\n• Average Gain: +${bStats.avgWin.toFixed(2)}%\n• Average Loss: ${bStats.avgLoss.toFixed(2)}%\n• Payoff Ratio: ${bStats.payoff.toFixed(2)}x\n\nBy Block Type:\n• TQQQ (3x): Win Rate ${tStats.winRate.toFixed(1)}% (${tStats.wins}W / ${tStats.losses}L) · Avg Gain +${tStats.avgWin.toFixed(2)}% · Avg Loss ${tStats.avgLoss.toFixed(2)}%\n• DEF (Sleeve): Win Rate ${dStats.winRate.toFixed(1)}% (${dStats.wins}W / ${dStats.losses}L) · Avg Gain +${dStats.avgWin.toFixed(2)}% · Avg Loss ${dStats.avgLoss.toFixed(2)}%`;
      const rob = s.robustness || {};
      const ddClass = m.max_dd_pct >= -30.5 ? "pos-val" : "warn-val";

      const bootStr = rob.boot_cagr_p5 !== undefined
        ? `${fmtPct(rob.boot_cagr_p5, 0)} / ${fmtPct(rob.boot_cagr_p50, 0)}<div class="sub-block-stat">DD ${fmtPct(rob.boot_max_dd_p95_worst, 0)}</div>`
        : "—";

      const stabCls = rob.param_cliff_flag ? "warn-val" : "pos-val";
      const stabStr = rob.stability_ratio !== undefined
        ? `<span class="${stabCls}">${(rob.stability_ratio * 100).toFixed(0)}%</span><div class="sub-block-stat" title="Deflated Sharpe Ratio (Multiple Testing)">DSR ${(rob.dsr || 0).toFixed(2)}</div>`
        : "—";

      const shuffStr = rob.shuff_p_value !== undefined
        ? `<span class="${rob.shuff_p_value < 0.05 ? 'pos-val' : ''}" title="Target Shuffling Monte Carlo Permutation Test (Aronson 2006)">p=${rob.shuff_p_value.toFixed(3)}</span>`
        : "—";
      const noiseStr = rob.noise_cagr_retention !== undefined
        ? `<span class="${rob.noise_cagr_retention >= 0.80 ? 'pos-val' : 'warn-val'}" title="Noise & Slippage Retention">${(rob.noise_cagr_retention * 100).toFixed(0)}%</span>`
        : "—";
      const alphaSign = (rob.crisis_alpha || 0) >= 0 ? "+" : "";
      const crisisAlphaStr = rob.crisis_alpha !== undefined
        ? `<span class="${(rob.crisis_alpha || 0) >= 0 ? 'pos-val' : 'neg-val'}" title="Crisis Alpha vs TQQQ">${alphaSign}${Number(rob.crisis_alpha).toFixed(0)}% α</span>`
        : "—";
      const guardStr = `${shuffStr}<div class="sub-block-stat">${noiseStr} · ${crisisAlphaStr}</div>`;

      const retSign = m.total_return_pct >= 0 ? "+" : "";
      const retCls = m.total_return_pct >= 0 ? "pos-val" : "neg-val";
      const cagrCls = m.cagr_pct >= 0 ? "pos-val" : "neg-val";

      const curReg = s.regimes[curIdx] || "TQQQ";
      const curAst = (s.assets && s.assets[curIdx]) || curReg;
      const holdStr = curReg === "TQQQ" ? "TQQQ" : `${curReg}·${curAst}`;
      const chkDisabledAttr = s.key === "2state_custom" ? "disabled" : "";

      const html = `
        <tr class="kpi-row ${isFocused || isInspected ? "focused-row" : ""} ${!isChecked ? "is-unchecked" : ""}" data-strat-key="${escapeHtml(s.key)}" title="Click row to inspect block stats · Check box to plot on charts">
          <td class="matrix-strat-cell">
            <div class="matrix-ident-wrap">
              <label class="matrix-chk-label" title="Toggle ${escapeHtml(s.label)} on workbench charts">
                <input type="checkbox" class="matrix-strat-chk" data-strat-key="${escapeHtml(s.key)}" ${isChecked ? "checked" : ""} ${chkDisabledAttr} />
                <span class="strat-dot" style="background:${s.color}"></span>
              </label>
              <div class="matrix-ident-main">
                <div class="matrix-ident-header">
                  <span class="matrix-strat-title">${escapeHtml(s.label)}</span>
                  <button type="button" class="matrix-focus-btn ${isFocused ? "active" : ""}" data-focus-key="${escapeHtml(s.key)}" title="${isFocused ? "Pinned as focus strategy on charts" : "Plot & pin switch markers to this strategy"}">${isFocused ? "Focused" : "Focus"}</button>
                </div>
                <div class="matrix-tag-row">
                  <span class="roster-tag ${defTag.cls}">${defTag.label}</span>
                  <span class="roster-tag rtag-struct">${strLabel}</span>
                </div>
                <div class="matrix-obj-block">
                  <div class="matrix-obj-copy">${escapeHtml(meta.objective)}</div>
                  <div class="matrix-obj-sleeves"><strong>Risk-On:</strong> ${escapeHtml(meta.riskOn)} · <strong>Def:</strong> ${escapeHtml(meta.defense)}</div>
                </div>
              </div>
            </div>
          </td>
          ${renderHoldingStateHtml(s, curIdx)}
          <td class="num ${retCls}">${retSign}${m.total_return_pct.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%</td>
          <td class="num">${fmtDollar1k(m.final_1k)}</td>
          <td class="num ${cagrCls}">${fmtPct(m.cagr_pct)}</td>
          <td class="num ${ddClass}">${fmtPct(m.max_dd_pct)}</td>
          <td class="num" title="${winTooltip}">
            <strong class="${bStats.winRate >= 50 ? 'pos-val' : 'warn-val'}">${bStats.winRate.toFixed(1)}%</strong>
            <div class="sub-block-stat">3x ${tStats.winRate.toFixed(0)}% · D ${dStats.winRate.toFixed(0)}%</div>
          </td>
          <td class="num" title="Average % Gain of Winning Blocks:\n• All: +${bStats.avgWin.toFixed(2)}%\n• TQQQ: +${tStats.avgWin.toFixed(2)}%\n• DEF: +${dStats.avgWin.toFixed(2)}%">
            <strong class="gain-val">+${bStats.avgWin.toFixed(2)}%</strong>
            <div class="sub-block-stat">3x +${tStats.avgWin.toFixed(1)}% · D +${dStats.avgWin.toFixed(1)}%</div>
          </td>
          <td class="num" title="Average % Loss of Losing Blocks:\n• All: ${bStats.avgLoss.toFixed(2)}%\n• TQQQ: ${tStats.avgLoss.toFixed(2)}%\n• DEF: ${dStats.avgLoss.toFixed(2)}%">
            <strong class="loss-val">${bStats.avgLoss.toFixed(2)}%</strong>
            <div class="sub-block-stat">3x ${tStats.avgLoss.toFixed(1)}% · D ${dStats.avgLoss.toFixed(1)}%</div>
          </td>
          <td class="num">${m.sharpe.toFixed(2)}</td>
          <td class="num">${m.calmar.toFixed(2)}</td>
          ${renderExtendedMetricCells(m)}
          <td class="num" title="${m.n_transitions} regime switches in active window (${m.transitions_per_yr}/yr)">
            <strong>${m.n_transitions}</strong><div class="sub-block-stat">${m.transitions_per_yr}/yr</div>
          </td>
          <td class="num">
            <div class="alloc-bar-inline">
              <span>${m.pct_tqqq.toFixed(0)}/${m.pct_qld.toFixed(0)}/${m.pct_def.toFixed(0)}%</span>
              <span class="alloc-track">
                <span style="width:${m.pct_tqqq}%;background:var(--state-tqqq)"></span>
                <span style="width:${m.pct_qld}%;background:var(--state-qld)"></span>
                <span style="width:${m.pct_def}%;background:var(--state-def)"></span>
              </span>
            </div>
          </td>
          <td class="num">${fmtPct(m.cagr_h1, 1)}<div class="sub-block-stat">${fmtPct(m.cagr_h2, 1)}</div></td>
          <td class="num">${bootStr}</td>
          <td class="num">${stabStr}</td>
          <td class="num">${guardStr}</td>
        </tr>
      `;

      return {
        html,
        sortVals: {
          label: s.label || s.short_label,
          holding_state: holdStr,
          total_return: m.total_return_pct,
          final_1k: m.final_1k,
          cagr: m.cagr_pct,
          max_dd: m.max_dd_pct,
          win_rate: bStats.count > 0 ? bStats.winRate : null,
          avg_gain: bStats.wins > 0 ? bStats.avgWin : null,
          avg_loss: bStats.losses > 0 ? bStats.avgLoss : null,
          sharpe: m.sharpe,
          calmar: m.calmar,
          burke: m.burke,
          martin: m.martin,
          cagr_ex_top_n: m.cagr_ex_top_n,
          cagr_ex_best_year: m.cagr_ex_best_year,
          def_only_cagr: m.def_only_cagr_pct,
          whipsaw_drag: m.whipsaw_drag_ppy,
          max_tuw: m.max_tuw_days,
          worst_year_ret: m.worst_year_ret_pct,
          switches: m.n_transitions,
          pct_tqqq: m.pct_tqqq,
          cagr_h2: m.cagr_h2,
          boot_p5: rob.boot_cagr_p5 !== undefined ? rob.boot_cagr_p5 : null,
          stab_ratio: rob.stability_ratio !== undefined ? rob.stability_ratio : null,
          crisis_alpha: rob.crisis_alpha !== undefined ? rob.crisis_alpha : null,
        },
      };
    });

    const showBenchInMatrix = (bKey) => {
      if (!state.raw.benchmarks || !state.raw.benchmarks[bKey]) return false;
      if (state.matrixScope === "selected" && !state.visibleBenchmarks[bKey]) return false;
      if (
        state.rosterDefenseFilter !== "all" ||
        state.rosterStructureFilter !== "all" ||
        state.rosterFamilyFilter !== "all" ||
        state.rosterHoldingFilter === "cash" ||
        state.rosterHoldingFilter === "def_asset" ||
        state.rosterHoldingFilter === "switch_pending"
      ) {
        return false;
      }
      const q = (state.rosterSearch || "").trim().toLowerCase();
      if (q && !`buy & hold ${bKey} benchmark passive`.toLowerCase().includes(q)) return false;
      return true;
    };

    // Append TQQQ Buy & Hold Benchmark Row (Computed dynamically for active window)
    if (showBenchInMatrix("TQQQ")) {
      const isTChecked = Boolean(state.visibleBenchmarks.TQQQ);
      const bmT = computeWindowMetrics(state.raw.benchmarks.TQQQ.eq, state.raw.benchmarks.TQQQ.dd, null, sIdx, eIdx);
      const retSignT = bmT.total_return_pct >= 0 ? "+" : "";
      const retClsT = bmT.total_return_pct >= 0 ? "pos-val" : "neg-val";
      const cagrClsT = bmT.cagr_pct >= 0 ? "pos-val" : "neg-val";

      rowItems.push({
        html: `
          <tr class="kpi-row ${!isTChecked ? "is-unchecked" : ""}" data-benchmark="TQQQ">
            <td class="matrix-strat-cell">
              <div class="matrix-ident-wrap">
                <label class="matrix-chk-label" title="Toggle Buy &amp; Hold TQQQ benchmark on charts">
                  <input type="checkbox" class="matrix-bench-chk" data-bench-key="TQQQ" ${isTChecked ? "checked" : ""} />
                  <span class="strat-dot" style="background:#64748B"></span>
                </label>
                <div class="matrix-ident-main">
                  <div class="matrix-ident-header">
                    <span class="matrix-strat-title" style="color:var(--text-secondary)">Buy &amp; Hold TQQQ (3x Benchmark)</span>
                  </div>
                  <div class="matrix-tag-row">
                    <span class="roster-tag rtag-fam">Passive 3x Baseline</span>
                  </div>
                  <div class="matrix-obj-block">
                    <div class="matrix-obj-copy">Unhedged passive 100% TQQQ exposure across all volatility regimes.</div>
                  </div>
                </div>
              </div>
            </td>
            ${renderHoldingStateHtml({ isBenchmark: true, key: "TQQQ" }, curIdx)}
            <td class="num ${retClsT}">${retSignT}${bmT.total_return_pct.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%</td>
            <td class="num">${fmtDollar1k(bmT.final_1k)}</td>
            <td class="num ${cagrClsT}">${fmtPct(bmT.cagr_pct)}</td>
            <td class="num neg-val">${fmtPct(bmT.max_dd_pct)}</td>
            <td class="num" style="color:var(--text-muted)">100% (1 blk)</td>
            <td class="num" style="color:var(--text-muted)">—</td>
            <td class="num" style="color:var(--text-muted)">—</td>
            <td class="num">${bmT.sharpe.toFixed(2)}</td>
            <td class="num">${bmT.calmar.toFixed(2)}</td>
            ${renderExtendedMetricCells(bmT)}
            <td class="num">0<div class="sub-block-stat">0.0/yr</div></td>
            <td class="num">100/0/0%</td>
            <td class="num">${fmtPct(bmT.cagr_h1, 1)}<div class="sub-block-stat">${fmtPct(bmT.cagr_h2, 1)}</div></td>
            <td class="num" style="color:var(--text-muted)">Ref</td>
            <td class="num" style="color:var(--text-muted)">N/A</td>
            <td class="num" style="color:var(--text-muted)">Ref</td>
          </tr>
        `,
        sortVals: {
          label: "Buy & Hold TQQQ (3x Benchmark)",
          holding_state: "TQQQ",
          total_return: bmT.total_return_pct,
          final_1k: bmT.final_1k,
          cagr: bmT.cagr_pct,
          max_dd: bmT.max_dd_pct,
          win_rate: null,
          avg_gain: null,
          avg_loss: null,
          sharpe: bmT.sharpe,
          calmar: bmT.calmar,
          burke: bmT.burke,
          martin: bmT.martin,
          cagr_ex_top_n: bmT.cagr_ex_top_n,
          cagr_ex_best_year: bmT.cagr_ex_best_year,
          def_only_cagr: null,
          whipsaw_drag: 0.0,
          max_tuw: bmT.max_tuw_days,
          worst_year_ret: bmT.worst_year_ret_pct,
          switches: 0,
          pct_tqqq: 100.0,
          cagr_h2: bmT.cagr_h2,
          boot_p5: null,
          stab_ratio: null,
          crisis_alpha: null,
        },
      });
    }

    // Append QQQ Buy & Hold Benchmark Row (Computed dynamically for active window)
    if (showBenchInMatrix("QQQ")) {
      const isQChecked = Boolean(state.visibleBenchmarks.QQQ);
      const bmQ = computeWindowMetrics(state.raw.benchmarks.QQQ.eq, state.raw.benchmarks.QQQ.dd, null, sIdx, eIdx);
      const retSignQ = bmQ.total_return_pct >= 0 ? "+" : "";
      const retClsQ = bmQ.total_return_pct >= 0 ? "pos-val" : "neg-val";
      const cagrClsQ = bmQ.cagr_pct >= 0 ? "pos-val" : "neg-val";

      rowItems.push({
        html: `
          <tr class="kpi-row ${!isQChecked ? "is-unchecked" : ""}" data-benchmark="QQQ">
            <td class="matrix-strat-cell">
              <div class="matrix-ident-wrap">
                <label class="matrix-chk-label" title="Toggle Buy &amp; Hold QQQ benchmark on charts">
                  <input type="checkbox" class="matrix-bench-chk" data-bench-key="QQQ" ${isQChecked ? "checked" : ""} />
                  <span class="strat-dot" style="background:#38BDF8;border:1px dashed #38BDF8"></span>
                </label>
                <div class="matrix-ident-main">
                  <div class="matrix-ident-header">
                    <span class="matrix-strat-title" style="color:var(--text-secondary)">Buy &amp; Hold QQQ (1x Benchmark)</span>
                  </div>
                  <div class="matrix-tag-row">
                    <span class="roster-tag rtag-fam">Passive 1x Baseline</span>
                  </div>
                  <div class="matrix-obj-block">
                    <div class="matrix-obj-copy">Unleveraged passive 100% Nasdaq-100 index benchmark.</div>
                  </div>
                </div>
              </div>
            </td>
            ${renderHoldingStateHtml({ isBenchmark: true, key: "QQQ" }, curIdx)}
            <td class="num ${retClsQ}">${retSignQ}${bmQ.total_return_pct.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%</td>
            <td class="num">${fmtDollar1k(bmQ.final_1k)}</td>
            <td class="num ${cagrClsQ}">${fmtPct(bmQ.cagr_pct)}</td>
            <td class="num neg-val">${fmtPct(bmQ.max_dd_pct)}</td>
            <td class="num" style="color:var(--text-muted)">100% (1 blk)</td>
            <td class="num" style="color:var(--text-muted)">—</td>
            <td class="num" style="color:var(--text-muted)">—</td>
            <td class="num">${bmQ.sharpe.toFixed(2)}</td>
            <td class="num">${bmQ.calmar.toFixed(2)}</td>
            ${renderExtendedMetricCells(bmQ)}
            <td class="num">0<div class="sub-block-stat">0.0/yr</div></td>
            <td class="num" style="color:var(--text-muted)">100% QQQ</td>
            <td class="num">${fmtPct(bmQ.cagr_h1, 1)}<div class="sub-block-stat">${fmtPct(bmQ.cagr_h2, 1)}</div></td>
            <td class="num" style="color:var(--text-muted)">Ref</td>
            <td class="num" style="color:var(--text-muted)">N/A</td>
            <td class="num" style="color:var(--text-muted)">Ref</td>
          </tr>
        `,
        sortVals: {
          label: "Buy & Hold QQQ (1x Benchmark)",
          holding_state: "QQQ",
          total_return: bmQ.total_return_pct,
          final_1k: bmQ.final_1k,
          cagr: bmQ.cagr_pct,
          max_dd: bmQ.max_dd_pct,
          win_rate: null,
          avg_gain: null,
          avg_loss: null,
          sharpe: bmQ.sharpe,
          calmar: bmQ.calmar,
          burke: bmQ.burke,
          martin: bmQ.martin,
          cagr_ex_top_n: bmQ.cagr_ex_top_n,
          cagr_ex_best_year: bmQ.cagr_ex_best_year,
          def_only_cagr: null,
          whipsaw_drag: 0.0,
          max_tuw: bmQ.max_tuw_days,
          worst_year_ret: bmQ.worst_year_ret_pct,
          switches: 0,
          pct_tqqq: null,
          cagr_h2: bmQ.cagr_h2,
          boot_p5: null,
          stab_ratio: null,
          crisis_alpha: null,
        },
      });
    }

    if (state.kpiSort && state.kpiSort.col) {
      const col = state.kpiSort.col;
      const mult = state.kpiSort.dir === "asc" ? 1 : -1;
      rowItems.sort((a, b) => {
        const va = a.sortVals[col];
        const vb = b.sortVals[col];
        const aMissing = va === null || va === undefined || (typeof va === "number" && Number.isNaN(va));
        const bMissing = vb === null || vb === undefined || (typeof vb === "number" && Number.isNaN(vb));
        if (aMissing && bMissing) return 0;
        if (aMissing) return 1;
        if (bMissing) return -1;
        if (typeof va === "string" && typeof vb === "string") {
          return va.localeCompare(vb) * mult;
        }
        return (va - vb) * mult;
      });
    }

    updateKpiSortHeaderIndicators();

    if (rowItems.length === 0) {
      tbody.innerHTML = `
        <tr>
          <td colspan="25" class="loading-cell">
            No strategies match the current search or filter scope.
            <button type="button" class="roster-mini-btn" id="matrixEmptyResetBtn" style="margin-left:8px;">Reset Search &amp; Filters</button>
          </td>
        </tr>`;
      document.getElementById("matrixEmptyResetBtn")?.addEventListener("click", resetRosterFilters);
    } else {
      tbody.innerHTML = rowItems.map((r) => r.html).join("");
    }

    tbody.querySelectorAll(".matrix-strat-chk").forEach((chk) => {
      chk.addEventListener("click", (e) => e.stopPropagation());
      chk.addEventListener("change", (e) => {
        e.stopPropagation();
        const key = e.target.getAttribute("data-strat-key");
        toggleStrategyVisibility(key, Boolean(e.target.checked));
      });
    });

    tbody.querySelectorAll(".matrix-bench-chk").forEach((chk) => {
      chk.addEventListener("click", (e) => e.stopPropagation());
      chk.addEventListener("change", (e) => {
        e.stopPropagation();
        const bKey = e.target.getAttribute("data-bench-key");
        state.visibleBenchmarks[bKey] = Boolean(e.target.checked);
        if (state.visibleStratKeys && state.visibleStratKeys.size === 0 && state.visibleBenchmarks.TQQQ && !state.visibleBenchmarks.QQQ) {
          state.rosterPreset = "tqqq_only";
        } else if (state.rosterPreset === "tqqq_only") {
          state.rosterPreset = "custom";
        }
        saveRosterPrefs();
        refreshDashboardViews();
      });
    });

    tbody.querySelectorAll(".matrix-focus-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const key = btn.getAttribute("data-focus-key");
        const allBase = state.raw ? state.raw.strategies : [];
        if (!state.visibleStratKeys) {
          state.visibleStratKeys = new Set(allBase.map((s) => s.key));
        }
        if (key !== "2state_custom") {
          state.visibleStratKeys.add(key);
          state.rosterPreset = state.visibleStratKeys.size === allBase.length ? "all" : "custom";
          saveRosterPrefs();
        }
        state.inspectKey = key;
        setFocusStrategy(key);
      });
    });

    tbody.querySelectorAll("tr[data-strat-key]").forEach((tr) => {
      tr.addEventListener("click", (e) => {
        if (e.target.closest("input, button, label, .clickable-sleeve-pill")) return;
        const key = tr.getAttribute("data-strat-key");
        state.inspectKey = key;
        const isChecked = key === "2state_custom" || !state.visibleStratKeys || state.visibleStratKeys.has(key);
        if (isChecked) {
          setFocusStrategy(key);
        } else {
          renderKpiMatrix();
        }
      });
    });

    renderKpiBlockSummary(state.inspectKey || state.focusKey);
  }

  function renderKpiBlockSummary(stratKey) {
    const el = document.getElementById("kpiBlockSummaryStrip");
    if (!el || !state.raw) return;
    const s = getAnyStrategyByKey(stratKey || state.focusKey);
    if (!s) {
      el.innerHTML = `<div style="padding:6px 12px;font-size:11.5px;color:var(--text-muted);">Buy &amp; Hold baseline mode active — check any strategy row above to plot it on the charts.</div>`;
      return;
    }
    const sIdx = state.startIdx !== null && state.startIdx !== undefined ? state.startIdx : 0;
    const eIdx = state.endIdx !== null && state.endIdx !== undefined ? state.endIdx : state.raw.dates.length - 1;
    const sBlocks = (s.blocks || []).filter((b) => !(b.end_idx < sIdx || b.start_idx > eIdx));
    const allStats = computeBlockStats(sBlocks);
    const tStats = computeBlockStats(sBlocks.filter((b) => b.regime === "TQQQ"));
    const dStats = computeBlockStats(sBlocks.filter((b) => b.regime === "DEF"));
    const qStats = computeBlockStats(sBlocks.filter((b) => b.regime === "QLD"));
    const splitStats = computeBlockStats(sBlocks.filter((b) => b.regime === "SPLIT"));

    const d0 = state.raw.dates[sIdx] || "";
    const d1 = state.raw.dates[eIdx] || "";

    function renderSummaryCard(title, pillHtml, stats) {
      if (!stats || stats.count === 0) return "";
      const winCls = stats.winRate >= 50 ? "pos-val" : "warn-val";
      return `
        <div class="kpi-summary-card">
          <div class="kpi-summary-card-hdr">
            <span class="block-type-pill">${pillHtml}</span>
            <span class="block-count-badge">${stats.count} blocks (${stats.wins}W / ${stats.losses}L)</span>
          </div>
          <div class="kpi-summary-triad">
            <div class="kpi-triad-col">
              <span class="kpi-triad-label">Win Rate</span>
              <span class="kpi-triad-val ${winCls}">${stats.winRate.toFixed(1)}%</span>
            </div>
            <div class="kpi-triad-col">
              <span class="kpi-triad-label">Average Gain</span>
              <span class="kpi-triad-val gain-val">+${stats.avgWin.toFixed(2)}%</span>
            </div>
            <div class="kpi-triad-col">
              <span class="kpi-triad-label">Average Loss</span>
              <span class="kpi-triad-val loss-val">${stats.avgLoss.toFixed(2)}%</span>
            </div>
          </div>
        </div>
      `;
    }

    const tCard = renderSummaryCard(
      "TQQQ 3x Risk-On",
      '<span class="ribbon-live-pill pill-tqqq">TQQQ (3x Risk-On)</span>',
      tStats
    );
    const dCard = renderSummaryCard(
      "DEF Defensive Sleeve",
      '<span class="ribbon-live-pill pill-def">DEF Sleeve</span>',
      dStats
    );
    const qCard = qStats.count > 0 ? renderSummaryCard(
      "QLD 2x Buffer",
      '<span class="ribbon-live-pill pill-qld">QLD (2x Buffer)</span>',
      qStats
    ) : "";
    const splitCard = splitStats.count > 0 ? renderSummaryCard(
      "SPLIT 50/50 Hybrid",
      '<span class="ribbon-live-pill pill-split">50/50 SPLIT</span>',
      splitStats
    ) : "";
    const aCard = renderSummaryCard(
      "All Regime Blocks Combined",
      '<span class="ribbon-live-pill" style="color:#A78BFA;background:#A78BFA18;border:1px solid #A78BFA45">ALL BLOCKS</span>',
      allStats
    );

    el.innerHTML = `
      <div class="kpi-block-summary-header">
        <div class="kpi-block-summary-title">
          <span class="strat-dot" style="background:${s.color}"></span>
          <span>Regime Block Performance: <strong>${s.label}</strong></span>
          <span style="color:var(--text-muted);font-weight:normal;font-size:11px;">(${d0} → ${d1})</span>
        </div>
        <div style="font-size:11px;color:var(--text-muted);">
          Payoff Ratio: <strong style="color:var(--text-primary)">${allStats.payoff.toFixed(2)}x</strong> · Net Avg / Block: <strong class="${allStats.netAvg >= 0 ? 'pos-val' : 'neg-val'}">${allStats.netAvg >= 0 ? '+' : ''}${allStats.netAvg.toFixed(2)}%</strong>
        </div>
      </div>
      <div class="kpi-block-summary-grid">
        ${tCard}
        ${splitCard}
        ${dCard}
        ${qCard}
        ${aCard}
      </div>
    `;
  }

  function setFocusStrategy(key) {
    state.focusKey = key;
    state.ledgerStratKey = key;
    const ledgerSel = document.getElementById("ledgerStratSelect");
    if (ledgerSel) ledgerSel.value = key;
    const badge = document.getElementById("focusStrategyBadge");
    const foc = getStrategyByKey(key);
    if (badge && foc) {
      badge.textContent = `Focus Switch Markers: ${foc.label}`;
    }
    renderStrategyRoster();
    renderKpiMatrix();
    renderRibbonLabels();
    renderCursorBlockTable();
    drawRibbons();
    drawMainChart();
    renderLedger();
  }

  function renderCursorBlockTable() {
    const tbody = document.getElementById("cursorBlockTableBody");
    const dateChip = document.getElementById("cursorBlockDateChip");
    if (!tbody || !state.raw) return;

    const idx = getActiveCursorIdx();
    const dStr = state.raw.dates[idx] || state.raw.dates[state.endIdx];
    const isPinned = state.pinnedIdx !== null && state.hoverIdx === null;
    if (dateChip) {
      const synthCutoff = state.raw.synthetic_cutoff_date || "2010-02-11";
      const isSynth = dStr < synthCutoff;
      const eraTag = isSynth ? " [Synthetic Model]" : " [Actual TQQQ]";
      dateChip.textContent = isPinned
        ? `Pinned Session: ${dStr}${eraTag} (Click ribbon to unpin)`
        : `Active Session: ${dStr}${eraTag} · Hover or click ribbon to lock`;
    }

    const strats = getActiveStrategies();
    if (strats.length === 0) {
      tbody.innerHTML = `<tr><td colspan="7" class="loading-cell">No active strategy selected (Buy &amp; Hold TQQQ baseline only)</td></tr>`;
      return;
    }
    tbody.innerHTML = strats
      .map((s) => {
        const blk =
          s.blocks.find((b) => idx >= b.start_idx && idx <= b.end_idx) ||
          s.blocks[s.blocks.length - 1];
        const dayPos = Math.max(1, idx - blk.start_idx + 1);
        const isFoc = s.key === state.focusKey;
        return `
          <tr class="${isFoc ? "active-block-row" : ""}" data-cstrat="${s.key}" data-cbstart="${blk.start_idx}" data-cbend="${blk.end_idx}" title="Click to focus ${s.short_label} and highlight this block (${blk.start_date} → ${blk.end_date})">
            <td>
              <span class="strat-cell-inner">
                <span class="strat-dot" style="background:${s.color}"></span>
                <span>${s.short_label}</span>
              </span>
            </td>
            <td>${getPillMarkup(blk.regime, blk.asset)}</td>
            <td class="cursor-why-cell" title="${blk.trigger_reason}">${blk.trigger_reason}</td>
            <td>${blk.start_date} → ${blk.end_date}</td>
            <td class="num">${blk.days}d <span style="color:var(--text-muted)">(Day ${dayPos}/${blk.days})</span></td>
            <td class="num ${blk.return_pct >= 0 ? "pos-val" : "neg-val"}"><strong>${fmtPct(blk.return_pct, 2, true)}</strong></td>
            <td class="num ${blk.alpha_vs_tqqq_pct >= 0 ? "pos-val" : "neg-val"}">${fmtPct(blk.alpha_vs_tqqq_pct, 2, true)}</td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll("tr[data-cstrat]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const key = tr.getAttribute("data-cstrat");
        const b0 = Number(tr.getAttribute("data-cbstart"));
        const b1 = Number(tr.getAttribute("data-cbend"));
        state.highlightedWindow = [b0, b1];
        setFocusStrategy(key);
      });
    });
  }

  function renderRibbonLabels() {
    const container = document.getElementById("ribbonLabels");
    if (!container || !state.raw) return;
    const strats = getActiveStrategies();
    if (strats.length === 0) {
      container.innerHTML = `<div class="ribbon-label-row" style="color:var(--text-muted);font-style:italic">No active strategy ribbons</div>`;
      return;
    }
    const idx = getActiveCursorIdx();
    container.innerHTML = strats
      .map((s) => {
        const reg = s.regimes[idx] || "TQQQ";
        const ast = s.assets[idx] || "TQQQ";
        const isFoc = s.key === state.focusKey;
        return `
          <div class="ribbon-label-row ${isFoc ? "active-focus" : ""}" data-rkey="${s.key}">
            <span class="strat-cell-inner">
              <span class="strat-dot" style="background:${s.color}"></span>
              <span>${s.short_label}</span>
            </span>
            ${getPillMarkup(reg, ast, { compact: true })}
          </div>
        `;
      })
      .join("");

    container.querySelectorAll(".ribbon-label-row").forEach((el) => {
      el.addEventListener("click", () => setFocusStrategy(el.getAttribute("data-rkey")));
    });
  }

  function drawRibbons() {
    const canvas = document.getElementById("ribbonCanvas");
    const box = document.getElementById("ribbonCanvasBox");
    if (!canvas || !box || !state.raw) return;
    const strats = getActiveStrategies();
    const rowH = 24;
    const totalH = Math.max(24, strats.length * rowH);
    const cssW = box.clientWidth || 900;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(cssW * dpr);
    canvas.height = Math.floor(totalH * dpr);
    canvas.style.height = `${totalH}px`;

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, totalH);
    if (strats.length === 0) {
      ctx.fillStyle = "#64748B";
      ctx.font = "11px 'IBM Plex Sans', sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("Buy & Hold Baseline Mode — select a strategy above to view regime ribbons", cssW / 2, totalH / 2);
      return;
    }

    const sIdx = state.startIdx;
    const eIdx = state.endIdx;
    const count = Math.max(1, eIdx - sIdx + 1);
    const padL = 8;
    const padR = 56;
    const plotW = Math.max(10, cssW - padL - padR);

    const xOf = (i) => padL + ((i - sIdx) / Math.max(1, count - 1)) * plotW;

    // Synthetic vs Actual Data Background Delineation
    const synthCutoff = state.raw.synthetic_cutoff_date || "2010-02-11";
    let synthEndIdx = state.raw.dates.findIndex((d) => d >= synthCutoff);
    synthEndIdx = synthEndIdx >= 0 ? synthEndIdx - 1 : state.raw.dates.length - 1;

    if (synthEndIdx >= sIdx) {
      const xSynthStart = xOf(sIdx);
      const xSynthEnd = eIdx <= synthEndIdx ? (cssW - padR) : xOf(synthEndIdx);
      ctx.save();
      // Shaded indigo-tinted background for synthetic model sessions
      ctx.fillStyle = "rgba(99, 102, 241, 0.14)";
      ctx.fillRect(xSynthStart, 0, Math.max(1, xSynthEnd - xSynthStart), totalH);

      // Vertical demarcation line
      if (synthEndIdx >= sIdx && synthEndIdx <= eIdx) {
        const divX = xOf(synthEndIdx);
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "rgba(129, 140, 248, 0.85)";
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(divX + 0.5, 0);
        ctx.lineTo(divX + 0.5, totalH);
        ctx.stroke();
      }
      ctx.restore();
    }

    strats.forEach((s, r) => {
      const y0 = r * rowH;
      const barY = y0 + 3.5;
      const barH = rowH - 7;

      // Draw contiguous spans in [sIdx..eIdx]
      let spanStart = sIdx;
      let defBlockSeq = 0;
      for (let i = sIdx + 1; i <= eIdx + 1; i++) {
        const isEnd = i > eIdx;
        const regChange = !isEnd && s.regimes[i] !== s.regimes[spanStart];
        const astChange = !isEnd && (s.regimes[spanStart] === "DEF" || s.regimes[spanStart] === "SPLIT" || s.regimes[spanStart] === "QLD") && s.assets && s.assets[i] !== s.assets[spanStart];

        if (isEnd || regChange || astChange) {
          const x1 = xOf(spanStart);
          const x2 = i <= eIdx ? xOf(i) : xOf(eIdx);
          const blockW = Math.max(1.2, x2 - x1);
          const reg = s.regimes[spanStart];
          const ast = (s.assets && s.assets[spanStart]) || "DEF";

          let fillColor = STATE_COLORS[reg] || "#10B981";
          let defSpec = null;
          const legs = parseHoldingConstituents(ast, reg);

          if (reg === "DEF") {
            defSpec = getDefSpec(ast);
            fillColor = (defBlockSeq % 2 === 0) ? defSpec.base : defSpec.alt;
            defBlockSeq++;
          }

          if (reg === "SPLIT" && legs.length >= 2) {
            const legColor = (tk) => {
              if (["TQQQ", "UPRO", "EFA", "EEM", "EWJ"].includes(tk)) return STATE_COLORS.TQQQ;
              if (["QLD", "SSO"].includes(tk)) return STATE_COLORS.QLD;
              return getDefSpec(tk).base;
            };
            ctx.globalAlpha = s.key === state.focusKey ? 0.90 : 0.62;
            let curY = barY;
            legs.forEach((l, li) => {
              const segH = li === legs.length - 1 ? Math.max(0.5, (barY + barH) - curY) : barH * l.weight;
              ctx.fillStyle = legColor(l.asset);
              ctx.fillRect(x1, curY, blockW, segH);
              curY += segH;
            });
          } else {
            ctx.fillStyle = fillColor;
            ctx.globalAlpha = s.key === state.focusKey ? 0.90 : 0.60;
            ctx.fillRect(x1, barY, blockW, barH);
          }

          // If DEF block, draw subtle top & bottom accent borders to define depth
          if (reg === "DEF" && defSpec && blockW >= 4) {
            ctx.fillStyle = defSpec.border;
            ctx.globalAlpha = (s.key === state.focusKey ? 0.60 : 0.35);
            ctx.fillRect(x1, barY, blockW, 1);
            ctx.fillRect(x1, barY + barH - 1, blockW, 1);
          }

          // Draw crisp boundary divider at start of span
          if (spanStart > sIdx) {
            ctx.globalAlpha = 1.0;
            // 1.8px notch divider
            ctx.fillStyle = "#0B0D10";
            ctx.fillRect(x1 - 1, barY, 1.8, barH);

            // Highlight tick at start of DEF blocks
            if (reg === "DEF") {
              ctx.fillStyle = "rgba(255, 255, 255, 0.75)";
              ctx.fillRect(x1 + 0.2, barY, 0.9, barH);
            }
          }

          // If DEF block is wide enough, render asset ticker / % badge text inside
          if (reg === "DEF" && blockW >= 20 && defSpec) {
            const fontSz = blockW >= 34 ? 10 : 9;
            ctx.font = `700 ${fontSz}px 'IBM Plex Mono', monospace`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillStyle = defSpec.text;
            ctx.globalAlpha = s.key === state.focusKey ? 0.95 : 0.85;
            const textX = x1 + blockW / 2;
            const textY = barY + barH / 2;
            let barLbl = ast;
            if (legs.length > 1) {
              if (blockW >= 120) {
                barLbl = legs.map((l) => `${l.pct}%${l.asset}`).join("+");
              } else if (blockW >= 62) {
                barLbl = legs.slice(0, 2).map((l) => `${l.pct}%${l.asset}`).join("+");
              } else {
                barLbl = `${legs[0].pct}%${legs[0].asset}+`;
              }
            }
            ctx.fillText(barLbl, textX, textY);
          }

          spanStart = i;
        }
      }
      ctx.globalAlpha = 1.0;

      // Right-axis gutter switch count label (aligns with chart y-axis gutter)
      ctx.fillStyle = "#8E99AB";
      ctx.font = "11px 'IBM Plex Mono', monospace";
      ctx.textAlign = "right";
      ctx.fillText(`${s.metrics.n_transitions}sw`, cssW - 4, y0 + 16);

      // Bottom row hairline
      ctx.strokeStyle = "#1E2530";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, y0 + rowH - 0.5);
      ctx.lineTo(cssW, y0 + rowH - 0.5);
      ctx.stroke();
    });

    // Right plot boundary hairline (aligned with mainChartCanvas)
    ctx.strokeStyle = "#1E2530";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cssW - padR + 0.5, 0);
    ctx.lineTo(cssW - padR + 0.5, totalH);
    ctx.stroke();

    // Dotted Yearly Dividers and Fainter Monthly Gridlines across ribbons
    if (state.showDateGrid && state.raw && state.raw.dates) {
      const pxPerSession = plotW / Math.max(1, count - 1);
      const pxPerMonth = pxPerSession * 21;
      const showMonths = pxPerMonth >= 12;

      ctx.save();
      for (let i = sIdx + 1; i <= eIdx; i++) {
        const prevDate = state.raw.dates[i - 1];
        const currDate = state.raw.dates[i];
        if (!prevDate || !currDate) continue;
        const isYearBoundary = currDate.slice(0, 4) !== prevDate.slice(0, 4);
        const isMonthBoundary = currDate.slice(0, 7) !== prevDate.slice(0, 7);

        if (isYearBoundary) {
          const x = Math.round(xOf(i));
          if (x >= padL && x <= cssW - padR) {
            ctx.setLineDash([2, 2]);
            ctx.strokeStyle = "rgba(148, 163, 184, 0.40)";
            ctx.lineWidth = 1.0;
            ctx.beginPath();
            ctx.moveTo(x + 0.5, 0);
            ctx.lineTo(x + 0.5, totalH);
            ctx.stroke();
          }
        } else if (isMonthBoundary && showMonths) {
          const x = Math.round(xOf(i));
          if (x >= padL && x <= cssW - padR) {
            ctx.setLineDash([]);
            ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
            ctx.lineWidth = 0.8;
            ctx.beginPath();
            ctx.moveTo(x + 0.5, 0);
            ctx.lineTo(x + 0.5, totalH);
            ctx.stroke();
          }
        }
      }
      ctx.restore();
    }

    // Highlighted divergence/ledger window overlay
    if (state.highlightedWindow) {
      const [hw0, hw1] = state.highlightedWindow;
      const c0 = Math.max(sIdx, hw0);
      const c1 = Math.min(eIdx, hw1);
      if (c1 >= c0) {
        const hx0 = xOf(c0);
        const hx1 = xOf(c1);
        ctx.fillStyle = "rgba(255, 255, 255, 0.12)";
        ctx.fillRect(hx0, 0, Math.max(3, hx1 - hx0), totalH);
        ctx.strokeStyle = "#F8FAFC";
        ctx.lineWidth = 1;
        ctx.strokeRect(hx0, 0.5, Math.max(3, hx1 - hx0), totalH - 1);
      }
    }

    // Active drag-to-zoom selection brush on ribbon
    if (state.dragStartIdx !== null && state.dragCurrentIdx !== null && state.dragStartIdx !== state.dragCurrentIdx) {
      const d0 = Math.max(sIdx, Math.min(state.dragStartIdx, state.dragCurrentIdx));
      const d1 = Math.min(eIdx, Math.max(state.dragStartIdx, state.dragCurrentIdx));
      const bx0 = xOf(d0);
      const bx1 = xOf(d1);
      ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
      ctx.fillRect(bx0, 0, Math.max(2, bx1 - bx0), totalH);
      ctx.strokeStyle = "#38BDF8";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(bx0, 0.5, Math.max(2, bx1 - bx0), totalH - 1);
    }

    // Crosshair vertical line
    const cIdx = state.hoverIdx !== null ? state.hoverIdx : state.pinnedIdx;
    if (cIdx !== null && cIdx >= sIdx && cIdx <= eIdx) {
      const cx = xOf(cIdx);
      ctx.strokeStyle = "#E6EDF3";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, 0);
      ctx.lineTo(cx, totalH);
      ctx.stroke();
    }
  }

  function drawMainChart() {
    const canvas = document.getElementById("mainChartCanvas");
    const box = document.getElementById("chartCanvasBox");
    if (!canvas || !box || !state.raw) return;

    const cssW = box.clientWidth || 900;
    const cssH = box.clientHeight || 400;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(cssW * dpr);
    canvas.height = Math.floor(cssH * dpr);
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const sIdx = state.startIdx;
    const eIdx = state.endIdx;
    const count = Math.max(1, eIdx - sIdx + 1);
    const padL = 8;
    const padR = 56;
    const plotW = Math.max(10, cssW - padL - padR);
    const splitY = Math.floor(cssH * 0.64);
    const eqTop = 12;
    const eqBot = splitY - 10;
    const eqH = Math.max(20, eqBot - eqTop);
    const ddTop = splitY + 10;
    const ddBot = cssH - 20;
    const ddH = Math.max(20, ddBot - ddTop);

    const xOf = (i) => padL + ((i - sIdx) / Math.max(1, count - 1)) * plotW;

    // Synthetic vs Actual Data Background Delineation
    const synthCutoff = state.raw.synthetic_cutoff_date || "2010-02-11";
    let synthEndIdx = state.raw.dates.findIndex((d) => d >= synthCutoff);
    synthEndIdx = synthEndIdx >= 0 ? synthEndIdx - 1 : state.raw.dates.length - 1;

    if (synthEndIdx >= sIdx) {
      const xSynthStart = xOf(sIdx);
      const xSynthEnd = eIdx <= synthEndIdx ? (cssW - padR) : xOf(synthEndIdx);
      ctx.save();
      // Shaded indigo-tinted background for synthetic model sessions
      ctx.fillStyle = "rgba(99, 102, 241, 0.085)";
      ctx.fillRect(xSynthStart, 0, Math.max(1, xSynthEnd - xSynthStart), cssH);

      // Vertical demarcation line
      if (synthEndIdx >= sIdx && synthEndIdx <= eIdx) {
        const divX = xOf(synthEndIdx);
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(129, 140, 248, 0.85)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(divX + 0.5, 0);
        ctx.lineTo(divX + 0.5, cssH);
        ctx.stroke();

        // Right side: Actual Data Label
        if (divX < cssW - padR - 130) {
          ctx.fillStyle = "#10B981";
          ctx.font = "bold 10px 'IBM Plex Mono', monospace";
          ctx.textAlign = "left";
          ctx.fillText("ACTUAL TQQQ DATA (2010 -> Present)", divX + 6, eqTop + 14);
        }
      }

      // Left side: Synthetic Model Label
      if (xSynthEnd - xSynthStart > 90) {
        ctx.fillStyle = "#A5B4FC";
        ctx.font = "bold 10px 'IBM Plex Mono', monospace";
        ctx.textAlign = "left";
        ctx.fillText("SYNTHETIC 3x MODEL (1999 -> 2010)", xSynthStart + 6, eqTop + 14);
      }
      ctx.restore();
    }

    const strats = getActiveStrategies();
    const tqqqBench = (state.visibleBenchmarks.TQQQ && state.raw.benchmarks) ? state.raw.benchmarks.TQQQ : null;
    const qqqBench = (state.visibleBenchmarks.QQQ && state.raw.benchmarks) ? state.raw.benchmarks.QQQ : null;
    const allSeries = [...strats];
    if (tqqqBench) allSeries.push(tqqqBench);
    if (qqqBench) allSeries.push(qqqBench);

    // Normalize starting equity to exactly $1,000 at sIdx for clean live subperiod comparison
    let minVal = Infinity;
    let maxVal = -Infinity;
    let minDD = -35.0;

    allSeries.forEach((s) => {
      const base = s.eq[sIdx] || 1.0;
      for (let i = sIdx; i <= eIdx; i++) {
        const dollarVal = 1000.0 * (s.eq[i] / base);
        const v = state.scaleMode === "log" ? Math.log10(Math.max(1.0, dollarVal)) : dollarVal;
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }
    });
    const ddSources = strats.length > 0 ? strats : allSeries;
    ddSources.forEach((s) => {
      for (let i = sIdx; i <= eIdx; i++) {
        if (s.dd && s.dd[i] < minDD) minDD = s.dd[i];
      }
    });
    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
      minVal = state.scaleMode === "log" ? 2.5 : 500;
      maxVal = state.scaleMode === "log" ? 4.0 : 2500;
    }
    if (maxVal <= minVal) maxVal = minVal + 1;

    const yOfEq = (dollarVal) => {
      const v = state.scaleMode === "log" ? Math.log10(Math.max(1.0, dollarVal)) : dollarVal;
      return eqBot - ((v - minVal) / (maxVal - minVal)) * eqH;
    };
    const yOfDD = (dd) => ddTop + (Math.abs(dd) / Math.abs(minDD)) * ddH;

    // Horizontal grid lines + right-axis labels (Equity starting at $1,000)
    ctx.strokeStyle = "#1E2530";
    ctx.fillStyle = "#8E99AB";
    ctx.font = "11px 'IBM Plex Mono', monospace";
    ctx.textAlign = "right";
    for (let g = 0; g <= 4; g++) {
      const frac = g / 4;
      const gy = eqBot - frac * eqH;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(cssW - padR, gy);
      ctx.stroke();
      const rawV = minVal + frac * (maxVal - minVal);
      const dollar = state.scaleMode === "log" ? Math.pow(10, rawV) : rawV;
      ctx.fillText(fmtDollar1k(dollar), cssW - 4, gy + 3);
    }

    // Divider between Equity & Drawdown + Right plot boundary hairline
    ctx.strokeStyle = "#2E3846";
    ctx.beginPath();
    ctx.moveTo(0, splitY + 0.5);
    ctx.lineTo(cssW, splitY + 0.5);
    ctx.stroke();

    ctx.strokeStyle = "#1E2530";
    ctx.beginPath();
    ctx.moveTo(cssW - padR + 0.5, 0);
    ctx.lineTo(cssW - padR + 0.5, cssH);
    ctx.stroke();

    // Dotted Yearly Dividers and Fainter Monthly Gridlines across main chart
    if (state.showDateGrid && state.raw && state.raw.dates) {
      const pxPerSession = plotW / Math.max(1, count - 1);
      const pxPerMonth = pxPerSession * 21;
      const showMonths = pxPerMonth >= 12;

      ctx.save();
      for (let i = sIdx + 1; i <= eIdx; i++) {
        const prevDate = state.raw.dates[i - 1];
        const currDate = state.raw.dates[i];
        if (!prevDate || !currDate) continue;
        const isYearBoundary = currDate.slice(0, 4) !== prevDate.slice(0, 4);
        const isMonthBoundary = currDate.slice(0, 7) !== prevDate.slice(0, 7);

        if (isYearBoundary) {
          const x = Math.round(xOf(i));
          if (x >= padL && x <= cssW - padR) {
            ctx.setLineDash([3, 3]);
            ctx.strokeStyle = "rgba(148, 163, 184, 0.38)";
            ctx.lineWidth = 1.1;
            ctx.beginPath();
            ctx.moveTo(x + 0.5, 0);
            ctx.lineTo(x + 0.5, cssH - 18);
            ctx.stroke();
          }
        } else if (isMonthBoundary && showMonths) {
          const x = Math.round(xOf(i));
          if (x >= padL && x <= cssW - padR) {
            ctx.setLineDash([]);
            ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
            ctx.lineWidth = 0.8;
            ctx.beginPath();
            ctx.moveTo(x + 0.5, 0);
            ctx.lineTo(x + 0.5, cssH - 18);
            ctx.stroke();
          }
        }
      }
      ctx.restore();
    }

    // Drawdown -30.40% reference line (3-State Baseline MaxDD)
    const ref30Y = yOfDD(-30.4);
    if (ref30Y >= ddTop && ref30Y <= ddBot) {
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = "rgba(244, 63, 94, 0.45)";
      ctx.beginPath();
      ctx.moveTo(padL, ref30Y);
      ctx.lineTo(cssW - padR, ref30Y);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#F43F5E";
      ctx.fillText("-30.4%", cssW - 4, ref30Y + 3);
    }

    // Highlighted window band
    if (state.highlightedWindow) {
      const [hw0, hw1] = state.highlightedWindow;
      const c0 = Math.max(sIdx, hw0);
      const c1 = Math.min(eIdx, hw1);
      if (c1 >= c0) {
        const hx0 = xOf(c0);
        const hx1 = xOf(c1);
        ctx.fillStyle = "rgba(56, 189, 248, 0.09)";
        ctx.fillRect(hx0, 0, Math.max(3, hx1 - hx0), cssH);
      }
    }

    // Draw QQQ unlevered benchmark dotted curve first
    if (qqqBench) {
      const baseQ = qqqBench.eq[sIdx] || 1.0;
      ctx.save();
      ctx.setLineDash([2, 2]);
      ctx.strokeStyle = "#38BDF8";
      ctx.lineWidth = 1.1;
      ctx.globalAlpha = 0.75;
      ctx.beginPath();
      for (let i = sIdx; i <= eIdx; i++) {
        const x = xOf(i);
        const y = yOfEq(1000.0 * (qqqBench.eq[i] / baseQ));
        if (i === sIdx) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      if (qqqBench.dd && strats.length === 0) {
        ctx.beginPath();
        for (let i = sIdx; i <= eIdx; i++) {
          const x = xOf(i);
          const y = yOfDD(qqqBench.dd[i]);
          if (i === sIdx) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    // Draw TQQQ benchmark dashed curve
    if (tqqqBench) {
      const baseT = tqqqBench.eq[sIdx] || 1.0;
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = "#64748B";
      ctx.lineWidth = strats.length === 0 ? 1.5 : 1.15;
      ctx.globalAlpha = strats.length === 0 ? 0.92 : 0.75;
      ctx.beginPath();
      for (let i = sIdx; i <= eIdx; i++) {
        const x = xOf(i);
        const y = yOfEq(1000.0 * (tqqqBench.eq[i] / baseT));
        if (i === sIdx) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      if (tqqqBench.dd && strats.length === 0) {
        ctx.beginPath();
        for (let i = sIdx; i <= eIdx; i++) {
          const x = xOf(i);
          const y = yOfDD(tqqqBench.dd[i]);
          if (i === sIdx) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    // Draw Strategy Equity & Drawdown Curves (non-focused first, focused on top)
    const ordered = [...strats].sort((a, b) => (a.key === state.focusKey ? 1 : b.key === state.focusKey ? -1 : 0));
    ordered.forEach((s) => {
      const isFoc = s.key === state.focusKey;
      const base = s.eq[sIdx] || 1.0;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = isFoc ? 2.1 : 1.15;
      ctx.globalAlpha = isFoc ? 1.0 : 0.65;

      // Equity path
      ctx.beginPath();
      for (let i = sIdx; i <= eIdx; i++) {
        const x = xOf(i);
        const y = yOfEq(1000.0 * (s.eq[i] / base));
        if (i === sIdx) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Drawdown path
      ctx.beginPath();
      for (let i = sIdx; i <= eIdx; i++) {
        const x = xOf(i);
        const y = yOfDD(s.dd[i]);
        if (i === sIdx) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.globalAlpha = 1.0;
    });

    // Draw Pinned State-Switch Markers on Focus Strategy Curve
    const foc = getStrategyByKey(state.focusKey);
    if (foc && state.showSwitchMarkers) {
      const base = foc.eq[sIdx] || 1.0;
      foc.switches.forEach((sw) => {
        if (sw.idx < sIdx || sw.idx > eIdx) return;
        const sx = xOf(sw.idx);
        const sy = yOfEq(1000.0 * (foc.eq[sw.idx] / base));

        let markerColor = STATE_COLORS[sw.to_regime] || "#38BDF8";
        if (sw.to_regime === "DEF") {
          const spec = getDefSpec(sw.to_asset);
          markerColor = spec.base;
        }

        ctx.save();
        ctx.translate(sx, sy);
        if (sw.is_regime_switch) {
          // Major regime change: diamond
          ctx.rotate(Math.PI / 4);
          ctx.fillStyle = markerColor;
          ctx.strokeStyle = "#0B0D10";
          ctx.lineWidth = 1.2;
          ctx.fillRect(-3.2, -3.2, 6.4, 6.4);
          ctx.strokeRect(-3.2, -3.2, 6.4, 6.4);
        } else {
          // Within-DEF sleeve rotation: crisp circle with white center dot
          ctx.fillStyle = markerColor;
          ctx.strokeStyle = "#0B0D10";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.arc(0, 0, 3.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = "#FFFFFF";
          ctx.beginPath();
          ctx.arc(0, 0, 1.0, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      });
    }

    // Adaptive X-axis date ticks along bottom
    ctx.fillStyle = "#8E99AB";
    ctx.textAlign = "center";
    if (count <= 45) {
      const step = Math.max(1, Math.floor(count / 6));
      for (let i = sIdx; i <= eIdx; i += step) {
        const x = xOf(i);
        if (x > 36 && x < cssW - padR - 24) {
          ctx.fillText(state.raw.dates[i].slice(5), x, cssH - 5);
        }
      }
    } else if (count <= 420) {
      let lastMonth = "";
      let lastX = -999;
      for (let i = sIdx; i <= eIdx; i++) {
        const ym = state.raw.dates[i].slice(0, 7);
        if (ym !== lastMonth) {
          lastMonth = ym;
          const x = xOf(i);
          if (x - lastX >= 68 && x > 32 && x < cssW - padR - 24) {
            ctx.fillText(ym, x, cssH - 5);
            lastX = x;
          }
        }
      }
    } else {
      let lastYear = "";
      let lastX = -999;
      for (let i = sIdx; i <= eIdx; i++) {
        const yr = state.raw.dates[i].slice(0, 4);
        if (yr !== lastYear) {
          lastYear = yr;
          const x = xOf(i);
          if (x - lastX >= 36 && x > 28 && x < cssW - padR - 20) {
            ctx.fillText(yr, x, cssH - 5);
            lastX = x;
          }
        }
      }
    }

    // Active drag-to-zoom selection brush on main chart
    if (state.dragStartIdx !== null && state.dragCurrentIdx !== null && state.dragStartIdx !== state.dragCurrentIdx) {
      const d0 = Math.max(sIdx, Math.min(state.dragStartIdx, state.dragCurrentIdx));
      const d1 = Math.min(eIdx, Math.max(state.dragStartIdx, state.dragCurrentIdx));
      const bx0 = xOf(d0);
      const bx1 = xOf(d1);
      ctx.fillStyle = "rgba(56, 189, 248, 0.16)";
      ctx.fillRect(bx0, 0, Math.max(2, bx1 - bx0), cssH);
      ctx.strokeStyle = "#38BDF8";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(bx0, 0.5, Math.max(2, bx1 - bx0), cssH - 1);
    }

    // Crosshair on main chart
    const cIdx = state.hoverIdx !== null ? state.hoverIdx : state.pinnedIdx;
    if (cIdx !== null && cIdx >= sIdx && cIdx <= eIdx) {
      const cx = xOf(cIdx);
      ctx.strokeStyle = "rgba(230, 237, 243, 0.7)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, 0);
      ctx.lineTo(cx, cssH);
      ctx.stroke();
    }
  }

  function handleTimelineHover(clientX, targetEl, padRight) {
    if (!state.raw) return;
    const rect = targetEl.getBoundingClientRect();
    const padL = 8;
    const plotW = Math.max(10, rect.width - padL - padRight);
    const relX = Math.max(0, Math.min(plotW, clientX - rect.left - padL));
    const count = Math.max(1, state.endIdx - state.startIdx + 1);
    const idx = Math.min(state.endIdx, Math.max(state.startIdx, state.startIdx + Math.round((relX / plotW) * (count - 1))));

    state.hoverIdx = idx;
    if (state.dragStartIdx !== null) {
      state.dragCurrentIdx = idx;
    }
    const dStr = state.raw.dates[idx];
    const sig = state.raw.signals;
    const roDate = document.getElementById("roDate");
    const roSignals = document.getElementById("roSignals");
    if (roDate) {
      const synthCutoff = state.raw.synthetic_cutoff_date || "2010-02-11";
      const isSynth = dStr < synthCutoff;
      const badge = isSynth
        ? ' <span class="era-chip era-synth" style="vertical-align:1px">Synthetic Model</span>'
        : ' <span class="era-chip era-actual" style="vertical-align:1px">Actual Market</span>';
      roDate.innerHTML = `${dStr}${badge}`;
    }
    if (roSignals) {
      let sTxt = `RVol-15: ${sig.rvol[idx].toFixed(1)}% · VR: ${sig.vr[idx].toFixed(2)} · SPY 200d: ${fmtPct(sig.spy_dist[idx], 1, true)}`;
      if (sig.rsi && sig.rsi[idx] !== undefined) {
        sTxt += ` · RSI-14: ${sig.rsi[idx].toFixed(1)}`;
      }
      if (sig.spy_50d_dist && sig.spy_50d_dist[idx] !== undefined) {
        sTxt += ` · SPY 50d: ${fmtPct(sig.spy_50d_dist[idx], 1, true)}`;
      }
      if (sig.flight_safety_mom && sig.flight_safety_mom[idx] !== undefined) {
        sTxt += ` · TLT/SPY: ${fmtPct(sig.flight_safety_mom[idx], 1, true)}`;
      }
      if (sig.credit_chg && sig.credit_chg[idx] !== undefined) {
        sTxt += ` · HYG/LQD: ${fmtPct(sig.credit_chg[idx], 1, true)}`;
      }
      roSignals.textContent = sTxt;
    }

    // Check if focus strategy switched within +/- 2 sessions of hoverIdx
    const callout = document.getElementById("switchCallout");
    const foc = getStrategyByKey(state.focusKey);
    if (callout && foc) {
      const nearSw = foc.switches.find((sw) => Math.abs(sw.idx - idx) <= 2);
      if (nearSw) {
        callout.hidden = false;
        const leftPx = Math.min(rect.width - 330, Math.max(10, clientX - rect.left + 12));
        callout.style.left = `${leftPx}px`;
        callout.style.top = "12px";
        const isRegSw = nearSw.is_regime_switch !== false;
        const swTitle = isRegSw ? "Regime Switch" : "DEF Sleeve Rotation";
        const toSpec = nearSw.to_regime === "DEF" ? getDefSpec(nearSw.to_asset) : null;
        const badgeColor = toSpec ? toSpec.base : (STATE_COLORS[nearSw.to_regime] || "var(--accent-primary)");

        callout.innerHTML = `
          <div style="font-weight:600;color:${badgeColor}">${foc.short_label} ${swTitle} · ${nearSw.exec_date || nearSw.date}</div>
          <div style="margin:2px 0"><strong>${nearSw.from_regime} (${nearSw.from_asset}) → ${nearSw.to_regime} (${nearSw.to_asset})</strong></div>
          <div style="color:var(--text-secondary)">${nearSw.trigger_reason || nearSw.reason}</div>
        `;
      } else {
        callout.hidden = true;
      }
    }

    renderRibbonLabels();
    renderCursorBlockTable();
    updateHoldingStateCells(idx);
    drawRibbons();
    drawMainChart();
  }

  function clearTimelineHover() {
    state.hoverIdx = null;
    const callout = document.getElementById("switchCallout");
    if (callout) callout.hidden = true;
    renderRibbonLabels();
    renderCursorBlockTable();
    updateHoldingStateCells(getActiveCursorIdx());
    drawRibbons();
    drawMainChart();
  }

  function populateSelectMenus() {
    const strats = getActiveStrategies();
    const selA = document.getElementById("divStratA");
    const selB = document.getElementById("divStratB");
    const selL = document.getElementById("ledgerStratSelect");

    const opts = strats.length > 0
      ? strats.map((s) => `<option value="${s.key}">${s.short_label}</option>`).join("")
      : `<option value="">None (B&amp;H Only)</option>`;
    if (selA) {
      selA.innerHTML = opts;
      if (strats.length > 0) {
        selA.value = strats.some((s) => s.key === state.divAKey) ? state.divAKey : strats[0].key;
      }
    }
    if (selB) {
      selB.innerHTML = opts;
      if (strats.length > 0) {
        selB.value = strats.some((s) => s.key === state.divBKey) ? state.divBKey : (strats[1] || strats[0]).key;
      }
    }
    if (selL) {
      selL.innerHTML = opts;
      if (strats.length > 0) {
        selL.value = strats.some((s) => s.key === state.ledgerStratKey) ? state.ledgerStratKey : state.focusKey;
      }
    }
  }

  function renderDivergenceInspector() {
    if (!state.raw) return;
    const sA = getStrategyByKey(state.divAKey);
    const sB = getStrategyByKey(state.divBKey);
    if (!sA || !sB) {
      const sumStrip = document.getElementById("divSummaryStrip");
      const tbody = document.getElementById("divergenceTableBody");
      if (sumStrip) sumStrip.innerHTML = `<span>Select at least one active strategy to inspect divergence windows.</span>`;
      if (tbody) tbody.innerHTML = `<tr><td colspan="7" class="loading-cell">No active strategy selected (B&amp;H Baseline Mode).</td></tr>`;
      return;
    }

    document.getElementById("thHoldA").textContent = `${sA.short_label}`;
    document.getElementById("thHoldB").textContent = `${sB.short_label}`;
    document.getElementById("thRetA").textContent = `${sA.short_label} Ret`;
    document.getElementById("thRetB").textContent = `${sB.short_label} Ret`;

    const dates = state.raw.dates;
    const episodes = [];
    let start = null;

    for (let i = state.startIdx; i <= state.endIdx + 1; i++) {
      const diff = i <= state.endIdx && sA.regimes[i] !== sB.regimes[i];
      if (diff && start === null) {
        start = i;
      } else if (!diff && start !== null) {
        const end = i - 1;
        const baseA = start > 0 ? sA.eq[start - 1] : 1.0;
        const baseB = start > 0 ? sB.eq[start - 1] : 1.0;
        const retA = (sA.eq[end] / baseA - 1.0) * 100.0;
        const retB = (sB.eq[end] / baseB - 1.0) * 100.0;
        episodes.push({
          startIdx: start,
          endIdx: end,
          startDate: dates[start],
          endDate: dates[end],
          days: end - start + 1,
          regA: sA.regimes[start],
          astA: sA.assets[start],
          regB: sB.regimes[start],
          astB: sB.assets[start],
          retA,
          retB,
          delta: retA - retB,
        });
        start = null;
      }
    }

    const totalDivDays = episodes.reduce((acc, e) => acc + e.days, 0);
    const winsA = episodes.filter((e) => e.delta > 0).length;
    const sumStrip = document.getElementById("divSummaryStrip");
    const divLimit = 15;
    const divHasMore = episodes.length > divLimit;
    if (sumStrip) {
      const expandBtnHtml = divHasMore
        ? `<button type="button" class="table-expand-btn" id="toggleShowAllDivBtn">${state.showAllDiv ? `Collapse to Latest ${divLimit}` : `Show All (${episodes.length})`}</button>`
        : "";
      sumStrip.innerHTML = `
        <span>Divergence Windows: <strong>${episodes.length}</strong></span>
        <span>Sessions Diverged: <strong>${totalDivDays}</strong></span>
        <span>${sA.short_label} Win Rate: <strong class="pos-val">${episodes.length ? Math.round((winsA * 100) / episodes.length) : 0}% (${winsA}/${episodes.length})</strong></span>
        ${expandBtnHtml}
      `;
      document.getElementById("toggleShowAllDivBtn")?.addEventListener("click", () => {
        state.showAllDiv = !state.showAllDiv;
        renderDivergenceInspector();
      });
    }

    const tbody = document.getElementById("divergenceTableBody");
    if (!tbody) return;
    if (episodes.length === 0) {
      tbody.innerHTML = `<tr><td colspan="7" class="loading-cell">Strategies held identical regime states across this window.</td></tr>`;
      return;
    }

    const divReversed = episodes.slice().reverse();
    const divShown = state.showAllDiv ? divReversed : divReversed.slice(0, divLimit);
    tbody.innerHTML = divShown
      .map((ep) => {
        const dCls = ep.delta >= 0 ? "pos-val" : "neg-val";
        return `
          <tr data-wstart="${ep.startIdx}" data-wend="${ep.endIdx}">
            <td>${ep.startDate} → ${ep.endDate}</td>
            <td class="num">${ep.days}d</td>
            <td>${getPillMarkup(ep.regA, ep.astA)}</td>
            <td>${getPillMarkup(ep.regB, ep.astB)}</td>
            <td class="num ${ep.retA >= 0 ? "pos-val" : "neg-val"}">${fmtPct(ep.retA, 2, true)}</td>
            <td class="num ${ep.retB >= 0 ? "pos-val" : "neg-val"}">${fmtPct(ep.retB, 2, true)}</td>
            <td class="num ${dCls}"><strong>${fmtPct(ep.delta, 2, true)}</strong></td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll("tr[data-wstart]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const w0 = Number(tr.getAttribute("data-wstart"));
        const w1 = Number(tr.getAttribute("data-wend"));
        state.highlightedWindow = [w0, w1];
        state.pinnedIdx = w0;
        renderRibbonLabels();
        renderCursorBlockTable();
        drawRibbons();
        drawMainChart();
      });
    });
  }

  function renderLedger() {
    if (!state.raw) return;
    const strat = getStrategyByKey(state.ledgerStratKey);
    if (!strat) {
      const sumEl = document.getElementById("ledgerSummaryStrip");
      const tbody = document.getElementById("ledgerTableBody");
      if (sumEl) sumEl.innerHTML = `<div style="padding:6px 10px;font-size:11.5px;color:var(--text-muted);">No active strategy selected for trade/block ledger.</div>`;
      if (tbody) tbody.innerHTML = `<tr><td colspan="8" class="loading-cell">Buy &amp; Hold baseline mode active — select a strategy above to view block transitions.</td></tr>`;
      return;
    }

    // 1. Identify all blocks within active zoom range
    const inWindowBlocks = (strat.blocks || []).filter(
      (b) => !(b.end_idx < state.startIdx || b.start_idx > state.endIdx)
    );

    // 2. Filter blocks for table view based on user regime filter / search
    const q = state.ledgerSearch.trim().toLowerCase();
    const filtered = inWindowBlocks.filter((b) => {
      if (state.ledgerRegimeFilter === "TQQQ" && b.regime !== "TQQQ") return false;
      if (state.ledgerRegimeFilter === "SPLIT" && b.regime !== "SPLIT") return false;
      if (state.ledgerRegimeFilter === "DEF" && b.regime !== "DEF") return false;
      if (state.ledgerRegimeFilter === "QLD" && b.regime !== "QLD") return false;
      if (state.ledgerRegimeFilter === "DONCH" && !b.trigger_reason.toLowerCase().includes("donchian")) return false;
      if (["TLT", "GLD", "XLU", "XLE", "BIL"].includes(state.ledgerRegimeFilter)) {
        const toks = String(b.asset || "").split("/");
        if (!(b.regime === "DEF" || b.regime === "SPLIT") || !toks.includes(state.ledgerRegimeFilter)) return false;
      }
      if (q) {
        const hay = `${b.start_date} ${b.end_date} ${b.regime} ${b.asset} ${b.trigger_reason}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    // 3. Compute detailed Win/Loss and Gain/Loss statistics per block type
    const allStats = computeBlockStats(inWindowBlocks);
    const tqqqStats = computeBlockStats(inWindowBlocks.filter((b) => b.regime === "TQQQ"));
    const splitStats = computeBlockStats(inWindowBlocks.filter((b) => b.regime === "SPLIT"));
    const defStats = computeBlockStats(inWindowBlocks.filter((b) => b.regime === "DEF"));
    const qldStats = computeBlockStats(inWindowBlocks.filter((b) => b.regime === "QLD"));
    const hasQld = qldStats.count > 0;

    // Defensive assets breakdown
    const defAssets = ["TLT", "GLD", "XLU", "XLE", "BIL"];
    const defAssetStats = defAssets
      .map((ast) => ({
        asset: ast,
        ...computeBlockStats(inWindowBlocks.filter((b) => b.regime === "DEF" && b.asset === ast)),
      }))
      .filter((s) => s.count > 0);

    function renderStatCard(title, pillHtml, stats, extraNetHtml = "") {
      if (!stats || stats.count === 0) return "";
      const winCls = stats.winRate >= 50 ? "pos-val" : "warn-val";
      const netCls = stats.netAvg >= 0 ? "pos-val" : "neg-val";
      return `
        <div class="block-stat-card" title="${title}: ${stats.wins} Wins, ${stats.losses} Losses. Avg Win +${stats.avgWin.toFixed(2)}%, Avg Loss ${stats.avgLoss.toFixed(2)}%">
          <div class="block-stat-header">
            <span class="block-type-pill">${pillHtml}</span>
            <span class="block-count-badge">${stats.count} blks (${stats.wins}W / ${stats.losses}L)</span>
          </div>
          <div class="win-loss-visual">
            <div class="win-loss-labels">
              <span class="${winCls}"><strong>Win Rate: ${stats.winRate.toFixed(1)}%</strong></span>
              <span style="color:#EF4444"><strong>Loss Rate: ${stats.lossRate.toFixed(1)}%</strong></span>
            </div>
            <div class="win-loss-track" title="${stats.wins} Wins / ${stats.losses} Losses">
              <div class="win-loss-fill" style="width:${stats.winRate}%"></div>
              <div class="loss-fill" style="width:${stats.lossRate}%"></div>
            </div>
          </div>
          <div class="gain-loss-row">
            <div class="gain-loss-item">
              <span class="gl-label">Average Gain</span>
              <span class="gl-value gain-val">+${stats.avgWin.toFixed(2)}%</span>
            </div>
            <div class="gain-loss-item">
              <span class="gl-label">Average Loss</span>
              <span class="gl-value loss-val">${stats.avgLoss.toFixed(2)}%</span>
            </div>
          </div>
          <div class="net-row">
            <span style="color:var(--text-secondary)">Net Avg: <strong class="${netCls}">${stats.netAvg >= 0 ? "+" : ""}${stats.netAvg.toFixed(2)}%</strong></span>
            <span style="color:var(--text-muted)">Payoff: <strong style="color:var(--text-primary)">${stats.payoff.toFixed(2)}x</strong>${extraNetHtml}</span>
          </div>
        </div>
      `;
    }

    const tqqqCard = renderStatCard(
      "TQQQ 3x Risk-On",
      '<span class="ribbon-live-pill pill-tqqq">TQQQ (3x Risk-On)</span>',
      tqqqStats
    );

    const defCard = renderStatCard(
      "DEF Defensive Sleeve",
      '<span class="ribbon-live-pill pill-def">DEF Sleeve</span>',
      defStats,
      defStats.avgAlpha ? ` · Alpha: <strong class="${defStats.avgAlpha >= 0 ? 'pos-val' : 'neg-val'}">${fmtPct(defStats.avgAlpha, 1, true)}</strong>` : ""
    );

    const qldCard = hasQld ? renderStatCard(
      "QLD 2x Buffer",
      '<span class="ribbon-live-pill pill-qld">QLD (2x Buffer)</span>',
      qldStats
    ) : "";

    const splitCard = splitStats.count > 0 ? renderStatCard(
      "SPLIT 50/50 Hybrid",
      '<span class="ribbon-live-pill pill-split">50/50 SPLIT</span>',
      splitStats
    ) : "";

    const allCard = renderStatCard(
      "All Regime Blocks Combined",
      '<span class="ribbon-live-pill" style="color:#A78BFA;background:#A78BFA18;border:1px solid #A78BFA45">ALL BLOCKS</span>',
      allStats
    );

    const defPillsHtml = defAssetStats
      .map((s) => {
        const spec = getDefSpec(s.asset);
        return `
          <span class="def-pill-stat clickable-sleeve-pill" data-sleeve-asset="${s.asset}" data-sleeve-regime="DEF" title="Click to compare ${spec.name} (${s.asset}) vs all active sleeves · ${s.wins}W / ${s.losses}L (${s.winRate.toFixed(1)}% Win), Avg Gain +${s.avgWin.toFixed(2)}%, Avg Loss ${s.avgLoss.toFixed(2)}%, Net ${fmtPct(s.netAvg, 2, true)}">
            <span class="ribbon-live-pill pill-def" style="color:${spec.base};background:${spec.base}18;border:1px solid ${spec.base}45">DEF · ${s.asset}</span>
            <span><strong>${s.winRate.toFixed(0)}%W</strong> (${s.wins}/${s.count})</span>
            <span class="gain-val">+${s.avgWin.toFixed(1)}%</span>
            <span style="color:var(--text-muted)">/</span>
            <span class="loss-val">${s.avgLoss.toFixed(1)}%</span>
          </span>
        `;
      })
      .join("");

    const isFiltered = (state.ledgerRegimeFilter !== "ALL") || Boolean(q);
    const filterInfo = isFiltered
      ? `<div style="font-size:11px;color:var(--text-secondary);padding-top:2px;">Showing <strong>${filtered.length}</strong> of ${inWindowBlocks.length} blocks matching filter <em>"${state.ledgerRegimeFilter}${q ? ' · ' + q : ''}"</em> (Filtered Net Avg: <strong class="${computeBlockStats(filtered).netAvg >= 0 ? 'pos-val' : 'neg-val'}">${fmtPct(computeBlockStats(filtered).netAvg, 2, true)}</strong>)</div>`
      : "";

    const ledgerLimit = 15;
    const ledgerHasMore = filtered.length > ledgerLimit;
    const expandLedgerHtml = ledgerHasMore
      ? `<button type="button" class="table-expand-btn" id="toggleShowAllLedgerBtn">${state.showAllLedger ? `Collapse to Latest ${ledgerLimit}` : `Show All Blocks (${filtered.length})`}</button>`
      : "";

    const sumEl = document.getElementById("ledgerSummaryStrip");
    if (sumEl) {
      sumEl.innerHTML = `
        <div class="block-stats-grid">
          ${tqqqCard}
          ${splitCard}
          ${defCard}
          ${qldCard}
          ${allCard}
        </div>
        ${defAssetStats.length > 0 ? `
          <div class="def-breakdown-strip">
            <span class="def-breakdown-title">Defensive Assets:</span>
            ${defPillsHtml}
            ${expandLedgerHtml}
          </div>
        ` : (expandLedgerHtml ? `<div class="def-breakdown-strip">${expandLedgerHtml}</div>` : "")}
        ${filterInfo}
      `;
      document.getElementById("toggleShowAllLedgerBtn")?.addEventListener("click", () => {
        state.showAllLedger = !state.showAllLedger;
        renderLedger();
      });
    }

    const tbody = document.getElementById("ledgerTableBody");
    if (!tbody) return;
    if (filtered.length === 0) {
      tbody.innerHTML = `<tr><td colspan="8" class="loading-cell">No regime blocks match the active filter criteria.</td></tr>`;
      return;
    }

    const ledgerReversed = filtered.slice().reverse();
    const ledgerShown = state.showAllLedger ? ledgerReversed : ledgerReversed.slice(0, ledgerLimit);
    tbody.innerHTML = ledgerShown
      .map((b) => {
        return `
          <tr data-bstart="${b.start_idx}" data-bend="${b.end_idx}">
            <td class="num">${b.block_id}</td>
            <td>${b.start_date} → ${b.end_date}</td>
            <td class="num">${b.days}d</td>
            <td>${getPillMarkup(b.regime, b.asset)}</td>
            <td class="num ${b.return_pct >= 0 ? "pos-val" : "neg-val"}">${fmtPct(b.return_pct, 2, true)}</td>
            <td class="num ${b.tqqq_return_pct >= 0 ? "pos-val" : "neg-val"}">${fmtPct(b.tqqq_return_pct, 2, true)}</td>
            <td class="num ${b.alpha_vs_tqqq_pct >= 0 ? "pos-val" : "neg-val"}"><strong>${fmtPct(b.alpha_vs_tqqq_pct, 2, true)}</strong></td>
            <td class="trigger-cell" title="${b.trigger_reason}">${b.trigger_reason}</td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll("tr[data-bstart]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const b0 = Number(tr.getAttribute("data-bstart"));
        const b1 = Number(tr.getAttribute("data-bend"));
        state.highlightedWindow = [b0, b1];
        state.pinnedIdx = b0;
        renderRibbonLabels();
        renderCursorBlockTable();
        drawRibbons();
        drawMainChart();
      });
    });
  }

  function bindEvents() {
    // Common time denominations (1W, 1M, 3M, 6M, YTD, 1Y, 3Y, 5Y, MAX)
    document.querySelectorAll("button[data-denom]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const denom = btn.getAttribute("data-denom");
        applyDenomination(denom);
      });
    });

    // Historical Stress Regime Presets dropdown
    const regimeSel = document.getElementById("regimePresetSelect");
    if (regimeSel) {
      regimeSel.addEventListener("change", (e) => {
        const val = e.target.value;
        if (!val) return;
        state.periodKey = val;
        state.highlightedWindow = null;
        state.pinnedIdx = null;
        updatePeriodIndices();
      });
    }

    // Custom Date Range Pickers (Start & End)
    const handleCustomDateChange = () => {
      const sVal = document.getElementById("customStartDate")?.value;
      const eVal = document.getElementById("customEndDate")?.value;
      if (!sVal || !eVal || !state.raw) return;
      const dates = state.raw.dates;
      let sIdx = dates.findIndex((d) => d >= sVal);
      if (sIdx < 0) sIdx = 0;
      let eIdx = -1;
      for (let i = dates.length - 1; i >= 0; i--) {
        if (dates[i] <= eVal) {
          eIdx = i;
          break;
        }
      }
      if (eIdx < 0) eIdx = dates.length - 1;
      if (sIdx < eIdx) {
        setZoomWindow(sIdx, eIdx);
      }
    };
    document.getElementById("customStartDate")?.addEventListener("change", handleCustomDateChange);
    document.getElementById("customEndDate")?.addEventListener("change", handleCustomDateChange);

    // Zoom Buttons (Zoom +, Zoom −, Reset)
    document.getElementById("zoomInBtn")?.addEventListener("click", () => {
      const center = state.pinnedIdx !== null ? state.pinnedIdx : Math.floor((state.startIdx + state.endIdx) / 2);
      const span = state.endIdx - state.startIdx + 1;
      const newSpan = Math.max(5, Math.round(span * 0.65));
      const newStart = Math.max(0, Math.round(center - newSpan / 2));
      const newEnd = Math.min(state.raw.dates.length - 1, newStart + newSpan - 1);
      setZoomWindow(newStart, newEnd);
    });
    document.getElementById("zoomOutBtn")?.addEventListener("click", () => {
      const center = state.pinnedIdx !== null ? state.pinnedIdx : Math.floor((state.startIdx + state.endIdx) / 2);
      const span = state.endIdx - state.startIdx + 1;
      const newSpan = Math.min(state.raw.dates.length, Math.round(span * 1.5));
      const newStart = Math.max(0, Math.round(center - newSpan / 2));
      const newEnd = Math.min(state.raw.dates.length - 1, newStart + newSpan - 1);
      setZoomWindow(newStart, newEnd);
    });
    document.getElementById("zoomResetBtn")?.addEventListener("click", () => {
      state.periodKey = "ACTUAL";
      state.highlightedWindow = null;
      state.pinnedIdx = null;
      const sel = document.getElementById("regimePresetSelect");
      if (sel) sel.value = "ACTUAL";
      updatePeriodIndices();
    });

    // Workbench Primary Mode Tabs (Regime Telemetry & Charts <-> Backtest & Strategy Selector)
    const wbTabBtns = Array.from(document.querySelectorAll("[data-wb-tab]"));
    wbTabBtns.forEach((btn, idx) => {
      btn.addEventListener("click", () => {
        setWorkbenchTab(btn.getAttribute("data-wb-tab"));
      });
      btn.addEventListener("keydown", (e) => {
        if (["ArrowRight", "ArrowLeft", "Home", "End"].includes(e.key)) {
          e.preventDefault();
          let nextIdx = idx;
          if (e.key === "ArrowRight") nextIdx = (idx + 1) % wbTabBtns.length;
          else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + wbTabBtns.length) % wbTabBtns.length;
          else if (e.key === "Home") nextIdx = 0;
          else if (e.key === "End") nextIdx = wbTabBtns.length - 1;
          const targetBtn = wbTabBtns[nextIdx];
          if (targetBtn) {
            setWorkbenchTab(targetBtn.getAttribute("data-wb-tab"));
            targetBtn.focus();
          }
        }
      });
    });

    document.getElementById("wbQuickSwitchTabBtn")?.addEventListener("click", () => {
      setWorkbenchTab(state.activeTab === "backtest" ? "telemetry" : "backtest");
    });

    document.querySelectorAll("[data-matrix-scope]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.matrixScope = btn.getAttribute("data-matrix-scope") || "all";
        renderStrategyRoster();
        renderKpiMatrix();
      });
    });

    document.getElementById("toggleMatrixObjectivesBtn")?.addEventListener("click", () => {
      state.showMatrixObjectives = !state.showMatrixObjectives;
      renderStrategyRoster();
      renderKpiMatrix();
    });

    const kpiSelectAllChk = document.getElementById("kpiSelectAllChk");
    if (kpiSelectAllChk) {
      kpiSelectAllChk.addEventListener("click", (e) => e.stopPropagation());
      kpiSelectAllChk.addEventListener("change", (e) => {
        e.stopPropagation();
        const shouldCheck = Boolean(e.target.checked);
        const allBase = state.raw ? state.raw.strategies : [];
        if (!state.visibleStratKeys) {
          state.visibleStratKeys = new Set(allBase.map((s) => s.key));
        }
        getFilteredSortedRosterStrategies().forEach(({ s }) => {
          if (s.key === "2state_custom") return;
          if (shouldCheck) state.visibleStratKeys.add(s.key);
          else state.visibleStratKeys.delete(s.key);
        });
        state.rosterPreset = state.visibleStratKeys.size === 0 && state.visibleBenchmarks.TQQQ && !state.visibleBenchmarks.QQQ
          ? "tqqq_only"
          : (state.visibleStratKeys.size === allBase.length ? "all" : "custom");
        saveRosterPrefs();
        refreshDashboardViews();
      });
    }

    document.querySelectorAll("[data-roster-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        applyRosterPreset(btn.getAttribute("data-roster-preset"));
      });
    });

    const rosterSearchInput = document.getElementById("rosterSearchInput");
    if (rosterSearchInput) {
      rosterSearchInput.addEventListener("input", (e) => {
        state.rosterSearch = e.target.value || "";
        renderStrategyRoster();
        renderKpiMatrix();
      });
      rosterSearchInput.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
          if (state.rosterSearch) {
            state.rosterSearch = "";
            rosterSearchInput.value = "";
            renderStrategyRoster();
            renderKpiMatrix();
          } else {
            rosterSearchInput.blur();
          }
        }
      });
    }

    const rosterSearchClear = document.getElementById("rosterSearchClear");
    if (rosterSearchClear && rosterSearchInput) {
      rosterSearchClear.addEventListener("click", () => {
        state.rosterSearch = "";
        rosterSearchInput.value = "";
        renderStrategyRoster();
        renderKpiMatrix();
        rosterSearchInput.focus();
      });
    }

    const rosterFamilySelect = document.getElementById("rosterFamilySelect");
    if (rosterFamilySelect) {
      rosterFamilySelect.addEventListener("change", (e) => {
        state.rosterFamilyFilter = e.target.value || "all";
        renderStrategyRoster();
        renderKpiMatrix();
      });
    }

    const SORT_SELECT_TO_KPI = {
      default: { col: null, dir: "desc" },
      calmar: { col: "calmar", dir: "desc" },
      martin: { col: "martin", dir: "desc" },
      burke: { col: "burke", dir: "desc" },
      cagr: { col: "cagr", dir: "desc" },
      cagr_ex_best_year: { col: "cagr_ex_best_year", dir: "desc" },
      def_only_cagr: { col: "def_only_cagr", dir: "desc" },
      whipsaw_drag: { col: "whipsaw_drag", dir: "desc" },
      max_tuw: { col: "max_tuw", dir: "asc" },
      worst_year_ret: { col: "worst_year_ret", dir: "desc" },
      sharpe: { col: "sharpe", dir: "desc" },
      mdd: { col: "max_dd", dir: "desc" },
      turnover: { col: "switches", dir: "asc" },
      name: { col: "label", dir: "asc" },
    };

    const rosterSortSelect = document.getElementById("rosterSortSelect");
    if (rosterSortSelect) {
      rosterSortSelect.addEventListener("change", (e) => {
        const val = e.target.value || "default";
        state.rosterSort = val;
        state.kpiSort = { ...(SORT_SELECT_TO_KPI[val] || SORT_SELECT_TO_KPI.default) };
        renderStrategyRoster();
        renderKpiMatrix();
      });
    }

    document.querySelectorAll("[data-roster-defense]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.rosterDefenseFilter = btn.getAttribute("data-roster-defense") || "all";
        renderStrategyRoster();
        renderKpiMatrix();
      });
    });

    document.querySelectorAll("[data-roster-holding]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.rosterHoldingFilter = btn.getAttribute("data-roster-holding") || "all";
        renderStrategyRoster();
        renderKpiMatrix();
      });
    });

    document.querySelectorAll("[data-roster-structure]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.rosterStructureFilter = btn.getAttribute("data-roster-structure") || "all";
        renderStrategyRoster();
        renderKpiMatrix();
      });
    });

    const rosterResetFiltersBtn = document.getElementById("rosterResetFiltersBtn");
    if (rosterResetFiltersBtn) {
      rosterResetFiltersBtn.addEventListener("click", resetRosterFilters);
    }

    const rosterSelectShownBtn = document.getElementById("rosterSelectShownBtn");
    if (rosterSelectShownBtn) {
      rosterSelectShownBtn.addEventListener("click", () => {
        const allBase = state.raw ? state.raw.strategies : [];
        if (!state.visibleStratKeys) state.visibleStratKeys = new Set(allBase.map((s) => s.key));
        getFilteredSortedRosterStrategies().forEach(({ s }) => state.visibleStratKeys.add(s.key));
        state.rosterPreset = state.visibleStratKeys.size === allBase.length ? "all" : "custom";
        saveRosterPrefs();
        refreshDashboardViews();
      });
    }

    const rosterOnlyShownBtn = document.getElementById("rosterOnlyShownBtn");
    if (rosterOnlyShownBtn) {
      rosterOnlyShownBtn.addEventListener("click", () => {
        const shown = getFilteredSortedRosterStrategies().map(({ s }) => s.key);
        state.visibleStratKeys = new Set(shown);
        state.rosterPreset = shown.length === 0 ? "tqqq_only" : "custom";
        saveRosterPrefs();
        refreshDashboardViews();
      });
    }

    const rosterHideShownBtn = document.getElementById("rosterHideShownBtn");
    if (rosterHideShownBtn) {
      rosterHideShownBtn.addEventListener("click", () => {
        const allBase = state.raw ? state.raw.strategies : [];
        if (!state.visibleStratKeys) state.visibleStratKeys = new Set(allBase.map((s) => s.key));
        getFilteredSortedRosterStrategies().forEach(({ s }) => state.visibleStratKeys.delete(s.key));
        state.rosterPreset = state.visibleStratKeys.size === 0 ? "tqqq_only" : "custom";
        saveRosterPrefs();
        refreshDashboardViews();
      });
    }

    document.querySelectorAll(".roster-bench-chk").forEach((chk) => {
      chk.addEventListener("change", (e) => {
        const bKey = e.target.getAttribute("data-bench-key");
        state.visibleBenchmarks[bKey] = Boolean(e.target.checked);
        if (state.visibleStratKeys && state.visibleStratKeys.size === 0 && state.visibleBenchmarks.TQQQ && !state.visibleBenchmarks.QQQ) {
          state.rosterPreset = "tqqq_only";
        } else if (state.rosterPreset === "tqqq_only") {
          state.rosterPreset = "custom";
        }
        saveRosterPrefs();
        refreshDashboardViews();
      });
    });

    // Inline Top-N Day Exclusion selector inside KPI Matrix header
    const kpiTopNSelect = document.getElementById("kpiTopNSelect");
    if (kpiTopNSelect) {
      ["click", "mousedown", "keydown"].forEach((evt) => {
        kpiTopNSelect.addEventListener(evt, (e) => e.stopPropagation());
      });
      kpiTopNSelect.addEventListener("change", (e) => {
        e.stopPropagation();
        const val = parseInt(e.target.value, 10);
        state.topNExclude = Number.isFinite(val) && val > 0 ? val : 10;
        renderKpiMatrix();
      });
    }

    // Sortable KPI Matrix Table Column Headers & Name Sort Button
    document.querySelectorAll("#kpiMatrixTable [data-sort-col]").forEach((el) => {
      const handleSort = (e) => {
        if (e && e.target && e.target.closest("select")) return;
        if (e) e.stopPropagation();
        const col = el.getAttribute("data-sort-col");
        if (!col) return;
        const defaultDir = KPI_SORT_DEFAULT_DIR[col] || "desc";
        if (state.kpiSort.col !== col) {
          state.kpiSort = { col, dir: defaultDir };
        } else if (state.kpiSort.dir === defaultDir) {
          state.kpiSort = { col, dir: defaultDir === "desc" ? "asc" : "desc" };
        } else {
          state.kpiSort = { col: null, dir: "desc" };
        }
        const matchOpt = Object.entries(SORT_SELECT_TO_KPI).find(
          ([, cfg]) => cfg.col === state.kpiSort.col && cfg.dir === state.kpiSort.dir
        );
        state.rosterSort = matchOpt ? matchOpt[0] : "default";
        if (rosterSortSelect) rosterSortSelect.value = state.rosterSort;
        renderStrategyRoster();
        renderKpiMatrix();
      };
      el.addEventListener("click", handleSort);
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          e.stopPropagation();
          handleSort(e);
        }
      });
    });

    // Scale mode toolbar
    document.querySelectorAll("button[data-scale]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("button[data-scale]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.scaleMode = btn.getAttribute("data-scale");
        const gLabel = document.getElementById("gutterScaleLabel");
        if (gLabel) {
          gLabel.textContent = state.scaleMode === "log"
            ? "Logarithmic Scale · $1,000 Window Origin · Pinned Switch Markers"
            : "Linear Dollar Scale · $1,000 Window Origin · Pinned Switch Markers";
        }
        drawMainChart();
      });
    });

    // Collapsible Parameter Lab Sidebar Toggle Handlers
    document.getElementById("topbarLabToggleBtn")?.addEventListener("click", () => toggleRail());
    document.getElementById("collapseRailBtn")?.addEventListener("click", () => toggleRail(true));

    // Switch Markers Toggle
    const markerBtn = document.getElementById("toggleMarkersBtn");
    if (markerBtn) {
      markerBtn.addEventListener("click", () => {
        state.showSwitchMarkers = !state.showSwitchMarkers;
        markerBtn.classList.toggle("active", state.showSwitchMarkers);
        markerBtn.lastChild.textContent = state.showSwitchMarkers ? " Markers: On" : " Markers: Off";
        drawMainChart();
      });
    }

    // Timeline Grid Dividers (Yearly Dotted & Monthly Faint) Toggle
    const gridBtn = document.getElementById("toggleGridBtn");
    if (gridBtn) {
      gridBtn.addEventListener("click", () => {
        state.showDateGrid = !state.showDateGrid;
        gridBtn.classList.toggle("active", state.showDateGrid);
        gridBtn.lastChild.textContent = state.showDateGrid ? " Grid: On" : " Grid: Off";
        drawRibbons();
        drawMainChart();
      });
    }

    // Parameter Lab Presets
    document.querySelectorAll("button[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("button[data-preset]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const pKey = btn.getAttribute("data-preset");
        const cfg = PRESET_CONFIGS[pKey];
        if (!cfg) return;
        const form = document.getElementById("paramForm");
        Object.entries(cfg).forEach(([k, v]) => {
          if (form.elements[k]) {
            if (form.elements[k].type === "checkbox") {
              form.elements[k].checked = Boolean(v);
            } else {
              form.elements[k].value = String(v);
            }
          }
        });
      });
    });

    // Static Read-Only GitHub Pages Monitor: Scenario/Parameter Lab removed (default parameters precomputed daily)

    // Canvas Mouse Wheel: Ctrl+Scroll = Zoom, Shift+Scroll or Horizontal Swipe = Pan; Normal Vertical Scroll = Page Scroll
    const handleCanvasWheel = (e) => {
      if (!state.raw) return;

      const isZoom = e.ctrlKey || e.metaKey;
      const isHorizSwipe = Math.abs(e.deltaX) > Math.abs(e.deltaY);
      const isShiftPan = e.shiftKey;

      if (!isZoom && !isHorizSwipe && !isShiftPan) {
        // Allow normal vertical mouse-wheel scrolling to navigate the page freely
        return;
      }

      e.preventDefault();
      const totalLen = state.raw.dates.length;
      const span = state.endIdx - state.startIdx + 1;

      if (isZoom) {
        const center = state.hoverIdx !== null ? state.hoverIdx : Math.floor((state.startIdx + state.endIdx) / 2);
        const factor = e.deltaY < 0 ? 0.72 : 1.38;
        const newSpan = Math.max(5, Math.min(totalLen, Math.round(span * factor)));
        const ratio = span > 0 ? (center - state.startIdx) / span : 0.5;
        const newStart = Math.max(0, Math.round(center - newSpan * ratio));
        const newEnd = Math.min(totalLen - 1, newStart + newSpan - 1);
        setZoomWindow(newStart, newEnd);
      } else {
        const delta = isHorizSwipe ? e.deltaX : e.deltaY;
        if (delta === 0) return;

        const shiftStep = Math.max(2, Math.min(80, Math.round(span * 0.035)));
        const direction = delta > 0 ? 1 : -1;
        const shift = direction * shiftStep;

        let newStart = state.startIdx + shift;
        let newEnd = state.endIdx + shift;

        if (newStart < 0) {
          newStart = 0;
          newEnd = Math.min(totalLen - 1, span - 1);
        } else if (newEnd >= totalLen) {
          newEnd = totalLen - 1;
          newStart = Math.max(0, totalLen - span);
        }

        if (newStart !== state.startIdx || newEnd !== state.endIdx) {
          setZoomWindow(newStart, newEnd);
        }
      }
    };

    // Canvas Drag-to-Zoom & Click-to-Pin
    const rCanvas = document.getElementById("ribbonCanvas");
    const mCanvas = document.getElementById("mainChartCanvas");

    const onCanvasMouseDown = () => {
      if (state.hoverIdx !== null) {
        state.dragStartIdx = state.hoverIdx;
        state.dragCurrentIdx = state.hoverIdx;
      }
    };

    const onCanvasMouseUp = () => {
      if (state.dragStartIdx !== null) {
        const start = state.dragStartIdx;
        const current = state.dragCurrentIdx !== null ? state.dragCurrentIdx : start;
        if (Math.abs(current - start) >= 2) {
          // Dragged selection -> zoom into window!
          const minI = Math.min(start, current);
          const maxI = Math.max(start, current);
          state.dragStartIdx = null;
          state.dragCurrentIdx = null;
          setZoomWindow(minI, maxI);
          return;
        } else {
          // Click without drag -> toggle pinned crosshair
          state.pinnedIdx = state.pinnedIdx === start ? null : start;
          renderRibbonLabels();
          renderCursorBlockTable();
        }
      }
      state.dragStartIdx = null;
      state.dragCurrentIdx = null;
      drawRibbons();
      drawMainChart();
    };

    const onCanvasDblClick = () => {
      state.periodKey = "ACTUAL";
      state.highlightedWindow = null;
      state.pinnedIdx = null;
      const sel = document.getElementById("regimePresetSelect");
      if (sel) sel.value = "ACTUAL";
      updatePeriodIndices();
    };

    if (rCanvas) {
      rCanvas.addEventListener("mousemove", (e) => handleTimelineHover(e.clientX, rCanvas, 56));
      rCanvas.addEventListener("mouseleave", clearTimelineHover);
      rCanvas.addEventListener("mousedown", onCanvasMouseDown);
      rCanvas.addEventListener("mouseup", onCanvasMouseUp);
      rCanvas.addEventListener("wheel", handleCanvasWheel, { passive: false });
      rCanvas.addEventListener("dblclick", onCanvasDblClick);
    }
    if (mCanvas) {
      mCanvas.addEventListener("mousemove", (e) => handleTimelineHover(e.clientX, mCanvas, 56));
      mCanvas.addEventListener("mouseleave", clearTimelineHover);
      mCanvas.addEventListener("mousedown", onCanvasMouseDown);
      mCanvas.addEventListener("mouseup", onCanvasMouseUp);
      mCanvas.addEventListener("wheel", handleCanvasWheel, { passive: false });
      mCanvas.addEventListener("dblclick", onCanvasDblClick);
    }
    window.addEventListener("mouseup", () => {
      if (state.dragStartIdx !== null) {
        onCanvasMouseUp();
      }
    });

    // Divergence & Ledger Controls
    document.getElementById("divStratA")?.addEventListener("change", (e) => {
      state.divAKey = e.target.value;
      renderDivergenceInspector();
    });
    document.getElementById("divStratB")?.addEventListener("change", (e) => {
      state.divBKey = e.target.value;
      renderDivergenceInspector();
    });
    document.getElementById("ledgerStratSelect")?.addEventListener("change", (e) => {
      state.ledgerStratKey = e.target.value;
      renderLedger();
    });
    document.getElementById("ledgerRegimeFilter")?.addEventListener("change", (e) => {
      state.ledgerRegimeFilter = e.target.value;
      renderLedger();
    });
    document.getElementById("ledgerSearchInput")?.addEventListener("input", (e) => {
      state.ledgerSearch = e.target.value;
      renderLedger();
    });

    // Strategy Profile Header Explainer Modal
    const headerBtn = document.getElementById("strategyProfileHeader");
    const modal = document.getElementById("explainerModal");
    const closeBtn = document.getElementById("closeExplainerBtn");

    function openExplainerModal() {
      if (!modal) return;
      modal.removeAttribute("hidden");
      headerBtn?.setAttribute("aria-expanded", "true");
      closeBtn?.focus();
      document.body.style.overflow = "hidden";
    }

    function closeExplainerModal() {
      if (!modal) return;
      modal.setAttribute("hidden", "");
      headerBtn?.setAttribute("aria-expanded", "false");
      headerBtn?.focus();
      document.body.style.overflow = "";
    }

    headerBtn?.addEventListener("click", openExplainerModal);
    headerBtn?.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openExplainerModal();
      }
    });

    closeBtn?.addEventListener("click", closeExplainerModal);

    modal?.addEventListener("click", (e) => {
      if (e.target === modal) {
        closeExplainerModal();
      }
    });

    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && modal && !modal.hasAttribute("hidden")) {
        closeExplainerModal();
      }
    });

    // Modal Tabs Navigation
    const tabBtns = modal?.querySelectorAll(".modal-tab-btn");
    const tabPanels = modal?.querySelectorAll(".modal-tab-panel");
    tabBtns?.forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetId = btn.getAttribute("data-tab");
        tabBtns.forEach((b) => b.classList.remove("active"));
        tabPanels?.forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        const targetPanel = document.getElementById(targetId);
        if (targetPanel) {
          targetPanel.classList.add("active");
        }
      });
    });

    // Active Sleeve % Comparison Inspector Modal
    const sleeveModal = document.getElementById("sleeveCompareModal");
    const closeSleeveBtn = document.getElementById("closeSleeveModalBtn");
    const activeSleeveHeader = document.getElementById("activeSleeveHeader");

    function getSleeveEqSeries(asset) {
      if (!state.raw) return null;
      if (state.raw.sleeve_eq && state.raw.sleeve_eq[asset]) {
        return state.raw.sleeve_eq[asset];
      }
      if (asset === "TQQQ" && state.raw.benchmarks?.TQQQ?.eq) {
        return state.raw.benchmarks.TQQQ.eq;
      }
      return null;
    }

    function computePctOverSpan(eqArr, idx0, idx1) {
      if (!eqArr || eqArr.length === 0) return 0.0;
      const n = eqArr.length;
      const c0 = Math.max(0, Math.min(n - 1, idx0));
      const c1 = Math.max(0, Math.min(n - 1, idx1));
      const base = eqArr[c0] > 0 ? eqArr[c0] : 1.0;
      return ((eqArr[c1] / base) - 1.0) * 100.0;
    }

    function computeMaxDdOverSpan(eqArr, idx0, idx1) {
      if (!eqArr || eqArr.length === 0) return 0.0;
      const n = eqArr.length;
      const c0 = Math.max(0, Math.min(n - 1, idx0));
      const c1 = Math.max(c0, Math.min(n - 1, idx1));
      let peak = eqArr[c0] > 0 ? eqArr[c0] : 1.0;
      let maxDd = 0.0;
      for (let i = c0; i <= c1; i++) {
        if (eqArr[i] > peak) peak = eqArr[i];
        const dd = ((eqArr[i] / peak) - 1.0) * 100.0;
        if (dd < maxDd) maxDd = dd;
      }
      return maxDd;
    }

    function computeSma50ExtPct(eqArr, idx) {
      if (!eqArr || eqArr.length === 0) return 0.0;
      const c1 = Math.max(0, Math.min(eqArr.length - 1, idx));
      const c0 = Math.max(0, c1 - 49);
      let sum = 0.0;
      let cnt = 0;
      for (let i = c0; i <= c1; i++) {
        sum += eqArr[i];
        cnt++;
      }
      const sma = cnt > 0 ? sum / cnt : eqArr[c1];
      return sma > 0 ? ((eqArr[c1] / sma) - 1.0) * 100.0 : 0.0;
    }

    function syncSelectedSleevePillsInDom() {
      const selAsset = state.selectedSleeveAsset;
      document.querySelectorAll(".clickable-sleeve-pill").forEach((el) => {
        const a = el.getAttribute("data-sleeve-asset");
        const b = el.getAttribute("data-sleeve-basket") || a;
        const legs = parseHoldingConstituents(b);
        el.classList.toggle(
          "sleeve-pill-selected",
          Boolean(selAsset && (a === selAsset || legs.some((l) => l.asset === selAsset)))
        );
      });
    }

    function renderSleeveComparisonModalContent() {
      const bodyEl = document.getElementById("sleeveModalBody");
      const quickBar = document.getElementById("sleeveModalQuickBar");
      const headerTags = document.getElementById("sleeveModalHeaderTags");
      if (!bodyEl || !state.raw) return;

      const ctx = state.selectedSleeveContext || {};
      const strat = getStrategyByKey(ctx.stratKey || state.focusKey);
      const evalIdx = ctx.evalIdx !== undefined && ctx.evalIdx !== null ? ctx.evalIdx : getActiveCursorIdx();
      const dates = state.raw.dates;
      const nDates = dates.length;

      const blk = (strat.blocks && strat.blocks.find((b) => evalIdx >= b.start_idx && evalIdx <= b.end_idx))
        || (ctx.bStart !== undefined && strat.blocks && strat.blocks.find((b) => b.start_idx === ctx.bStart))
        || (strat.blocks && strat.blocks[strat.blocks.length - 1])
        || { start_idx: state.startIdx, end_idx: state.endIdx, start_date: dates[state.startIdx], end_date: dates[state.endIdx], days: state.endIdx - state.startIdx + 1, regime: "TQQQ", asset: "TQQQ", return_pct: 0, trigger_reason: "Window Span" };

      const bStart = ctx.bStart !== undefined && ctx.bStart !== null ? ctx.bStart : blk.start_idx;
      const bEnd = ctx.bEnd !== undefined && ctx.bEnd !== null ? ctx.bEnd : blk.end_idx;
      const baseIdx = Math.max(0, bStart - 1);
      const entrySigIdx = Math.max(0, bStart - 1);

      const blkLegs = parseHoldingConstituents(blk.asset, blk.regime);
      const blkHoldingLabel = blkLegs.length > 1
        ? blkLegs.map((l) => `${l.pct}% ${l.asset}`).join(" + ")
        : blkLegs[0].asset;
      const rawCandidate = state.selectedSleeveAsset || blkLegs[0].asset;
      const parsedCand = parseHoldingConstituents(rawCandidate, blk.regime)[0].asset;
      const selAsset = SLEEVE_CATALOG.some((item) => item.asset === parsedCand) ? parsedCand : blkLegs[0].asset;
      state.selectedSleeveAsset = selAsset;
      const selSpec = SLEEVE_CATALOG.find((item) => item.asset === selAsset) || SLEEVE_CATALOG[0];

      // Determine strategy's defensive lookback parameters
      const defCfg = strat.params?.def_sleeve || (strat.key.includes("3state") ? "90_30" : (strat.key.includes("weekly") ? "60_20" : "63_21"));
      const longDays = defCfg === "90_30" ? 90 : (defCfg === "60_20" ? 60 : 63);
      const shortDays = defCfg === "90_30" ? 30 : (defCfg === "60_20" ? 20 : 21);
      const extCap = defCfg === "60_20" ? 20.0 : 15.0;

      // Compute metrics for all 7 active sleeves
      const sleeveRows = SLEEVE_CATALOG.map((item) => {
        const eq = getSleeveEqSeries(item.asset);
        const blkRet = computePctOverSpan(eq, baseIdx, bEnd);
        const blkDd = computeMaxDdOverSpan(eq, bStart, bEnd);
        const momLong = computePctOverSpan(eq, Math.max(0, entrySigIdx - longDays), entrySigIdx);
        const momShort = computePctOverSpan(eq, Math.max(0, entrySigIdx - shortDays), entrySigIdx);
        const ext50 = computeSma50ExtPct(eq, entrySigIdx);

        const curMomLong = computePctOverSpan(eq, Math.max(0, evalIdx - longDays), evalIdx);
        const curMomShort = computePctOverSpan(eq, Math.max(0, evalIdx - shortDays), evalIdx);
        const curExt50 = computeSma50ExtPct(eq, evalIdx);

        const ret1M = computePctOverSpan(eq, Math.max(0, evalIdx - 21), evalIdx);
        const ret3M = computePctOverSpan(eq, Math.max(0, evalIdx - 63), evalIdx);
        const ret1Y = computePctOverSpan(eq, Math.max(0, evalIdx - 252), evalIdx);
        const winRet = computePctOverSpan(eq, state.startIdx, state.endIdx);

        const qualifiesDef = item.isDef && item.asset !== "BIL" && momLong > 0.0 && momShort > 0.0 && ext50 <= extCap;
        const qualifiesDefCur = item.isDef && item.asset !== "BIL" && curMomLong > 0.0 && curMomShort > 0.0 && curExt50 <= extCap;
        return {
          ...item,
          blkRet,
          blkDd,
          momLong,
          momShort,
          ext50,
          curMomLong,
          curMomShort,
          curExt50,
          ret1M,
          ret3M,
          ret1Y,
          winRet,
          qualifiesDef,
          qualifiesDefCur,
        };
      });

      // Rank qualifying defensive ETFs at block entry and at evalIdx
      const qualDefs = sleeveRows
        .filter((r) => r.qualifiesDef)
        .sort((a, b) => b.momLong - a.momLong);
      const qualDefsCur = sleeveRows
        .filter((r) => r.qualifiesDefCur)
        .sort((a, b) => b.curMomLong - a.curMomLong);

      sleeveRows.forEach((r) => {
        if (!r.isDef) {
          r.gateBadge = r.asset === "TQQQ"
            ? '<span class="gate-neutral-pill">3x Risk-On Core</span>'
            : '<span class="gate-neutral-pill">2x Buffer Core</span>';
        } else if (r.asset === "BIL") {
          r.gateBadge = qualDefs.length === 0
            ? '<span class="gate-pass-pill">#1 Cash Fallback (Active)</span>'
            : '<span class="gate-neutral-pill">0% Beta Cash Fallback</span>';
        } else {
          let entryHtml = "";
          if (r.qualifiesDef) {
            const rank = qualDefs.findIndex((q) => q.asset === r.asset) + 1;
            entryHtml = rank === 1
              ? `<span class="gate-pass-pill">Entry (${dates[entrySigIdx]}): #1 Rank</span>`
              : `<span class="gate-pass-pill">Entry (${dates[entrySigIdx]}): #${rank} Pass</span>`;
          } else {
            const reasons = [];
            if (r.momLong <= 0) reasons.push(`${longDays}d≤0%`);
            if (r.momShort <= 0) reasons.push(`${shortDays}d≤0%`);
            if (r.ext50 > extCap) reasons.push(`Ext>+${extCap}%`);
            entryHtml = `<span class="gate-fail-pill">Entry (${dates[entrySigIdx]}): Failed (${reasons.join(", ")})</span>`;
          }

          let curHtml = "";
          if (evalIdx > entrySigIdx) {
            if (r.qualifiesDefCur) {
              const cRank = qualDefsCur.findIndex((q) => q.asset === r.asset) + 1;
              curHtml = `<div style="margin-top:3px"><span class="gate-pass-pill">Now (${dates[evalIdx]}): #${cRank} Pass</span></div>`;
            } else {
              const cReasons = [];
              if (r.curMomLong <= 0) cReasons.push(`${longDays}d≤0%`);
              if (r.curMomShort <= 0) cReasons.push(`${shortDays}d≤0%`);
              if (r.curExt50 > extCap) cReasons.push(`Ext>+${extCap}%`);
              curHtml = `<div style="margin-top:3px"><span class="gate-fail-pill">Now (${dates[evalIdx]}): Failed (${cReasons.join(", ")})</span></div>`;
            }
          }
          r.gateBadge = entryHtml + curHtml;
        }
      });

      const selectedRow = sleeveRows.find((r) => r.asset === selAsset) || sleeveRows[0];
      const maxAbsBlkRet = Math.max(1.0, ...sleeveRows.map((r) => Math.abs(r.blkRet)));

      if (headerTags) {
        headerTags.innerHTML = `
          <span class="meta-chip">Highlighted Sleeve: <strong>${selSpec.label}</strong></span>
          <span class="meta-chip">Active Block Holding: <strong>${blkHoldingLabel}</strong></span>
          <span class="meta-chip">Strategy: <strong>${strat.short_label}</strong></span>
          <span class="meta-chip">Block: ${dates[bStart]} → ${dates[bEnd]} (${bEnd - bStart + 1}d)</span>
          <span class="meta-chip">Session: ${dates[evalIdx]}</span>
        `;
      }

      if (quickBar) {
        quickBar.innerHTML = `
          <span class="sleeve-selector-label">Click Sleeve to Highlight &amp; Compare:</span>
          ${sleeveRows
            .map((r) => {
              const isAct = r.asset === selAsset;
              const sign = r.blkRet > 0 ? "+" : "";
              const retCls = r.blkRet >= 0 ? "pos-val" : "neg-val";
              return `
                <button type="button" class="sleeve-select-btn ${isAct ? "active" : ""}" data-quick-sleeve="${r.asset}" data-quick-regime="${r.regime}">
                  <span class="strat-dot" style="background:${r.color}"></span>
                  <span>${r.label}</span>
                  <span class="${retCls}">${sign}${r.blkRet.toFixed(2)}%</span>
                </button>
              `;
            })
            .join("")}
        `;
        quickBar.querySelectorAll("button[data-quick-sleeve]").forEach((btn) => {
          btn.addEventListener("click", () => {
            state.selectedSleeveAsset = btn.getAttribute("data-quick-sleeve");
            syncSelectedSleevePillsInDom();
            renderSleeveComparisonModalContent();
          });
        });
      }

      // Compute Strategy Sleeve Attribution across active zoom window [state.startIdx, state.endIdx]
      const s0 = state.startIdx;
      const e0 = state.endIdx;
      const totalWinDays = Math.max(1, e0 - s0 + 1);
      const inWinBlocks = (strat.blocks || []).filter((b) => b.end_idx >= s0 && b.start_idx <= e0);

      const attributionRows = SLEEVE_CATALOG.map((item) => {
        let daysHeld = 0;
        for (let i = s0; i <= e0; i++) {
          const r = strat.regimes[i];
          const a = strat.assets[i];
          const legs = parseHoldingConstituents(a, r);
          const matchLeg = legs.find((l) => l.asset === item.asset);
          if (matchLeg) {
            daysHeld += matchLeg.weight;
          }
        }
        const allocPct = (daysHeld / totalWinDays) * 100.0;
        const matchingBlocks = inWinBlocks.filter((b) => {
          const legs = parseHoldingConstituents(b.asset, b.regime);
          return legs.some((l) => l.asset === item.asset);
        });
        const bStats = computeBlockStats(matchingBlocks);
        let compMult = 1.0;
        matchingBlocks.forEach((b) => {
          compMult *= 1.0 + (b.return_pct || 0) / 100.0;
        });
        const compRetPct = (compMult - 1.0) * 100.0;

        return {
          ...item,
          daysHeld: Math.round(daysHeld * 10) / 10,
          allocPct,
          bStats,
          compRetPct,
        };
      });

      // Cross-strategy comparison at evalIdx
      const allStrats = getActiveStrategies();
      const crossStratRowsHtml = allStrats
        .map((s) => {
          const curBlk =
            s.blocks.find((b) => evalIdx >= b.start_idx && evalIdx <= b.end_idx) ||
            s.blocks[s.blocks.length - 1];
          const heldLegs = parseHoldingConstituents(curBlk.asset, curBlk.regime);
          const matchHeldLeg = heldLegs.find((l) => l.asset === selAsset);
          const isHoldingSelected = Boolean(matchHeldLeg);

          let stratDaysInSelected = 0;
          for (let i = s0; i <= e0; i++) {
            const r = s.regimes[i];
            const a = s.assets[i];
            const resLegs = parseHoldingConstituents(a, r);
            const mLeg = resLegs.find((l) => l.asset === selAsset);
            if (mLeg) {
              stratDaysInSelected += mLeg.weight;
            }
          }
          stratDaysInSelected = Math.round(stratDaysInSelected * 10) / 10;
          const stratAllocSelectedPct = (stratDaysInSelected / totalWinDays) * 100.0;

          return `
            <tr class="${isHoldingSelected ? "selected-sleeve-row" : ""}">
              <td>
                <span class="strat-cell-inner">
                  <span class="strat-dot" style="background:${s.color}"></span>
                  <strong>${s.short_label}</strong>
                  ${isHoldingSelected ? `<span class="selected-sleeve-badge">★ HOLDING ${matchHeldLeg.pct}%</span>` : ""}
                </span>
              </td>
              <td>${getPillMarkup(curBlk.regime, curBlk.asset)}</td>
              <td>${curBlk.start_date} → ${curBlk.end_date} (${curBlk.days}d)</td>
              <td class="num ${curBlk.return_pct >= 0 ? "pos-val" : "neg-val"}"><strong>${fmtPct(curBlk.return_pct, 2, true)}</strong></td>
              <td class="num ${curBlk.alpha_vs_tqqq_pct >= 0 ? "pos-val" : "neg-val"}">${fmtPct(curBlk.alpha_vs_tqqq_pct, 2, true)}</td>
              <td class="num">${stratAllocSelectedPct.toFixed(1)}% <span class="cell-sub">(${stratDaysInSelected}d in ${selSpec.label})</span></td>
            </tr>
          `;
        })
        .join("");

      bodyEl.innerHTML = `
        <div class="explainer-section">
          <div class="explainer-banner">
            <div class="banner-title">
              Highlighted Active Sleeve: <strong style="color:${selSpec.color}">${selSpec.label} — ${selSpec.name}</strong>
              <span class="selected-sleeve-badge">★ SELECTED SLEEVE</span>
              <span class="meta-chip" style="margin-left:6px">Active Holding: <strong>${blkHoldingLabel}</strong></span>
            </div>
            <p class="banner-body">
              Comparing all 14 active US &amp; Global sleeves during <strong>${strat.label}</strong>'s block from <strong>${dates[bStart]} → ${dates[bEnd]} (${bEnd - bStart + 1} trading days)</strong>.
              Strategy block return (Next-Open execution): <strong class="${blk.return_pct >= 0 ? "pos-val" : "neg-val"}">${fmtPct(blk.return_pct, 2, true)}</strong> ·
              Pure <strong>${selSpec.label}</strong> close-to-close span return: <strong class="${selectedRow.blkRet >= 0 ? "pos-val" : "neg-val"}">${fmtPct(selectedRow.blkRet, 2, true)}</strong>
              (vs TQQQ's <strong>${fmtPct(sleeveRows[0].blkRet, 2, true)}</strong>) · Active zoom window (${dates[s0]} → ${dates[e0]}): <strong class="${selectedRow.winRet >= 0 ? "pos-val" : "neg-val"}">${fmtPct(selectedRow.winRet, 2, true)}</strong>.
            </p>
          </div>

          <h3 class="subhead-title">1. Active Block &amp; Multi-Horizon % Return Comparison (${dates[bStart]} → ${dates[bEnd]})</h3>
          <div class="like-for-like-wrap">
            <table class="like-for-like-table">
              <thead>
                <tr>
                  <th scope="col">Active Sleeve &amp; Role</th>
                  <th scope="col" class="sleeve-pct-cell">Block Span % (${dates[bStart]} → ${dates[bEnd]})</th>
                  <th scope="col" class="num">Selected vs Sleeve (Δ %)</th>
                  <th scope="col" class="num">Block Max DD %</th>
                  <th scope="col" class="num">Entry Mom (${longDays}d / ${shortDays}d)</th>
                  <th scope="col" class="num">Entry 50d Ext %</th>
                  <th scope="col">3-Gate Selection Status (at Entry)</th>
                  <th scope="col" class="num">1M / 3M / 1Y Trailing % (at ${dates[evalIdx]})</th>
                </tr>
              </thead>
              <tbody>
                ${sleeveRows
                  .map((r) => {
                    const isSel = r.asset === selAsset;
                    const blkLeg = blkLegs.find((l) => l.asset === r.asset);
                    const barW = Math.min(100, Math.max(4, Math.round((Math.abs(r.blkRet) / maxAbsBlkRet) * 100)));
                    const barColor = r.blkRet >= 0 ? "#10B981" : "#F43F5E";
                    const diffSelectedVsRow = selectedRow.blkRet - r.blkRet;
                    const diffText = isSel
                      ? '<span style="color:var(--accent-primary);font-weight:600">0.00% (Baseline)</span>'
                      : `<span class="${diffSelectedVsRow >= 0 ? "pos-val" : "neg-val"}"><strong>${fmtPct(diffSelectedVsRow, 2, true)}</strong></span>`;
                    return `
                      <tr class="${isSel ? "selected-sleeve-row" : ""}" data-modal-sleeve-row="${r.asset}" style="cursor:pointer" title="Click to highlight ${r.label}">
                        <td>
                          <div class="strat-name-head">
                            ${getPillMarkup(r.regime, r.asset)}
                            <strong>${r.name}</strong>
                            ${isSel ? '<span class="selected-sleeve-badge">★ SELECTED</span>' : ""}
                            ${blkLeg ? `<span class="selected-sleeve-badge" style="background:rgba(16,185,129,0.16);border-color:rgba(16,185,129,0.45);color:#34D399">${blkLeg.pct}% IN BLOCK</span>` : ""}
                          </div>
                        </td>
                        <td class="sleeve-pct-cell">
                          <div class="sleeve-pct-bar-wrap">
                            <span class="num ${r.blkRet >= 0 ? "pos-val" : "neg-val"}"><strong>${fmtPct(r.blkRet, 2, true)}</strong></span>
                            <div class="sleeve-pct-bar-track">
                              <div class="sleeve-pct-bar-fill" style="width:${barW}%;background:${barColor}"></div>
                            </div>
                          </div>
                        </td>
                        <td class="num">${diffText}</td>
                        <td class="num ${r.blkDd < -10 ? "neg-val" : ""}">${fmtPct(r.blkDd, 2)}</td>
                        <td class="num">
                          <span class="${r.momLong > 0 ? "pos-val" : "neg-val"}">${fmtPct(r.momLong, 1, true)}</span> /
                          <span class="${r.momShort > 0 ? "pos-val" : "neg-val"}">${fmtPct(r.momShort, 1, true)}</span>
                        </td>
                        <td class="num ${r.ext50 > extCap ? "neg-val" : ""}">${fmtPct(r.ext50, 2, true)}</td>
                        <td>${r.gateBadge}</td>
                        <td class="num">
                          <span class="${r.ret1M >= 0 ? "pos-val" : "neg-val"}">${fmtPct(r.ret1M, 1, true)}</span> ·
                          <span class="${r.ret3M >= 0 ? "pos-val" : "neg-val"}">${fmtPct(r.ret3M, 1, true)}</span> ·
                          <span class="${r.ret1Y >= 0 ? "pos-val" : "neg-val"}">${fmtPct(r.ret1Y, 1, true)}</span>
                        </td>
                      </tr>
                    `;
                  })
                  .join("")}
              </tbody>
            </table>
          </div>

          <h3 class="subhead-title" style="margin-top:16px;">2. ${strat.short_label} — Active Sleeve % Allocation &amp; Block Win/Loss Breakdown (${dates[s0]} → ${dates[e0]})</h3>
          <div class="like-for-like-wrap">
            <table class="like-for-like-table">
              <thead>
                <tr>
                  <th scope="col">Active Sleeve</th>
                  <th scope="col" class="sleeve-pct-cell">% Time Allocation (${totalWinDays} Sessions)</th>
                  <th scope="col" class="num">Blocks (Wins / Losses)</th>
                  <th scope="col" class="num">Win Rate %</th>
                  <th scope="col" class="num">Avg Gain %</th>
                  <th scope="col" class="num">Avg Loss %</th>
                  <th scope="col" class="num">Net Avg / Block %</th>
                  <th scope="col" class="num">Compounded Sleeve Return %</th>
                  <th scope="col" class="num">Avg Alpha vs TQQQ %</th>
                </tr>
              </thead>
              <tbody>
                ${attributionRows
                  .map((r) => {
                    const isSel = r.asset === selAsset;
                    const bs = r.bStats;
                    const barW = Math.min(100, Math.max(2, Math.round(r.allocPct)));
                    return `
                      <tr class="${isSel ? "selected-sleeve-row" : ""}" data-modal-sleeve-row="${r.asset}" style="cursor:pointer">
                        <td>
                          <div class="strat-name-head">
                            ${getPillMarkup(r.regime, r.asset)}
                            <strong>${r.name}</strong>
                            ${isSel ? '<span class="selected-sleeve-badge">★ SELECTED</span>' : ""}
                          </div>
                        </td>
                        <td class="sleeve-pct-cell">
                          <div class="sleeve-pct-bar-wrap">
                            <span class="num"><strong>${r.allocPct.toFixed(1)}%</strong> <span style="color:var(--text-muted)">(${r.daysHeld}d)</span></span>
                            <div class="sleeve-pct-bar-track">
                              <div class="sleeve-pct-bar-fill" style="width:${barW}%;background:${r.color}"></div>
                            </div>
                          </div>
                        </td>
                        <td class="num">${bs.count > 0 ? `<strong>${bs.count}</strong> (${bs.wins}W / ${bs.losses}L)` : "0 blocks"}</td>
                        <td class="num ${bs.winRate >= 50 ? "pos-val" : ""}">${bs.count > 0 ? `${bs.winRate.toFixed(1)}%` : "—"}</td>
                        <td class="num pos-val">${bs.wins > 0 ? `+${bs.avgWin.toFixed(2)}%` : "—"}</td>
                        <td class="num neg-val">${bs.losses > 0 ? `${bs.avgLoss.toFixed(2)}%` : "—"}</td>
                        <td class="num ${bs.netAvg >= 0 ? "pos-val" : "neg-val"}">${bs.count > 0 ? `<strong>${fmtPct(bs.netAvg, 2, true)}</strong>` : "—"}</td>
                        <td class="num ${r.compRetPct >= 0 ? "pos-val" : "neg-val"}">${bs.count > 0 ? `<strong>${fmtPct(r.compRetPct, 2, true)}</strong>` : "—"}</td>
                        <td class="num ${bs.avgAlpha >= 0 ? "pos-val" : "neg-val"}">${bs.count > 0 ? fmtPct(bs.avgAlpha, 2, true) : "—"}</td>
                      </tr>
                    `;
                  })
                  .join("")}
              </tbody>
            </table>
          </div>

          <h3 class="subhead-title" style="margin-top:16px;">3. Cross-Strategy Active Sleeve Comparison at Session ${dates[evalIdx]}</h3>
          <div class="like-for-like-wrap">
            <table class="like-for-like-table">
              <thead>
                <tr>
                  <th scope="col">Strategy Profile</th>
                  <th scope="col">Active Sleeve Held (at ${dates[evalIdx]})</th>
                  <th scope="col">Active Block Span</th>
                  <th scope="col" class="num">Active Block Return %</th>
                  <th scope="col" class="num">Block vs TQQQ %</th>
                  <th scope="col" class="num">% Time in ${selSpec.label} (Window)</th>
                </tr>
              </thead>
              <tbody>
                ${crossStratRowsHtml}
              </tbody>
            </table>
          </div>
        </div>
      `;

      bodyEl.querySelectorAll("tr[data-modal-sleeve-row]").forEach((tr) => {
        tr.addEventListener("click", () => {
          state.selectedSleeveAsset = tr.getAttribute("data-modal-sleeve-row");
          syncSelectedSleevePillsInDom();
          renderSleeveComparisonModalContent();
        });
      });
    }

    function openSleeveComparisonModal(asset, regime, context = {}) {
      if (!sleeveModal || !state.raw) return;
      state.selectedSleeveAsset = asset || "TQQQ";
      state.selectedSleeveContext = context;
      syncSelectedSleevePillsInDom();
      renderSleeveComparisonModalContent();
      sleeveModal.removeAttribute("hidden");
      closeSleeveBtn?.focus();
      document.body.style.overflow = "hidden";
    }

    function closeSleeveComparisonModal() {
      if (!sleeveModal) return;
      sleeveModal.setAttribute("hidden", "");
      document.body.style.overflow = "";
    }

    closeSleeveBtn?.addEventListener("click", closeSleeveComparisonModal);
    sleeveModal?.addEventListener("click", (e) => {
      if (e.target === sleeveModal) {
        closeSleeveComparisonModal();
      }
    });

    activeSleeveHeader?.addEventListener("click", () => {
      const foc = getStrategyByKey(state.focusKey);
      if (!foc) return;
      const idx = getActiveCursorIdx();
      const blk = foc.blocks.find((b) => idx >= b.start_idx && idx <= b.end_idx) || foc.blocks[foc.blocks.length - 1];
      const ast = blk.regime === "TQQQ" ? "TQQQ" : (blk.regime === "QLD" ? "QLD" : (blk.asset || "BIL"));
      openSleeveComparisonModal(ast, blk.regime, {
        stratKey: foc.key,
        bStart: blk.start_idx,
        bEnd: blk.end_idx,
        evalIdx: idx,
      });
    });

    activeSleeveHeader?.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        activeSleeveHeader.click();
      }
    });

    // Delegated click listener for any active sleeve pill across the workbench
    document.addEventListener("click", (e) => {
      const pill = e.target.closest(".clickable-sleeve-pill[data-sleeve-asset]");
      if (!pill) return;
      // Ignore clicks inside the modal table rows since they have their own row switcher
      if (sleeveModal && sleeveModal.contains(pill) && !sleeveModal.hasAttribute("hidden")) {
        return;
      }
      e.stopPropagation();
      const asset = pill.getAttribute("data-sleeve-asset") || "TQQQ";
      const regime = pill.getAttribute("data-sleeve-regime") || "TQQQ";

      let stratKey = state.focusKey;
      let bStart = null;
      let bEnd = null;
      let evalIdx = getActiveCursorIdx();

      const cRow = pill.closest("tr[data-cstrat]");
      if (cRow) {
        stratKey = cRow.getAttribute("data-cstrat") || stratKey;
        bStart = Number(cRow.getAttribute("data-cbstart"));
        bEnd = Number(cRow.getAttribute("data-cbend"));
      } else {
        const kRow = pill.closest("tr[data-strat-key]");
        if (kRow && kRow.getAttribute("data-strat-key") !== "TQQQ" && kRow.getAttribute("data-strat-key") !== "QQQ") {
          stratKey = kRow.getAttribute("data-strat-key") || stratKey;
        }
        const rRow = pill.closest(".ribbon-label-row[data-rkey]");
        if (rRow) {
          stratKey = rRow.getAttribute("data-rkey") || stratKey;
        }
        const lRow = pill.closest("tr[data-bstart]");
        if (lRow) {
          stratKey = state.ledgerStratKey || stratKey;
          bStart = Number(lRow.getAttribute("data-bstart"));
          bEnd = Number(lRow.getAttribute("data-bend"));
          evalIdx = bStart;
        }
        const dRow = pill.closest("tr[data-dstart]");
        if (dRow) {
          bStart = Number(dRow.getAttribute("data-dstart"));
          bEnd = Number(dRow.getAttribute("data-dend"));
          evalIdx = bStart;
        }
      }

      openSleeveComparisonModal(asset, regime, {
        stratKey,
        bStart,
        bEnd,
        evalIdx,
      });
    });

    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && sleeveModal && !sleeveModal.hasAttribute("hidden")) {
        closeSleeveComparisonModal();
      }
    });

    window.addEventListener("resize", () => {
      drawRibbons();
      drawMainChart();
    });
  }

  function renderDailyNextMoveStrip() {
    const strip = document.getElementById("dailyNextMoveStrip");
    const refreshChip = document.getElementById("pagesRefreshChip");
    if (!state.raw) return;

    const dates = state.raw.dates || [];
    const latestDate = dates.length > 0 ? dates[dates.length - 1] : "—";
    const rm = state.raw.refresh_meta || {};
    const lastUtc = rm.last_refresh_utc ? rm.last_refresh_utc.replace("T", " ").replace("Z", " UTC") : null;

    if (refreshChip) {
      refreshChip.textContent = `Latest Close: ${latestDate}`;
      refreshChip.title = lastUtc
        ? `Precomputed daily via GitHub Actions · Last build: ${lastUtc}`
        : `Precomputed daily snapshot through ${latestDate}`;
    }

    if (!strip) return;
    const strats = state.raw.strategies || [];
    const pending = [];
    strats.forEach((s) => {
      const live = getStrategyLiveHolding(s);
      if (live.hasChange) {
        pending.push({ s, live });
      }
    });
    const holdCount = strats.length - pending.length;

    const statusBadge = pending.length > 0
      ? `<span class="daily-status-pill has-switches">${pending.length} Next-Open Switch${pending.length > 1 ? "es" : ""} · ${holdCount} Hold</span>`
      : `<span class="daily-status-pill all-hold">All ${strats.length} Strategies: HOLD at Next Open</span>`;

    const switchChips = pending.slice(0, 6).map(({ s, live }) => (
      `<button type="button" class="daily-switch-chip" data-jump-strat="${escapeHtml(s.key)}" title="Trigger: ${escapeHtml(live.triggerReason || "Regime transition")} · Click to inspect">
        <strong>${escapeHtml(s.short_label || s.label)}:</strong>
        <span>${escapeHtml(live.curAst)} → ${escapeHtml(live.nxtAst)}</span>
      </button>`
    )).join("");

    const moreSwitchBtn = pending.length > 0
      ? `<button type="button" class="roster-mini-btn" id="dailyFilterSwitchesBtn">${state.rosterHoldingFilter === "switch_pending" ? "Show All Strategies" : `Filter Switching (${pending.length})`}</button>`
      : "";

    const buildTag = lastUtc ? `<span class="daily-next-session">Built: <strong>${escapeHtml(lastUtc)}</strong></span>` : "";

    strip.innerHTML = `
      <div class="daily-next-left">
        <span class="daily-next-session">Signal Close: <strong>${escapeHtml(latestDate)}</strong> → Next Market Open:</span>
        ${statusBadge}
        ${switchChips}
      </div>
      <div class="daily-next-right">
        ${moreSwitchBtn}
        ${buildTag}
      </div>
    `;

    strip.querySelectorAll("[data-jump-strat]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-jump-strat");
        state.inspectKey = key;
        setWorkbenchTab("backtest");
        setFocusStrategy(key);
      });
    });

    const filterBtn = document.getElementById("dailyFilterSwitchesBtn");
    if (filterBtn) {
      filterBtn.addEventListener("click", () => {
        state.rosterHoldingFilter = state.rosterHoldingFilter === "switch_pending" ? "all" : "switch_pending";
        state.matrixScope = "all";
        setWorkbenchTab("backtest");
        renderStrategyRoster();
        renderKpiMatrix();
      });
    }
  }

  function updateRefreshChipTooltip() {
    const chip = document.getElementById("sampleRangeChip");
    if (!chip || !state.raw) return;
    const rm = state.raw.refresh_meta;
    if (rm && rm.last_refresh_utc) {
      chip.title = `Daily GitHub Pages Snapshot · Last updated: ${rm.last_refresh_utc}`;
    }
    renderDailyNextMoveStrip();
  }

  async function fetchStaticStatus() {
    const candidates = [`./api/status.json?t=${Date.now()}`, `./api/status?t=${Date.now()}`];
    for (const url of candidates) {
      try {
        const res = await fetch(url, { cache: "no-store" });
        if (res.ok) return await res.json();
      } catch (_err) {
        // Try fallback
      }
    }
    return null;
  }

  async function fetchStaticTelemetry(versionTag = "") {
    const qs = versionTag ? `?v=${encodeURIComponent(versionTag)}` : `?t=${Date.now()}`;
    const candidates = [`./api/data.json${qs}`, `./api/data${qs}`];
    for (const url of candidates) {
      try {
        const res = await fetch(url);
        if (res.ok) return await res.json();
      } catch (_err) {
        // Try fallback
      }
    }
    throw new Error("Unable to load precomputed strategy telemetry JSON");
  }

  async function loadAndRenderTelemetry(isBackgroundSync = false) {
    const statusMeta = await fetchStaticStatus();
    const versionTag = statusMeta ? (statusMeta.last_refresh_utc || statusMeta.latest_date || "") : "";
    const newData = await fetchStaticTelemetry(versionTag);
    const prevEndIdx = state.endIdx;
    const prevTotal = state.raw && state.raw.dates ? state.raw.dates.length : 0;
    const wasAtLatest = !isBackgroundSync || (prevTotal > 0 && prevEndIdx >= prevTotal - 1);

    state.raw = newData;
    if (!isBackgroundSync) {
      initStrategyRoster();
    } else {
      ensureActiveSelectionsValid();
      renderStrategyRoster();
    }
    if (state.raw && state.raw.subperiod_label) {
      const subH = document.getElementById("subperiodCagrHeader");
      if (subH) subH.textContent = state.raw.subperiod_label;
    }
    syncRegimeSelectLabels();
    const regimeSel = document.getElementById("regimePresetSelect");
    if (regimeSel) regimeSel.value = state.periodKey;
    if (wasAtLatest) {
      updatePeriodIndices();
      populateSelectMenus();
    } else {
      populateSelectMenus();
      renderKpiMatrix();
      renderRibbonLabels();
      renderCursorBlockTable();
      drawRibbons();
      drawMainChart();
      renderDivergenceInspector();
      renderLedger();
    }
    updateRefreshChipTooltip();
  }

  async function init() {
    bindEvents();
    setWorkbenchTab(state.activeTab);
    await loadAndRenderTelemetry(false);
    setWorkbenchTab(state.activeTab);

    // Poll ./api/status.json periodically so open tabs pick up new daily GitHub Pages deployments automatically
    setInterval(async () => {
      try {
        const status = await fetchStaticStatus();
        if (!status) return;
        const curRefresh = state.raw?.refresh_meta?.last_refresh_utc;
        const curLatest = state.raw?.dates?.[state.raw.dates.length - 1];
        if (
          (status.last_refresh_utc && status.last_refresh_utc !== curRefresh) ||
          (status.latest_date && status.latest_date !== curLatest)
        ) {
          await loadAndRenderTelemetry(true);
        }
      } catch (_err) {
        // Ignore transient network errors during background poll
      }
    }, 15 * 60 * 1000);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
