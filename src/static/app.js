/* Regime Switching Strategy Workbench — Client Telemetry & Canvas Engine */
(() => {
  "use strict";

  const STATE_COLORS = {
    TQQQ: "#10B981",
    QLD: "#F59E0B",
    DEF: "#38BDF8",
  };

  const DEF_SLEEVE_COLORS = {
    TLT: { base: "#38BDF8", alt: "#0284C7", border: "#7DD3FC", text: "#041C32", name: "20+ Year Treasuries" },
    GLD: { base: "#FBBF24", alt: "#D97706", border: "#FDE68A", text: "#3E2602", name: "Gold Trust" },
    XLU: { base: "#2DD4BF", alt: "#0D9488", border: "#99F6E4", text: "#042F2E", name: "Utilities Sector" },
    XLE: { base: "#FB923C", alt: "#EA580C", border: "#FED7AA", text: "#431407", name: "Energy Sector" },
    BIL: { base: "#A5B4FC", alt: "#6366F1", border: "#C7D2FE", text: "#1E1B4B", name: "1-3 Mo T-Bills Cash" },
    DEFAULT: { base: "#38BDF8", alt: "#0284C7", border: "#7DD3FC", text: "#041C32", name: "Defensive Sleeve" },
  };

  function getDefSpec(asset) {
    return DEF_SLEEVE_COLORS[asset] || DEF_SLEEVE_COLORS.DEFAULT;
  }

  function getPillMarkup(reg, ast) {
    if (reg === "TQQQ") {
      return `<span class="ribbon-live-pill pill-tqqq">TQQQ</span>`;
    }
    if (reg === "QLD") {
      return `<span class="ribbon-live-pill pill-qld">QLD</span>`;
    }
    const spec = getDefSpec(ast);
    const label = ast ? `DEF·${ast}` : "DEF";
    return `<span class="ribbon-live-pill pill-def" style="color:${spec.base};background:${spec.base}18;border:1px solid ${spec.base}45">${label}</span>`;
  }

  const PRESET_CONFIGS = {
    low_dd: {
      exit_rvol: 24.0, exit_vr: 1.35, exit_spy: -2.5, bull_rvol_buf: 0.0, exit_credit: -4.0,
      entry_rvol: 22.0, entry_vr: 1.30, entry_spy: -2.5, entry_logic_mode: 2,
      donchian_rec_mode: 2, recovery_bounce_pct: 4.0, recovery_timeout_days: 25, rerank_def_days: 0, min_hold_tqqq: 2, min_hold_def: 3,
    },
    max_ret: {
      exit_rvol: 25.0, exit_vr: 1.45, exit_spy: -3.0, bull_rvol_buf: 0.0, exit_credit: -4.0,
      entry_rvol: 22.0, entry_vr: 1.30, entry_spy: -3.0, entry_logic_mode: 2,
      donchian_rec_mode: 2, recovery_bounce_pct: 4.0, recovery_timeout_days: 25, rerank_def_days: 0, min_hold_tqqq: 2, min_hold_def: 3,
    },
    weekly: {
      exit_rvol: 36.0, exit_vr: 1.45, exit_spy: -3.5, bull_rvol_buf: 0.0, exit_credit: -4.0,
      entry_rvol: 24.0, entry_vr: 1.25, entry_spy: -1.0, entry_logic_mode: 0,
      donchian_rec_mode: 2, recovery_bounce_pct: 3.0, recovery_timeout_days: 25, rerank_def_days: 5, min_hold_tqqq: 1, min_hold_def: 4,
    },
    rsi: {
      exit_rvol: 32.0, exit_vr: 1.40, exit_spy: -3.0, bull_rvol_buf: 0.0, exit_credit: -4.0,
      entry_rvol: 28.0, entry_vr: 1.25, entry_spy: -2.0, entry_logic_mode: 2,
      donchian_rec_mode: 2, recovery_bounce_pct: 3.5, recovery_timeout_days: 25, rerank_def_days: 21, min_hold_tqqq: 1, min_hold_def: 3,
      use_rsi_entry: true, entry_rsi_min: 36.0, use_spy50_exit: false, exit_spy50: -1.5, use_flight_safety_exit: false, exit_flight_safety: 4.5,
    },
    macro: {
      exit_rvol: 34.0, exit_vr: 1.45, exit_spy: -3.0, bull_rvol_buf: 0.0, exit_credit: -4.0,
      entry_rvol: 30.0, entry_vr: 1.25, entry_spy: -2.0, entry_logic_mode: 2,
      donchian_rec_mode: 2, recovery_bounce_pct: 4.0, recovery_timeout_days: 25, rerank_def_days: 21, min_hold_tqqq: 1, min_hold_def: 3,
      use_rsi_entry: false, entry_rsi_min: 35.0, use_spy50_exit: false, exit_spy50: -1.5, use_flight_safety_exit: true, exit_flight_safety: 4.5,
    },
    all_weather: {
      exit_rvol: 33.0, exit_vr: 1.45, exit_spy: -3.0, bull_rvol_buf: 0.0, exit_credit: -4.0,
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

    const curBadge = getPillMarkup(curReg, curAst);
    if (!hasChange) {
      const tooltip = `Holding ${curAst || curReg} sustained (no regime change)`;
      return `
        <td class="state-col-cell">
          <div class="holding-state-wrap" title="${tooltip}">
            <span class="state-change-container no-transition">${curBadge}</span>
          </div>
        </td>
      `;
    }

    const nxtBadge = getPillMarkup(nxtReg, nxtAst);
    const trigDisplay = trigger || "Regime transition rule triggered";
    const headerTitle = `${curAst || curReg} → ${nxtAst || nxtReg}`;

    return `
      <td class="state-col-cell">
        <div class="holding-state-wrap" title="Trigger: ${trigDisplay}">
          <span class="state-change-container has-transition">
            ${curBadge}
            <span class="state-arrow-icon" aria-hidden="true">→</span>
            ${nxtBadge}
            <span class="state-trigger-badge" title="${trigDisplay}">ⓘ</span>
          </span>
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
    const tbody = document.getElementById("kpiMatrixBody");
    if (!tbody || !state.raw) return;
    const strats = getActiveStrategies();
    strats.forEach((s) => {
      const row = tbody.querySelector(`tr[data-strat-key="${s.key}"]`);
      if (row) {
        const stateCell = row.querySelector(".state-col-cell");
        if (stateCell) {
          stateCell.outerHTML = renderHoldingStateHtml(s, idx);
        }
      }
    });
  }

  const state = {
    raw: null,
    strategies: [],
    customStrategy: null,
    focusKey: "2state_low_dd",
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
    divAKey: "2state_low_dd",
    divBKey: "3state_orig",
    ledgerStratKey: "2state_low_dd",
    ledgerRegimeFilter: "ALL",
    ledgerSearch: "",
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

    // Window peak-to-trough drawdown within [sIdx, eIdx]
    let peak = eqArr[sIdx];
    let max_dd = 0.0;
    for (let i = sIdx; i <= eIdx; i++) {
      if (eqArr[i] > peak) peak = eqArr[i];
      const dd = (eqArr[i] / peak - 1.0) * 100.0;
      if (dd < max_dd) max_dd = dd;
    }

    // Daily returns within window for Sharpe
    let sumR = 0.0;
    let sumR2 = 0.0;
    let countR = 0;
    for (let i = sIdx + 1; i <= eIdx; i++) {
      const r = eqArr[i] / eqArr[i - 1] - 1.0;
      sumR += r;
      sumR2 += r * r;
      countR++;
    }
    let sharpe = 0.0;
    if (countR > 1) {
      const mean = sumR / countR;
      const variance = Math.max(1e-12, (sumR2 - countR * mean * mean) / (countR - 1));
      const std = Math.sqrt(variance);
      sharpe = (mean / std) * Math.sqrt(252);
    }
    const calmar = max_dd < 0 ? cagr_pct / Math.abs(max_dd) : 0.0;

    // Regimes & transitions within window
    let n_transitions = 0;
    let tqqq_days = 0;
    let qld_days = 0;
    let def_days = 0;

    if (regimesArr && regimesArr.length > 0) {
      for (let i = sIdx; i <= eIdx; i++) {
        const reg = regimesArr[i];
        if (reg === "TQQQ") tqqq_days++;
        else if (reg === "QLD") qld_days++;
        else def_days++;

        if (i > sIdx && regimesArr[i] !== regimesArr[i - 1]) {
          n_transitions++;
        }
      }
    } else {
      tqqq_days = n + 1;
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
      n_transitions,
      transitions_per_yr,
      pct_tqqq,
      pct_qld,
      pct_def,
      cagr_h1,
      cagr_h2,
    };
  }

  function getActiveStrategies() {
    if (!state.raw) return [];
    const list = [...state.raw.strategies];
    if (state.customStrategy) {
      list.unshift(state.customStrategy);
    }
    return list;
  }

  function getStrategyByKey(key) {
    return getActiveStrategies().find((s) => s.key === key) || getActiveStrategies()[0];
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

    const strats = getActiveStrategies();
    const rowsHtml = strats.map((s) => {
      const m = computeWindowMetrics(s.eq, s.dd, s.regimes, sIdx, eIdx);
      const sBlocks = (s.blocks || []).filter((b) => !(b.end_idx < sIdx || b.start_idx > eIdx));
      const bStats = computeBlockStats(sBlocks);
      const tStats = computeBlockStats(sBlocks.filter((b) => b.regime === "TQQQ"));
      const dStats = computeBlockStats(sBlocks.filter((b) => b.regime === "DEF"));
      const winTooltip = `Regime Blocks in Window (${sBlocks.length} blocks):\n• Win Rate: ${bStats.winRate.toFixed(1)}% (${bStats.wins}W / ${bStats.losses}L)\n• Average Gain: +${bStats.avgWin.toFixed(2)}%\n• Average Loss: ${bStats.avgLoss.toFixed(2)}%\n• Payoff Ratio: ${bStats.payoff.toFixed(2)}x\n\nBy Block Type:\n• TQQQ (3x): Win Rate ${tStats.winRate.toFixed(1)}% (${tStats.wins}W / ${tStats.losses}L) · Avg Gain +${tStats.avgWin.toFixed(2)}% · Avg Loss ${tStats.avgLoss.toFixed(2)}%\n• DEF (Sleeve): Win Rate ${dStats.winRate.toFixed(1)}% (${dStats.wins}W / ${dStats.losses}L) · Avg Gain +${dStats.avgWin.toFixed(2)}% · Avg Loss ${dStats.avgLoss.toFixed(2)}%`;
      const rob = s.robustness || {};
      const isFocused = s.key === state.focusKey;
      const ddClass = m.max_dd_pct >= -30.5 ? "pos-val" : "warn-val";

      const bootStr = rob.boot_cagr_p5 !== undefined
        ? `${fmtPct(rob.boot_cagr_p5, 0)} / ${fmtPct(rob.boot_cagr_p50, 0)} <span style="color:var(--text-muted)">(${fmtPct(rob.boot_max_dd_p95_worst, 0)})</span>`
        : "—";

      const stabCls = rob.param_cliff_flag ? "warn-val" : "pos-val";
      const stabStr = rob.stability_ratio !== undefined
        ? `<span class="${stabCls}">${(rob.stability_ratio * 100).toFixed(0)}%</span> · <span title="Deflated Sharpe Ratio (Multiple Testing)">DSR ${(rob.dsr || 0).toFixed(2)}</span>`
        : "—";

      const shuffStr = rob.shuff_p_value !== undefined
        ? `<span class="${rob.shuff_p_value < 0.05 ? 'pos-val' : ''}" title="Target Shuffling Monte Carlo Permutation Test (Aronson 2006)">p=${rob.shuff_p_value.toFixed(3)}</span>`
        : "—";
      const noiseStr = rob.noise_cagr_retention !== undefined
        ? `<span class="${rob.noise_cagr_retention >= 0.80 ? 'pos-val' : 'warn-val'}" title="Noise & Slippage Retention">${(rob.noise_cagr_retention * 100).toFixed(0)}% ret</span>`
        : "—";
      const alphaSign = (rob.crisis_alpha || 0) >= 0 ? "+" : "";
      const crisisAlphaStr = rob.crisis_alpha !== undefined
        ? `<span class="${(rob.crisis_alpha || 0) >= 0 ? 'pos-val' : 'neg-val'}" title="Crisis Alpha vs TQQQ">${alphaSign}${Number(rob.crisis_alpha).toFixed(1)}% α</span>`
        : "—";
      const guardStr = `${shuffStr} · ${noiseStr} · ${crisisAlphaStr}`;

      const retSign = m.total_return_pct >= 0 ? "+" : "";
      const retCls = m.total_return_pct >= 0 ? "pos-val" : "neg-val";
      const cagrCls = m.cagr_pct >= 0 ? "pos-val" : "neg-val";

      return `
        <tr class="kpi-row ${isFocused ? "focused-row" : ""}" data-strat-key="${s.key}" title="Click to focus ${s.label} switch markers on chart">
          <td>
            <div class="strat-cell-inner">
              <span class="strat-dot" style="background:${s.color}"></span>
              <span>${s.label}</span>
            </div>
          </td>
          ${renderHoldingStateHtml(s, getActiveCursorIdx())}
          <td class="num ${retCls}">${retSign}${m.total_return_pct.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%</td>
          <td class="num">${fmtDollar1k(m.final_1k)}</td>
          <td class="num ${cagrCls}">${fmtPct(m.cagr_pct)}</td>
          <td class="num ${ddClass}">${fmtPct(m.max_dd_pct)}</td>
          <td class="num" title="${winTooltip}">
            <strong class="${bStats.winRate >= 50 ? 'pos-val' : 'warn-val'}">${bStats.winRate.toFixed(1)}%</strong>
            <div class="sub-block-stat">TQQQ ${tStats.winRate.toFixed(0)}% · DEF ${dStats.winRate.toFixed(0)}%</div>
          </td>
          <td class="num" title="Average % Gain of Winning Blocks:\n• All: +${bStats.avgWin.toFixed(2)}%\n• TQQQ: +${tStats.avgWin.toFixed(2)}%\n• DEF: +${dStats.avgWin.toFixed(2)}%">
            <strong class="gain-val">+${bStats.avgWin.toFixed(2)}%</strong>
            <div class="sub-block-stat">TQQQ +${tStats.avgWin.toFixed(1)}% · DEF +${dStats.avgWin.toFixed(1)}%</div>
          </td>
          <td class="num" title="Average % Loss of Losing Blocks:\n• All: ${bStats.avgLoss.toFixed(2)}%\n• TQQQ: ${tStats.avgLoss.toFixed(2)}%\n• DEF: ${dStats.avgLoss.toFixed(2)}%">
            <strong class="loss-val">${bStats.avgLoss.toFixed(2)}%</strong>
            <div class="sub-block-stat">TQQQ ${tStats.avgLoss.toFixed(1)}% · DEF ${dStats.avgLoss.toFixed(1)}%</div>
          </td>
          <td class="num">${m.sharpe.toFixed(2)}</td>
          <td class="num">${m.calmar.toFixed(2)}</td>
          <td class="num" title="${m.n_transitions} regime switches in active window (${m.transitions_per_yr}/yr)">
            ${m.n_transitions} <span style="color:var(--text-muted)">(${m.transitions_per_yr}/yr)</span>
          </td>
          <td class="num">
            <div class="alloc-bar-inline">
              <span>${m.pct_tqqq.toFixed(0)}% / ${m.pct_qld.toFixed(0)}% / ${m.pct_def.toFixed(0)}%</span>
              <span class="alloc-track">
                <span style="width:${m.pct_tqqq}%;background:var(--state-tqqq)"></span>
                <span style="width:${m.pct_qld}%;background:var(--state-qld)"></span>
                <span style="width:${m.pct_def}%;background:var(--state-def)"></span>
              </span>
            </div>
          </td>
          <td class="num">${fmtPct(m.cagr_h1, 1)} / ${fmtPct(m.cagr_h2, 1)}</td>
          <td class="num">${bootStr}</td>
          <td class="num">${stabStr}</td>
          <td class="num">${guardStr}</td>
        </tr>
      `;
    });

    // Append TQQQ Buy & Hold Benchmark Row (Computed dynamically for active window)
    if (state.raw.benchmarks && state.raw.benchmarks.TQQQ) {
      const bmT = computeWindowMetrics(state.raw.benchmarks.TQQQ.eq, state.raw.benchmarks.TQQQ.dd, null, sIdx, eIdx);
      const retSignT = bmT.total_return_pct >= 0 ? "+" : "";
      const retClsT = bmT.total_return_pct >= 0 ? "pos-val" : "neg-val";
      const cagrClsT = bmT.cagr_pct >= 0 ? "pos-val" : "neg-val";

      rowsHtml.push(`
        <tr class="kpi-row" data-benchmark="TQQQ">
          <td>
            <div class="strat-cell-inner">
              <span class="strat-dot" style="background:#64748B"></span>
              <span style="color:var(--text-secondary)">Buy &amp; Hold TQQQ (3x Benchmark)</span>
            </div>
          </td>
          ${renderHoldingStateHtml({ isBenchmark: true, key: "TQQQ" }, getActiveCursorIdx())}
          <td class="num ${retClsT}">${retSignT}${bmT.total_return_pct.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%</td>
          <td class="num">${fmtDollar1k(bmT.final_1k)}</td>
          <td class="num ${cagrClsT}">${fmtPct(bmT.cagr_pct)}</td>
          <td class="num neg-val">${fmtPct(bmT.max_dd_pct)}</td>
          <td class="num" style="color:var(--text-muted)">100% (1 blk)</td>
          <td class="num" style="color:var(--text-muted)">—</td>
          <td class="num" style="color:var(--text-muted)">—</td>
          <td class="num">${bmT.sharpe.toFixed(2)}</td>
          <td class="num">${bmT.calmar.toFixed(2)}</td>
          <td class="num">0 <span style="color:var(--text-muted)">(0.0/yr)</span></td>
          <td class="num">100% / 0% / 0%</td>
          <td class="num">${fmtPct(bmT.cagr_h1, 1)} / ${fmtPct(bmT.cagr_h2, 1)}</td>
          <td class="num" style="color:var(--text-muted)">Benchmark Ref</td>
          <td class="num" style="color:var(--text-muted)">N/A</td>
          <td class="num" style="color:var(--text-muted)">Benchmark Ref</td>
        </tr>
      `);
    }

    // Append QQQ Buy & Hold Benchmark Row (Computed dynamically for active window)
    if (state.raw.benchmarks && state.raw.benchmarks.QQQ) {
      const bmQ = computeWindowMetrics(state.raw.benchmarks.QQQ.eq, state.raw.benchmarks.QQQ.dd, null, sIdx, eIdx);
      const retSignQ = bmQ.total_return_pct >= 0 ? "+" : "";
      const retClsQ = bmQ.total_return_pct >= 0 ? "pos-val" : "neg-val";
      const cagrClsQ = bmQ.cagr_pct >= 0 ? "pos-val" : "neg-val";

      rowsHtml.push(`
        <tr class="kpi-row" data-benchmark="QQQ">
          <td>
            <div class="strat-cell-inner">
              <span class="strat-dot" style="background:#38BDF8;border:1px dashed #38BDF8"></span>
              <span style="color:var(--text-secondary)">Buy &amp; Hold QQQ (1x Benchmark)</span>
            </div>
          </td>
          ${renderHoldingStateHtml({ isBenchmark: true, key: "QQQ" }, getActiveCursorIdx())}
          <td class="num ${retClsQ}">${retSignQ}${bmQ.total_return_pct.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%</td>
          <td class="num">${fmtDollar1k(bmQ.final_1k)}</td>
          <td class="num ${cagrClsQ}">${fmtPct(bmQ.cagr_pct)}</td>
          <td class="num neg-val">${fmtPct(bmQ.max_dd_pct)}</td>
          <td class="num" style="color:var(--text-muted)">100% (1 blk)</td>
          <td class="num" style="color:var(--text-muted)">—</td>
          <td class="num" style="color:var(--text-muted)">—</td>
          <td class="num">${bmQ.sharpe.toFixed(2)}</td>
          <td class="num">${bmQ.calmar.toFixed(2)}</td>
          <td class="num">0 <span style="color:var(--text-muted)">(0.0/yr)</span></td>
          <td class="num" style="color:var(--text-muted)">100% QQQ (1x)</td>
          <td class="num">${fmtPct(bmQ.cagr_h1, 1)} / ${fmtPct(bmQ.cagr_h2, 1)}</td>
          <td class="num" style="color:var(--text-muted)">Benchmark Ref</td>
          <td class="num" style="color:var(--text-muted)">N/A</td>
          <td class="num" style="color:var(--text-muted)">Benchmark Ref</td>
        </tr>
      `);
    }

    tbody.innerHTML = rowsHtml.join("");

    tbody.querySelectorAll("tr[data-strat-key]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const key = tr.getAttribute("data-strat-key");
        setFocusStrategy(key);
      });
    });

    renderKpiBlockSummary(state.focusKey);
  }

  function renderKpiBlockSummary(stratKey) {
    const el = document.getElementById("kpiBlockSummaryStrip");
    if (!el || !state.raw) return;
    const s = getStrategyByKey(stratKey || state.focusKey);
    if (!s) {
      el.innerHTML = "";
      return;
    }
    const sIdx = state.startIdx !== null && state.startIdx !== undefined ? state.startIdx : 0;
    const eIdx = state.endIdx !== null && state.endIdx !== undefined ? state.endIdx : state.raw.dates.length - 1;
    const sBlocks = (s.blocks || []).filter((b) => !(b.end_idx < sIdx || b.start_idx > eIdx));
    const allStats = computeBlockStats(sBlocks);
    const tStats = computeBlockStats(sBlocks.filter((b) => b.regime === "TQQQ"));
    const dStats = computeBlockStats(sBlocks.filter((b) => b.regime === "DEF"));
    const qStats = computeBlockStats(sBlocks.filter((b) => b.regime === "QLD"));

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
      '<span class="ribbon-live-pill pill-def">DEF (Defensive Sleeve)</span>',
      dStats
    );
    const qCard = qStats.count > 0 ? renderSummaryCard(
      "QLD 2x Buffer",
      '<span class="ribbon-live-pill pill-qld">QLD (2x Buffer)</span>',
      qStats
    ) : "";
    const aCard = renderSummaryCard(
      "All Regime Blocks Combined",
      '<span class="ribbon-live-pill" style="color:#A78BFA;background:#A78BFA18;border:1px solid #A78BFA45">ALL REGIME BLOCKS</span>',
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
            ${getPillMarkup(reg, ast)}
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
    const totalH = strats.length * rowH;
    const cssW = box.clientWidth || 900;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(cssW * dpr);
    canvas.height = Math.floor(totalH * dpr);
    canvas.style.height = `${totalH}px`;

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, totalH);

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
        const astChange = !isEnd && s.regimes[spanStart] === "DEF" && s.assets && s.assets[i] !== s.assets[spanStart];

        if (isEnd || regChange || astChange) {
          const x1 = xOf(spanStart);
          const x2 = i <= eIdx ? xOf(i) : xOf(eIdx);
          const blockW = Math.max(1.2, x2 - x1);
          const reg = s.regimes[spanStart];
          const ast = (s.assets && s.assets[spanStart]) || "DEF";

          let fillColor = STATE_COLORS[reg] || "#10B981";
          let defSpec = null;

          if (reg === "DEF") {
            defSpec = getDefSpec(ast);
            fillColor = (defBlockSeq % 2 === 0) ? defSpec.base : defSpec.alt;
            defBlockSeq++;
          }

          ctx.fillStyle = fillColor;
          ctx.globalAlpha = s.key === state.focusKey ? 0.90 : 0.60;
          ctx.fillRect(x1, barY, blockW, barH);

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

          // If DEF block is wide enough, render asset ticker badge text inside
          if (reg === "DEF" && blockW >= 20 && defSpec) {
            const fontSz = blockW >= 34 ? 10 : 9;
            ctx.font = `700 ${fontSz}px 'IBM Plex Mono', monospace`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillStyle = defSpec.text;
            ctx.globalAlpha = s.key === state.focusKey ? 0.95 : 0.85;
            const textX = x1 + blockW / 2;
            const textY = barY + barH / 2;
            ctx.fillText(ast, textX, textY);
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
    const tqqqBench = state.raw.benchmarks ? state.raw.benchmarks.TQQQ : null;
    const qqqBench = state.raw.benchmarks ? state.raw.benchmarks.QQQ : null;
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
    strats.forEach((s) => {
      for (let i = sIdx; i <= eIdx; i++) {
        if (s.dd && s.dd[i] < minDD) minDD = s.dd[i];
      }
    });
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
      ctx.restore();
    }

    // Draw TQQQ benchmark dashed curve
    if (tqqqBench) {
      const baseT = tqqqBench.eq[sIdx] || 1.0;
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = "#64748B";
      ctx.lineWidth = 1.15;
      ctx.globalAlpha = 0.75;
      ctx.beginPath();
      for (let i = sIdx; i <= eIdx; i++) {
        const x = xOf(i);
        const y = yOfEq(1000.0 * (tqqqBench.eq[i] / baseT));
        if (i === sIdx) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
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

    const opts = strats.map((s) => `<option value="${s.key}">${s.short_label}</option>`).join("");
    if (selA) {
      selA.innerHTML = opts;
      selA.value = strats.some((s) => s.key === state.divAKey) ? state.divAKey : strats[0].key;
    }
    if (selB) {
      selB.innerHTML = opts;
      selB.value = strats.some((s) => s.key === state.divBKey) ? state.divBKey : "3state_orig";
    }
    if (selL) {
      selL.innerHTML = opts;
      selL.value = strats.some((s) => s.key === state.ledgerStratKey) ? state.ledgerStratKey : state.focusKey;
    }
  }

  function renderDivergenceInspector() {
    if (!state.raw) return;
    const sA = getStrategyByKey(state.divAKey);
    const sB = getStrategyByKey(state.divBKey);
    if (!sA || !sB) return;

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
    if (sumStrip) {
      sumStrip.innerHTML = `
        <span>Divergence Windows: <strong>${episodes.length}</strong></span>
        <span>Sessions Diverged: <strong>${totalDivDays}</strong></span>
        <span>${sA.short_label} Win Rate: <strong class="pos-val">${episodes.length ? Math.round((winsA * 100) / episodes.length) : 0}% (${winsA}/${episodes.length})</strong></span>
      `;
    }

    const tbody = document.getElementById("divergenceTableBody");
    if (!tbody) return;
    if (episodes.length === 0) {
      tbody.innerHTML = `<tr><td colspan="7" class="loading-cell">Strategies held identical regime states across this window.</td></tr>`;
      return;
    }

    tbody.innerHTML = episodes
      .slice()
      .reverse()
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
    if (!strat) return;

    // 1. Identify all blocks within active zoom range
    const inWindowBlocks = (strat.blocks || []).filter(
      (b) => !(b.end_idx < state.startIdx || b.start_idx > state.endIdx)
    );

    // 2. Filter blocks for table view based on user regime filter / search
    const q = state.ledgerSearch.trim().toLowerCase();
    const filtered = inWindowBlocks.filter((b) => {
      if (state.ledgerRegimeFilter === "TQQQ" && b.regime !== "TQQQ") return false;
      if (state.ledgerRegimeFilter === "DEF" && b.regime !== "DEF") return false;
      if (state.ledgerRegimeFilter === "QLD" && b.regime !== "QLD") return false;
      if (state.ledgerRegimeFilter === "DONCH" && !b.trigger_reason.toLowerCase().includes("donchian")) return false;
      if (["TLT", "GLD", "XLU", "XLE", "BIL"].includes(state.ledgerRegimeFilter) && (b.regime !== "DEF" || b.asset !== state.ledgerRegimeFilter)) return false;
      if (q) {
        const hay = `${b.start_date} ${b.end_date} ${b.regime} ${b.asset} ${b.trigger_reason}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    // 3. Compute detailed Win/Loss and Gain/Loss statistics per block type
    const allStats = computeBlockStats(inWindowBlocks);
    const tqqqStats = computeBlockStats(inWindowBlocks.filter((b) => b.regime === "TQQQ"));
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
      '<span class="ribbon-live-pill pill-def">DEF (Defensive Sleeve)</span>',
      defStats,
      defStats.avgAlpha ? ` · Alpha: <strong class="${defStats.avgAlpha >= 0 ? 'pos-val' : 'neg-val'}">${fmtPct(defStats.avgAlpha, 1, true)}</strong>` : ""
    );

    const qldCard = hasQld ? renderStatCard(
      "QLD 2x Buffer",
      '<span class="ribbon-live-pill pill-qld">QLD (2x Buffer)</span>',
      qldStats
    ) : "";

    const allCard = renderStatCard(
      "All Regime Blocks Combined",
      '<span class="ribbon-live-pill" style="color:#A78BFA;background:#A78BFA18;border:1px solid #A78BFA45">ALL REGIME BLOCKS</span>',
      allStats
    );

    const defPillsHtml = defAssetStats
      .map((s) => {
        const spec = getDefSpec(s.asset);
        return `
          <span class="def-pill-stat" title="${spec.name}: ${s.wins}W / ${s.losses}L (${s.winRate.toFixed(1)}% Win), Avg Gain +${s.avgWin.toFixed(2)}%, Avg Loss ${s.avgLoss.toFixed(2)}%, Net ${fmtPct(s.netAvg, 2, true)}">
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

    const sumEl = document.getElementById("ledgerSummaryStrip");
    if (sumEl) {
      sumEl.innerHTML = `
        <div class="block-stats-grid">
          ${tqqqCard}
          ${defCard}
          ${qldCard}
          ${allCard}
        </div>
        ${defAssetStats.length > 0 ? `
          <div class="def-breakdown-strip">
            <span class="def-breakdown-title">Defensive Assets:</span>
            ${defPillsHtml}
          </div>
        ` : ""}
        ${filterInfo}
      `;
    }

    const tbody = document.getElementById("ledgerTableBody");
    if (!tbody) return;
    if (filtered.length === 0) {
      tbody.innerHTML = `<tr><td colspan="8" class="loading-cell">No regime blocks match the active filter criteria.</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .slice()
      .reverse()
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

    // Live Custom 2-State Form Submission
    const form = document.getElementById("paramForm");
    const clearBtn = document.getElementById("clearCustomBtn");
    if (form) {
      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const badge = document.getElementById("labLatencyBadge");
        const t0 = performance.now();
        const fd = new FormData(form);
        const payload = Object.fromEntries(fd.entries());
        payload.use_rsi_entry = form.elements["use_rsi_entry"] ? form.elements["use_rsi_entry"].checked : false;
        payload.use_spy50_exit = form.elements["use_spy50_exit"] ? form.elements["use_spy50_exit"].checked : false;
        payload.use_flight_safety_exit = form.elements["use_flight_safety_exit"] ? form.elements["use_flight_safety_exit"].checked : false;
        try {
          const res = await fetch("/api/backtest", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          const data = await res.json();
          if (data.ok && data.strategy) {
            const dt = (performance.now() - t0).toFixed(0);
            const rob = data.strategy.robustness;
            const robSummary = rob ? ` · Stab ${(rob.stability_ratio * 100).toFixed(0)}% · Crisis α ${rob.crisis_alpha >= 0 ? '+' : ''}${(rob.crisis_alpha || 0).toFixed(0)}%` : "";
            if (badge) badge.textContent = `Simulated ${dt}ms${robSummary}`;
            state.customStrategy = data.strategy;
            state.focusKey = "2state_custom";
            state.divAKey = "2state_custom";
            state.ledgerStratKey = "2state_custom";
            if (clearBtn) clearBtn.hidden = false;
            populateSelectMenus();
            setFocusStrategy("2state_custom");
            renderDivergenceInspector();
          }
        } catch (err) {
          if (badge) badge.textContent = "Error";
        }
      });
    }

    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        state.customStrategy = null;
        clearBtn.hidden = true;
        state.focusKey = "2state_low_dd";
        state.divAKey = "2state_low_dd";
        state.ledgerStratKey = "2state_low_dd";
        populateSelectMenus();
        setFocusStrategy("2state_low_dd");
        renderDivergenceInspector();
      });
    }

    // Canvas Mouse Wheel: Zoom when Ctrl is held, Pan Left/Right otherwise
    const handleCanvasWheel = (e) => {
      e.preventDefault();
      if (!state.raw) return;

      const totalLen = state.raw.dates.length;
      const span = state.endIdx - state.startIdx + 1;

      if (e.ctrlKey || e.metaKey) {
        // Zoom in/out ONLY when Control (or Cmd on macOS) is held
        const center = state.hoverIdx !== null ? state.hoverIdx : Math.floor((state.startIdx + state.endIdx) / 2);
        const factor = e.deltaY < 0 ? 0.72 : 1.38;
        const newSpan = Math.max(5, Math.min(totalLen, Math.round(span * factor)));
        const ratio = span > 0 ? (center - state.startIdx) / span : 0.5;
        const newStart = Math.max(0, Math.round(center - newSpan * ratio));
        const newEnd = Math.min(totalLen - 1, newStart + newSpan - 1);
        setZoomWindow(newStart, newEnd);
      } else {
        // Normal wheel scrolling: PAN HORIZONTALLY LEFT AND RIGHT
        const delta = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
        if (delta === 0) return;

        // Proportional horizontal shift step (~3.5% of visible span, min 2 sessions, max 80)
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

    window.addEventListener("resize", () => {
      drawRibbons();
      drawMainChart();
    });
  }

  async function init() {
    bindEvents();
    const res = await fetch("/api/data");
    state.raw = await res.json();
    if (state.raw && state.raw.subperiod_label) {
      const subH = document.getElementById("subperiodCagrHeader");
      if (subH) subH.textContent = state.raw.subperiod_label;
    }
    syncRegimeSelectLabels();
    const regimeSel = document.getElementById("regimePresetSelect");
    if (regimeSel) regimeSel.value = state.periodKey;
    updatePeriodIndices();
    populateSelectMenus();
    renderKpiMatrix();
    renderRibbonLabels();
    renderCursorBlockTable();
    drawRibbons();
    drawMainChart();
    renderDivergenceInspector();
    renderLedger();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
