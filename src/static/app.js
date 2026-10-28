/* Regime Switching Strategy Workbench — Client Telemetry & Canvas Engine */
(() => {
  "use strict";

  const STATE_COLORS = {
    TQQQ: "#10B981",
    QLD: "#F59E0B",
    DEF: "#38BDF8",
  };

  const PRESET_CONFIGS = {
    low_dd: {
      exit_rvol: 24.0, exit_vr: 1.35, exit_spy: -2.5, bull_rvol_buf: 0.0, exit_credit: -4.0,
      entry_rvol: 22.0, entry_vr: 1.30, entry_spy: -2.5, entry_logic_mode: 2,
      donchian_rec_mode: 2, recovery_bounce_pct: 4.0, rerank_def_days: 0, min_hold_tqqq: 2, min_hold_def: 3,
    },
    max_ret: {
      exit_rvol: 25.0, exit_vr: 1.45, exit_spy: -3.0, bull_rvol_buf: 0.0, exit_credit: -4.0,
      entry_rvol: 22.0, entry_vr: 1.30, entry_spy: -3.0, entry_logic_mode: 2,
      donchian_rec_mode: 2, recovery_bounce_pct: 4.0, rerank_def_days: 0, min_hold_tqqq: 2, min_hold_def: 3,
    },
    weekly: {
      exit_rvol: 36.0, exit_vr: 1.45, exit_spy: -3.5, bull_rvol_buf: 0.0, exit_credit: -4.0,
      entry_rvol: 24.0, entry_vr: 1.25, entry_spy: -1.0, entry_logic_mode: 0,
      donchian_rec_mode: 2, recovery_bounce_pct: 3.0, rerank_def_days: 5, min_hold_tqqq: 1, min_hold_def: 4,
    },
  };

  const PERIOD_RANGES = {
    ALL: ["2019-01-25", "2026-10-27"],
    COVID: ["2020-01-02", "2020-09-30"],
    BEAR22: ["2021-11-15", "2023-03-31"],
    POST23: ["2023-01-01", "2026-10-27"],
    Y25_26: ["2025-01-01", "2026-10-27"],
  };

  const state = {
    raw: null,
    strategies: [],
    customStrategy: null,
    focusKey: "2state_low_dd",
    periodKey: "ALL",
    startIdx: 0,
    endIdx: 0,
    scaleMode: "log",
    showSwitchMarkers: true,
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

  function fmtDollar10k(mult) {
    const val = mult * 10000;
    if (val >= 1e6) return `$${(val / 1e6).toFixed(2)}M`;
    if (val >= 1e3) return `$${(val / 1e3).toFixed(1)}k`;
    return `$${val.toFixed(0)}`;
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

    const chip = document.getElementById("sampleRangeChip");
    if (chip) {
      chip.textContent = `${dates[c0]} → ${dates[c1]} (${c1 - c0 + 1} sessions) · next_open`;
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

    renderRibbonLabels();
    renderCursorBlockTable();
    drawRibbons();
    drawMainChart();
    renderDivergenceInspector();
    renderLedger();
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
    const strats = getActiveStrategies();
    const rowsHtml = strats.map((s) => {
      const m = s.metrics;
      const isFocused = s.key === state.focusKey;
      const ddClass = m.max_dd_pct >= -30.5 ? "pos-val" : "warn-val";
      return `
        <tr class="kpi-row ${isFocused ? "focused-row" : ""}" data-strat-key="${s.key}" title="Click to focus ${s.label} switch markers on chart">
          <td>
            <div class="strat-cell-inner">
              <span class="strat-dot" style="background:${s.color}"></span>
              <span>${s.label}</span>
              <span class="family-tag">${s.family}</span>
            </div>
          </td>
          <td class="num pos-val">+${m.total_return_pct.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%</td>
          <td class="num">${fmtDollar10k(m.final_multiple)}</td>
          <td class="num pos-val">${fmtPct(m.cagr_pct)}</td>
          <td class="num ${ddClass}">${fmtPct(m.max_dd_pct)}</td>
          <td class="num">${m.sharpe.toFixed(2)}</td>
          <td class="num">${m.calmar.toFixed(2)}</td>
          <td class="num">${m.n_transitions} <span style="color:var(--text-muted)">(${m.transitions_per_yr}/yr)</span></td>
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
          <td class="num">${fmtPct(m.cagr_2019_2022, 1)} / ${fmtPct(m.cagr_2023_2026, 1)}</td>
        </tr>
      `;
    });

    // Append TQQQ Buy & Hold Benchmark Row
    const bm = state.raw.benchmarks.TQQQ.metrics;
    rowsHtml.push(`
      <tr class="kpi-row" data-benchmark="TQQQ">
        <td>
          <div class="strat-cell-inner">
            <span class="strat-dot" style="background:#64748B"></span>
            <span style="color:var(--text-secondary)">Buy &amp; Hold TQQQ (3x Benchmark)</span>
            <span class="family-tag">Unhedged 3x</span>
          </div>
        </td>
        <td class="num">+${bm.total_return_pct.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%</td>
        <td class="num">${fmtDollar10k(bm.final_multiple)}</td>
        <td class="num">${fmtPct(bm.cagr_pct)}</td>
        <td class="num neg-val">${fmtPct(bm.max_dd_pct)}</td>
        <td class="num">${bm.sharpe.toFixed(2)}</td>
        <td class="num">${bm.calmar.toFixed(2)}</td>
        <td class="num">0 <span style="color:var(--text-muted)">(0.0/yr)</span></td>
        <td class="num">100% / 0% / 0%</td>
        <td class="num" style="color:var(--text-muted)">Passive 3x Hold</td>
      </tr>
    `);

    tbody.innerHTML = rowsHtml.join("");

    tbody.querySelectorAll("tr[data-strat-key]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const key = tr.getAttribute("data-strat-key");
        setFocusStrategy(key);
      });
    });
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
      dateChip.textContent = isPinned
        ? `Pinned Session: ${dStr} (Click ribbon to unpin)`
        : `Active Session: ${dStr} · Hover or click ribbon to lock`;
    }

    const strats = getActiveStrategies();
    tbody.innerHTML = strats
      .map((s) => {
        const blk =
          s.blocks.find((b) => idx >= b.start_idx && idx <= b.end_idx) ||
          s.blocks[s.blocks.length - 1];
        const pillCls = blk.regime === "TQQQ" ? "pill-tqqq" : blk.regime === "QLD" ? "pill-qld" : "pill-def";
        const sleeveLabel = blk.regime === "DEF" ? `DEF · ${blk.asset}` : blk.regime;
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
            <td><span class="ribbon-live-pill ${pillCls}">${sleeveLabel}</span></td>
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
        const pillClass = reg === "TQQQ" ? "pill-tqqq" : reg === "QLD" ? "pill-qld" : "pill-def";
        const pillText = reg === "DEF" ? `DEF·${ast}` : reg;
        const isFoc = s.key === state.focusKey;
        return `
          <div class="ribbon-label-row ${isFoc ? "active-focus" : ""}" data-rkey="${s.key}">
            <span class="strat-cell-inner">
              <span class="strat-dot" style="background:${s.color}"></span>
              <span>${s.short_label}</span>
            </span>
            <span class="ribbon-live-pill ${pillClass}">${pillText}</span>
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

    strats.forEach((s, r) => {
      const y0 = r * rowH;
      const barY = y0 + 4;
      const barH = rowH - 8;

      // Draw contiguous spans in [sIdx..eIdx]
      let spanStart = sIdx;
      for (let i = sIdx + 1; i <= eIdx + 1; i++) {
        if (i > eIdx || s.regimes[i] !== s.regimes[spanStart]) {
          const x1 = xOf(spanStart);
          const x2 = i <= eIdx ? xOf(i) : xOf(eIdx);
          const reg = s.regimes[spanStart];
          ctx.fillStyle = STATE_COLORS[reg] || "#10B981";
          ctx.globalAlpha = s.key === state.focusKey ? 0.88 : 0.56;
          ctx.fillRect(x1, barY, Math.max(1.2, x2 - x1), barH);

          // Draw crisp switch hairline tick at boundary
          if (spanStart > sIdx) {
            ctx.globalAlpha = 1.0;
            ctx.fillStyle = "#0B0D10";
            ctx.fillRect(x1 - 0.5, barY, 1.2, barH);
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
    const cssH = box.clientHeight || 330;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(cssW * dpr);
    canvas.height = Math.floor(cssH * dpr);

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

    const strats = getActiveStrategies();
    const tqqqBench = state.raw.benchmarks.TQQQ;
    const allSeries = [...strats, tqqqBench];

    // Normalize equity to 1.0 at sIdx for clean subperiod comparison
    let minVal = Infinity;
    let maxVal = -Infinity;
    let minDD = -35.0;

    allSeries.forEach((s) => {
      const base = s.eq[sIdx] || 1.0;
      for (let i = sIdx; i <= eIdx; i++) {
        const norm = s.eq[i] / base;
        const v = state.scaleMode === "log" ? Math.log10(Math.max(1e-4, norm)) : norm;
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
        if (s.dd[i] < minDD) minDD = s.dd[i];
      }
    });
    if (maxVal <= minVal) maxVal = minVal + 1;

    const yOfEq = (norm) => {
      const v = state.scaleMode === "log" ? Math.log10(Math.max(1e-4, norm)) : norm;
      return eqBot - ((v - minVal) / (maxVal - minVal)) * eqH;
    };
    const yOfDD = (dd) => ddTop + (Math.abs(dd) / Math.abs(minDD)) * ddH;

    // Horizontal grid lines + right-axis labels (Equity)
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
      const mult = state.scaleMode === "log" ? Math.pow(10, rawV) : rawV;
      ctx.fillText(state.scaleMode === "log" ? fmtDollar10k(mult) : `${mult.toFixed(1)}x`, cssW - 4, gy + 3);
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

    // Draw TQQQ benchmark dashed curve first
    {
      const base = tqqqBench.eq[sIdx] || 1.0;
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = "#475569";
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      for (let i = sIdx; i <= eIdx; i++) {
        const x = xOf(i);
        const y = yOfEq(tqqqBench.eq[i] / base);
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
        const y = yOfEq(s.eq[i] / base);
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
        if (!sw.is_regime_switch || sw.idx < sIdx || sw.idx > eIdx) return;
        const sx = xOf(sw.idx);
        const sy = yOfEq(foc.eq[sw.idx] / base);
        const toColor = STATE_COLORS[sw.to_regime] || "#38BDF8";

        ctx.save();
        ctx.translate(sx, sy);
        ctx.rotate(Math.PI / 4);
        ctx.fillStyle = toColor;
        ctx.strokeStyle = "#0B0D10";
        ctx.lineWidth = 1.2;
        ctx.fillRect(-3.2, -3.2, 6.4, 6.4);
        ctx.strokeRect(-3.2, -3.2, 6.4, 6.4);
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
      for (let i = sIdx; i <= eIdx; i++) {
        const yr = state.raw.dates[i].slice(0, 4);
        if (yr !== lastYear) {
          lastYear = yr;
          const x = xOf(i);
          if (x > 28 && x < cssW - padR - 20) {
            ctx.fillText(yr, x, cssH - 5);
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
    if (roDate) roDate.textContent = dStr;
    if (roSignals) {
      roSignals.textContent = `RVol-15: ${sig.rvol[idx].toFixed(1)}% · VR: ${sig.vr[idx].toFixed(2)} · SPY 200d: ${fmtPct(sig.spy_dist[idx], 1, true)} · HYG/LQD: ${fmtPct(sig.credit_chg[idx], 1, true)}`;
    }

    // Check if focus strategy switched within +/- 2 sessions of hoverIdx
    const callout = document.getElementById("switchCallout");
    const foc = getStrategyByKey(state.focusKey);
    if (callout && foc) {
      const nearSw = foc.switches.find((sw) => sw.is_regime_switch && Math.abs(sw.idx - idx) <= 2);
      if (nearSw) {
        callout.hidden = false;
        const leftPx = Math.min(rect.width - 330, Math.max(10, clientX - rect.left + 12));
        callout.style.left = `${leftPx}px`;
        callout.style.top = "12px";
        callout.innerHTML = `
          <div style="font-weight:600;color:var(--accent-primary)">${foc.short_label} Switch · ${nearSw.exec_date}</div>
          <div style="margin:2px 0"><strong>${nearSw.from_regime} (${nearSw.from_asset}) → ${nearSw.to_regime} (${nearSw.to_asset})</strong></div>
          <div style="color:var(--text-secondary)">${nearSw.trigger_reason}</div>
        `;
      } else {
        callout.hidden = true;
      }
    }

    renderRibbonLabels();
    renderCursorBlockTable();
    drawRibbons();
    drawMainChart();
  }

  function clearTimelineHover() {
    state.hoverIdx = null;
    const callout = document.getElementById("switchCallout");
    if (callout) callout.hidden = true;
    renderRibbonLabels();
    renderCursorBlockTable();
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
        const clsA = ep.regA === "TQQQ" ? "pill-tqqq" : ep.regA === "QLD" ? "pill-qld" : "pill-def";
        const clsB = ep.regB === "TQQQ" ? "pill-tqqq" : ep.regB === "QLD" ? "pill-qld" : "pill-def";
        const dCls = ep.delta >= 0 ? "pos-val" : "neg-val";
        return `
          <tr data-wstart="${ep.startIdx}" data-wend="${ep.endIdx}">
            <td>${ep.startDate} → ${ep.endDate}</td>
            <td class="num">${ep.days}d</td>
            <td><span class="ribbon-live-pill ${clsA}">${ep.regA === "DEF" ? `DEF·${ep.astA}` : ep.regA}</span></td>
            <td><span class="ribbon-live-pill ${clsB}">${ep.regB === "DEF" ? `DEF·${ep.astB}` : ep.regB}</span></td>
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

    const q = state.ledgerSearch.trim().toLowerCase();
    const filtered = strat.blocks.filter((b) => {
      if (b.end_idx < state.startIdx || b.start_idx > state.endIdx) return false;
      if (state.ledgerRegimeFilter === "TQQQ" && b.regime !== "TQQQ") return false;
      if (state.ledgerRegimeFilter === "DEF" && b.regime !== "DEF") return false;
      if (state.ledgerRegimeFilter === "QLD" && b.regime !== "QLD") return false;
      if (state.ledgerRegimeFilter === "DONCH" && !b.trigger_reason.toLowerCase().includes("donchian")) return false;
      if (q) {
        const hay = `${b.start_date} ${b.end_date} ${b.regime} ${b.asset} ${b.trigger_reason}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const defBlocks = filtered.filter((b) => b.regime === "DEF");
    const avgAlpha = defBlocks.length
      ? defBlocks.reduce((acc, b) => acc + b.alpha_vs_tqqq_pct, 0) / defBlocks.length
      : 0;

    const sumEl = document.getElementById("ledgerSummaryStrip");
    if (sumEl) {
      sumEl.innerHTML = `
        <span>Blocks Shown: <strong>${filtered.length}</strong></span>
        <span>Strategy Transitions: <strong>${strat.metrics.n_transitions} (${strat.metrics.transitions_per_yr}/yr)</strong></span>
        <span>Avg DEF Block Alpha vs TQQQ: <strong class="${avgAlpha >= 0 ? "pos-val" : "neg-val"}">${fmtPct(avgAlpha, 2, true)}</strong></span>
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
        const pillCls = b.regime === "TQQQ" ? "pill-tqqq" : b.regime === "QLD" ? "pill-qld" : "pill-def";
        const label = b.regime === "DEF" ? `DEF · ${b.asset}` : b.regime;
        return `
          <tr data-bstart="${b.start_idx}" data-bend="${b.end_idx}">
            <td class="num">${b.block_id}</td>
            <td>${b.start_date} → ${b.end_date}</td>
            <td class="num">${b.days}d</td>
            <td><span class="ribbon-live-pill ${pillCls}">${label}</span></td>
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
      applyDenomination("MAX");
    });

    // Scale mode toolbar
    document.querySelectorAll("button[data-scale]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("button[data-scale]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.scaleMode = btn.getAttribute("data-scale");
        const gLabel = document.getElementById("gutterScaleLabel");
        if (gLabel) {
          gLabel.textContent = state.scaleMode === "log" ? "Logarithmic Scale · Pinned Switch Markers" : "Linear Multiple Scale · Pinned Switch Markers";
        }
        drawMainChart();
      });
    });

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
          if (form.elements[k]) form.elements[k].value = String(v);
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
        try {
          const res = await fetch("/api/backtest", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          const data = await res.json();
          if (data.ok && data.strategy) {
            const dt = (performance.now() - t0).toFixed(0);
            if (badge) badge.textContent = `Simulated ${dt}ms`;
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

    // Canvas Mouse Wheel Zoom
    const handleCanvasWheel = (e) => {
      e.preventDefault();
      if (!state.raw) return;
      const center = state.hoverIdx !== null ? state.hoverIdx : Math.floor((state.startIdx + state.endIdx) / 2);
      const span = state.endIdx - state.startIdx + 1;
      const factor = e.deltaY < 0 ? 0.72 : 1.38;
      const newSpan = Math.max(5, Math.min(state.raw.dates.length, Math.round(span * factor)));
      const ratio = span > 0 ? (center - state.startIdx) / span : 0.5;
      const newStart = Math.max(0, Math.round(center - newSpan * ratio));
      const newEnd = Math.min(state.raw.dates.length - 1, newStart + newSpan - 1);
      setZoomWindow(newStart, newEnd);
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
      applyDenomination("MAX");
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

    window.addEventListener("resize", () => {
      drawRibbons();
      drawMainChart();
    });
  }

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

    window.addEventListener("resize", () => {
      drawRibbons();
      drawMainChart();
    });
  }

  async function init() {
    bindEvents();
    const res = await fetch("/api/data");
    state.raw = await res.json();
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
