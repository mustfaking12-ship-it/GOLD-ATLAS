/* GOLD ATLAS MT5 Auto-Trading Bot — Real-Time Web UI */

const state = {
  status: null,
  activeSymbol: "XAUUSD",
  timeframe: "H4",
  liveChart: null,
  candleSeries: null,
  overlayLines: [],
  btChart: null,
  btSeries: null,
  pfChart: null,
  goalChart: null,
  ws: null,
};

const $ = (id) => document.getElementById(id);

function showToast(msg, type = "ok") {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = msg;
  $("toastContainer").appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}

function fmtMoney(v) {
  const n = Number(v || 0);
  const sign = n < 0 ? "-" : "";
  return `${sign}$${Math.abs(n).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function fmtPrice(v) {
  if (v == null || Number.isNaN(Number(v))) return "—";
  const n = Number(v);
  const a = Math.abs(n);
  if (a < 20) return n.toFixed(5);
  if (a < 500) return n.toFixed(3);
  // Preserve 3rd decimal digit when broker uses 3-digit quotes (e.g. Exness XAUUSDm)
  const hasThird = Math.abs(n * 100 - Math.round(n * 100)) > 1e-4;
  return hasThird ? n.toFixed(3) : n.toFixed(2);
}

function fmtTime(iso) {
  if (!iso) return "—";
  return iso.replace("T", " ").slice(0, 19);
}

/* --- Tabs --- */
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "strategies") loadStrategies();
    if (btn.dataset.tab === "risk") loadRiskAndTelegram();
    if (btn.dataset.tab === "journal") loadTradesAndJournal();
    if (btn.dataset.tab === "backtest") loadBacktestRuns();
  });
});

/* --- WebSocket Live Updates --- */
function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/live`);
  state.ws = ws;

  ws.onopen = () => {
    $("wsStatusPill").className = "conn-pill online";
    $("wsStatusText").textContent = "متصل لحظياً (WebSocket)";
  };

  ws.onmessage = (ev) => {
    try {
      const payload = JSON.parse(ev.data);
      renderStatus(payload);
    } catch (e) {
      console.error("WS parse error", e);
    }
  };

  ws.onclose = () => {
    $("wsStatusPill").className = "conn-pill offline";
    $("wsStatusText").textContent = "جاري إعادة الاتصال...";
    setTimeout(connectWebSocket, 2500);
  };
}

function renderStatus(data) {
  state.status = data;
  const acc = data.account || {};
  const paper = data.paper_account || {};
  const tick = data.tick;
  const risk = data.risk_status || {};

  const ticksMap = data.ticks || {};
  const activeTick = ticksMap[state.activeSymbol] || tick;
  $("hdrSymbol").textContent = state.activeSymbol;
  $("chartSymbol").textContent = state.activeSymbol;

  if (activeTick) {
    $("hdrBid").textContent = fmtPrice(activeTick.bid);
    $("hdrAsk").textContent = fmtPrice(activeTick.ask);
    $("hdrSpread").textContent = `${activeTick.spread_points.toFixed(1)} pts`;
  }

  renderWatchlist(data.watchlist || [], ticksMap);

  const modeBadge = $("hdrAccountMode");
  modeBadge.textContent = acc.connected ? `${acc.trade_mode} #${acc.login || ""}` : "MT5 غير متصل";
  modeBadge.className = `badge ${acc.trade_mode === "REAL" ? "badge-real" : "badge-demo"}`;

  $("mt5MiniInfo").textContent = acc.connected
    ? `MT5 متصل · ${acc.server || ""} (${acc.trade_mode})`
    : `MT5 غير متصل: ${acc.last_error || ""}`;

  // Health & News blackout indicator
  const health = data.health || {};
  const up = Number(health.uptime_seconds || 0);
  const upStr = up >= 3600 ? `${Math.floor(up / 3600)}h ${Math.floor((up % 3600) / 60)}m` : `${Math.floor(up / 60)}m ${up % 60}s`;
  $("healthMiniInfo").textContent = `Uptime: ${upStr}${health.stale_quote ? " · ⚠️ سعر متوقف" : ""}`;

  const news = data.news_status || {};
  const newsBadge = $("hdrNewsBadge");
  if (news.enabled && news.in_blackout) {
    newsBadge.className = "badge badge-danger";
    newsBadge.textContent = `📰 حظر أخبار: ${news.active_event?.title || "USD High Impact"}`;
    newsBadge.classList.remove("hidden");
  } else if (news.enabled && news.next_event && news.next_event.minutes_until <= 120) {
    newsBadge.className = "badge badge-warn";
    newsBadge.textContent = `⏳ خبر بعد ${Math.round(news.next_event.minutes_until)}د: ${news.next_event.title}`;
    newsBadge.classList.remove("hidden");
  } else {
    newsBadge.classList.add("hidden");
  }

  // Mode buttons
  document.querySelectorAll("#modeGroup .mode-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === data.mode);
  });

  // Kill Switch Banner
  if (risk.kill_switch_active) {
    $("killBanner").classList.remove("hidden");
    $("killBannerReason").textContent = risk.kill_switch_reason || "";
  } else {
    $("killBanner").classList.add("hidden");
  }

  // Algo Trading Disabled Warning Banner
  const algoBanner = $("algoDisabledBanner");
  if (algoBanner) {
    if (acc.connected && !acc.trade_allowed) {
      algoBanner.classList.remove("hidden");
    } else {
      algoBanner.classList.add("hidden");
    }
  }

  // KPIs
  $("kpiServer").textContent = acc.server || "غير متصل";
  $("kpiMt5Balance").textContent = fmtMoney(acc.balance);
  $("kpiMt5Equity").textContent = fmtMoney(acc.equity);
  $("kpiMt5FreeMargin").textContent = fmtMoney(acc.margin_free);

  $("kpiPaperEquity").textContent = fmtMoney(paper.equity);
  $("kpiPaperBalance").textContent = fmtMoney(paper.balance);
  const pf = Number(paper.floating_pnl || 0);
  $("kpiPaperFloating").textContent = `${pf >= 0 ? "+" : ""}${fmtMoney(pf)}`;
  $("kpiPaperFloating").className = `mono ${pf >= 0 ? "pnl-pos" : "pnl-neg"}`;

  $("kpiDailyDd").textContent = `${Number(risk.daily_drawdown_pct || 0).toFixed(2)}%`;
  $("kpiMonthlyDd").textContent = `${Number(risk.monthly_drawdown_pct || 0).toFixed(2)}%`;
  $("kpiMaxMonthlyDd").textContent = `${Number(risk.max_monthly_loss_pct || 5).toFixed(1)}%`;
  $("kpiTotalDd").textContent = `${Number(risk.total_drawdown_pct || 0).toFixed(2)}%`;

  const positions = data.positions || [];
  $("kpiOpenCount").textContent = String(positions.length);
  const dr = Number(risk.daily_realized_pnl || 0);
  $("kpiDailyRealized").textContent = `${dr >= 0 ? "+" : ""}${fmtMoney(dr)}`;
  $("kpiDailyRealized").className = `mono ${dr >= 0 ? "pnl-pos" : "pnl-neg"}`;
  const mr = Number(risk.monthly_realized_pnl || 0);
  $("kpiMonthlyRealized").textContent = `${mr >= 0 ? "+" : ""}${fmtMoney(mr)}`;
  $("kpiMonthlyRealized").className = `mono ${mr >= 0 ? "pnl-pos" : "pnl-neg"}`;

  renderGoalAndShield(data.goal_progress || {}, risk, data.broker_symbol_map || {});
  renderOpenPositions(positions);
}

function renderGoalAndShield(goal, risk, symbolMap) {
  if (!$("goalShieldCard")) return;
  const target = Number(goal.monthly_goal_usd || 1000);
  const mTotal = Number(goal.monthly_total_pnl || 0);
  const gPct = Math.max(0, Math.min(100, Number(goal.goal_pct || 0)));
  if ($("goalTargetTitle")) $("goalTargetTitle").textContent = `$${target.toLocaleString("en-US", { maximumFractionDigits: 0 })}`;
  if ($("goalMonthlyText")) {
    $("goalMonthlyText").textContent = `${mTotal >= 0 ? "+" : ""}${fmtMoney(mTotal)} / ${fmtMoney(target)} (${gPct.toFixed(1)}%)`;
    $("goalMonthlyText").className = `mono ${mTotal >= 0 ? "pnl-pos" : "pnl-neg"}`;
  }
  if ($("goalMonthlyBar")) $("goalMonthlyBar").style.width = `${gPct}%`;
  if ($("goalMonthlyPower")) $("goalMonthlyPower").textContent = `${fmtMoney(goal.estimated_monthly_power_usd || 0)}/شهر (~${Number(goal.estimated_monthly_rate_pct || 0).toFixed(2)}%)`;
  if ($("goalRequiredBal")) $("goalRequiredBal").textContent = fmtMoney(goal.required_balance_for_goal_usd || 0);

  const dBuf = Number(risk.daily_flatten_buffer_pct ?? 3.5);
  const tBuf = Number(risk.total_flatten_buffer_pct ?? 7.5);
  const dLim = Number(risk.floating_daily_flatten_pct ?? 3.5);
  const safetyPct = dLim > 0 ? Math.max(0, Math.min(100, (dBuf / dLim) * 100)) : 100;
  if ($("shieldBufferText")) $("shieldBufferText").textContent = `متبقي يومي ${dBuf.toFixed(2)}% (حد -${dLim.toFixed(1)}%) · كلي ${tBuf.toFixed(2)}%`;
  if ($("shieldSafetyBar")) {
    $("shieldSafetyBar").style.width = `${safetyPct}%`;
    $("shieldSafetyBar").className = `radar-bar-fill ${safetyPct > 50 ? "ready" : safetyPct > 25 ? "near" : "disabled"}`;
  }
  if ($("shieldEffRisk")) $("shieldEffRisk").textContent = `${Number(risk.effective_risk_pct ?? risk.base_risk_pct ?? 0.75).toFixed(2)}%`;
  if ($("shieldMinLotCap")) $("shieldMinLotCap").textContent = risk.enable_min_lot_risk_cap ? `${Number(risk.max_actual_risk_multiplier ?? 2.5).toFixed(1)}x مفعّل` : "معطّل";

  const thrBadge = $("ddThrottleBadge");
  if (thrBadge) {
    if (risk.dd_throttled) {
      thrBadge.textContent = `🛡️ مخاطرة مقلّصة تلقائياً (${Number(risk.effective_risk_pct || 0).toFixed(2)}%)`;
      thrBadge.className = "badge badge-warn";
    } else {
      thrBadge.textContent = `✅ مخاطرة طبيعية (${Number(risk.effective_risk_pct ?? risk.base_risk_pct ?? 0.75).toFixed(2)}%)`;
      thrBadge.className = "badge badge-ok";
    }
  }
  const fsBadge = $("floatShieldBadge");
  if (fsBadge) {
    fsBadge.textContent = risk.enable_floating_equity_guard
      ? `🛡️ إغلاق عائم -${dLim.toFixed(1)}% نشط`
      : "⚠️ درع السيولة معطّل";
    fsBadge.className = `badge ${risk.enable_floating_equity_guard ? "badge-demo" : "badge-warn"}`;
  }

  const strip = $("brokerSymbolMapStrip");
  const entries = Object.values(symbolMap || {});
  if (strip && entries.length) {
    strip.innerHTML = `<span class="muted" style="font-size:0.78rem;">رموز الوسيط:</span> ` + entries
      .map((item) => {
        const label = item.aliased ? `${item.canonical} → ${item.broker_symbol}` : item.canonical;
        const ok = item.tradeable;
        return `<span class="broker-sym-pill ${ok ? "ok" : "blocked"}" title="trade_mode=${item.trade_mode} · min_lot=${item.volume_min}">${ok ? "✅" : "⛔"} ${label}</span>`;
      })
      .join("");
  }
}

function renderWatchlist(watchlist, ticksMap) {
  const strip = $("watchlistStrip");
  if (!strip || !watchlist.length) return;
  strip.innerHTML = watchlist
    .map((sym) => {
      const t = ticksMap[sym];
      const dig = t ? (t.bid < 10 ? 5 : t.bid < 500 ? 3 : 2) : 2;
      const bidTxt = t ? t.bid.toFixed(dig) : "—";
      const spTxt = t ? `${t.spread_points.toFixed(1)} pts` : "غير متاح";
      return `
      <div class="watch-pill ${sym === state.activeSymbol ? "active" : ""}" onclick="selectSymbol('${sym}')">
        <span class="w-sym">${sym}</span>
        <span class="w-bid mono">${bidTxt}</span>
        <span class="w-sp mono">Sp: ${spTxt}</span>
      </div>`;
    })
    .join("");
}

window.selectSymbol = (sym) => {
  state.activeSymbol = sym;
  if (state.status) renderStatus(state.status);
  loadChartBars(state.timeframe, sym);
};

/* --- Market Regime Readiness Radar --- */
async function loadMarketRadar(forceRefresh = false) {
  const grid = $("marketRadarGrid");
  if (!grid) return;
  try {
    const data = await api(`/api/market-radar${forceRefresh ? "?refresh=true" : ""}`);
    const isActive = data.overall_regime === "ACTIVE";
    const badge = $("radarOverallBadge");
    if (badge) {
      badge.textContent = isActive
        ? `🟢 نشط (${data.ready_assets}/${data.total_assets} أصل فوق SMA200)`
        : `🛡️ حماية رأس المال (${data.ready_assets}/${data.total_assets} جاهز)`;
      badge.className = `badge ${isActive ? "badge-ok" : "badge-demo"}`;
    }
    if ($("radarOverallTitle")) {
      $("radarOverallTitle").textContent = isActive
        ? "سوق صاعد نشط — البوت يقتنص الفرص"
        : "حماية نقدية ذكية — رأس مالك محمي خارج الهبوط";
    }
    if ($("radarOverallSub")) {
      const disabledNote =
        data.disabled_assets > 0
          ? ` · ⚠️ تنبيه: ${data.disabled_assets} أصل مغلق من الوسيط (trade_mode=0 — لا يمكن تنفيذ أوامر عليه في هذا الحساب).`
          : "";
      $("radarOverallSub").textContent = isActive
        ? `الأصول الخضراء فوق D1 SMA200 وتستقبل إشارات الدخول تلقائياً، والبقية في وضع الحماية.${disabledNote}`
        : data.closest_symbol
        ? `أقرب أصل متاح للعودة فوق خط الأمان D1 SMA200 هو ${data.closest_symbol} (يحتاج صعود +${Number(data.closest_needed_pct || 0).toFixed(2)}% فقط).${disabledNote}`
        : `جميع الأصول المتاحة أسفل D1 SMA200 حالياً.${disabledNote}`;
    }

    const assets = data.assets || [];
    if (!assets.length) {
      grid.innerHTML = `<div class="muted">لا توجد أصول مفعّلة حالياً في الاستراتيجيات.</div>`;
      return;
    }

    grid.innerHTML = assets
      .map((a) => {
        const px = fmtPrice(a.current_price);
        const s200 = fmtPrice(a.sma200);
        const gap = a.gap_pct != null ? Number(a.gap_pct) : null;
        const need = a.needed_move_pct != null ? Number(a.needed_move_pct) : null;
        const st = a.tradeable === false || a.status === "BROKER_DISABLED" ? "BROKER_DISABLED" : a.status;
        const cls = st === "BROKER_DISABLED" ? "disabled" : st === "READY" ? "ready" : st === "NEAR" ? "near" : "";
        const barCls = st === "BROKER_DISABLED" ? "disabled" : st === "READY" ? "ready" : st === "NEAR" ? "near" : "cash";
        const statusBadge =
          st === "BROKER_DISABLED"
            ? `<span class="badge badge-danger">⛔ مغلق من الوسيط</span>`
            : st === "READY"
            ? `<span class="badge badge-ok">🟢 جاهز للدخول</span>`
            : st === "NEAR"
            ? `<span class="badge badge-warn">🟡 قريب جداً</span>`
            : `<span class="badge badge-demo">🛡️ حماية كاش</span>`;
        const pctWidth =
          st === "BROKER_DISABLED" || st === "READY"
            ? 100
            : Math.max(8, Math.min(96, Math.round(100 - Math.min(92, (need || 0) * 5))));
        const needText =
          st === "BROKER_DISABLED"
            ? `التداول معطّل على هذا الوسيط (trade_mode=${a.trade_mode ?? 0})`
            : st === "READY"
            ? `فوق SMA200 بنسبة +${Math.abs(gap || 0).toFixed(2)}%`
            : `يحتاج صعود +${(need || 0).toFixed(2)}% (تحت منذ ${a.days_below_sma200} يوم)`;

        return `
        <div class="radar-tile ${cls}" onclick="selectSymbol('${a.symbol}')">
          <div class="radar-top">
            <span class="radar-sym mono">${a.aliased && a.broker_symbol ? `${a.symbol} → ${a.broker_symbol}` : a.symbol}</span>
            ${statusBadge}
          </div>
          <div class="radar-metrics mono">
            <span>السعر: <strong>${px}</strong></span>
            <span>SMA200: <strong>${s200}</strong></span>
          </div>
          <div class="radar-bar-track">
            <div class="radar-bar-fill ${barCls}" style="width:${pctWidth}%"></div>
          </div>
          <div class="radar-foot">
            <span>${needText}</span>
            <span>${a.enabled_count} استراتيجيات</span>
          </div>
        </div>`;
      })
      .join("");
  } catch (e) {
    console.warn("Market radar error:", e);
  }
}

$("btnRefreshRadar")?.addEventListener("click", () => loadMarketRadar(true));

function renderOpenPositions(positions) {
  const tbody = $("openPositionsBody");
  if (!positions.length) {
    tbody.innerHTML = `<tr><td colspan="11" class="empty">لا توجد صفقات مفتوحة حالياً</td></tr>`;
    return;
  }
  tbody.innerHTML = positions
    .map((p) => {
      const pnlClass = p.profit >= 0 ? "pnl-pos" : "pnl-neg";
      const sltp = `${fmtPrice(p.stop_loss)} / ${fmtPrice(p.take_profit)}`;
      return `
      <tr>
        <td class="mono">#${p.ticket}</td>
        <td><span class="badge ${p.mode === "LIVE" ? "badge-ok" : "badge-demo"}">${p.mode}</span></td>
        <td class="mono"><strong>${p.symbol}</strong></td>
        <td class="mono">${p.strategy_id || "manual"}</td>
        <td><span class="badge ${p.direction === "BUY" ? "badge-ok" : "badge-danger"}">${p.direction}</span></td>
        <td class="mono">${p.volume.toFixed(2)}</td>
        <td class="mono">${fmtPrice(p.entry_price)}</td>
        <td class="mono">${fmtPrice(p.current_price)}</td>
        <td class="mono">${sltp}</td>
        <td class="mono ${pnlClass}">${p.profit >= 0 ? "+" : ""}${p.profit.toFixed(2)}</td>
        <td><button class="btn btn-danger btn-sm" onclick="closePosition(${p.ticket}, '${p.mode}')">إغلاق</button></td>
      </tr>`;
    })
    .join("");
}

window.closePosition = async (ticket, mode) => {
  try {
    const res = await api(`/api/positions/${ticket}/close?mode=${mode}`, { method: "POST" });
    showToast(res.message || "تم إغلاق الصفقة", "ok");
  } catch (e) {
    showToast(e.message, "err");
  }
};

/* --- Live Candlestick Chart --- */
function initLiveChart() {
  const container = $("liveChart");
  if (!window.LightweightCharts) {
    container.innerHTML = `<div class="empty">تعذر تحميل مكتبة الشارت (تحقق من الاتصال بالإنترنت).</div>`;
    return;
  }
  state.liveChart = LightweightCharts.createChart(container, {
    layout: { background: { color: "#0b111e" }, textColor: "#9fb0c9" },
    grid: { vertLines: { color: "#172236" }, horzLines: { color: "#172236" } },
    timeScale: { timeVisible: true, secondsVisible: false, borderColor: "#1f2d47" },
    rightPriceScale: { borderColor: "#1f2d47" },
  });
  state.candleSeries = state.liveChart.addCandlestickSeries({
    upColor: "#10b981",
    downColor: "#ef4444",
    borderUpColor: "#10b981",
    borderDownColor: "#ef4444",
    wickUpColor: "#10b981",
    wickDownColor: "#ef4444",
  });
  new ResizeObserver(() => {
    if (state.liveChart) state.liveChart.applyOptions({ width: container.clientWidth, height: container.clientHeight });
  }).observe(container);
}

async function loadChartBars(tf = state.timeframe, sym = state.activeSymbol) {
  state.timeframe = tf;
  state.activeSymbol = sym;
  try {
    const data = await api(`/api/bars?symbol=${encodeURIComponent(sym)}&timeframe=${tf}&count=220`);
    if (!state.candleSeries || !data.bars.length) return;
    const candles = data.bars.map((b) => ({
      time: Math.floor(new Date(b.time_utc).getTime() / 1000),
      open: b.open,
      high: b.high,
      low: b.low,
      close: b.close,
    }));
    state.candleSeries.setData(candles);

    // Clear previous overlay price lines
    state.overlayLines.forEach((line) => state.candleSeries.removePriceLine(line));
    state.overlayLines = [];
    (data.overlays || []).forEach((ov) => {
      const line = state.candleSeries.createPriceLine({
        price: ov.price,
        color: ov.color || "#f59e0b",
        lineWidth: 2,
        lineStyle: 2,
        axisLabelVisible: true,
        title: ov.label,
      });
      state.overlayLines.push(line);
    });
  } catch (e) {
    console.error("Chart load error:", e);
  }
}

document.querySelectorAll("#tfGroup .tf-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#tfGroup .tf-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    loadChartBars(btn.dataset.tf);
  });
});
$("btnRefreshChart").addEventListener("click", () => loadChartBars(state.timeframe));

/* --- Mode Switching & Kill Switch --- */
document.querySelectorAll("#modeGroup .mode-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const mode = btn.dataset.mode;
    if (mode === "LIVE") {
      const acc = state.status?.account || {};
      $("liveModalAccountInfo").innerHTML = `
        <div>حالة MT5: <strong>${acc.connected ? "متصل" : "غير متصل"}</strong></div>
        <div>نوع الحساب: <strong>${acc.trade_mode || "UNKNOWN"}</strong> · الخادم: <strong>${acc.server || "—"}</strong></div>
        <div>الرصيد: <strong class="mono">${fmtMoney(acc.balance)}</strong> · الهامش الحر: <strong class="mono">${fmtMoney(acc.margin_free)}</strong></div>
      `;
      $("liveModal").classList.remove("hidden");
      return;
    }
    try {
      const res = await api("/api/engine/mode", {
        method: "POST",
        body: JSON.stringify({ mode, confirm_live: false }),
      });
      showToast(res.message, "ok");
    } catch (e) {
      showToast(e.message, "err");
    }
  });
});

$("btnConfirmLive").addEventListener("click", async () => {
  $("liveModal").classList.add("hidden");
  try {
    const res = await api("/api/engine/mode", {
      method: "POST",
      body: JSON.stringify({ mode: "LIVE", confirm_live: true }),
    });
    showToast(res.message, "ok");
  } catch (e) {
    showToast(e.message, "err");
  }
});
$("btnCancelLive").addEventListener("click", () => $("liveModal").classList.add("hidden"));

$("btnKillSwitch").addEventListener("click", async () => {
  if (!confirm("هل أنت متأكد من تفعيل KILL SWITCH؟ سيتم إيقاف التداول الآلي وإغلاق جميع صفقات البوت المفتوحة فوراً!")) {
    return;
  }
  try {
    const res = await api("/api/engine/kill-switch", {
      method: "POST",
      body: JSON.stringify({ close_positions: true, reason: "Manual Kill Switch triggered from Web Dashboard" }),
    });
    showToast(`تم تفعيل KILL SWITCH وإغلاق ${res.closed_positions} صفقة`, "err");
  } catch (e) {
    showToast(e.message, "err");
  }
});

$("btnResetKill").addEventListener("click", async () => {
  try {
    await api("/api/engine/reset-kill-switch", { method: "POST" });
    showToast("تم إلغاء قفل الطوارئ — يمكنك اختيار وضع التشغيل الآن", "ok");
  } catch (e) {
    showToast(e.message, "err");
  }
});

$("btnReconnectMt5").addEventListener("click", async () => {
  try {
    const res = await api("/api/mt5/reconnect", { method: "POST" });
    showToast(res.message, res.connected ? "ok" : "err");
    loadChartBars(state.timeframe);
  } catch (e) {
    showToast(e.message, "err");
  }
});

/* --- Strategies Tab --- */
async function loadStrategies() {
  const list = await api("/api/strategies");
  const grid = $("strategiesGrid");
  grid.innerHTML = list
    .map((s) => {
      const stageBadge =
        s.lifecycle_stage === "verified" ? "badge-ok" : s.lifecycle_stage === "paper" ? "badge-demo" : "badge-warn";
      const paramInputs = Object.entries(s.params)
        .map(([k, v]) => {
          if (typeof v === "boolean") {
            return `<label class="checkbox-row"><input type="checkbox" data-param="${k}" ${v ? "checked" : ""}/><span>${k}</span></label>`;
          }
          const type = typeof v === "number" ? "number" : "text";
          return `<label>${k}<input type="${type}" step="any" data-param="${k}" value="${v}"/></label>`;
        })
        .join("");

      return `
      <div class="card strat-card" data-sid="${s.strategy_id}">
        <div class="strat-head">
          <div>
            <h3>${s.name_ar}</h3>
            <div class="muted mono">${s.strategy_id} · ${s.timeframe} · Magic ${s.magic}</div>
          </div>
          <span class="badge ${stageBadge}">${s.lifecycle_stage}</span>
        </div>
        <p class="muted">${s.description_ar}</p>
        <label class="checkbox-row">
          <input type="checkbox" class="strat-enabled" ${s.enabled ? "checked" : ""} />
          <strong>تفعيل الاستراتيجية في محرك التداول</strong>
        </label>
        <label>الأصول / الأزواج المفعّلة (مفصولة بفاصلة)
          <input type="text" class="strat-symbols mono" value="${(s.symbols || ["XAUUSD"]).join(", ")}" />
        </label>
        <div class="strat-params">${paramInputs}</div>
        <button class="btn btn-gold btn-sm" onclick="saveStrategy('${s.strategy_id}')">💾 حفظ إعدادات الاستراتيجية</button>
      </div>`;
    })
    .join("");
}

window.saveStrategy = async (sid) => {
  const card = document.querySelector(`.strat-card[data-sid="${sid}"]`);
  const enabled = card.querySelector(".strat-enabled").checked;
  const symbols = card
    .querySelector(".strat-symbols")
    .value.split(",")
    .map((x) => x.trim().toUpperCase())
    .filter(Boolean);
  const params = {};
  card.querySelectorAll("[data-param]").forEach((inp) => {
    const key = inp.dataset.param;
    if (inp.type === "checkbox") params[key] = inp.checked;
    else if (inp.type === "number") params[key] = Number(inp.value);
    else params[key] = inp.value;
  });
  try {
    await api(`/api/strategies/${sid}`, {
      method: "PUT",
      body: JSON.stringify({ enabled, symbols, params }),
    });
    showToast(`تم حفظ إعدادات ${sid} (${symbols.join(", ")})`, "ok");
    loadChartBars(state.timeframe, state.activeSymbol);
  } catch (e) {
    showToast(e.message, "err");
  }
};

/* --- Backtest Lab --- */
$("backtestForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const btn = $("btnRunBacktest");
  btn.disabled = true;
  btn.textContent = "⏳ جاري سحب بيانات MT5 وتشغيل الباكتست...";
  try {
    const payload = {
      strategy_id: $("btStrategy").value,
      symbol: $("btSymbol").value,
      days_back: Number($("btDays").value),
      initial_balance: Number($("btBalance").value),
      risk_per_trade_pct: Number($("btRiskPct").value),
      commission_per_oz: Number($("btComm").value),
      slippage_per_oz: Number($("btSlip").value),
      swap_per_oz_night: Number($("btSwap").value),
      oos_split_pct: Number($("btOos").value),
    };
    const run = await api("/api/backtest/run", { method: "POST", body: JSON.stringify(payload) });
    renderBacktestResult(run);
    loadBacktestRuns();
    showToast(`اكتمل الباكتست (${run.metrics.total_trades} صفقة)`, "ok");
  } catch (e) {
    showToast(e.message, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "▶ تشغيل الباكتست الآن";
  }
});

function renderBacktestResult(run) {
  $("btResultsArea").classList.remove("hidden");
  const m = run.metrics;
  $("btRunMeta").textContent = `${run.run_id} | ${run.timeframe} | Bars: ${m.bars_analyzed} | SHA-256: ${run.config_sha256.slice(0, 14)}...`;
  const expBtn = $("btnExportBtJson");
  expBtn.href = `/api/export/backtest/${encodeURIComponent(run.run_id)}.json`;
  expBtn.classList.remove("hidden");

  const ciBadge = $("btCiBadge");
  if (m.total_trades === 0) {
    ciBadge.textContent = "لا توجد صفقات";
    ciBadge.className = "badge badge-muted";
  } else if (m.ci_includes_zero) {
    ciBadge.textContent = `⚠️ فاصل الثقة 95% يشمل الصفر [${m.ci_95_low_usd}, ${m.ci_95_high_usd}]`;
    ciBadge.className = "badge badge-warn";
  } else if (m.ci_95_low_usd > 0) {
    ciBadge.textContent = `✅ فاصل الثقة 95% موجب بالكامل [${m.ci_95_low_usd}, ${m.ci_95_high_usd}]`;
    ciBadge.className = "badge badge-ok";
  } else {
    ciBadge.textContent = `❌ فاصل الثقة 95% سالب [${m.ci_95_low_usd}, ${m.ci_95_high_usd}]`;
    ciBadge.className = "badge badge-danger";
  }

  $("btKpiGrid").innerHTML = `
    <div class="card kpi"><div class="kpi-label">صافي الربح / العائد</div><div class="kpi-value mono ${m.net_pnl_usd >= 0 ? "pnl-pos" : "pnl-neg"}">${fmtMoney(m.net_pnl_usd)}</div><div class="kpi-sub">العائد: ${m.return_pct}% · الرصيد النهائي: ${fmtMoney(m.final_balance_usd)}</div></div>
    <div class="card kpi"><div class="kpi-label">عدد الصفقات / نسبة الفوز</div><div class="kpi-value mono">${m.total_trades}</div><div class="kpi-sub">نسبة الفوز: ${m.win_rate_pct}% (${m.winning_trades} ربح / ${m.losing_trades} خسارة)</div></div>
    <div class="card kpi"><div class="kpi-label">أقصى تراجع (Max DD)</div><div class="kpi-value mono pnl-neg">${m.max_drawdown_pct}%</div><div class="kpi-sub">${fmtMoney(-m.max_drawdown_usd)}</div></div>
    <div class="card kpi"><div class="kpi-label">Profit Factor / Sharpe</div><div class="kpi-value mono">${m.profit_factor}</div><div class="kpi-sub">Sharpe: ${m.sharpe_approx} · متوسط الصفقة: ${fmtMoney(m.avg_trade_usd)}</div></div>
  `;

  const renderKv = (obj) => `
    <div class="kv-item"><div class="k">الصفقات</div><div class="v mono">${obj.total_trades}</div></div>
    <div class="kv-item"><div class="k">الصافي</div><div class="v mono ${obj.net_pnl_usd >= 0 ? "pnl-pos" : "pnl-neg"}">${fmtMoney(obj.net_pnl_usd)}</div></div>
    <div class="kv-item"><div class="k">نسبة الفوز</div><div class="v mono">${obj.win_rate_pct}%</div></div>
    <div class="kv-item"><div class="k">Profit Factor</div><div class="v mono">${obj.profit_factor}</div></div>
    <div class="kv-item"><div class="k">أقصى تراجع</div><div class="v mono">${obj.max_drawdown_pct}%</div></div>
    <div class="kv-item"><div class="k">95% CI</div><div class="v mono">[${obj.ci_95_low_usd}, ${obj.ci_95_high_usd}]</div></div>
  `;
  $("btIsSummary").innerHTML = renderKv(m.in_sample || {});
  $("btOosSummary").innerHTML = renderKv(m.out_of_sample || {});

  // Equity curve chart
  const container = $("btEquityChart");
  container.innerHTML = "";
  if (window.LightweightCharts && run.equity_curve?.length) {
    state.btChart = LightweightCharts.createChart(container, {
      layout: { background: { color: "#0b111e" }, textColor: "#9fb0c9" },
      grid: { vertLines: { color: "#172236" }, horzLines: { color: "#172236" } },
      timeScale: { timeVisible: true },
    });
    state.btSeries = state.btChart.addAreaSeries({
      lineColor: "#f59e0b",
      topColor: "rgba(245, 158, 11, 0.35)",
      bottomColor: "rgba(245, 158, 11, 0.02)",
      lineWidth: 2,
    });
    // Ensure strictly ascending timestamps
    const seen = new Set();
    const pts = [];
    for (const p of run.equity_curve) {
      const ts = Math.floor(new Date(p.time).getTime() / 1000);
      if (!seen.has(ts)) {
        seen.add(ts);
        pts.push({ time: ts, value: p.equity });
      }
    }
    pts.sort((a, b) => a.time - b.time);
    state.btSeries.setData(pts);
    state.btChart.timeScale().fitContent();
  }

  $("btTradesBody").innerHTML = (run.trades || []).length
    ? run.trades
        .slice()
        .reverse()
        .map(
          (t) => `
      <tr>
        <td class="mono">#${t.ticket}</td>
        <td><span class="badge ${t.direction === "BUY" ? "badge-ok" : "badge-danger"}">${t.direction}</span></td>
        <td class="mono">${t.volume}</td>
        <td class="mono">${fmtTime(t.opened_at)}</td>
        <td class="mono">${t.entry_price}</td>
        <td class="mono">${t.exit_price}</td>
        <td class="mono ${t.pnl_usd >= 0 ? "pnl-pos" : "pnl-neg"}">${t.pnl_usd >= 0 ? "+" : ""}${t.pnl_usd.toFixed(2)}</td>
        <td>${t.reason}</td>
      </tr>`
        )
        .join("")
    : `<tr><td colspan="8" class="empty">لا توجد صفقات في هذه الفترة</td></tr>`;
}

async function loadBacktestRuns() {
  const runs = await api("/api/backtest/runs");
  $("btRunsBody").innerHTML = runs.length
    ? runs
        .map((r) => {
          const m = r.metrics || {};
          return `
        <tr>
          <td class="mono">${r.run_id}</td>
          <td class="mono">${r.strategy_id}</td>
          <td class="mono">${r.timeframe}</td>
          <td class="mono">${m.total_trades ?? 0}</td>
          <td class="mono ${(m.net_pnl_usd || 0) >= 0 ? "pnl-pos" : "pnl-neg"}">${fmtMoney(m.net_pnl_usd)}</td>
          <td class="mono">${m.max_drawdown_pct ?? 0}%</td>
          <td class="mono">[${m.ci_95_low_usd ?? 0}, ${m.ci_95_high_usd ?? 0}]</td>
          <td><button class="btn btn-ghost btn-sm" onclick="viewBacktestRun('${r.run_id}')">عرض</button></td>
        </tr>`;
        })
        .join("")
    : `<tr><td colspan="8" class="empty">لم يتم تشغيل أي باكتست بعد</td></tr>`;
}

window.viewBacktestRun = async (runId) => {
  try {
    const run = await api(`/api/backtest/runs/${runId}`);
    renderBacktestResult(run);
  } catch (e) {
    showToast(e.message, "err");
  }
};
$("btnReloadBtRuns").addEventListener("click", loadBacktestRuns);

/* --- Multi-Asset Monthly Portfolio Backtest --- */
$("portfolioBtForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const pairs = Array.from(document.querySelectorAll("#pfPairChecks input:checked")).map((el) => ({
    strategy_id: el.dataset.sid,
    symbol: el.dataset.sym,
  }));
  if (!pairs.length) {
    showToast("اختر مساراً واحداً على الأقل", "err");
    return;
  }
  const btn = $("btnRunPortfolioBt");
  btn.disabled = true;
  btn.textContent = "⏳ جاري تشغيل محاكاة المحفظة متعددة الأصول...";
  try {
    const res = await api("/api/backtest/portfolio", {
      method: "POST",
      body: JSON.stringify({
        pairs,
        days_back: Number($("pfDays").value),
        initial_balance: Number($("pfBalance").value),
        risk_per_trade_pct: Number($("pfRiskPct").value),
        monthly_loss_cap_pct: Number($("pfMonthlyCap").value),
        prevent_overlap: false,
        prevent_same_symbol_overlap: $("pfPreventSameSym").checked,
      }),
    });
    renderPortfolioBacktest(res);
    showToast(`اكتمل باكتست المحفظة الشهرية (${res.metrics.total_trades} صفقة)`, "ok");
  } catch (e) {
    showToast(e.message, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "📊 تشغيل باكتست المحفظة الشهرية";
  }
});

function renderPortfolioBacktest(res) {
  $("pfResultsArea").classList.remove("hidden");
  const m = res.metrics;
  const ms = res.monthly_summary || m.monthly_summary || {};
  const ov = res.overlap_audit;
  $("pfKpiGrid").innerHTML = `
    <div class="card kpi"><div class="kpi-label">الصافي المجمّع / العائد</div><div class="kpi-value mono ${m.net_pnl_usd >= 0 ? "pnl-pos" : "pnl-neg"}">${fmtMoney(m.net_pnl_usd)}</div><div class="kpi-sub">العائد: ${m.return_pct}% · النهائي: ${fmtMoney(m.final_balance_usd)} · PF: ${m.profit_factor}</div></div>
    <div class="card kpi"><div class="kpi-label">📅 الاستمرارية الشهرية (Monthly Win)</div><div class="kpi-value mono pnl-pos">${ms.monthly_win_rate_pct ?? 0}%</div><div class="kpi-sub">${ms.pos_months ?? 0} / ${ms.months_active ?? 0} شهر رابح · متوسط الشهر: ${ms.avg_month_pct >= 0 ? "+" : ""}${ms.avg_month_pct ?? 0}%</div></div>
    <div class="card kpi"><div class="kpi-label">أسوأ شهر / أقصى تراجع</div><div class="kpi-value mono pnl-neg">${ms.worst_month_pct ?? 0}%</div><div class="kpi-sub">Max DD: ${m.max_drawdown_pct}% · Ret/DD: ${m.calmar_ratio} · أطول سلسلة خسارة: ${ms.max_red_streak ?? 0} شهر</div></div>
    <div class="card kpi"><div class="kpi-label">فترة الثقة 95% / الصفقات</div><div class="kpi-value mono ${!m.ci_includes_zero && m.ci_95_low_usd > 0 ? "pnl-pos" : ""}">[${m.ci_95_low_usd}, ${m.ci_95_high_usd}]</div><div class="kpi-sub">${m.ci_includes_zero ? "يشمل الصفر" : "✅ موجب بالكامل"} · ${ov.accepted_trades} صفقة (توقف شهري: ${ov.skipped_monthly_cap_trades ?? 0})</div></div>
  `;

  // Render Monthly Heatmap (latest 36 months)
  const months = (res.monthly_returns || []).slice(-36);
  $("pfMonthlyHeatmap").innerHTML = months.length
    ? months
        .map((row) => {
          const cls = row.return_pct > 0 ? "pos" : row.return_pct < 0 ? "neg" : "";
          const pnlCls = row.return_pct > 0 ? "pnl-pos" : row.return_pct < 0 ? "pnl-neg" : "";
          return `
          <div class="month-tile ${cls}">
            <div class="m-ym mono">${row.month}</div>
            <div class="m-ret mono ${pnlCls}">${row.return_pct >= 0 ? "+" : ""}${row.return_pct}%</div>
            <div class="m-trd">${row.trades} صفقة (${fmtMoney(row.pnl_usd)})</div>
          </div>`;
        })
        .join("")
    : `<div class="muted">لا توجد بيانات شهرية</div>`;

  const container = $("pfEquityChart");
  container.innerHTML = "";
  if (window.LightweightCharts && res.equity_curve?.length) {
    state.pfChart = LightweightCharts.createChart(container, {
      layout: { background: { color: "#0b111e" }, textColor: "#9fb0c9" },
      grid: { vertLines: { color: "#172236" }, horzLines: { color: "#172236" } },
      timeScale: { timeVisible: true },
    });
    const series = state.pfChart.addAreaSeries({
      lineColor: "#10b981",
      topColor: "rgba(16, 185, 129, 0.35)",
      bottomColor: "rgba(16, 185, 129, 0.02)",
      lineWidth: 2,
    });
    const byTime = new Map();
    for (const p of res.equity_curve) {
      const ts = Math.floor(new Date(p.time).getTime() / 1000);
      byTime.set(ts, p.equity);
    }
    const pts = Array.from(byTime.entries()).sort((a, b) => a[0] - b[0]).map(([time, value]) => ({ time, value }));
    series.setData(pts);
    state.pfChart.timeScale().fitContent();
  }

  $("pfStratBody").innerHTML = Object.entries(res.per_strategy || {})
    .map(
      ([sid, s]) => `
    <tr>
      <td class="mono">${sid}</td>
      <td class="mono">${s.timeframe}</td>
      <td class="mono">${s.accepted_trades} / ${s.trades}</td>
      <td class="mono ${s.accepted_pnl_usd >= 0 ? "pnl-pos" : "pnl-neg"}">${fmtMoney(s.accepted_pnl_usd)}</td>
      <td class="mono">${s.accepted_pf}</td>
    </tr>`
    )
    .join("");

  $("pfYearlyBody").innerHTML = (res.yearly || [])
    .map(
      (y) => `
    <tr>
      <td class="mono">${y.year}</td>
      <td class="mono">${y.trades}</td>
      <td class="mono">${y.wins}</td>
      <td class="mono ${y.pnl_usd >= 0 ? "pnl-pos" : "pnl-neg"}">${fmtMoney(y.pnl_usd)}</td>
    </tr>`
    )
    .join("");
}

/* --- v4.0 Personal Account Empirical Monte Carlo Goal Simulator --- */
$("goalSimForm")?.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const btn = $("btnRunGoalSim");
  btn.disabled = true;
  btn.textContent = "⏳ جاري تشغيل 500 محاكاة Monte Carlo...";
  try {
    const res = await api("/api/analytics/goal-simulator", {
      method: "POST",
      body: JSON.stringify({
        starting_balance: Number($("gsStartBal").value),
        monthly_deposit: Number($("gsMonthlyDep").value),
        risk_per_trade_pct: Number($("gsRiskPct").value),
        monthly_goal_usd: Number($("gsGoalUsd").value),
        horizon_months: Number($("gsHorizon").value),
        simulations: 500,
      }),
    });
    renderGoalSimulator(res);
    showToast("اكتملت محاكاة المسار التراكمي للحساب الشخصي!", "ok");
  } catch (e) {
    showToast(`خطأ في المحاكي: ${e.message}`, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "🚀 محاكاة المسار (500 مسار Monte Carlo)";
  }
});

function renderGoalSimulator(res) {
  $("goalSimResults").classList.remove("hidden");
  const s = res.summary || {};
  const oos = res.oos_profile || {};
  const goalUsd = Number(res.inputs?.monthly_goal_usd || 1000);
  const medMo = s.median_months_to_goal != null ? `${s.median_months_to_goal} شهراً` : `أكثر من ${res.inputs?.horizon_months} شهراً`;
  $("goalSimKpiGrid").innerHTML = `
    <div class="card kpi"><div class="kpi-label">الرصيد المطلوب لـ ${fmtMoney(goalUsd)}/شهر</div><div class="kpi-value mono">${fmtMoney(s.required_balance_for_goal_usd)}</div><div class="kpi-sub">متوسط الشهر OOS: +${oos.avg_monthly_return_pct}% (${oos.green_months_pct}% أشهر خضراء)</div></div>
    <div class="card kpi"><div class="kpi-label">الزمن الوسيط للوصول للهدف (P50)</div><div class="kpi-value mono pnl-pos">${medMo}</div><div class="kpi-sub">احتمال الوصول خلال ${res.inputs?.horizon_months} شهراً: ${s.prob_reach_goal_in_horizon_pct}%</div></div>
    <div class="card kpi"><div class="kpi-label">الرصيد المتوقع بنهاية المدة (P50)</div><div class="kpi-value mono pnl-pos">${fmtMoney(s.p50_end_balance_usd)}</div><div class="kpi-sub">دخل شهري متوقع: ${fmtMoney(s.p50_end_monthly_income_usd)}/شهر · متشائم P10: ${fmtMoney(s.p10_end_balance_usd)}</div></div>
    <div class="card kpi"><div class="kpi-label">أقصى تراجع متوقع (مع الدرع)</div><div class="kpi-value mono pnl-neg">${s.median_max_dd_pct}%</div><div class="kpi-sub">أسوأ 10% (P90 DD): ${s.p90_max_dd_pct}% · إجمالي الإيداعات: ${fmtMoney(s.total_deposited_usd)}</div></div>
  `;
  $("goalSimNote").textContent = `مبنية على ${oos.sample_months} شهراً حقيقياً Out-of-Sample (2023–2026) مع سقف خسارة شهري -${oos.monthly_loss_cap_pct}% وتقليص المخاطرة التلقائي (${oos.dd_throttling}). الرصيد المتفائل P90 بنهاية المدة: ${fmtMoney(s.p90_end_balance_usd)}.`;

  const container = $("goalSimChart");
  container.innerHTML = "";
  if (window.LightweightCharts && res.trajectory?.length) {
    state.goalChart = LightweightCharts.createChart(container, {
      layout: { background: { color: "#0b111e" }, textColor: "#9fb0c9" },
      grid: { vertLines: { color: "#172236" }, horzLines: { color: "#172236" } },
      timeScale: { timeVisible: false },
    });
    const baseEpoch = Math.floor(Date.now() / 1000);
    const makePts = (key) =>
      res.trajectory.map((pt) => ({
        time: baseEpoch + pt.month * 30 * 86400,
        value: pt[key],
      }));
    const s90 = state.goalChart.addLineSeries({ color: "#10b981", lineWidth: 2, title: "متفائل P90" });
    const s50 = state.goalChart.addLineSeries({ color: "#f59e0b", lineWidth: 3, title: "واقعي P50" });
    const s10 = state.goalChart.addLineSeries({ color: "#ef4444", lineWidth: 2, lineStyle: 2, title: "متشائم P10" });
    s90.setData(makePts("p90_balance"));
    s50.setData(makePts("p50_balance"));
    s10.setData(makePts("p10_balance"));
    state.goalChart.timeScale().fitContent();
  }
}

/* --- Risk, News & Telegram Tab --- */
async function loadRiskAndTelegram() {
  const [rk, tg, news] = await Promise.all([api("/api/risk"), api("/api/telegram"), api("/api/news")]);
  $("rkRiskPct").value = rk.risk_per_trade_pct;
  $("rkFixedLot").value = rk.fixed_lot_override ?? "";
  $("rkDailyLoss").value = rk.max_daily_loss_pct;
  $("rkMonthlyLoss").value = rk.max_monthly_loss_pct;
  $("rkTotalDd").value = rk.max_total_drawdown_pct;
  $("rkMaxSpread").value = rk.max_spread_points;
  $("rkMaxSpreadAtr").value = rk.max_spread_atr_pct;
  $("rkMaxPos").value = rk.max_open_positions;
  $("rkMaxPerSym").value = rk.max_positions_per_symbol;
  $("rkSessStart").value = rk.session_start_utc;
  $("rkSessEnd").value = rk.session_end_utc;
  $("rkMarginBuf").value = rk.min_free_margin_buffer_pct;
  $("rkQuoteAge").value = rk.max_quote_age_seconds;
  $("rkNewsBefore").value = rk.news_blackout_before_min;
  $("rkNewsAfter").value = rk.news_blackout_after_min;
  $("rkBeRR").value = rk.breakeven_trigger_rr;
  $("rkBeOffset").value = rk.breakeven_offset_usd;
  $("rkTrailStart").value = rk.trailing_start_usd;
  $("rkTrailDist").value = rk.trailing_distance_usd;
  $("rkMonthlyGoal").value = rk.monthly_goal_usd ?? 1000;
  $("rkFloatDaily").value = rk.floating_daily_flatten_pct ?? 3.5;
  $("rkFloatTotal").value = rk.floating_total_dd_flatten_pct ?? 7.5;
  $("rkThrottleDd").value = rk.dd_throttle_threshold_pct ?? 3.0;
  $("rkThrottleMult").value = rk.dd_throttle_multiplier ?? 0.5;
  $("rkMinLotMult").value = rk.max_actual_risk_multiplier ?? 2.5;

  $("rkEnableFloatGuard").checked = rk.enable_floating_equity_guard ?? true;
  $("rkEnableDdThrottle").checked = rk.enable_dd_throttling ?? true;
  $("rkEnableMinLotCap").checked = rk.enable_min_lot_risk_cap ?? true;
  $("rkAutoResumeDemo").checked = rk.auto_resume_demo_live ?? false;
  $("rkEnableBe").checked = rk.enable_breakeven;
  $("rkEnableTrail").checked = rk.enable_trailing_stop;
  $("rkFreeMargin").checked = rk.enable_free_margin_check;
  $("rkNewsFilter").checked = rk.enable_news_filter;
  $("rkPreventOverlap").checked = rk.prevent_strategy_overlap;
  $("rkEnableSession").checked = rk.enable_session_filter;
  $("rkAllowReal").checked = rk.allow_live_on_real_account;

  $("tgEnabled").checked = tg.enabled;
  $("tgToken").value = tg.bot_token || "";
  $("tgChatId").value = tg.chat_id || "";
  $("tgNotifyTrades").checked = tg.notify_trades;
  $("tgNotifyKill").checked = tg.notify_kill_switch;
  $("tgNotifySignals").checked = tg.notify_signals;

  renderNewsEvents(news.events || []);
}

function renderNewsEvents(events) {
  $("newsEventsBody").innerHTML = events.length
    ? events
        .map(
          (ev) => `
      <tr>
        <td>${ev.title}</td>
        <td class="mono">${ev.currency}</td>
        <td><span class="badge ${ev.impact === "HIGH" ? "badge-danger" : "badge-warn"}">${ev.impact}</span></td>
        <td class="mono">${fmtTime(ev.event_time_utc)}</td>
        <td class="muted">${ev.source}</td>
        <td><button class="btn btn-danger btn-sm" onclick="deleteNewsEvent(${ev.id})">حذف</button></td>
      </tr>`
        )
        .join("")
    : `<tr><td colspan="6" class="empty">لا توجد أحداث اقتصادية مسجلة</td></tr>`;
}

window.deleteNewsEvent = async (id) => {
  try {
    await api(`/api/news/${id}`, { method: "DELETE" });
    showToast("تم حذف الحدث الاقتصادي", "ok");
    const news = await api("/api/news");
    renderNewsEvents(news.events || []);
  } catch (e) {
    showToast(e.message, "err");
  }
};

$("newsAddForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const rawDt = $("newsTimeUtc").value;
  if (!rawDt) return;
  const isoUtc = rawDt.endsWith("Z") ? rawDt : `${rawDt}:00Z`;
  try {
    await api("/api/news", {
      method: "POST",
      body: JSON.stringify({
        title: $("newsTitle").value.trim(),
        currency: "USD",
        impact: $("newsImpact").value,
        event_time_utc: isoUtc,
      }),
    });
    $("newsTitle").value = "";
    showToast("تمت إضافة الحدث إلى تقويم الحظر", "ok");
    const news = await api("/api/news");
    renderNewsEvents(news.events || []);
  } catch (e) {
    showToast(e.message, "err");
  }
});

$("btnRefreshNewsFeed").addEventListener("click", async () => {
  const btn = $("btnRefreshNewsFeed");
  btn.disabled = true;
  try {
    const res = await api("/api/news/refresh", { method: "POST" });
    showToast(res.message, res.ok ? "ok" : "err");
    const news = await api("/api/news");
    renderNewsEvents(news.events || []);
  } catch (e) {
    showToast(e.message, "err");
  } finally {
    btn.disabled = false;
  }
});

$("riskForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const fixedVal = $("rkFixedLot").value.trim();
  const payload = {
    risk_per_trade_pct: Number($("rkRiskPct").value),
    fixed_lot_override: fixedVal ? Number(fixedVal) : null,
    max_daily_loss_pct: Number($("rkDailyLoss").value),
    max_monthly_loss_pct: Number($("rkMonthlyLoss").value),
    max_total_drawdown_pct: Number($("rkTotalDd").value),
    max_spread_points: Number($("rkMaxSpread").value),
    max_spread_atr_pct: Number($("rkMaxSpreadAtr").value),
    max_open_positions: Number($("rkMaxPos").value),
    max_positions_per_symbol: Number($("rkMaxPerSym").value),
    session_start_utc: Number($("rkSessStart").value),
    session_end_utc: Number($("rkSessEnd").value),
    min_free_margin_buffer_pct: Number($("rkMarginBuf").value),
    max_quote_age_seconds: Number($("rkQuoteAge").value),
    news_blackout_before_min: Number($("rkNewsBefore").value),
    news_blackout_after_min: Number($("rkNewsAfter").value),
    breakeven_trigger_rr: Number($("rkBeRR").value),
    breakeven_offset_usd: Number($("rkBeOffset").value),
    trailing_start_usd: Number($("rkTrailStart").value),
    trailing_distance_usd: Number($("rkTrailDist").value),
    monthly_goal_usd: Number($("rkMonthlyGoal").value),
    floating_daily_flatten_pct: Number($("rkFloatDaily").value),
    floating_total_dd_flatten_pct: Number($("rkFloatTotal").value),
    dd_throttle_threshold_pct: Number($("rkThrottleDd").value),
    dd_throttle_multiplier: Number($("rkThrottleMult").value),
    max_actual_risk_multiplier: Number($("rkMinLotMult").value),
    enable_floating_equity_guard: $("rkEnableFloatGuard").checked,
    enable_dd_throttling: $("rkEnableDdThrottle").checked,
    enable_min_lot_risk_cap: $("rkEnableMinLotCap").checked,
    auto_resume_demo_live: $("rkAutoResumeDemo").checked,
    enable_breakeven: $("rkEnableBe").checked,
    enable_trailing_stop: $("rkEnableTrail").checked,
    enable_free_margin_check: $("rkFreeMargin").checked,
    enable_news_filter: $("rkNewsFilter").checked,
    prevent_strategy_overlap: $("rkPreventOverlap").checked,
    enable_session_filter: $("rkEnableSession").checked,
    allow_live_on_real_account: $("rkAllowReal").checked,
  };
  try {
    await api("/api/risk", { method: "PUT", body: JSON.stringify(payload) });
    showToast("تم حفظ إعدادات المخاطر ودرع الحماية بنجاح", "ok");
  } catch (e) {
    showToast(e.message, "err");
  }
});

window.applyRiskPreset = async (presetName) => {
  try {
    const res = await api(`/api/risk/preset/${presetName}`, { method: "POST" });
    await loadRiskAndTelegram();
    showToast(`تم تطبيق قالب المخاطر (${res.preset}) بنجاح!`, "ok");
  } catch (e) {
    showToast(e.message, "err");
  }
};

async function saveTelegramConfig() {
  const payload = {
    enabled: $("tgEnabled").checked,
    bot_token: $("tgToken").value.trim(),
    chat_id: $("tgChatId").value.trim(),
    notify_trades: $("tgNotifyTrades").checked,
    notify_kill_switch: $("tgNotifyKill").checked,
    notify_signals: $("tgNotifySignals").checked,
  };
  await api("/api/telegram", { method: "PUT", body: JSON.stringify(payload) });
}

$("telegramForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  try {
    await saveTelegramConfig();
    showToast("تم حفظ إعدادات تيليغرام", "ok");
  } catch (e) {
    showToast(e.message, "err");
  }
});

$("btnTestTelegram").addEventListener("click", async () => {
  try {
    await saveTelegramConfig();
    const res = await api("/api/telegram/test", { method: "POST" });
    showToast(res.message || "تم إرسال رسالة الاختبار إلى تيليغرام!", "ok");
  } catch (e) {
    showToast(`فشل تيليغرام: ${e.message}`, "err");
  }
});

$("btnResetPaper1000").addEventListener("click", async () => {
  try {
    await api("/api/engine/paper-reset?balance=1000", { method: "POST" });
    showToast("تم ضبط رصيد المحفظة الورقية على $1,000", "ok");
  } catch (e) {
    showToast(e.message, "err");
  }
});

$("btnResetPaper").addEventListener("click", async () => {
  try {
    await api("/api/engine/paper-reset?balance=10000", { method: "POST" });
    showToast("تمت إعادة ضبط المحفظة الورقية إلى $10,000", "ok");
  } catch (e) {
    showToast(e.message, "err");
  }
});

$("btnDemoSelfTest").addEventListener("click", async () => {
  const acc = state.status?.account || {};
  if (acc.trade_mode !== "DEMO") {
    showToast(`ممنوع! هذا الاختبار يعمل فقط على حسابات DEMO (الحساب الحالي: ${acc.trade_mode || "غير متصل"})`, "err");
    return;
  }
  if (!confirm("سيتم فتح صفقة اختبارية بحجم 0.01 لوت على حساب MT5 DEMO وتعديل وقفها وإغلاقها فوراً للتحقق من التنفيذ والمزامنة. متابعة؟")) {
    return;
  }
  const btn = $("btnDemoSelfTest");
  const out = $("demoSelfTestOutput");
  btn.disabled = true;
  btn.textContent = "⏳ جاري اختبار التنفيذ الحي...";
  try {
    const res = await api("/api/mt5/demo-selftest", {
      method: "POST",
      body: JSON.stringify({ confirm_demo_test: true, volume: 0.01 }),
    });
    out.classList.remove("hidden");
    out.innerHTML = `
      <div><strong>✅ نجح اختبار التنفيذ الحي على DEMO (#${res.ticket})</strong></div>
      <div class="mono">الدخول: ${res.entry_price} | الإغلاق: ${res.close_price} | الانزلاق: ${res.entry_slippage}</div>
      <div>المزامنة في SQLite: <strong>${res.synced_to_db ? "✅ تم التحديث تلقائياً" : "⚠️ قيد المراجعة"}</strong></div>
    `;
    showToast("اكتمل اختبار التنفيذ والمزامنة على DEMO بنجاح!", "ok");
  } catch (e) {
    out.classList.remove("hidden");
    out.innerHTML = `<div class="pnl-neg">❌ فشل الاختبار: ${e.message}</div>`;
    showToast(e.message, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "🧪 اختبار تنفيذ Demo حي (0.01 لوت)";
  }
});

/* --- Trades & Decision Journal Tab --- */
async function loadTradesAndJournal() {
  const [trades, journal] = await Promise.all([api("/api/trades?limit=100"), api("/api/journal?limit=120")]);
  $("tradesHistoryBody").innerHTML = trades.length
    ? trades
        .map(
          (t) => `
      <tr>
        <td class="mono">#${t.ticket}</td>
        <td><span class="badge ${t.mode === "LIVE" ? "badge-ok" : "badge-demo"}">${t.mode}</span></td>
        <td class="mono"><strong>${t.symbol}</strong></td>
        <td class="mono">${t.strategy_id}</td>
        <td><span class="badge ${t.direction === "BUY" ? "badge-ok" : "badge-danger"}">${t.direction}</span></td>
        <td class="mono">${Number(t.volume).toFixed(2)}</td>
        <td class="mono">${fmtPrice(t.fill_price)}</td>
        <td class="mono">${t.close_price ? fmtPrice(t.close_price) : "—"}</td>
        <td class="mono">${fmtPrice(t.slippage || 0)}</td>
        <td class="mono ${t.pnl >= 0 ? "pnl-pos" : "pnl-neg"}">${t.pnl >= 0 ? "+" : ""}${Number(t.pnl).toFixed(2)}</td>
        <td><span class="badge ${t.status === "OPEN" ? "badge-warn" : "badge-muted"}">${t.status}</span></td>
        <td>${t.close_reason || "—"}</td>
      </tr>`
        )
        .join("")
    : `<tr><td colspan="12" class="empty">لا توجد صفقات مسجلة بعد</td></tr>`;

  $("journalBody").innerHTML = journal.length
    ? journal
        .map((j) => {
          const actBadge =
            j.action === "ENTER_LONG"
              ? "badge-ok"
              : j.action === "ENTER_SHORT"
              ? "badge-danger"
              : j.action === "RISK_BLOCKED" || j.action === "KILL_SWITCH"
              ? "badge-warn"
              : "badge-muted";
          return `
        <tr>
          <td class="mono">${fmtTime(j.timestamp_utc)}</td>
          <td><span class="badge badge-demo">${j.mode}</span></td>
          <td class="mono"><strong>${j.symbol}</strong></td>
          <td class="mono">${j.strategy_id}</td>
          <td><span class="badge ${actBadge}">${j.action}</span></td>
          <td class="mono">${j.bid ? `${fmtPrice(j.bid)} / ${fmtPrice(j.ask)}` : "—"}</td>
          <td class="mono">${j.spread_points != null ? Number(j.spread_points).toFixed(1) : "—"}</td>
          <td>${j.risk_approved ? "✅" : `⛔ ${j.risk_reason}`}</td>
          <td>${j.reason}${j.invalidation_rule ? ` — <span class="muted">${j.invalidation_rule}</span>` : ""}</td>
        </tr>`;
        })
        .join("")
    : `<tr><td colspan="9" class="empty">لا توجد قرارات مسجلة بعد — سيُسجل أول قرار عند إغلاق الشمعة القادمة</td></tr>`;
}
$("btnReloadJournal").addEventListener("click", loadTradesAndJournal);

/* --- Boot --- */
initLiveChart();
document.querySelectorAll("#tfGroup .tf-btn").forEach((b) => b.classList.toggle("active", b.dataset.tf === state.timeframe));
loadChartBars(state.timeframe, state.activeSymbol);
loadMarketRadar();
connectWebSocket();
setInterval(() => loadChartBars(state.timeframe, state.activeSymbol), 30000);
setInterval(() => loadMarketRadar(false), 60000);
