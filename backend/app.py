"""FastAPI application with REST API, WebSocket live stream, and static Web UI."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from .backtester import Backtester
from .config import DB_PATH, FRONTEND_DIR
from .database import Database
from .goal_simulator import run_personal_goal_simulation
from .models import (
    BacktestRequest,
    BotMode,
    DemoSelfTestRequest,
    GoalSimulatorRequest,
    KillSwitchRequest,
    ModeChangeRequest,
    NewsEventCreate,
    PortfolioBacktestRequest,
    RiskConfig,
    StrategyUpdateRequest,
    TelegramConfig,
)
from .mt5_bridge import BaseMT5Bridge, LiveMT5Bridge
from .news_filter import NewsFilter
from .portfolio_backtester import PortfolioBacktester
from .risk_manager import RiskManager
from .strategies.registry import StrategyRegistry
from .trading_engine import TradingEngine
from .telegram_notifier import TelegramNotifier


def _configure_logging() -> None:
    ga_logger = logging.getLogger("gold_atlas")
    if not ga_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S"))
        ga_logger.addHandler(handler)
    ga_logger.setLevel(logging.INFO)
    ga_logger.propagate = False


def create_app(
    bridge: Optional[BaseMT5Bridge] = None,
    db_path: Path = DB_PATH,
    start_loop: bool = True,
) -> FastAPI:
    _configure_logging()
    db = Database(db_path=db_path)

    saved_risk = db.get_setting("risk_config")
    risk_cfg = RiskConfig(**saved_risk) if saved_risk else RiskConfig()
    risk_manager = RiskManager(risk_cfg)

    saved_tg = db.get_setting("telegram_config")
    tg_cfg = TelegramConfig(**saved_tg) if saved_tg else TelegramConfig()
    telegram = TelegramNotifier(tg_cfg)

    mt5_bridge = bridge if bridge is not None else LiveMT5Bridge()
    news_filter = NewsFilter(db)
    registry = StrategyRegistry(db)
    backtester = Backtester(mt5_bridge, registry, db)
    portfolio_backtester = PortfolioBacktester(backtester)
    engine = TradingEngine(mt5_bridge, db, registry, risk_manager, telegram, news_filter=news_filter)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if mt5_bridge.is_mock or not start_loop:
            mt5_bridge.connect()
        if start_loop:
            await engine.start()
        try:
            yield
        finally:
            await engine.stop()
            mt5_bridge.disconnect()

    app = FastAPI(title="GOLD ATLAS MT5 Trader", version="4.1.0", lifespan=lifespan)

    # Expose internals on app.state for tests & debugging
    app.state.db = db
    app.state.bridge = mt5_bridge
    app.state.registry = registry
    app.state.risk_manager = risk_manager
    app.state.telegram = telegram
    app.state.news_filter = news_filter
    app.state.backtester = backtester
    app.state.portfolio_backtester = portfolio_backtester
    app.state.engine = engine

    # --- Health & Status ---
    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        return engine.get_status_payload()

    @app.get("/api/market-radar")
    def get_market_radar(refresh: bool = Query(default=False)) -> dict[str, Any]:
        return engine.get_market_radar(force_refresh=refresh)

    @app.post("/api/mt5/reconnect")
    async def reconnect_mt5() -> dict[str, Any]:
        def _do_reconnect() -> tuple[bool, str, dict[str, Any]]:
            mt5_bridge.disconnect()
            ok, msg = mt5_bridge.connect()
            engine.invalidate_broker_caches()
            return ok, msg, mt5_bridge.get_account_snapshot().model_dump()

        ok, msg, acc_dump = await asyncio.to_thread(_do_reconnect)
        return {"connected": ok, "message": msg, "account": acc_dump}

    @app.get("/api/symbols")
    def list_symbols() -> list[dict[str, Any]]:
        out = []
        for sym in engine.get_watchlist():
            spec = mt5_bridge.get_symbol_spec(sym)
            tick = mt5_bridge.get_tick(sym)
            out.append(
                {
                    "symbol": sym,
                    "spec": spec.model_dump(),
                    "tick": tick.model_dump() if tick else None,
                }
            )
        return out

    @app.get("/api/bars")
    def get_bars(
        symbol: Optional[str] = Query(default=None),
        timeframe: str = Query(default="M5"),
        count: int = Query(default=200, ge=20, le=1000),
    ) -> dict[str, Any]:
        sym = (symbol or mt5_bridge.symbol).upper()
        tf = timeframe.upper()
        bars = mt5_bridge.get_bars(tf, count=count, symbol=sym)
        overlays = []
        for s in registry.enabled_strategies():
            if s.timeframe.upper() == tf and sym in s.symbols and len(bars) > 2:
                overlays.extend(s.get_chart_overlays(bars[:-1]))
        return {
            "symbol": sym,
            "timeframe": tf,
            "bars": [b.model_dump() for b in bars],
            "overlays": overlays,
        }

    # --- Engine Controls ---
    @app.post("/api/engine/mode")
    def change_mode(req: ModeChangeRequest) -> dict[str, Any]:
        ok, msg = engine.set_mode(req.mode, confirm_live=req.confirm_live)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        return {"ok": True, "mode": engine.mode.value, "message": msg}

    @app.post("/api/engine/kill-switch")
    async def kill_switch(req: KillSwitchRequest) -> dict[str, Any]:
        return await engine.trigger_kill_switch(close_positions=req.close_positions, reason=req.reason)

    @app.post("/api/engine/reset-kill-switch")
    def reset_kill_switch() -> dict[str, Any]:
        return engine.reset_kill_switch()

    @app.post("/api/engine/paper-reset")
    def reset_paper_balance(balance: float = Query(default=10000.0, ge=100.0, le=1_000_000.0)) -> dict[str, Any]:
        engine._paper_balance = float(balance)
        db.set_setting("paper_balance", engine._paper_balance)
        return {"ok": True, "paper_balance": engine._paper_balance}

    # --- Strategies ---
    @app.get("/api/strategies")
    def list_strategies() -> list[dict[str, Any]]:
        return [item.model_dump() for item in registry.list_items()]

    @app.put("/api/strategies/{strategy_id}")
    def update_strategy(strategy_id: str, req: StrategyUpdateRequest) -> dict[str, Any]:
        try:
            updated = registry.update(strategy_id, req)
            return updated.model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    # --- Risk Settings ---
    @app.get("/api/risk")
    def get_risk() -> dict[str, Any]:
        return risk_manager.config.model_dump()

    @app.put("/api/risk")
    def update_risk(cfg: RiskConfig) -> dict[str, Any]:
        risk_manager.update_config(cfg)
        db.set_setting("risk_config", cfg.model_dump())
        return cfg.model_dump()

    @app.post("/api/risk/preset/{preset_name}")
    def apply_risk_preset(preset_name: str) -> dict[str, Any]:
        presets: dict[str, dict[str, Any]] = {
            "personal_balanced": {
                "risk_per_trade_pct": 0.75,
                "max_daily_loss_pct": 3.5,
                "max_monthly_loss_pct": 5.0,
                "max_total_drawdown_pct": 10.0,
                "max_open_positions": 4,
                "max_positions_per_symbol": 1,
                "enable_floating_equity_guard": True,
                "floating_daily_flatten_pct": 3.5,
                "floating_total_dd_flatten_pct": 7.5,
                "enable_dd_throttling": True,
                "dd_throttle_threshold_pct": 3.0,
                "dd_throttle_multiplier": 0.5,
                "enable_min_lot_risk_cap": True,
                "max_actual_risk_multiplier": 2.5,
            },
            "personal_growth": {
                "risk_per_trade_pct": 1.0,
                "max_daily_loss_pct": 3.5,
                "max_monthly_loss_pct": 6.0,
                "max_total_drawdown_pct": 12.0,
                "max_open_positions": 4,
                "max_positions_per_symbol": 2,
                "enable_floating_equity_guard": True,
                "floating_daily_flatten_pct": 3.5,
                "floating_total_dd_flatten_pct": 8.0,
                "enable_dd_throttling": True,
                "dd_throttle_threshold_pct": 3.0,
                "dd_throttle_multiplier": 0.5,
                "enable_min_lot_risk_cap": True,
                "max_actual_risk_multiplier": 2.5,
            },
            "conservative": {
                "risk_per_trade_pct": 0.5,
                "max_daily_loss_pct": 2.5,
                "max_monthly_loss_pct": 4.0,
                "max_total_drawdown_pct": 8.0,
                "max_open_positions": 3,
                "max_positions_per_symbol": 1,
                "enable_floating_equity_guard": True,
                "floating_daily_flatten_pct": 3.0,
                "floating_total_dd_flatten_pct": 6.5,
                "enable_dd_throttling": True,
                "dd_throttle_threshold_pct": 2.5,
                "dd_throttle_multiplier": 0.5,
                "enable_min_lot_risk_cap": True,
                "max_actual_risk_multiplier": 2.0,
            },
        }
        key = preset_name.strip().lower()
        if key not in presets:
            raise HTTPException(status_code=400, detail=f"Unknown risk preset '{preset_name}'. Valid: {list(presets)}")
        merged = {**risk_manager.config.model_dump(), **presets[key]}
        new_cfg = RiskConfig(**merged)
        risk_manager.update_config(new_cfg)
        db.set_setting("risk_config", new_cfg.model_dump())
        return {"ok": True, "preset": key, "config": new_cfg.model_dump()}

    # --- Personal Account Growth & $1,000/Month Goal Simulator ---
    @app.post("/api/analytics/goal-simulator")
    def simulate_personal_goal(req: GoalSimulatorRequest) -> dict[str, Any]:
        return run_personal_goal_simulation(
            req,
            monthly_cap_pct=risk_manager.config.max_monthly_loss_pct,
            dd_throttle_threshold_pct=risk_manager.config.dd_throttle_threshold_pct,
            dd_throttle_multiplier=risk_manager.config.dd_throttle_multiplier,
        )

    # --- Telegram Settings ---
    @app.get("/api/telegram")
    def get_telegram() -> dict[str, Any]:
        data = telegram.config.model_dump()
        # Return token masked only? Keep full locally since this is localhost-only personal bot
        return data

    @app.put("/api/telegram")
    def update_telegram(cfg: TelegramConfig) -> dict[str, Any]:
        telegram.update_config(cfg)
        db.set_setting("telegram_config", cfg.model_dump())
        return cfg.model_dump()

    @app.post("/api/telegram/test")
    async def test_telegram() -> dict[str, Any]:
        ok, msg = await telegram.send_message(
            "✅ <b>GOLD ATLAS MT5 Trader</b>\nتم اختبار اتصال تنبيهات تيليغرام بنجاح!",
            force=True,
        )
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        return {"ok": True, "message": msg}

    # --- Positions, Trades & Decision Journal ---
    @app.get("/api/positions")
    def list_positions() -> list[dict[str, Any]]:
        return [p.model_dump() for p in engine.get_open_positions()]

    @app.post("/api/positions/{ticket}/close")
    async def close_position(ticket: int, mode: str = Query(default="PAPER")) -> dict[str, Any]:
        ok, msg = await engine.close_position(ticket, mode.upper(), reason="Manual close from Web UI")
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        return {"ok": True, "message": msg}

    @app.get("/api/trades")
    def list_trades(limit: int = Query(default=100, ge=1, le=500), mode: Optional[str] = None) -> list[dict[str, Any]]:
        return db.get_trades(limit=limit, mode=mode)

    @app.get("/api/journal")
    def list_journal(limit: int = Query(default=100, ge=1, le=500), strategy_id: Optional[str] = None) -> list[dict[str, Any]]:
        return db.get_journal(limit=limit, strategy_id=strategy_id)

    # --- Backtest Lab ---
    @app.post("/api/backtest/run")
    async def run_backtest(req: BacktestRequest) -> dict[str, Any]:
        try:
            result = await asyncio.to_thread(backtester.run, req)
            return result
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/backtest/runs")
    def list_backtest_runs(limit: int = Query(default=25, ge=1, le=100)) -> list[dict[str, Any]]:
        return db.list_backtest_runs(limit=limit)

    @app.get("/api/backtest/runs/{run_id}")
    def get_backtest_run(run_id: str) -> dict[str, Any]:
        run = db.get_backtest_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Backtest run not found")
        return run

    @app.post("/api/backtest/portfolio")
    async def run_portfolio_backtest(req: PortfolioBacktestRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(portfolio_backtester.run, req)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # --- Safe Demo-Only Live Execution Round-Trip Self-Test ---
    @app.post("/api/mt5/demo-selftest")
    async def demo_execution_selftest(req: DemoSelfTestRequest) -> dict[str, Any]:
        if not req.confirm_demo_test:
            raise HTTPException(status_code=400, detail="Explicit confirmation (confirm_demo_test=true) is required")
        acc = mt5_bridge.get_account_snapshot()
        if not acc.connected:
            raise HTTPException(status_code=400, detail="MetaTrader 5 is not connected")
        if acc.trade_mode != "DEMO":
            raise HTTPException(
                status_code=403,
                detail=f"Safety lock: Demo Self-Test is strictly forbidden on {acc.trade_mode} accounts (DEMO only)!",
            )
        if not acc.trade_allowed:
            raise HTTPException(status_code=400, detail="Algo Trading is disabled in MetaTrader 5 terminal")

        tick = mt5_bridge.get_tick()
        spec = mt5_bridge.get_symbol_spec()
        if tick is None:
            raise HTTPException(status_code=400, detail="Live XAUUSD tick unavailable (market may be closed)")

        vol = max(spec.volume_min, round(req.volume, 2))
        canon_sym = spec.canonical_name or spec.name
        req_margin = mt5_bridge.estimate_required_margin(canon_sym, "BUY", vol, tick.ask)
        if req_margin is not None and acc.margin_free < req_margin:
            raise HTTPException(
                status_code=400,
                detail=f"Insufficient Demo free margin (${acc.margin_free:.2f} < ${req_margin:.2f} needed for {vol:.2f} lot)",
            )

        steps: list[dict[str, Any]] = []
        sl_init = round(tick.ask - 15.0, spec.digits)
        tp_init = round(tick.ask + 20.0, spec.digits)

        # 1. Open micro Demo test order
        open_res = mt5_bridge.send_market_order(
            symbol=canon_sym,
            direction="BUY",
            volume=vol,
            stop_loss=sl_init,
            take_profit=tp_init,
            magic=202699,
            comment="GA_DEMO_SELFTEST",
            deviation=risk_manager.config.default_slippage_points,
        )
        steps.append({"step": "1_open_order", "ok": open_res.success, "detail": open_res.message, "fill": open_res.fill_price})
        if not open_res.success or not open_res.ticket:
            raise HTTPException(status_code=400, detail=f"Demo order open failed: {open_res.message}")

        ticket = open_res.ticket
        db.insert_trade(
            {
                "mode": "LIVE",
                "ticket": ticket,
                "strategy_id": "demo_selftest",
                "symbol": canon_sym,
                "direction": "BUY",
                "volume": vol,
                "requested_price": open_res.requested_price,
                "fill_price": open_res.fill_price,
                "slippage": open_res.slippage,
                "stop_loss": sl_init,
                "take_profit": tp_init,
                "status": "OPEN",
                "magic": 202699,
                "account_login": int(acc.login or 0),
            }
        )

        # 2. Modify SL to verify TRADE_ACTION_SLTP
        sl_mod = round(tick.ask - 14.0, spec.digits)
        mod_res = mt5_bridge.modify_position_sl_tp(ticket, sl_mod, tp_init)
        steps.append({"step": "2_modify_sl", "ok": mod_res.success, "detail": mod_res.message, "new_sl": sl_mod})
        if mod_res.success:
            db.update_trade_sl_tp(ticket, "LIVE", sl_mod, tp_init)

        # 3. Close immediately
        close_res = mt5_bridge.close_position(ticket, deviation=risk_manager.config.default_slippage_points, comment="GA_SELFTEST_END")
        steps.append({"step": "3_close_order", "ok": close_res.success, "detail": close_res.message, "close_price": close_res.fill_price})

        # 4. Sync closed deal from MT5 history_deals_get into SQLite + Telegram
        await asyncio.sleep(0.4)
        synced = await engine.sync_closed_live_positions()
        steps.append({"step": "4_reconcile_deal_sync", "ok": synced >= 1, "synced_count": synced})

        saved_rows = [t for t in db.get_trades(limit=10, mode="LIVE") if int(t["ticket"]) == ticket]
        trade_summary = saved_rows[0] if saved_rows else None

        return {
            "ok": bool(open_res.success and close_res.success),
            "account_mode": acc.trade_mode,
            "ticket": ticket,
            "volume": vol,
            "entry_price": open_res.fill_price,
            "close_price": close_res.fill_price,
            "entry_slippage": open_res.slippage,
            "synced_to_db": synced >= 1,
            "trade_record": trade_summary,
            "steps": steps,
        }

    # --- News Blackout Calendar ---
    @app.get("/api/news")
    def list_news() -> dict[str, Any]:
        return {
            "enabled": risk_manager.config.enable_news_filter,
            "before_min": risk_manager.config.news_blackout_before_min,
            "after_min": risk_manager.config.news_blackout_after_min,
            "status": news_filter.get_blackout_status(
                before_min=risk_manager.config.news_blackout_before_min,
                after_min=risk_manager.config.news_blackout_after_min,
            ),
            "events": news_filter.list_events(limit=100),
        }

    @app.post("/api/news")
    def add_news(req: NewsEventCreate) -> dict[str, Any]:
        try:
            return news_filter.add_event(
                title=req.title,
                event_time_utc=req.event_time_utc,
                currency=req.currency,
                impact=req.impact,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/api/news/{event_id}")
    def delete_news(event_id: int) -> dict[str, Any]:
        ok = news_filter.delete_event(event_id)
        if not ok:
            raise HTTPException(status_code=404, detail="News event not found")
        return {"ok": True, "deleted_id": event_id}

    @app.post("/api/news/refresh")
    async def refresh_news_feed() -> dict[str, Any]:
        ok, msg, count = await news_filter.refresh_from_feed()
        return {"ok": ok, "message": msg, "imported": count}

    # --- CSV & JSON Exports ---
    @app.get("/api/export/trades.csv")
    def export_trades_csv() -> Response:
        rows = db.get_trades(limit=5000)
        buf = io.StringIO()
        fields = [
            "id", "mode", "ticket", "strategy_id", "symbol", "direction", "volume",
            "requested_price", "fill_price", "slippage", "stop_loss", "take_profit",
            "close_price", "commission", "swap", "pnl", "status", "opened_at", "closed_at", "close_reason", "magic",
        ]
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
        content = "\ufeff" + buf.getvalue()
        return Response(
            content=content.encode("utf-8"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="gold_atlas_trades.csv"'},
        )

    @app.get("/api/export/journal.csv")
    def export_journal_csv() -> Response:
        rows = db.get_journal(limit=5000)
        buf = io.StringIO()
        fields = [
            "id", "timestamp_utc", "mode", "strategy_id", "symbol", "action", "direction",
            "bid", "ask", "spread_points", "stop_loss", "take_profit", "risk_approved",
            "risk_reason", "reason", "invalidation_rule",
        ]
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
        content = "\ufeff" + buf.getvalue()
        return Response(
            content=content.encode("utf-8"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="gold_atlas_decision_journal.csv"'},
        )

    @app.get("/api/export/backtest/{run_id}.json")
    def export_backtest_json(run_id: str) -> Response:
        run = db.get_backtest_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Backtest run not found")
        payload = json.dumps(run, ensure_ascii=False, indent=2)
        return Response(
            content=payload.encode("utf-8"),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{run_id}.json"'},
        )

    # --- Live WebSocket Stream ---
    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket):
        await websocket.accept()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=5)

        async def push(payload: dict[str, Any]) -> None:
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            await queue.put(payload)

        engine.subscribe(push)
        try:
            # Send initial snapshot immediately
            await websocket.send_json(engine.get_status_payload())
            while True:
                try:
                    data = await asyncio.wait_for(queue.get(), timeout=15.0)
                    await websocket.send_json(data)
                except asyncio.TimeoutError:
                    await websocket.send_json(engine.get_status_payload())
        except WebSocketDisconnect:
            pass
        finally:
            engine.unsubscribe(push)

    # --- Frontend Static Serving ---
    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def index():
        index_file = FRONTEND_DIR / "index.html"
        if not index_file.exists():
            return {"message": "GOLD ATLAS MT5 Trader API running. Frontend not built yet."}
        return FileResponse(str(index_file))

    return app


app = create_app()
