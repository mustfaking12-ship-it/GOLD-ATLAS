"""Comprehensive automated test suite for GOLD ATLAS MT5 Auto-Trading Bot."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.backtester import Backtester
from backend.database import Database
from backend.models import (
    AccountSnapshot,
    BacktestRequest,
    BarData,
    BotMode,
    DecisionAction,
    PositionInfo,
    RiskConfig,
    SignalDecision,
    SymbolSpec,
    TickData,
)
from backend.mt5_bridge import MockMT5Bridge, calc_pnl_usd
from backend.risk_manager import RiskManager
from backend.strategies.d1_ibs_rsi2_combo import D1IBSRSI2ComboStrategy
from backend.strategies.d1_macro_breakout import D1MacroBreakoutStrategy
from backend.strategies.d1_rsi2_dip_buy import D1RSI2DipBuyStrategy
from backend.strategies.d1_turn_of_month import D1TurnOfMonthStrategy
from backend.strategies.d1_turnaround_tuesday import D1TurnaroundTuesdayStrategy
from backend.strategies.donchian_h4 import DonchianH4Strategy
from backend.strategies.h1_mtf_pullback import H1MTFPullbackStrategy
from backend.strategies.h4_donchian_regime import H4DonchianRegimeStrategy
from backend.strategies.h4_rsi3_snapback import H4RSI3SnapbackStrategy
from backend.strategies.orb_strategy import OpeningRangeBreakoutStrategy
from backend.strategies.registry import StrategyRegistry
from backend.strategies.vol_compression import VolatilityCompressionStrategy


# --- RiskManager Tests ---
def _sample_spec() -> SymbolSpec:
    return SymbolSpec(
        name="XAUUSD",
        digits=2,
        point=0.01,
        contract_size=100.0,
        trade_tick_size=0.01,
        trade_tick_value=1.0,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
    )


def _sample_tick(bid: float = 2650.0, spread: float = 0.20) -> TickData:
    return TickData(
        symbol="XAUUSD",
        bid=bid,
        ask=bid + spread,
        mid=bid + spread / 2.0,
        spread_price=spread,
        spread_points=round(spread / 0.01, 2),
        timestamp_utc=datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc).isoformat(),
    )


def _sample_account(equity: float = 10000.0, trade_mode: str = "DEMO", margin_free: float | None = None) -> AccountSnapshot:
    return AccountSnapshot(
        connected=True,
        trade_mode=trade_mode,
        balance=equity,
        equity=equity,
        margin_free=equity if margin_free is None else margin_free,
        trade_allowed=True,
        terminal_connected=True,
    )


def test_risk_manager_dynamic_lot_sizing():
    rm = RiskManager(RiskConfig(risk_per_trade_pct=1.0))
    # Equity $10,000, 1% risk = $100. SL distance = $10 -> 1000 ticks * $1/tick/lot = $1000/lot -> 0.10 lot
    lot = rm.calculate_lot_size(equity=10000.0, entry_price=2650.0, stop_loss=2640.0, spec=_sample_spec())
    assert lot == 0.10


def test_risk_manager_blocks_wide_spread():
    rm = RiskManager(RiskConfig(max_spread_points=30.0))
    now = datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc)
    dec = SignalDecision(strategy_id="orb_ny", action=DecisionAction.ENTER_LONG, direction="BUY", stop_loss=2640.0)
    res = rm.evaluate_entry(dec, BotMode.PAPER, _sample_account(), _sample_tick(spread=0.55), _sample_spec(), [], now)
    assert not res.approved
    assert "Spread too wide" in res.reason


def test_risk_manager_blocks_strategy_overlap():
    rm = RiskManager(RiskConfig(max_open_positions=3, max_positions_per_symbol=2, prevent_strategy_overlap=True))
    now = datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc)
    dec = SignalDecision(strategy_id="donchian_h4", action=DecisionAction.ENTER_LONG, direction="BUY", stop_loss=2630.0)
    existing = [
        PositionInfo(
            ticket=1, mode="PAPER", symbol="XAUUSD", direction="BUY",
            volume=0.05, entry_price=2645.0, current_price=2650.0, strategy_id="orb_ny"
        )
    ]
    res = rm.evaluate_entry(dec, BotMode.PAPER, _sample_account(), _sample_tick(), _sample_spec(), existing, now)
    assert not res.approved
    assert "overlap" in res.reason.lower()


def test_risk_manager_triggers_kill_switch_on_daily_loss():
    rm = RiskManager(RiskConfig(max_daily_loss_pct=2.0))
    now = datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc)
    rm.update_equity_watermarks(10000.0, now)
    dec = SignalDecision(strategy_id="orb_ny", action=DecisionAction.ENTER_LONG, direction="BUY", stop_loss=2640.0)
    res = rm.evaluate_entry(dec, BotMode.PAPER, _sample_account(equity=9750.0), _sample_tick(), _sample_spec(), [], now)
    assert not res.approved
    assert rm.kill_switch_active
    assert "Daily loss limit" in rm.kill_switch_reason


def test_risk_manager_blocks_live_on_real_account_by_default():
    rm = RiskManager(RiskConfig(allow_live_on_real_account=False))
    now = datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc)
    dec = SignalDecision(strategy_id="orb_ny", action=DecisionAction.ENTER_LONG, direction="BUY", stop_loss=2640.0)
    res = rm.evaluate_entry(dec, BotMode.LIVE, _sample_account(trade_mode="REAL"), _sample_tick(), _sample_spec(), [], now)
    assert not res.approved
    assert "REAL account" in res.reason


def test_risk_manager_blocks_stale_quote():
    rm = RiskManager(RiskConfig(max_quote_age_seconds=60))
    now = datetime(2026, 12, 10, 14, 5, tzinfo=timezone.utc)  # 5 minutes after _sample_tick
    dec = SignalDecision(strategy_id="orb_ny", action=DecisionAction.ENTER_LONG, direction="BUY", stop_loss=2640.0)
    res = rm.evaluate_entry(dec, BotMode.PAPER, _sample_account(), _sample_tick(), _sample_spec(), [], now)
    assert not res.approved
    assert "Stale quote" in res.reason


def test_risk_manager_blocks_news_blackout():
    rm = RiskManager(RiskConfig(enable_news_filter=True))
    now = datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc)
    dec = SignalDecision(strategy_id="orb_ny", action=DecisionAction.ENTER_LONG, direction="BUY", stop_loss=2640.0)
    event = {"title": "US CPI Release", "impact": "HIGH"}
    res = rm.evaluate_entry(
        dec, BotMode.PAPER, _sample_account(), _sample_tick(), _sample_spec(), [], now, news_blackout_event=event
    )
    assert not res.approved
    assert "News blackout" in res.reason


def test_risk_manager_free_margin_check():
    rm = RiskManager(RiskConfig(enable_free_margin_check=True, min_free_margin_buffer_pct=20.0, fixed_lot_override=0.05))
    now = datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc)
    dec = SignalDecision(strategy_id="orb_ny", action=DecisionAction.ENTER_LONG, direction="BUY", stop_loss=2640.0)
    # Only $60 free margin, while 0.05 lot needs $185 -> should block
    res = rm.evaluate_entry(
        dec,
        BotMode.LIVE,
        _sample_account(equity=60.0, trade_mode="DEMO", margin_free=60.0),
        _sample_tick(),
        _sample_spec(),
        [],
        now,
        required_margin_fn=lambda sym, d, vol, px: vol * px,
    )
    assert not res.approved
    assert "Insufficient free margin" in res.reason


def test_risk_manager_breakeven_and_trailing_stop():
    rm = RiskManager(
        RiskConfig(
            enable_breakeven=True,
            breakeven_trigger_rr=1.0,
            breakeven_offset_usd=0.25,
            enable_trailing_stop=True,
            trailing_start_usd=12.0,
            trailing_distance_usd=5.0,
        )
    )
    pos = PositionInfo(
        ticket=101,
        mode="PAPER",
        symbol="XAUUSD",
        direction="BUY",
        volume=0.05,
        entry_price=2650.0,
        current_price=2660.0,
        stop_loss=2640.0,  # initial risk = $10
    )
    # Move +$10 -> triggers Breakeven (2650.25)
    new_sl, reason = rm.compute_managed_sl(pos, _sample_tick(bid=2660.0), _sample_spec(), initial_sl=2640.0)
    assert new_sl == 2650.25
    assert "Breakeven" in reason

    # Move +$15 -> triggers Trailing Stop (2665 - 5 = 2660.00)
    pos.stop_loss = 2650.25
    trail_sl, reason2 = rm.compute_managed_sl(pos, _sample_tick(bid=2665.0), _sample_spec(), initial_sl=2640.0)
    assert trail_sl == 2660.0
    assert "Trailing" in reason2

    # Price retraces to 2662 -> must NOT widen/lower existing SL (2660.0)
    pos.stop_loss = 2660.0
    retrace_sl, _ = rm.compute_managed_sl(pos, _sample_tick(bid=2662.0), _sample_spec(), initial_sl=2640.0)
    assert retrace_sl is None


# --- Strategy Tests ---
def test_donchian_h4_breakout_and_exit():
    strat = DonchianH4Strategy()
    start = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    bars = [
        BarData(
            time_utc=(start + timedelta(hours=4 * i)).isoformat(),
            open=2600.0,
            high=2610.0,
            low=2590.0,
            close=2602.0,
        )
        for i in range(25)
    ]
    # Add breakout bar above 2610
    bars.append(
        BarData(
            time_utc=(start + timedelta(hours=4 * 25)).isoformat(),
            open=2605.0,
            high=2620.0,
            low=2604.0,
            close=2618.0,
        )
    )
    dec = strat.evaluate(bars, _sample_tick(bid=2618.0), None)
    assert dec.action == DecisionAction.ENTER_LONG
    assert dec.direction == "BUY"
    assert dec.stop_loss is not None and dec.stop_loss < 2618.0

    # Now add a breakdown bar below exit channel (2590) -> should emit EXIT
    pos = PositionInfo(
        ticket=10, mode="PAPER", symbol="XAUUSD", direction="BUY",
        volume=0.05, entry_price=2618.2, current_price=2585.0,
        opened_at=bars[-1].time_utc, strategy_id="donchian_h4",
    )
    bars.append(
        BarData(
            time_utc=(start + timedelta(hours=4 * 26)).isoformat(),
            open=2610.0,
            high=2611.0,
            low=2580.0,
            close=2585.0,
        )
    )
    exit_dec = strat.evaluate(bars, _sample_tick(bid=2585.0), pos)
    assert exit_dec.action == DecisionAction.EXIT


def test_orb_ny_breakout_signal():
    strat = OpeningRangeBreakoutStrategy()
    # Dec 10, 2026 is EST (UTC-5): 08:30 NY = 13:30 UTC; 09:00 NY = 14:00 UTC
    base = datetime(2026, 12, 10, 13, 0, tzinfo=timezone.utc)
    bars = []
    # Pre-opening bars 13:00 - 13:25
    for i in range(6):
        bars.append(BarData(time_utc=(base + timedelta(minutes=5 * i)).isoformat(), open=2650, high=2652, low=2648, close=2650))
    # Opening range 13:30 - 13:55 (6 bars): range [2645, 2655]
    for i in range(6, 12):
        bars.append(BarData(time_utc=(base + timedelta(minutes=5 * i)).isoformat(), open=2650, high=2655, low=2645, close=2651))
    # First post-opening bar at 14:00 UTC (09:00 NY) closes above 2655
    bars.append(BarData(time_utc=(base + timedelta(minutes=60)).isoformat(), open=2652, high=2660, low=2651, close=2658))

    dec = strat.evaluate(bars, _sample_tick(bid=2658.0), None)
    assert dec.action == DecisionAction.ENTER_LONG
    assert dec.stop_loss == 2645.0
    overlays = strat.get_chart_overlays(bars)
    assert len(overlays) == 2


def test_volatility_compression_signal():
    strat = VolatilityCompressionStrategy()
    start = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    bars = []
    # 130 wide volatile bars (width ~20)
    for i in range(130):
        bars.append(
            BarData(
                time_utc=(start + timedelta(minutes=15 * i)).isoformat(),
                open=2600.0, high=2612.0, low=2592.0, close=2601.0,
            )
        )
    # 8 tightly compressed bars (width = 2.0)
    for i in range(130, 138):
        bars.append(
            BarData(
                time_utc=(start + timedelta(minutes=15 * i)).isoformat(),
                open=2600.0, high=2601.0, low=2599.0, close=2600.5,
            )
        )
    # Breakout bar above 2601.0
    bars.append(
        BarData(
            time_utc=(start + timedelta(minutes=15 * 138)).isoformat(),
            open=2600.8, high=2605.0, low=2600.5, close=2604.0,
        )
    )
    dec = strat.evaluate(bars, _sample_tick(bid=2604.0), None)
    assert dec.action == DecisionAction.ENTER_LONG


# --- Backtester & API Integration Tests ---
def test_backtester_and_api_end_to_end(tmp_path: Path):
    db_file = tmp_path / "test_bot.db"
    mock_bridge = MockMT5Bridge(initial_balance=10000.0, trade_mode="DEMO")
    app = create_app(bridge=mock_bridge, db_path=db_file, start_loop=False)

    with TestClient(app) as client:
        # 1. Status endpoint
        r = client.get("/api/status")
        assert r.status_code == 200
        status = r.json()
        assert status["symbol"] == "XAUUSD"
        assert status["account"]["trade_mode"] == "DEMO"
        assert status["mode"] == "PAPER"

        # 2. Bars endpoint
        r = client.get("/api/bars?timeframe=H4&count=60")
        assert r.status_code == 200
        assert len(r.json()["bars"]) == 60

        # 3. Strategies list & update
        r = client.get("/api/strategies")
        assert r.status_code == 200
        assert len(r.json()) == 17
        r = client.put(
            "/api/strategies/donchian_h4",
            json={"enabled": True, "symbols": ["XAUUSD", "US500"], "params": {"entry_length": 18}},
        )
        assert r.status_code == 200
        assert r.json()["enabled"] is True
        assert r.json()["symbols"] == ["XAUUSD", "US500"]
        assert r.json()["params"]["entry_length"] == 18

        # 4. LIVE mode requires explicit confirmation
        r = client.post("/api/engine/mode", json={"mode": "LIVE", "confirm_live": False})
        assert r.status_code == 400
        r = client.post("/api/engine/mode", json={"mode": "LIVE", "confirm_live": True})
        assert r.status_code == 200
        assert r.json()["mode"] == "LIVE"

        # 5. Kill switch stops bot & activates lock
        r = client.post("/api/engine/kill-switch", json={"close_positions": True, "reason": "Unit test kill"})
        assert r.status_code == 200
        assert r.json()["kill_switch_active"] is True
        r = client.get("/api/status")
        assert r.json()["mode"] == "STOPPED"
        assert r.json()["risk_status"]["kill_switch_active"] is True

        # Reset kill switch
        r = client.post("/api/engine/reset-kill-switch")
        assert r.status_code == 200
        assert r.json()["kill_switch_active"] is False

        # 6. Risk & Telegram settings persistence
        r = client.put("/api/risk", json={"risk_per_trade_pct": 0.75, "max_spread_points": 45.0})
        assert r.status_code == 200
        assert r.json()["risk_per_trade_pct"] == 0.75

        r = client.put("/api/telegram", json={"enabled": True, "bot_token": "TEST", "chat_id": "123"})
        assert r.status_code == 200
        assert r.json()["enabled"] is True

        # 7. Backtest Lab run + provenance persistence
        r = client.post(
            "/api/backtest/run",
            json={"strategy_id": "donchian_h4", "days_back": 180, "initial_balance": 10000.0},
        )
        assert r.status_code == 200
        bt = r.json()
        assert bt["run_id"].startswith("BT-")
        assert len(bt["config_sha256"]) == 64
        assert "in_sample" in bt["metrics"]
        assert "out_of_sample" in bt["metrics"]

        r = client.get("/api/backtest/runs")
        assert r.status_code == 200
        assert any(item["run_id"] == bt["run_id"] for item in r.json())

        # 8. WebSocket live stream connects and returns initial status
        with client.websocket_connect("/ws/live") as ws:
            msg = ws.receive_json()
            assert msg["symbol"] == "XAUUSD"
            assert "account" in msg

        # 9. Frontend HTML is served at /
        r = client.get("/")
        assert r.status_code == 200
        assert "GOLD ATLAS" in r.text

        # 10. News Calendar API CRUD
        r = client.get("/api/news")
        assert r.status_code == 200
        assert len(r.json()["events"]) >= 3  # seeded templates
        now_iso = datetime.now(timezone.utc).isoformat()
        r = client.post(
            "/api/news",
            json={"title": "Emergency Fed Speech", "currency": "USD", "impact": "HIGH", "event_time_utc": now_iso},
        )
        assert r.status_code == 200
        ev_id = r.json()["id"]
        # Blackout should now be active!
        st2 = client.get("/api/status").json()
        assert st2["news_status"]["in_blackout"] is True
        r = client.delete(f"/api/news/{ev_id}")
        assert r.status_code == 200

        # 11. CSV & JSON Exports
        r = client.get("/api/export/trades.csv")
        assert r.status_code == 200
        assert "strategy_id" in r.text
        r = client.get("/api/export/journal.csv")
        assert r.status_code == 200
        assert "risk_approved" in r.text
        r = client.get(f"/api/export/backtest/{bt['run_id']}.json")
        assert r.status_code == 200
        assert r.json()["run_id"] == bt["run_id"]


def test_live_closed_deal_reconciliation_and_sl_sync(tmp_path: Path):
    import asyncio

    db_file = tmp_path / "sync_test.db"
    mock_bridge = MockMT5Bridge(initial_balance=10000.0, trade_mode="DEMO")
    app = create_app(bridge=mock_bridge, db_path=db_file, start_loop=False)
    engine = app.state.engine
    db = app.state.db
    rm = app.state.risk_manager

    # Enable trailing stop & breakeven
    rm.update_config(
        RiskConfig(enable_breakeven=True, breakeven_trigger_rr=1.0, breakeven_offset_usd=0.20, enable_trailing_stop=False)
    )

    # Open a mock LIVE position and record it in SQLite
    order = mock_bridge.send_market_order("XAUUSD", "BUY", 0.05, 2640.0, 2680.0, 202601, "orb_ny")
    assert order.success and order.ticket is not None
    db.insert_trade(
        {
            "mode": "LIVE",
            "ticket": order.ticket,
            "strategy_id": "orb_ny",
            "symbol": "XAUUSD",
            "direction": "BUY",
            "volume": 0.05,
            "requested_price": order.fill_price,
            "fill_price": order.fill_price,
            "stop_loss": 2640.0,
            "take_profit": 2680.0,
            "status": "OPEN",
            "magic": 202601,
        }
    )

    # Price rallies +$12 -> manage_open_positions_sl should move LIVE SL to Breakeven in MT5 and SQLite!
    mock_bridge.set_mock_price(2662.50, spread=0.20)
    moved = asyncio.run(engine.manage_open_positions_sl())
    assert moved == 1
    assert mock_bridge.get_open_positions()[0].stop_loss == round(order.fill_price + 0.20, 2)

    # Now simulate MT5 externally hitting Take Profit at 2680.0
    mock_bridge.simulate_external_close(order.ticket, close_price=2680.0, reason="MT5 Take Profit Hit")
    reconciled = asyncio.run(engine.sync_closed_live_positions())
    assert reconciled == 1

    trades = db.get_trades(limit=5, mode="LIVE")
    assert len(trades) == 1
    assert trades[0]["status"] == "CLOSED"
    assert trades[0]["close_price"] == 2680.0
    assert trades[0]["close_reason"] == "MT5 Take Profit Hit"
    assert trades[0]["pnl"] > 0


def test_validated_d1_macro_breakout_and_trail():
    strat = D1MacroBreakoutStrategy()
    start = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    bars = []
    # 210 uptrending bars slowly rising from 2500 to 2700, then flat ceiling at 2705
    for i in range(210):
        px = 2500.0 + i * 1.0
        bars.append(BarData(time_utc=(start + timedelta(days=i)).isoformat(), open=px - 2, high=px + 5, low=px - 5, close=px))
    # Breakout bar above 30-day high
    bars.append(BarData(time_utc=(start + timedelta(days=210)).isoformat(), open=2710, high=2750, low=2708, close=2745))
    dec = strat.evaluate(bars, _sample_tick(bid=2745.0), None)
    assert dec.action == DecisionAction.ENTER_LONG
    assert dec.stop_loss is not None and dec.stop_loss < 2745.0

    # Simulate rally -> Chandelier trail tightens SL
    pos = PositionInfo(
        ticket=77, mode="PAPER", symbol="XAUUSD", direction="BUY", volume=0.05,
        entry_price=2745.2, current_price=2850.0, stop_loss=dec.stop_loss,
        opened_at=bars[-1].time_utc, strategy_id="d1_macro_breakout",
    )
    bars.append(BarData(time_utc=(start + timedelta(days=211)).isoformat(), open=2745, high=2860, low=2740, close=2850))
    hold_dec = strat.evaluate(bars, _sample_tick(bid=2850.0), pos)
    assert hold_dec.action == DecisionAction.ABSTAIN
    assert hold_dec.metadata.get("update_stop_loss", 0) > dec.stop_loss


def test_validated_h1_mtf_pullback_causal_d1_filter():
    strat = H1MTFPullbackStrategy()
    d1_start = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    d1_bars = [
        BarData(time_utc=(d1_start + timedelta(days=i)).isoformat(), open=2500 + i, high=2508 + i, low=2495 + i, close=2502 + i)
        for i in range(220)
    ]
    # H1 bars on day 221 during London session (09:00 UTC), sharp dip then bullish reclaim above EMA20
    h1_start = datetime(2025, 8, 8, 12, 0, tzinfo=timezone.utc)
    h1_bars = []
    for i in range(42):
        px = 2720.0
        h1_bars.append(BarData(time_utc=(h1_start + timedelta(hours=i)).isoformat(), open=px, high=px + 2, low=px - 2, close=px))
    # Sharp 3-bar flush to push RSI7 < 30
    for k, drop in enumerate([2712.0, 2704.0, 2696.0], start=42):
        h1_bars.append(BarData(time_utc=(h1_start + timedelta(hours=k)).isoformat(), open=drop + 6, high=drop + 7, low=drop - 2, close=drop))
    # Bullish reclaim candle at 09:00 UTC closing > EMA20
    reclaim_ts = datetime(2025, 8, 10, 9, 0, tzinfo=timezone.utc)
    h1_bars.append(BarData(time_utc=reclaim_ts.isoformat(), open=2698.0, high=2730.0, low=2697.0, close=2728.0))

    dec = strat.evaluate(h1_bars, _sample_tick(bid=2728.0), None, higher_tf_bars=d1_bars)
    assert dec.action == DecisionAction.ENTER_LONG
    assert dec.stop_loss is not None and dec.stop_loss < 2728.0


def test_validated_d1_turn_of_month_entry_and_exit():
    strat = D1TurnOfMonthStrategy()
    start = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    bars = [
        BarData(time_utc=(start + timedelta(days=i)).isoformat(), open=2500 + i, high=2506 + i, low=2495 + i, close=2502 + i)
        for i in range(210)
    ]
    # Day 28 entry
    bars.append(BarData(time_utc="2025-08-28T00:00:00+00:00", open=2720, high=2730, low=2715, close=2728))
    dec = strat.evaluate(bars, _sample_tick(bid=2728.0), None)
    assert dec.action == DecisionAction.ENTER_LONG

    # Day 4 next month exit
    pos = PositionInfo(
        ticket=88, mode="PAPER", symbol="XAUUSD", direction="BUY", volume=0.05,
        entry_price=2728.2, current_price=2750.0, stop_loss=dec.stop_loss,
        opened_at="2025-08-28T00:00:00+00:00", strategy_id="d1_turn_of_month",
    )
    bars.append(BarData(time_utc="2025-09-04T00:00:00+00:00", open=2745, high=2755, low=2740, close=2750))
    ex = strat.evaluate(bars, _sample_tick(bid=2750.0), pos)
    assert ex.action == DecisionAction.EXIT


def test_portfolio_backtest_and_demo_selftest_guards(tmp_path: Path):
    # 1. DEMO mode: Portfolio backtest & Demo Self-Test succeed
    demo_app = create_app(
        bridge=MockMT5Bridge(initial_balance=1000.0, trade_mode="DEMO"),
        db_path=tmp_path / "demo.db",
        start_loop=False,
    )
    with TestClient(demo_app) as client:
        r = client.post(
            "/api/backtest/portfolio",
            json={
                "strategy_ids": ["donchian_h4", "d1_turn_of_month"],
                "days_back": 365,
                "initial_balance": 1000.0,
                "prevent_overlap": True,
            },
        )
        assert r.status_code == 200
        pf = r.json()
        assert pf["run_id"].startswith("PF-")
        assert "overlap_audit" in pf
        assert "per_strategy" in pf
        assert "yearly" in pf

        # Demo Self-Test rejects without confirmation
        r = client.post("/api/mt5/demo-selftest", json={"confirm_demo_test": False})
        assert r.status_code == 400

        # Demo Self-Test succeeds on DEMO with confirmation
        r = client.post("/api/mt5/demo-selftest", json={"confirm_demo_test": True, "volume": 0.01})
        assert r.status_code == 200
        res = r.json()
        assert res["ok"] is True
        assert res["account_mode"] == "DEMO"
        assert res["synced_to_db"] is True
        assert res["trade_record"]["status"] == "CLOSED"

    # 2. REAL mode: Demo Self-Test MUST be strictly forbidden (HTTP 403)
    real_app = create_app(
        bridge=MockMT5Bridge(initial_balance=10000.0, trade_mode="REAL"),
        db_path=tmp_path / "real.db",
        start_loop=False,
    )
    with TestClient(real_app) as client:
        r = client.post("/api/mt5/demo-selftest", json={"confirm_demo_test": True, "volume": 0.01})
        assert r.status_code == 403
        assert "forbidden" in r.json()["detail"].lower()


def test_multi_asset_pnl_and_monthly_risk_cap():
    bridge = MockMT5Bridge()
    # Exact universal PnL across Metals, Indices, and Forex
    assert round(calc_pnl_usd(bridge.get_symbol_spec("XAUUSD"), "BUY", 3700.0, 3710.0, 0.01), 2) == 10.0
    assert round(calc_pnl_usd(bridge.get_symbol_spec("US500"), "BUY", 7000.0, 7020.0, 0.1), 2) == 2.0
    assert round(calc_pnl_usd(bridge.get_symbol_spec("EURUSD"), "BUY", 1.08000, 1.08100, 0.01), 2) == 1.0
    assert round(calc_pnl_usd(bridge.get_symbol_spec("USDJPY"), "SELL", 161.200, 161.100, 0.01), 2) == 0.62

    # Per-symbol cap allows US500 while XAUUSD is open, but blocks second XAUUSD
    rm = RiskManager(RiskConfig(max_open_positions=4, max_positions_per_symbol=1, prevent_strategy_overlap=False))
    now = datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc)
    open_xau = [
        PositionInfo(ticket=1, mode="PAPER", symbol="XAUUSD", direction="BUY", volume=0.01, entry_price=3700, current_price=3705, strategy_id="h1_mtf_pullback")
    ]
    dec = SignalDecision(strategy_id="h4_rsi3_snapback", action=DecisionAction.ENTER_LONG, direction="BUY", stop_loss=6960.0)
    us500_tick = bridge.get_tick("US500")
    assert us500_tick is not None
    us500_tick.timestamp_utc = now.isoformat()
    ok_us500 = rm.evaluate_entry(dec, BotMode.PAPER, _sample_account(), us500_tick, bridge.get_symbol_spec("US500"), open_xau, now)
    assert ok_us500.approved

    dec_xau2 = SignalDecision(strategy_id="d1_macro_breakout", action=DecisionAction.ENTER_LONG, direction="BUY", stop_loss=3660.0)
    blk_xau = rm.evaluate_entry(dec_xau2, BotMode.PAPER, _sample_account(), _sample_tick(), bridge.get_symbol_spec("XAUUSD"), open_xau, now)
    assert not blk_xau.approved
    assert "XAUUSD" in blk_xau.reason

    # Monthly loss limit (-5%) triggers Kill Switch cleanly across days in same month
    rm2 = RiskManager(RiskConfig(max_daily_loss_pct=10.0, max_monthly_loss_pct=5.0))
    day1 = datetime(2026, 12, 1, 14, 0, tzinfo=timezone.utc)
    day10 = datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc)
    rm2.update_equity_watermarks(1000.0, day1)
    rm2.update_equity_watermarks(960.0, day10)  # daily reset on day10 at 960, monthly still 1000
    res_m = rm2.evaluate_entry(dec_xau2, BotMode.PAPER, _sample_account(equity=945.0), _sample_tick(), _sample_spec(), [], day10)
    assert not res_m.approved
    assert rm2.kill_switch_active
    assert "Monthly loss limit" in rm2.kill_switch_reason


def test_validated_index_strategies_and_multi_asset_portfolio_api(tmp_path: Path):
    # Unit test H4 RSI(3) Snapback & D1 RSI(2) Dip-Buy
    d1_start = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    d1_bars = [
        BarData(time_utc=(d1_start + timedelta(days=i)).isoformat(), open=5000 + i * 5, high=5015 + i * 5, low=4990 + i * 5, close=5005 + i * 5)
        for i in range(215)
    ]
    # Add sharp 3-day dip so RSI(2) < 15 while staying > SMA200
    for k, px in enumerate([6040, 5980, 5900], start=215):
        d1_bars.append(BarData(time_utc=(d1_start + timedelta(days=k)).isoformat(), open=px + 30, high=px + 40, low=px - 10, close=px))
    d1_strat = D1RSI2DipBuyStrategy()
    d1_dec = d1_strat.evaluate(d1_bars, _sample_tick(bid=5900.0), None)
    assert d1_dec.action == DecisionAction.ENTER_LONG

    # H4 RSI(3) Snapback with causal D1 uptrend
    h4_start = datetime(2025, 8, 1, 0, 0, tzinfo=timezone.utc)
    h4_bars = [
        BarData(time_utc=(h4_start + timedelta(hours=4 * i)).isoformat(), open=6050, high=6060, low=6040, close=6050)
        for i in range(32)
    ]
    for k, px in enumerate([6030, 6000, 5960], start=32):
        h4_bars.append(BarData(time_utc=(h4_start + timedelta(hours=4 * k)).isoformat(), open=px + 20, high=px + 25, low=px - 5, close=px))
    h4_strat = H4RSI3SnapbackStrategy()
    h4_dec = h4_strat.evaluate(h4_bars, _sample_tick(bid=5960.0), None, higher_tf_bars=d1_bars)
    assert h4_dec.action == DecisionAction.ENTER_LONG

    # Multi-Asset API endpoints: /api/symbols, /api/bars?symbol=US500, /api/backtest/portfolio with pairs
    app = create_app(bridge=MockMT5Bridge(initial_balance=1000.0, trade_mode="DEMO"), db_path=tmp_path / "ma.db", start_loop=False)
    with TestClient(app) as client:
        r = client.get("/api/symbols")
        assert r.status_code == 200
        syms = [item["symbol"] for item in r.json()]
        assert "XAUUSD" in syms and "US500" in syms and "USTEC" in syms

        r = client.get("/api/bars?symbol=US500&timeframe=H4&count=60")
        assert r.status_code == 200
        assert r.json()["symbol"] == "US500" and len(r.json()["bars"]) == 60

        r = client.post(
            "/api/backtest/portfolio",
            json={
                "pairs": [
                    {"strategy_id": "h4_rsi3_snapback", "symbol": "US500"},
                    {"strategy_id": "d1_turn_of_month", "symbol": "XAUUSD"},
                ],
                "days_back": 365,
                "initial_balance": 1000.0,
                "monthly_loss_cap_pct": 5.0,
            },
        )
        assert r.status_code == 200
        pf = r.json()
        assert "monthly_summary" in pf
        assert "monthly_returns" in pf
        assert len(pf["pairs"]) == 2


def test_v21_new_validated_strategies():
    # 1. H4 Donchian-40 Regime-Filtered Trend Trail
    d1_start = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    d1_bars = [
        BarData(time_utc=(d1_start + timedelta(days=i)).isoformat(), open=3000 + i * 2, high=3010 + i * 2, low=2990 + i * 2, close=3005 + i * 2)
        for i in range(215)
    ]
    h4_start = datetime(2025, 8, 5, 0, 0, tzinfo=timezone.utc)
    h4_bars = [
        BarData(time_utc=(h4_start + timedelta(hours=4 * i)).isoformat(), open=3430, high=3440, low=3420, close=3432)
        for i in range(45)
    ]
    # Breakout bar above 40-bar high (3440)
    h4_bars.append(BarData(time_utc=(h4_start + timedelta(hours=4 * 45)).isoformat(), open=3435, high=3465, low=3433, close=3460))
    h4_don = H4DonchianRegimeStrategy()
    dec_don = h4_don.evaluate(h4_bars, _sample_tick(bid=3460.0), None, higher_tf_bars=d1_bars)
    assert dec_don.action == DecisionAction.ENTER_LONG
    assert dec_don.stop_loss is not None and dec_don.stop_loss < 3460.0
    pos_don = PositionInfo(
        ticket=91, mode="PAPER", symbol="XAUUSD", direction="BUY", volume=0.01,
        entry_price=3460.2, current_price=3560.0, stop_loss=dec_don.stop_loss,
        opened_at=h4_bars[-1].time_utc, strategy_id="h4_donchian_regime",
    )
    h4_bars.append(BarData(time_utc=(h4_start + timedelta(hours=4 * 46)).isoformat(), open=3460, high=3580, low=3458, close=3570))
    hold_don = h4_don.evaluate(h4_bars, _sample_tick(bid=3570.0), pos_don, higher_tf_bars=d1_bars)
    assert hold_don.action == DecisionAction.ABSTAIN
    assert hold_don.metadata.get("update_stop_loss", 0) > dec_don.stop_loss

    # 2. D1 IBS + RSI(2) Combo Snapback
    idx_start = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    idx_bars = [
        BarData(time_utc=(idx_start + timedelta(days=i)).isoformat(), open=5000 + i * 5, high=5015 + i * 5, low=4990 + i * 5, close=5005 + i * 5)
        for i in range(215)
    ]
    # Sharp red close near low (IBS < 0.25) and RSI(2) < 25 while staying > SMA200
    idx_bars.append(BarData(time_utc=(idx_start + timedelta(days=215)).isoformat(), open=6070, high=6080, low=6010, close=6015))
    idx_bars.append(BarData(time_utc=(idx_start + timedelta(days=216)).isoformat(), open=6015, high=6030, low=5930, close=5935))
    ibs_strat = D1IBSRSI2ComboStrategy()
    ibs_dec = ibs_strat.evaluate(idx_bars, _sample_tick(bid=5935.0), None)
    assert ibs_dec.action == DecisionAction.ENTER_LONG
    pos_ibs = PositionInfo(
        ticket=92, mode="PAPER", symbol="US500", direction="BUY", volume=0.1,
        entry_price=5935.2, current_price=6050.0, stop_loss=ibs_dec.stop_loss,
        opened_at=idx_bars[-1].time_utc, strategy_id="d1_ibs_rsi2_combo",
    )
    # Next day closes above previous high (6030) -> EXIT
    idx_bars.append(BarData(time_utc=(idx_start + timedelta(days=217)).isoformat(), open=5940, high=6060, low=5935, close=6050))
    ibs_ex = ibs_strat.evaluate(idx_bars, _sample_tick(bid=6050.0), pos_ibs)
    assert ibs_ex.action == DecisionAction.EXIT

    # 3. D1 Turnaround Tuesday Edge
    tue_strat = D1TurnaroundTuesdayStrategy()
    # 2025-08-04 is a Monday (weekday == 0)
    tue_bars = [
        BarData(time_utc=(datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=i)).isoformat(), open=5000 + i * 5, high=5015 + i * 5, low=4990 + i * 5, close=5005 + i * 5)
        for i in range(214)
    ]
    # Add a Monday red down-day (2025-08-04) above SMA200
    tue_bars.append(BarData(time_utc="2025-08-04T00:00:00+00:00", open=6070, high=6075, low=6010, close=6020))
    tue_dec = tue_strat.evaluate(tue_bars, _sample_tick(bid=6020.0), None)
    assert tue_dec.action == DecisionAction.ENTER_LONG
    # Tuesday bar closes above Monday high -> EXIT
    pos_tue = PositionInfo(
        ticket=93, mode="PAPER", symbol="US500", direction="BUY", volume=0.1,
        entry_price=6020.2, current_price=6090.0, stop_loss=tue_dec.stop_loss,
        opened_at="2025-08-04T00:00:00+00:00", strategy_id="d1_turnaround_tuesday",
    )
    tue_bars.append(BarData(time_utc="2025-08-05T00:00:00+00:00", open=6025, high=6095, low=6020, close=6090))
    tue_ex = tue_strat.evaluate(tue_bars, _sample_tick(bid=6090.0), pos_tue)
    assert tue_ex.action == DecisionAction.EXIT


def test_orphan_position_exit_management_when_strategy_disabled(tmp_path: Path):
    import asyncio
    from backend.models import StrategyUpdateRequest, TelegramConfig
    from backend.telegram_notifier import TelegramNotifier
    from backend.trading_engine import TradingEngine

    db = Database(tmp_path / "orphan.db")
    bridge = MockMT5Bridge(initial_balance=1000.0, trade_mode="DEMO")
    registry = StrategyRegistry(db)
    rm = RiskManager(RiskConfig())
    tg = TelegramNotifier(TelegramConfig())
    engine = TradingEngine(bridge, db, registry, rm, tg)
    engine.mode = BotMode.PAPER

    # Disable ALL strategies so none are allowed to open new entries
    for item in registry.list_items():
        registry.update(item.strategy_id, StrategyUpdateRequest(enabled=False))

    # Craft deterministic D1 bars where d1_turn_of_month (currently DISABLED!) owns an open position
    # and the latest closed bar is day 4 (triggering EXIT)
    start = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    bars_for_exit = [
        BarData(time_utc=(start + timedelta(days=i)).isoformat(), open=2500 + i, high=2506 + i, low=2495 + i, close=2502 + i)
        for i in range(210)
    ]
    bars_for_exit.append(BarData(time_utc="2025-09-04T00:00:00+00:00", open=2745, high=2755, low=2740, close=2750))
    bars_for_exit.append(BarData(time_utc="2025-09-05T00:00:00+00:00", open=2750, high=2756, low=2745, close=2752))  # forming bar

    db.insert_trade(
        {
            "mode": "PAPER",
            "ticket": 777001,
            "strategy_id": "d1_turn_of_month",
            "symbol": "XAUUSD",
            "direction": "BUY",
            "volume": 0.01,
            "requested_price": 2728.0,
            "fill_price": 2728.0,
            "slippage": 0.0,
            "stop_loss": 2690.0,
            "take_profit": None,
            "status": "OPEN",
            "magic": 202606,
        }
    )

    bridge.get_bars = lambda tf, count=260, symbol=None: bars_for_exit  # type: ignore[method-assign]
    asyncio.run(engine.step_once())

    # The orphaned position MUST be closed even though d1_turn_of_month is disabled!
    assert len(db.get_open_paper_trades()) == 0

    # Now feed a Day-28 entry bar while d1_turn_of_month is STILL disabled -> MUST NOT open a new trade!
    bars_for_entry = list(bars_for_exit[:-2]) + [
        BarData(time_utc="2025-09-28T00:00:00+00:00", open=2745, high=2755, low=2740, close=2750),
        BarData(time_utc="2025-09-29T00:00:00+00:00", open=2750, high=2756, low=2745, close=2752),
    ]
    bridge.get_bars = lambda tf, count=260, symbol=None: bars_for_entry  # type: ignore[method-assign]
    asyncio.run(engine.step_once())
    assert len(db.get_open_paper_trades()) == 0


def test_market_radar_endpoint(tmp_path: Path):
    app = create_app(bridge=MockMT5Bridge(initial_balance=1000.0, trade_mode="DEMO"), db_path=tmp_path / "radar.db", start_loop=False)
    with TestClient(app) as client:
        r = client.get("/api/market-radar?refresh=true")
        assert r.status_code == 200
        radar = r.json()
        assert radar["overall_regime"] in ("ACTIVE", "CASH_PROTECT")
        assert radar["total_assets"] >= 3
        syms = {a["symbol"]: a for a in radar["assets"]}
        assert "XAUUSD" in syms and "US500" in syms and "USTEC" in syms
        assert syms["XAUUSD"]["sma200"] is not None
        assert syms["XAUUSD"]["enabled_count"] >= 1


def test_broker_trade_mode_disabled_guard(tmp_path: Path):
    rm = RiskManager(RiskConfig())
    now = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
    dec = SignalDecision(strategy_id="h4_rsi3_snapback", action=DecisionAction.ENTER_LONG, direction="BUY", stop_loss=6950.0)
    disabled_spec = SymbolSpec(name="US500", digits=2, point=0.01, trade_mode=0, tradeable=False)
    res = rm.evaluate_entry(dec, BotMode.LIVE, _sample_account(), _sample_tick(bid=7000.0, spread=0.50), disabled_spec, [], now)
    assert not res.approved
    assert "TRADE_DISABLED" in res.reason

    bridge = MockMT5Bridge(initial_balance=1000.0, trade_mode="DEMO")
    bridge.disabled_symbols.add("US500")
    app = create_app(bridge=bridge, db_path=tmp_path / "disabled_sym.db", start_loop=False)
    with TestClient(app) as client:
        r = client.get("/api/market-radar?refresh=true")
        assert r.status_code == 200
        radar = r.json()
        syms = {a["symbol"]: a for a in radar["assets"]}
        assert syms["US500"]["tradeable"] is False
        assert syms["US500"]["trade_mode"] == 0
        assert syms["US500"]["status"] == "BROKER_DISABLED"
        assert syms["XAUUSD"]["tradeable"] is True
        assert radar["disabled_assets"] >= 1


def test_vwap_ema_scalp_m15_buy_sell_and_eod_exit():
    from backend.strategies.vwap_ema_scalp_m15 import VWAPEMAScalpM15Strategy

    strat = VWAPEMAScalpM15Strategy()

    # 1. BUY setup at 10:00 UTC in smooth uptrend + dip touch EMA9 -> green reclaim above VWAP
    t0 = datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc)
    buy_bars = []
    # Previous day warmup (40 bars on Dec 17) + Dec 18 morning uptrend (38 bars)
    start_dt = datetime(2026, 12, 17, 14, 0, tzinfo=timezone.utc)
    for i in range(79):
        px = 3600.0 + i * 0.6
        buy_bars.append(
            BarData(
                time_utc=(start_dt + timedelta(minutes=15 * i)).isoformat(),
                open=px - 0.3, high=px + 0.8, low=px - 0.6, close=px, tick_volume=100,
            )
        )
    # Dip candle touching below EMA9 so prev_low <= prev_EMA9 and keeping RSI7 < 65
    dip_ts = datetime(2026, 12, 18, 9, 45, tzinfo=timezone.utc)
    buy_bars.append(BarData(time_utc=dip_ts.isoformat(), open=3646.5, high=3647.0, low=3640.0, close=3641.5, tick_volume=100))
    # Green reclaim candle at 10:00 UTC above EMA9 & above daily VWAP (~3635)
    rec_ts = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
    buy_bars.append(BarData(time_utc=rec_ts.isoformat(), open=3641.5, high=3648.5, low=3641.0, close=3647.5, tick_volume=100))

    dec_buy = strat.evaluate(buy_bars, _sample_tick(bid=3647.5, spread=0.15), None)
    assert dec_buy.action == DecisionAction.ENTER_LONG
    assert dec_buy.stop_loss is not None and dec_buy.take_profit is not None
    assert dec_buy.stop_loss < dec_buy.entry_price < dec_buy.take_profit

    # 2. Same-day flat EXIT at 20:00 UTC
    pos_buy = PositionInfo(
        ticket=95, mode="PAPER", symbol="XAUUSD", direction="BUY", volume=0.01,
        entry_price=dec_buy.entry_price, current_price=3650.0,
        stop_loss=dec_buy.stop_loss, take_profit=dec_buy.take_profit,
        opened_at=rec_ts.isoformat(), strategy_id="vwap_ema_scalp_m15",
    )
    eod_bars = list(buy_bars) + [
        BarData(time_utc="2026-12-18T20:00:00+00:00", open=3649.0, high=3651.0, low=3648.0, close=3650.0, tick_volume=100)
    ]
    dec_exit = strat.evaluate(eod_bars, _sample_tick(bid=3650.0), pos_buy)
    assert dec_exit.action == DecisionAction.EXIT

    # 3. SELL setup at 14:00 UTC in smooth downtrend + bounce touch EMA9 -> red breakdown below VWAP
    sell_bars = []
    start_sell = datetime(2026, 12, 17, 18, 0, tzinfo=timezone.utc)
    for i in range(79):
        px = 3700.0 - i * 0.6
        sell_bars.append(
            BarData(
                time_utc=(start_sell + timedelta(minutes=15 * i)).isoformat(),
                open=px + 0.3, high=px + 0.6, low=px - 0.8, close=px, tick_volume=100,
            )
        )
    bounce_ts = datetime(2026, 12, 18, 13, 45, tzinfo=timezone.utc)
    sell_bars.append(BarData(time_utc=bounce_ts.isoformat(), open=3653.5, high=3660.0, low=3653.0, close=3658.5, tick_volume=100))
    drop_ts = datetime(2026, 12, 18, 14, 0, tzinfo=timezone.utc)
    sell_bars.append(BarData(time_utc=drop_ts.isoformat(), open=3658.5, high=3659.0, low=3651.5, close=3652.5, tick_volume=100))

    dec_sell = strat.evaluate(sell_bars, _sample_tick(bid=3652.5, spread=0.15), None)
    assert dec_sell.action == DecisionAction.ENTER_SHORT
    assert dec_sell.stop_loss is not None and dec_sell.take_profit is not None
    assert dec_sell.take_profit < dec_sell.entry_price < dec_sell.stop_loss


def test_h4_donchian_bidir_adx_buy_sell_and_chandelier_trail():
    from backend.strategies.h4_donchian_bidir_adx import H4DonchianBiDirADXStrategy

    strat = H4DonchianBiDirADXStrategy()
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)

    # 1. Strong uptrend (EMA50 > EMA200, ADX > 20) + breakout above 20-bar high -> ENTER_LONG
    up_bars = [
        BarData(
            time_utc=(t0 + timedelta(hours=4 * i)).isoformat(),
            open=3000.0 + i * 2.0, high=3006.0 + i * 2.0, low=2998.0 + i * 2.0, close=3004.0 + i * 2.0,
        )
        for i in range(215)
    ]
    prior_hi = max(b.high for b in up_bars[-20:])
    up_bars.append(
        BarData(
            time_utc=(t0 + timedelta(hours=4 * 215)).isoformat(),
            open=prior_hi - 1.0, high=prior_hi + 25.0, low=prior_hi - 2.0, close=prior_hi + 20.0,
        )
    )
    dec_buy = strat.evaluate(up_bars, _sample_tick(bid=prior_hi + 20.0, spread=0.15), None)
    assert dec_buy.action == DecisionAction.ENTER_LONG
    assert dec_buy.stop_loss is not None and dec_buy.stop_loss < dec_buy.entry_price
    # Upward Chandelier trail tightening on higher bar
    pos_buy = PositionInfo(
        ticket=101, mode="LIVE", symbol="XAUUSD", direction="BUY", volume=0.01,
        entry_price=dec_buy.entry_price, current_price=prior_hi + 80.0, stop_loss=dec_buy.stop_loss,
        opened_at=up_bars[-1].time_utc, strategy_id="h4_donchian_bidir_adx",
    )
    up_bars.append(
        BarData(
            time_utc=(t0 + timedelta(hours=4 * 216)).isoformat(),
            open=prior_hi + 20.0, high=prior_hi + 90.0, low=prior_hi + 18.0, close=prior_hi + 85.0,
        )
    )
    hold_buy = strat.evaluate(up_bars, _sample_tick(bid=prior_hi + 85.0), pos_buy)
    assert hold_buy.action == DecisionAction.ABSTAIN
    assert hold_buy.metadata.get("update_stop_loss", 0) > dec_buy.stop_loss

    # 2. Strong downtrend (EMA50 < EMA200, ADX > 20) + breakdown below 20-bar low -> ENTER_SHORT
    dn_bars = [
        BarData(
            time_utc=(t0 + timedelta(hours=4 * i)).isoformat(),
            open=4000.0 - i * 2.0, high=4002.0 - i * 2.0, low=3994.0 - i * 2.0, close=3996.0 - i * 2.0,
        )
        for i in range(215)
    ]
    prior_lo = min(b.low for b in dn_bars[-20:])
    dn_bars.append(
        BarData(
            time_utc=(t0 + timedelta(hours=4 * 215)).isoformat(),
            open=prior_lo + 1.0, high=prior_lo + 2.0, low=prior_lo - 25.0, close=prior_lo - 20.0,
        )
    )
    dec_sell = strat.evaluate(dn_bars, _sample_tick(bid=prior_lo - 20.0, spread=0.15), None)
    assert dec_sell.action == DecisionAction.ENTER_SHORT
    assert dec_sell.stop_loss is not None and dec_sell.stop_loss > dec_sell.entry_price
    # Downward Chandelier trail tightening on lower bar
    pos_sell = PositionInfo(
        ticket=102, mode="LIVE", symbol="XAUUSD", direction="SELL", volume=0.01,
        entry_price=dec_sell.entry_price, current_price=prior_lo - 80.0, stop_loss=dec_sell.stop_loss,
        opened_at=dn_bars[-1].time_utc, strategy_id="h4_donchian_bidir_adx",
    )
    dn_bars.append(
        BarData(
            time_utc=(t0 + timedelta(hours=4 * 216)).isoformat(),
            open=prior_lo - 20.0, high=prior_lo - 18.0, low=prior_lo - 90.0, close=prior_lo - 85.0,
        )
    )
    hold_sell = strat.evaluate(dn_bars, _sample_tick(bid=prior_lo - 85.0), pos_sell)
    assert hold_sell.action == DecisionAction.ABSTAIN
    assert hold_sell.metadata.get("update_stop_loss", 99999) < dec_sell.stop_loss

    # 3. Flat choppy market (ADX <= 20) -> ABSTAIN even on slight high break
    flat_bars = [
        BarData(
            time_utc=(t0 + timedelta(hours=4 * i)).isoformat(),
            open=3500.0, high=3510.0, low=3490.0, close=3500.0 + (1.0 if i % 2 == 0 else -1.0),
        )
        for i in range(215)
    ]
    flat_bars.append(BarData(time_utc=(t0 + timedelta(hours=4 * 215)).isoformat(), open=3500.0, high=3512.0, low=3499.0, close=3511.5))
    dec_flat = strat.evaluate(flat_bars, _sample_tick(bid=3511.5), None)
    assert dec_flat.action == DecisionAction.ABSTAIN
    assert "ADX" in dec_flat.reason


def test_v40_floating_equity_shield_auto_flatten(tmp_path: Path):
    import asyncio
    from backend.models import TelegramConfig
    from backend.telegram_notifier import TelegramNotifier
    from backend.trading_engine import TradingEngine

    db = Database(tmp_path / "shield.db")
    bridge = MockMT5Bridge(initial_balance=1000.0, trade_mode="DEMO")
    registry = StrategyRegistry(db)
    cfg = RiskConfig(enable_floating_equity_guard=True, floating_daily_flatten_pct=3.5, floating_total_dd_flatten_pct=7.5)
    rm = RiskManager(cfg)
    rm.update_equity_watermarks(1000.0)
    tg = TelegramNotifier(TelegramConfig())
    engine = TradingEngine(bridge, db, registry, rm, tg)
    ok, _ = engine.set_mode(BotMode.LIVE, confirm_live=True)
    assert ok

    # Open a bot-owned LIVE position on XAUUSD and simulate a -4.0% floating equity drop (-$40 on $1,000)
    res = bridge.send_market_order("XAUUSD", "BUY", 0.01, 2600.0, 2700.0, magic=202613, comment="GA:h4_donchian_bidir_adx")
    assert res.success and res.ticket is not None
    bridge._positions[res.ticket].profit = -40.0

    asyncio.run(engine.step_once())

    assert rm.kill_switch_active is True
    assert "Floating-Equity Daily Shield" in rm.kill_switch_reason
    assert engine.mode == BotMode.STOPPED
    assert len(bridge.get_open_positions()) == 0


def test_v40_drawdown_throttling_and_recovery():
    cfg = RiskConfig(
        risk_per_trade_pct=1.0,
        enable_dd_throttling=True,
        dd_throttle_threshold_pct=3.0,
        dd_throttle_multiplier=0.5,
    )
    rm = RiskManager(cfg)
    spec = SymbolSpec(name="XAUUSD", canonical_name="XAUUSD")

    # Peak at $10,000 -> normal 1.0% risk
    rm.update_equity_watermarks(10000.0)
    eff, throttled = rm.get_effective_risk_pct(10000.0)
    assert eff == 1.0 and throttled is False
    lot_normal = rm.calculate_lot_size(10000.0, 2650.0, 2640.0, spec)  # $100 risk / $10 per 0.01 lot -> 0.10 lot
    assert lot_normal == 0.10

    # Drop 3.5% to $9,650 -> throttled to 0.5% risk -> lot halves (~0.04 lot)
    eff_dd, throttled_dd = rm.get_effective_risk_pct(9650.0)
    assert eff_dd == 0.5 and throttled_dd is True
    lot_dd = rm.calculate_lot_size(9650.0, 2650.0, 2640.0, spec)
    assert lot_dd == 0.04  # floor(48.25 / 1000) = 0.04

    # Recovery to new peak $10,200 -> restores normal 1.0% risk
    rm.update_equity_watermarks(10200.0)
    eff_rec, throttled_rec = rm.get_effective_risk_pct(10200.0)
    assert eff_rec == 1.0 and throttled_rec is False


def test_v40_min_lot_actual_risk_cap_blocks_oversized_silver():
    cfg = RiskConfig(risk_per_trade_pct=0.75, enable_min_lot_risk_cap=True, max_actual_risk_multiplier=2.5)
    rm = RiskManager(cfg)
    now = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
    # XAGUSD: 0.01 lot = 50 oz -> $1.00 SL = $50 actual risk
    xag_spec = SymbolSpec(
        name="XAGUSD", canonical_name="XAGUSD", digits=3, point=0.001,
        contract_size=5000.0, trade_tick_size=0.001, trade_tick_value=5.0,
        volume_min=0.01, volume_max=100.0, volume_step=0.01,
    )
    dec = SignalDecision(strategy_id="h4_donchian_bidir_adx", action=DecisionAction.ENTER_LONG, direction="BUY", stop_loss=41.500)
    tick = TickData(symbol="XAGUSD", bid=42.494, ask=42.500, mid=42.497, spread_price=0.006, spread_points=6.0, timestamp_utc=now.isoformat())

    # On $1,000 balance: target=$7.50, 2.5x cap=$18.75 < $50 actual risk -> BLOCKED
    small_acc = _sample_account().model_copy(update={"balance": 1000.0, "equity": 1000.0, "margin_free": 1000.0})
    res_small = rm.evaluate_entry(dec, BotMode.LIVE, small_acc, tick, xag_spec, [], now)
    assert res_small.approved is False
    assert "Min-lot risk cap blocked" in res_small.reason

    # On $5,000 balance: target=$37.50, 2.5x cap=$93.75 >= $50 actual risk -> APPROVED
    rm2 = RiskManager(cfg)
    big_acc = _sample_account().model_copy(update={"balance": 5000.0, "equity": 5000.0, "margin_free": 5000.0})
    res_big = rm2.evaluate_entry(dec, BotMode.LIVE, big_acc, tick, xag_spec, [], now)
    assert res_big.approved is True
    assert res_big.volume == 0.01


def test_v40_broker_symbol_alias_resolver_and_status(tmp_path: Path):
    bridge = MockMT5Bridge(initial_balance=1000.0, trade_mode="DEMO")
    bridge.broker_aliases = {"XAUUSD": "XAUUSDm", "US500": "US500.cash", "USTEC": "US100.cash"}
    assert bridge.resolve_broker_symbol("USTEC") == "US100.cash"
    assert bridge.to_canonical_symbol("US100.cash") == "USTEC"
    assert bridge.to_canonical_symbol("US500.cash") == "US500"

    app = create_app(bridge=bridge, db_path=tmp_path / "alias.db", start_loop=False)
    with TestClient(app) as client:
        st = client.get("/api/status").json()
        smap = st["broker_symbol_map"]
        assert smap["XAUUSD"]["broker_symbol"] == "XAUUSDm" and smap["XAUUSD"]["aliased"] is True
        assert smap["US500"]["broker_symbol"] == "US500.cash" and smap["US500"]["tradeable"] is True
        assert smap["USTEC"]["broker_symbol"] == "US100.cash" and smap["USTEC"]["tradeable"] is True
        assert "goal_progress" in st
        assert st["goal_progress"]["monthly_goal_usd"] == 1000.0

        radar = client.get("/api/market-radar?refresh=true").json()
        assets = {a["symbol"]: a for a in radar["assets"]}
        assert assets["US500"]["broker_symbol"] == "US500.cash"
        assert assets["US500"]["aliased"] is True


def test_v40_goal_simulator_and_risk_presets_api(tmp_path: Path):
    app = create_app(bridge=MockMT5Bridge(initial_balance=1000.0, trade_mode="DEMO"), db_path=tmp_path / "goal.db", start_loop=False)
    with TestClient(app) as client:
        r = client.post(
            "/api/analytics/goal-simulator",
            json={
                "starting_balance": 1000.0,
                "monthly_deposit": 300.0,
                "risk_per_trade_pct": 0.75,
                "monthly_goal_usd": 1000.0,
                "horizon_months": 36,
                "simulations": 300,
            },
        )
        assert r.status_code == 200
        sim = r.json()
        assert sim["oos_profile"]["sample_months"] == 48
        s = sim["summary"]
        assert s["required_balance_for_goal_usd"] > 10000.0
        assert s["p10_end_balance_usd"] <= s["p50_end_balance_usd"] <= s["p90_end_balance_usd"]
        assert len(sim["trajectory"]) == 37

        # Test one-click risk presets
        p1 = client.post("/api/risk/preset/personal_balanced")
        assert p1.status_code == 200
        assert p1.json()["config"]["risk_per_trade_pct"] == 0.75
        assert p1.json()["config"]["enable_floating_equity_guard"] is True

        p2 = client.post("/api/risk/preset/personal_growth")
        assert p2.status_code == 200
        assert p2.json()["config"]["risk_per_trade_pct"] == 1.0

        p_bad = client.post("/api/risk/preset/nonexistent")
        assert p_bad.status_code == 400


def test_v40_demo_auto_resume_opt_in_never_resumes_real(tmp_path: Path):
    import asyncio
    from backend.models import TelegramConfig
    from backend.telegram_notifier import TelegramNotifier
    from backend.trading_engine import TradingEngine

    # 1. DEMO account with opt-in enabled & saved bot_mode=LIVE -> auto-resumes LIVE
    db_demo = Database(tmp_path / "resume_demo.db")
    db_demo.set_setting("bot_mode", BotMode.LIVE.value)
    cfg = RiskConfig(auto_resume_demo_live=True)
    eng_demo = TradingEngine(
        MockMT5Bridge(initial_balance=1000.0, trade_mode="DEMO"),
        db_demo,
        StrategyRegistry(db_demo),
        RiskManager(cfg),
        TelegramNotifier(TelegramConfig()),
    )
    assert eng_demo.mode == BotMode.STOPPED
    asyncio.run(eng_demo.step_once())
    assert eng_demo.mode == BotMode.LIVE

    # 2. REAL account with same opt-in & saved bot_mode=LIVE -> MUST NEVER auto-resume LIVE!
    db_real = Database(tmp_path / "resume_real.db")
    db_real.set_setting("bot_mode", BotMode.LIVE.value)
    eng_real = TradingEngine(
        MockMT5Bridge(initial_balance=1000.0, trade_mode="REAL"),
        db_real,
        StrategyRegistry(db_real),
        RiskManager(cfg),
        TelegramNotifier(TelegramConfig()),
    )
    asyncio.run(eng_real.step_once())
    assert eng_real.mode == BotMode.STOPPED


def test_v41_broker_alias_cache_no_poisoning_and_duplicate_guard():
    bridge = MockMT5Bridge(initial_balance=10000.0, trade_mode="DEMO")
    bridge.broker_aliases = {"XAUUSD": "XAUUSDm", "US500": "US500m", "USTEC": "USTECm"}
    # Passing an already-aliased broker symbol must NOT poison canonical resolution!
    assert bridge.resolve_broker_symbol("XAUUSD") == "XAUUSDm"
    assert bridge.resolve_broker_symbol("XAUUSDm") == "XAUUSDm"
    assert bridge.to_canonical_symbol("XAUUSDm") == "XAUUSD"
    assert bridge.to_canonical_symbol("XAUUSDM") == "XAUUSD"

    # RiskManager must block duplicate open trade from same strategy even with case mismatch
    rm = RiskManager(RiskConfig(max_open_positions=6, max_positions_per_symbol=2))
    now = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)
    spec = bridge.get_symbol_spec("XAUUSD")
    dec = SignalDecision(strategy_id="vwap_ema_scalp_m15", action=DecisionAction.ENTER_LONG, direction="BUY", stop_loss=2640.0)
    existing = [
        PositionInfo(
            ticket=123, mode="LIVE", symbol="XAUUSDM", direction="BUY", volume=0.05,
            entry_price=2650.0, current_price=2651.0, strategy_id="vwap_ema_scalp_m15", magic=202612,
        )
    ]
    tick = TickData(symbol="XAUUSD", bid=2650.0, ask=2650.2, mid=2650.1, spread_price=0.2, spread_points=20.0, timestamp_utc=now.isoformat())
    res = rm.evaluate_entry(dec, BotMode.LIVE, _sample_account(), tick, spec, existing, now)
    assert res.approved is False
    assert "Duplicate position blocked" in res.reason


def test_v41_reset_kill_switch_reanchors_daily_equity_and_allows_live_resume(tmp_path: Path):
    import asyncio
    from backend.models import TelegramConfig
    from backend.telegram_notifier import TelegramNotifier
    from backend.trading_engine import TradingEngine

    db = Database(tmp_path / "ks_reset.db")
    bridge = MockMT5Bridge(initial_balance=10000.0, trade_mode="DEMO")
    rm = RiskManager(RiskConfig(enable_floating_equity_guard=True, floating_daily_flatten_pct=3.5))
    engine = TradingEngine(bridge, db, StrategyRegistry(db), rm, TelegramNotifier(TelegramConfig()))
    ok, _ = engine.set_mode(BotMode.LIVE, confirm_live=True)
    assert ok

    # Establish peak $10,500 then drop balance to $10,100 (-3.81% daily loss) -> Kill Switch triggers
    rm.update_equity_watermarks(10500.0, account_key="LIVE:999999")
    bridge._balance = 10100.0
    asyncio.run(engine.step_once())
    assert rm.kill_switch_active is True
    assert engine.mode == BotMode.STOPPED

    # Reset Kill Switch via engine -> re-anchors daily_start_equity to $10,100 -> LIVE stays active!
    reset_res = engine.reset_kill_switch()
    assert reset_res["kill_switch_active"] is False
    assert reset_res["reanchored_equity"] == 10100.0
    ok2, _ = engine.set_mode(BotMode.LIVE, confirm_live=True)
    assert ok2
    asyncio.run(engine.step_once())
    assert rm.kill_switch_active is False
    assert engine.mode == BotMode.LIVE


def test_v41_stopped_mode_shows_real_mt5_equity_not_fake_90pct_dd(tmp_path: Path):
    bridge = MockMT5Bridge(initial_balance=10149.05, trade_mode="DEMO")
    app = create_app(bridge=bridge, db_path=tmp_path / "stopped_eq.db", start_loop=False)
    app.state.engine._paper_balance = 1000.0
    app.state.engine.mode = BotMode.STOPPED
    app.state.risk_manager.update_equity_watermarks(10500.0, account_key="LIVE:999999")

    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert st["goal_progress"]["current_equity"] == 10149.05
        # Real DD from 10500 -> 10149.05 is ~3.34%, NOT 90.49% from comparing Paper $1,000!
        assert 3.0 <= st["risk_status"]["daily_drawdown_pct"] <= 3.6
        assert st["risk_status"]["daily_drawdown_pct"] < 10.0


def test_v41_watermarks_persist_across_restart_and_isolate_accounts(tmp_path: Path):
    from backend.models import TelegramConfig
    from backend.telegram_notifier import TelegramNotifier
    from backend.trading_engine import TradingEngine

    db_path = tmp_path / "wm_persist.db"
    db1 = Database(db_path)
    rm1 = RiskManager(RiskConfig())
    eng1 = TradingEngine(MockMT5Bridge(initial_balance=10500.0), db1, StrategyRegistry(db1), rm1, TelegramNotifier(TelegramConfig()))
    rm1.update_equity_watermarks(10500.0, account_key="LIVE:222222")
    eng1._persist_watermarks()

    # Simulate fresh process restart against same DB
    db2 = Database(db_path)
    rm2 = RiskManager(RiskConfig())
    _ = TradingEngine(MockMT5Bridge(initial_balance=10200.0), db2, StrategyRegistry(db2), rm2, TelegramNotifier(TelegramConfig()))
    assert rm2.watermark_account_key == "LIVE:222222"
    assert rm2.peak_equity == 10500.0
    assert rm2.daily_start_equity == 10500.0

    # Switching to a different account resets watermarks cleanly instead of mixing balances!
    rm2.update_equity_watermarks(1000.0, account_key="LIVE:333333")
    assert rm2.watermark_account_key == "LIVE:333333"
    assert rm2.peak_equity == 1000.0
    assert rm2.daily_start_equity == 1000.0


def test_v41_vwap_daily_trade_cap_and_post_loss_cooldown(tmp_path: Path):
    import asyncio
    from backend.models import StrategyUpdateRequest, TelegramConfig
    from backend.telegram_notifier import TelegramNotifier
    from backend.trading_engine import TradingEngine

    db = Database(tmp_path / "antichop.db")
    bridge = MockMT5Bridge(initial_balance=10000.0, trade_mode="DEMO")
    registry = StrategyRegistry(db)
    for item in registry.list_items():
        registry.update(item.strategy_id, StrategyUpdateRequest(enabled=(item.strategy_id == "vwap_ema_scalp_m15")))
    engine = TradingEngine(bridge, db, registry, RiskManager(RiskConfig()), TelegramNotifier(TelegramConfig()))
    engine.mode = BotMode.PAPER

    # Craft valid M15 BUY signal bars on XAUUSD (same clean dip-reclaim setup with RSI7 < 65)
    start_dt = datetime(2026, 12, 22, 14, 0, tzinfo=timezone.utc)
    bars = [
        BarData(
            time_utc=(start_dt + timedelta(minutes=15 * i)).isoformat(),
            open=3600.0 + i * 0.6 - 0.3, high=3600.0 + i * 0.6 + 0.8,
            low=3600.0 + i * 0.6 - 0.6, close=3600.0 + i * 0.6, tick_volume=100,
        )
        for i in range(79)
    ]
    bars.append(BarData(time_utc="2026-12-23T09:45:00+00:00", open=3646.5, high=3647.0, low=3640.0, close=3641.5, tick_volume=100))
    bars.append(BarData(time_utc="2026-12-23T10:00:00+00:00", open=3641.5, high=3648.5, low=3641.0, close=3647.5, tick_volume=100))
    bars.append(BarData(time_utc="2026-12-23T10:15:00+00:00", open=3647.5, high=3648.0, low=3647.0, close=3647.8, tick_volume=100))  # forming
    bridge.get_bars = lambda tf, count=260, symbol=None: bars  # type: ignore[method-assign]

    # 1. Insert a losing trade closed 5 minutes ago -> post-loss cooldown (30m) MUST block new entry!
    now = datetime.now(timezone.utc)
    db.insert_trade(
        {
            "mode": "PAPER", "ticket": 600001, "strategy_id": "vwap_ema_scalp_m15", "symbol": "XAUUSD",
            "direction": "BUY", "volume": 0.05, "requested_price": 3620.0, "fill_price": 3620.0,
            "pnl": -50.0, "status": "CLOSED",
            "opened_at": (now - timedelta(minutes=45)).isoformat(),
            "closed_at": (now - timedelta(minutes=5)).isoformat(),
        }
    )
    asyncio.run(engine.step_once())
    assert len(db.get_open_paper_trades()) == 0
    latest_j = db.get_journal(limit=1)[0]
    assert latest_j["action"] == "RISK_BLOCKED"
    assert "cooldown" in latest_j["risk_reason"].lower()

    # 2. Insert 2 more trades today (total 3/3) and advance bar timestamp -> daily trade cap MUST block!
    for idx in (2, 3):
        db.insert_trade(
            {
                "mode": "PAPER", "ticket": 600000 + idx, "strategy_id": "vwap_ema_scalp_m15", "symbol": "XAUUSD",
                "direction": "BUY", "volume": 0.05, "requested_price": 3620.0, "fill_price": 3620.0,
                "pnl": 80.0, "status": "CLOSED",
                "opened_at": (now - timedelta(hours=2)).isoformat(),
                "closed_at": (now - timedelta(hours=1)).isoformat(),
            }
        )
    engine._last_evaluated_bar.clear()
    asyncio.run(engine.step_once())
    assert len(db.get_open_paper_trades()) == 0
    latest_j2 = db.get_journal(limit=1)[0]
    assert latest_j2["action"] == "RISK_BLOCKED"
    assert "daily trade cap" in latest_j2["risk_reason"].lower()


def test_v41_close_position_records_realized_deal_pnl(tmp_path: Path):
    import asyncio
    from backend.models import TelegramConfig
    from backend.telegram_notifier import TelegramNotifier
    from backend.trading_engine import TradingEngine

    db = Database(tmp_path / "close_pnl.db")
    bridge = MockMT5Bridge(initial_balance=10000.0, trade_mode="DEMO")
    engine = TradingEngine(bridge, db, StrategyRegistry(db), RiskManager(RiskConfig()), TelegramNotifier(TelegramConfig()))
    bridge.set_mock_price(2650.0, spread=0.20)
    res = bridge.send_market_order("XAUUSD", "BUY", 0.10, 2630.0, 2690.0, magic=202612, comment="GA:vwap_ema_scalp_m15")
    assert res.success and res.ticket is not None
    db.insert_trade(
        {
            "mode": "LIVE", "ticket": res.ticket, "strategy_id": "vwap_ema_scalp_m15", "symbol": "XAUUSD",
            "direction": "BUY", "volume": 0.10, "requested_price": res.fill_price, "fill_price": res.fill_price,
            "status": "OPEN", "magic": 202612, "account_login": 999999,
        }
    )
    # Move price +$10 without refreshing _known_live_tickets -> close_position must still pull exact deal PnL!
    bridge.set_mock_price(2660.0, spread=0.20)
    ok, _ = asyncio.run(engine.close_position(res.ticket, "LIVE", reason="Manual close"))
    assert ok
    saved = db.get_trades(limit=5, mode="LIVE")[0]
    assert saved["status"] == "CLOSED"
    assert saved["pnl"] > 90.0  # +$9.80 * 10 oz = +$98.00 exact realized profit!
    assert saved["commission"] == -0.20


def test_exness_3digit_gold_spread_normalization():
    rm = RiskManager(RiskConfig(max_spread_points=400.0, max_spread_atr_pct=20.0))
    now = datetime(2026, 12, 28, 10, 0, tzinfo=timezone.utc)
    spec_3d = SymbolSpec(
        name="XAUUSDm",
        canonical_name="XAUUSD",
        digits=3,
        point=0.001,
        contract_size=100.0,
        trade_tick_size=0.001,
        trade_tick_value=0.1,
        volume_min=0.01,
        volume_max=200.0,
        volume_step=0.01,
    )
    # Normal Exness $0.45 gold spread = 450 raw 3-digit points -> normalized 45.0 std pts -> APPROVED
    tick_ok = TickData(
        symbol="XAUUSD", bid=3605.000, ask=3605.450, mid=3605.225,
        spread_price=0.450, spread_points=450.0, timestamp_utc=now.isoformat(),
    )
    dec = SignalDecision(
        strategy_id="h4_donchian_bidir_adx", action=DecisionAction.ENTER_LONG,
        direction="BUY", stop_loss=3565.000, metadata={"atr": 25.0},
    )
    res_ok = rm.evaluate_entry(dec, BotMode.LIVE, _sample_account(10080.0), tick_ok, spec_3d, [], now)
    assert res_ok.approved, res_ok.reason

    # Extreme $4.50 gold spread = 4500 raw 3-digit points -> normalized 450.0 > 400.0 -> BLOCKED
    tick_bad = TickData(
        symbol="XAUUSD", bid=3605.000, ask=3609.500, mid=3607.250,
        spread_price=4.500, spread_points=4500.0, timestamp_utc=now.isoformat(),
    )
    res_bad = rm.evaluate_entry(dec, BotMode.LIVE, _sample_account(10080.0), tick_bad, spec_3d, [], now)
    assert not res_bad.approved
    assert "Spread too wide" in res_bad.reason


def test_risk_manager_blocks_zero_equity_in_live_and_enforces_monthly_floating_shield():
    rm = RiskManager(RiskConfig(max_monthly_loss_pct=5.0, floating_daily_flatten_pct=8.0, floating_total_dd_flatten_pct=12.0))
    now = datetime(2026, 12, 28, 10, 0, tzinfo=timezone.utc)
    fresh_tick = _sample_tick().model_copy(update={"timestamp_utc": now.isoformat()})
    dec = SignalDecision(strategy_id="h4_donchian_bidir_adx", action=DecisionAction.ENTER_LONG, direction="BUY", stop_loss=2640.0)
    bad_acc = _sample_account(equity=0.0, trade_mode="DEMO")
    res = rm.evaluate_entry(dec, BotMode.LIVE, bad_acc, fresh_tick, _sample_spec(), [], now)
    assert not res.approved
    assert "equity" in res.reason.lower()

    # Floating monthly loss >= 5.0% triggers emergency flatten even if daily/total caps are looser
    rm.update_equity_watermarks(10000.0, now_utc=datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc), account_key="LIVE:222222")
    rm.update_equity_watermarks(9700.0, now_utc=now, account_key="LIVE:222222")  # new day starts at 9700
    hit, reason = rm.check_floating_equity_guard(9480.0, now_utc=now, account_key="LIVE:222222")  # -5.2% monthly, -2.27% daily
    assert hit
    assert "Monthly Shield" in reason


def test_d1_turn_of_month_safe_on_forex_prices():
    strat = D1TurnOfMonthStrategy()
    base_dt = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    bars = []
    px = 1.05000
    for i in range(210):
        t = base_dt + timedelta(days=i)
        # Ensure last bar falls on day >= 28 with gentle uptrend
        px += 0.0002
        bars.append(BarData(time_utc=t.isoformat(), open=px - 0.0005, high=px + 0.0010, low=px - 0.0010, close=px))
    bars[-1] = BarData(
        time_utc=datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc).isoformat(),
        open=px - 0.0005, high=px + 0.0010, low=px - 0.0010, close=px,
    )
    tick = TickData(
        symbol="EURUSD", bid=px, ask=px + 0.00010, mid=px + 0.00005,
        spread_price=0.00010, spread_points=10.0, timestamp_utc=datetime(2026, 12, 28, 10, 0, tzinfo=timezone.utc).isoformat(),
    )
    dec = strat.evaluate(bars, tick, None)
    assert dec.action == DecisionAction.ENTER_LONG
    assert dec.stop_loss is not None
    assert 0.9 < dec.stop_loss < tick.ask  # Never negative!


def test_db_isolates_open_live_trades_and_cooldown_by_account_login(tmp_path: Path):
    db = Database(tmp_path / "acct_iso.db")
    now = datetime.now(timezone.utc)
    db.insert_trade({
        "mode": "LIVE", "ticket": 1001, "strategy_id": "vwap_ema_scalp_m15", "symbol": "XAUUSD",
        "direction": "BUY", "volume": 0.01, "requested_price": 3600.0, "fill_price": 3600.0,
        "status": "OPEN", "account_login": 111111,
    })
    db.insert_trade({
        "mode": "LIVE", "ticket": 2002, "strategy_id": "vwap_ema_scalp_m15", "symbol": "XAUUSD",
        "direction": "BUY", "volume": 0.01, "requested_price": 3600.0, "fill_price": 3600.0,
        "status": "OPEN", "account_login": 222222,
    })
    db.insert_trade({
        "mode": "LIVE", "ticket": 1002, "strategy_id": "vwap_ema_scalp_m15", "symbol": "XAUUSD",
        "direction": "BUY", "volume": 0.01, "requested_price": 3600.0, "fill_price": 3600.0,
        "pnl": -25.0, "status": "CLOSED", "opened_at": now.isoformat(), "closed_at": now.isoformat(),
        "account_login": 111111,
    })
    exness_open = db.get_open_live_trades(account_login=222222)
    assert [r["ticket"] for r in exness_open] == [2002]
    cnt_ex, last_loss_ex = db.get_strategy_today_stats("LIVE", "vwap_ema_scalp_m15", "XAUUSD", now.strftime("%Y-%m-%d"), account_login=222222)
    assert cnt_ex == 1
    assert last_loss_ex is None


def test_new_exness_daytrade_and_m30_scalp_strategies():
    from backend.strategies.h1_donchian_adx_daytrade import H1DonchianADXDayTradeStrategy
    from backend.strategies.h1_supertrend_adx_daytrade import H1SuperTrendADXDayTradeStrategy
    from backend.strategies.m30_keltner_adx_scalp import M30KeltnerADXScalpStrategy

    # 1. H1 Donchian-20 ADX Day-Trade: BUY breakout in London/NY + Chandelier trail + 24h timeout
    s_don = H1DonchianADXDayTradeStrategy()
    base = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    bars_h1 = []
    px = 3500.0
    for i in range(240):
        t = base + timedelta(hours=i)
        px += 1.0
        bars_h1.append(BarData(time_utc=t.isoformat(), open=px - 0.5, high=px + 1.5, low=px - 1.5, close=px))
    # Force final closed bar at 14:00 UTC with strong breakout above prior 20-bar high
    brk_t = datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc)
    bars_h1[-1] = BarData(time_utc=brk_t.isoformat(), open=px, high=px + 25.0, low=px - 1.0, close=px + 22.0)
    tick_xau = TickData(symbol="XAUUSD", bid=px + 22.0, ask=px + 22.2, mid=px + 22.1, spread_price=0.2, spread_points=200.0, timestamp_utc=brk_t.isoformat())
    dec = s_don.evaluate(bars_h1, tick_xau, None)
    assert dec.action == DecisionAction.ENTER_LONG
    assert dec.stop_loss is not None and dec.stop_loss < tick_xau.ask

    # 2. H1 SuperTrend + ADX Day-Trade: flip exit when SuperTrend turns opposite
    s_st = H1SuperTrendADXDayTradeStrategy()
    open_pos_sell = PositionInfo(
        ticket=701, mode="LIVE", symbol="USTEC", direction="SELL", volume=0.1,
        entry_price=px + 10.0, current_price=px + 22.0, stop_loss=px + 40.0,
        strategy_id=s_st.strategy_id, opened_at=(brk_t - timedelta(hours=2)).isoformat(),
    )
    dec_st_exit = s_st.evaluate(bars_h1, tick_xau, open_pos_sell)
    assert dec_st_exit.action == DecisionAction.EXIT
    assert "SuperTrend" in dec_st_exit.reason

    # 3. M30 Keltner-1.8 + ADX Scalp: BUY breakout during London/NY + mandatory 20:00 UTC zero-swap exit
    s_kelt = M30KeltnerADXScalpStrategy()
    bars_m30 = []
    px2 = 27000.0
    for i in range(230):
        t = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc) + timedelta(minutes=30 * i)
        px2 += 5.0
        bars_m30.append(BarData(time_utc=t.isoformat(), open=px2 - 2.0, high=px2 + 8.0, low=px2 - 8.0, close=px2))
    # Pull back below k_up_prev on bars[-2], then surge above k_up_cur on bars[-1] at 14:30 UTC
    bars_m30[-2] = BarData(
        time_utc=datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc).isoformat(),
        open=px2, high=px2 + 4.0, low=px2 - 40.0, close=px2 - 35.0,
    )
    bars_m30[-1] = BarData(
        time_utc=datetime(2026, 12, 15, 14, 30, tzinfo=timezone.utc).isoformat(),
        open=px2 - 35.0, high=px2 + 95.0, low=px2 - 35.0, close=px2 + 90.0,
    )
    tick_nq = TickData(symbol="USTEC", bid=px2 + 90.0, ask=px2 + 91.0, mid=px2 + 90.5, spread_price=1.0, spread_points=100.0, timestamp_utc=bars_m30[-1].time_utc)
    dec_k = s_kelt.evaluate(bars_m30, tick_nq, None)
    assert dec_k.action == DecisionAction.ENTER_LONG
    assert dec_k.stop_loss is not None and dec_k.stop_loss < tick_nq.ask

    # Same-day 20:00 UTC flat exit check (zero swap!)
    bars_m30_eod = list(bars_m30)
    bars_m30_eod[-1] = BarData(
        time_utc=datetime(2026, 12, 15, 20, 0, tzinfo=timezone.utc).isoformat(),
        open=px2 + 85.0, high=px2 + 95.0, low=px2 + 80.0, close=px2 + 88.0,
    )
    open_k = PositionInfo(
        ticket=702, mode="LIVE", symbol="USTEC", direction="BUY", volume=0.1,
        entry_price=px2 + 91.0, current_price=px2 + 88.0, stop_loss=px2 + 40.0,
        strategy_id=s_kelt.strategy_id, opened_at=datetime(2026, 12, 15, 14, 30, tzinfo=timezone.utc).isoformat(),
    )
    dec_eod = s_kelt.evaluate(bars_m30_eod, tick_nq, open_k)
    assert dec_eod.action == DecisionAction.EXIT
    assert "zero swap" in dec_eod.reason.lower()

    # 4. H1 Keltner-1.5 + ADX Day-Trade (DE40): BUY breakout on H1
    from backend.strategies.h1_keltner_adx_daytrade import H1KeltnerADXDayTradeStrategy
    s_de40 = H1KeltnerADXDayTradeStrategy()
    bars_de = []
    px3 = 26000.0
    for i in range(230):
        t = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc) + timedelta(hours=i)
        px3 += 6.0
        bars_de.append(BarData(time_utc=t.isoformat(), open=px3 - 3.0, high=px3 + 10.0, low=px3 - 10.0, close=px3))
    bars_de[-2] = BarData(time_utc=datetime(2026, 12, 15, 13, 0, tzinfo=timezone.utc).isoformat(), open=px3, high=px3 + 5.0, low=px3 - 45.0, close=px3 - 40.0)
    bars_de[-1] = BarData(time_utc=datetime(2026, 12, 15, 14, 0, tzinfo=timezone.utc).isoformat(), open=px3 - 40.0, high=px3 + 120.0, low=px3 - 40.0, close=px3 + 115.0)
    tick_de = TickData(symbol="DE40", bid=px3 + 115.0, ask=px3 + 116.0, mid=px3 + 115.5, spread_price=1.0, spread_points=10.0, timestamp_utc=bars_de[-1].time_utc)
    dec_de = s_de40.evaluate(bars_de, tick_de, None)
    assert dec_de.action == DecisionAction.ENTER_LONG
    assert dec_de.stop_loss is not None and dec_de.stop_loss < tick_de.ask













