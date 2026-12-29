"""Async live & paper trading engine with Decision Journal, SL/TP monitor, and Kill Switch."""

from __future__ import annotations

import asyncio
import logging
import time as monotonic_time
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine, Optional

from .config import DEFAULT_WATCHLIST, ENGINE_POLL_INTERVAL_SECONDS, STRATEGY_MAGIC_MAP
from .database import Database
from .goal_simulator import estimate_oos_monthly_rate
from .models import (
    AccountSnapshot,
    BotMode,
    DecisionAction,
    PositionInfo,
    RiskConfig,
    TelegramConfig,
    TickData,
    utc_now_iso,
)
from .mt5_bridge import BaseMT5Bridge, calc_pnl_usd
from .news_filter import NewsFilter
from .risk_manager import RiskManager
from .strategies.registry import StrategyRegistry
from .telegram_notifier import TelegramNotifier

logger = logging.getLogger("gold_atlas.engine")


class TradingEngine:
    def __init__(
        self,
        bridge: BaseMT5Bridge,
        db: Database,
        registry: StrategyRegistry,
        risk_manager: RiskManager,
        telegram: TelegramNotifier,
        news_filter: Optional[NewsFilter] = None,
    ):
        self.bridge = bridge
        self.db = db
        self.registry = registry
        self.risk_manager = risk_manager
        self.telegram = telegram
        self.news_filter = news_filter or NewsFilter(db)

        # Safety: never auto-resume LIVE on REAL accounts; only allow opt-in DEMO auto-resume once connected
        saved_mode = self.db.get_setting("bot_mode", BotMode.PAPER.value)
        self._saved_mode_str: str = str(saved_mode or BotMode.PAPER.value)
        self._demo_auto_resume_checked: bool = False
        self.mode: BotMode = BotMode.PAPER if saved_mode == BotMode.PAPER.value else BotMode.STOPPED

        # Restore persisted equity watermarks across restarts so daily/monthly DD shields survive reboots!
        saved_wm = self.db.get_setting("risk_watermarks")
        if saved_wm:
            self.risk_manager.load_watermarks(saved_wm)

        self._task: Optional[asyncio.Task] = None
        self._running = False
        self._started_mono = monotonic_time.monotonic()
        self._last_news_refresh_mono: float = 0.0
        self._last_persisted_wm: Optional[dict[str, object]] = dict(saved_wm) if isinstance(saved_wm, dict) else None
        self._last_evaluated_bar: dict[str, str] = {}
        self._last_tick: Optional[TickData] = None
        self._last_account: AccountSnapshot = AccountSnapshot()
        self._paper_ticket_seq: int = int(self.db.get_setting("paper_ticket_seq", 500001) or 500001)
        self._paper_balance: float = float(self.db.get_setting("paper_balance", 10000.0) or 10000.0)
        self._known_live_tickets: dict[int, PositionInfo] = {}
        self._initial_sl_by_ticket: dict[int, float] = {}
        self._mt5_was_connected: bool = False
        self._reconnect_attempts: int = 0
        self._next_reconnect_mono: float = 0.0
        self._radar_cache: dict[str, Any] = {}
        self._radar_cache_mono: float = 0.0
        self._symbol_map_cache: dict[str, dict[str, object]] = {}
        self._symbol_map_cache_mono: float = 0.0
        self._symbol_map_cache_login: Optional[int] = None
        self._subscribers: set[Callable[[dict[str, Any]], Coroutine[Any, Any, None]]] = set()

    def invalidate_broker_caches(self) -> None:
        self._symbol_map_cache = {}
        self._symbol_map_cache_mono = 0.0
        self._symbol_map_cache_login = None
        self._radar_cache = {}
        self._radar_cache_mono = 0.0

    def subscribe(self, callback: Callable[[dict[str, Any]], Coroutine[Any, Any, None]]) -> None:
        self._subscribers.add(callback)

    def unsubscribe(self, callback: Callable[[dict[str, Any]], Coroutine[Any, Any, None]]) -> None:
        self._subscribers.discard(callback)

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="gold-atlas-trading-loop")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def set_mode(self, new_mode: BotMode, confirm_live: bool = False) -> tuple[bool, str]:
        if new_mode == BotMode.LIVE:
            if not confirm_live:
                return False, "Explicit confirmation (confirm_live=true) is required to enable LIVE mode"
            acc = self.bridge.get_account_snapshot()
            if not acc.connected:
                return False, "Cannot enable LIVE mode while MetaTrader 5 is disconnected"
            if acc.trade_mode == "REAL" and not self.risk_manager.config.allow_live_on_real_account:
                return False, "REAL account detected — enable 'allow_live_on_real_account' in Risk Settings first"
            if self.risk_manager.kill_switch_active:
                return False, "Reset Kill Switch before enabling LIVE mode"

        self.mode = new_mode
        if new_mode != BotMode.LIVE:
            self.db.set_setting("bot_mode", new_mode.value)
            self._saved_mode_str = new_mode.value
        else:
            acc = self.bridge.get_account_snapshot()
            if acc.trade_mode == "DEMO" and self.risk_manager.config.auto_resume_demo_live:
                self.db.set_setting("bot_mode", BotMode.LIVE.value)
                self._saved_mode_str = BotMode.LIVE.value
        return True, f"Engine mode switched to {new_mode.value}"

    def _persist_watermarks(self) -> None:
        wm = self.risk_manager.export_watermarks()
        if wm != self._last_persisted_wm:
            self.db.set_setting("risk_watermarks", wm)
            self._last_persisted_wm = wm

    def reset_kill_switch(self) -> dict[str, Any]:
        """Reset Kill Switch and re-anchor breached daily/DD watermarks to live equity so resuming LIVE works cleanly."""
        acc = self.bridge.get_account_snapshot()
        paper_open = [p for p in self.get_open_positions() if p.mode == "PAPER"]
        paper_equity = round(self._paper_balance + sum(p.profit for p in paper_open), 2)
        use_live = (self.mode == BotMode.LIVE) or (self.mode == BotMode.STOPPED and acc.connected and acc.equity > 0)
        cur_eq = float(acc.equity) if (use_live and acc.equity > 0) else paper_equity
        acc_key = f"LIVE:{acc.login}" if (use_live and acc.login) else "PAPER"
        self.risk_manager.update_equity_watermarks(cur_eq, account_key=acc_key)
        self.risk_manager.reset_kill_switch(current_equity=cur_eq)
        self._persist_watermarks()
        return {
            "ok": True,
            "kill_switch_active": False,
            "reanchored_equity": round(cur_eq, 2),
        }

    def _next_paper_ticket(self) -> int:
        t = self._paper_ticket_seq
        self._paper_ticket_seq += 1
        self.db.set_setting("paper_ticket_seq", self._paper_ticket_seq)
        return t

    def get_watchlist(self) -> list[str]:
        syms = list(DEFAULT_WATCHLIST)
        for s in self.registry.active_symbols():
            if s not in syms:
                syms.append(s)
        return syms

    def get_market_radar(self, force_refresh: bool = False) -> dict[str, Any]:
        """Compute Market Regime Readiness Radar (D1 SMA200 distance & strategy readiness) for active symbols."""
        now_mono = monotonic_time.monotonic()
        active_syms = self.registry.active_symbols() or ["XAUUSD", "US500", "USTEC"]
        cache_sig = ",".join(active_syms)
        if (
            not force_refresh
            and self._radar_cache
            and self._radar_cache.get("_sig") == cache_sig
            and (now_mono - self._radar_cache_mono) < 20.0
        ):
            return self._radar_cache["payload"]

        enabled = self.registry.enabled_strategies()
        items: list[dict[str, Any]] = []
        for sym in active_syms:
            tick = self.bridge.get_tick(sym)
            spec = self.bridge.get_symbol_spec(sym)
            d1_raw = self.bridge.get_bars("D1", count=360, symbol=sym)
            d1_closed = d1_raw[:-1] if len(d1_raw) > 1 else d1_raw
            strat_objs = [s for s in enabled if sym in s.symbols]

            if len(d1_closed) < 201:
                items.append(
                    {
                        "symbol": sym,
                        "broker_symbol": spec.name,
                        "aliased": spec.name != sym,
                        "digits": spec.digits,
                        "trade_mode": spec.trade_mode,
                        "tradeable": spec.tradeable,
                        "current_price": tick.bid if tick else (d1_closed[-1].close if d1_closed else None),
                        "prev_d1_close": d1_closed[-1].close if d1_closed else None,
                        "sma200": None,
                        "gap_pct": None,
                        "needed_move_pct": None,
                        "needed_points": None,
                        "days_below_sma200": 0,
                        "is_bull_regime": False,
                        "status": "BROKER_DISABLED" if not spec.tradeable else "WARMUP",
                        "enabled_strategies": [s.strategy_id for s in strat_objs],
                        "enabled_count": len(strat_objs),
                    }
                )
                continue

            closes = [b.close for b in d1_closed]
            prev_close = float(closes[-1])
            sma200 = sum(closes[-200:]) / 200.0
            cur_px = float(tick.bid) if tick else prev_close

            # Trailing count of closed D1 days below causal rolling SMA200
            days_below = 0
            for idx in range(len(closes) - 1, 199, -1):
                s200_i = sum(closes[idx - 199 : idx + 1]) / 200.0
                if closes[idx] <= s200_i:
                    days_below += 1
                else:
                    break

            is_bull = (prev_close > sma200) and spec.tradeable
            gap_pct = ((cur_px / sma200) - 1.0) * 100.0
            needed_pct = ((sma200 / max(cur_px, 1e-9)) - 1.0) * 100.0
            needed_pts = sma200 - cur_px
            if not spec.tradeable:
                status = "BROKER_DISABLED"
            else:
                status = "READY" if is_bull else ("NEAR" if needed_pct <= 3.0 else "CASH_PROTECT")

            items.append(
                {
                    "symbol": sym,
                    "broker_symbol": spec.name,
                    "aliased": spec.name != sym,
                    "digits": spec.digits,
                    "trade_mode": spec.trade_mode,
                    "tradeable": spec.tradeable,
                    "last_d1_date": d1_closed[-1].time_utc[:10],
                    "current_price": round(cur_px, spec.digits),
                    "prev_d1_close": round(prev_close, spec.digits),
                    "sma200": round(sma200, spec.digits),
                    "gap_pct": round(gap_pct, 2),
                    "needed_move_pct": round(max(0.0, needed_pct), 2),
                    "needed_points": round(needed_pts, spec.digits),
                    "days_below_sma200": days_below,
                    "is_bull_regime": is_bull,
                    "status": status,
                    "enabled_strategies": [s.strategy_id for s in strat_objs],
                    "enabled_count": len(strat_objs),
                }
            )

        bull_count = sum(1 for it in items if it["is_bull_regime"] and it["tradeable"])
        disabled_count = sum(1 for it in items if not it["tradeable"])
        below_items = [
            it for it in items
            if it["tradeable"] and not it["is_bull_regime"] and it["needed_move_pct"] is not None
        ]
        closest = min(below_items, key=lambda it: it["needed_move_pct"]) if below_items else None

        payload = {
            "timestamp_utc": utc_now_iso(),
            "overall_regime": "ACTIVE" if bull_count > 0 else "CASH_PROTECT",
            "ready_assets": bull_count,
            "disabled_assets": disabled_count,
            "total_assets": len(items),
            "closest_symbol": closest["symbol"] if closest else None,
            "closest_needed_pct": closest["needed_move_pct"] if closest else None,
            "assets": items,
        }
        self._radar_cache = {"_sig": cache_sig, "payload": payload}
        self._radar_cache_mono = now_mono
        return payload

    def get_open_positions(self, mode_override: Optional[BotMode] = None) -> list[PositionInfo]:
        active_mode = mode_override or self.mode
        positions: list[PositionInfo] = []

        # Paper positions from SQLite (multi-symbol!)
        for row in self.db.get_open_paper_trades():
            sym = row["symbol"]
            tick = self.bridge.get_tick(sym)
            spec = self.bridge.get_symbol_spec(sym)
            cur_px = row["fill_price"]
            if tick:
                cur_px = tick.bid if row["direction"] == "BUY" else tick.ask
            pnl = calc_pnl_usd(spec, row["direction"], float(row["fill_price"]), cur_px, float(row["volume"]))
            positions.append(
                PositionInfo(
                    ticket=int(row["ticket"]),
                    mode="PAPER",
                    symbol=sym,
                    direction=row["direction"],
                    volume=float(row["volume"]),
                    entry_price=float(row["fill_price"]),
                    current_price=round(cur_px, spec.digits),
                    stop_loss=row["stop_loss"],
                    take_profit=row["take_profit"],
                    profit=round(pnl, 2),
                    magic=int(row["magic"]),
                    strategy_id=row["strategy_id"],
                    comment=row["strategy_id"],
                    opened_at=row["opened_at"],
                )
            )

        # Live MT5 positions across ALL symbols
        if active_mode == BotMode.LIVE or self.bridge.get_account_snapshot().connected:
            live_pos = self.bridge.get_open_positions(symbol=None)
            magic_to_strat = {v: k for k, v in STRATEGY_MAGIC_MAP.items()}
            for p in live_pos:
                if p.magic in magic_to_strat:
                    p.strategy_id = magic_to_strat[p.magic]
                positions.append(p)
        return positions

    def get_status_payload(self) -> dict[str, Any]:
        acc = self.bridge.get_account_snapshot()
        watchlist = self.get_watchlist()
        ticks_map = self.bridge.get_ticks(watchlist)
        tick = ticks_map.get(self.bridge.symbol) or self.bridge.get_tick()
        self._last_account = acc
        self._last_tick = tick
        positions = self.get_open_positions()
        paper_open = [p for p in positions if p.mode == "PAPER"]
        paper_floating = sum(p.profit for p in paper_open)
        paper_equity = round(self._paper_balance + paper_floating, 2)

        use_live = (self.mode == BotMode.LIVE) or (self.mode == BotMode.STOPPED and acc.connected and acc.equity > 0)
        effective_equity = float(acc.equity) if (use_live and acc.equity > 0) else paper_equity
        acc_key = f"LIVE:{acc.login}" if (use_live and acc.login) else "PAPER"
        # Only mutate equity watermarks when actively monitoring (or first init) — never pollute LIVE watermarks with Paper wallet!
        if self.mode != BotMode.STOPPED or self.risk_manager.watermark_account_key != acc_key:
            if self.risk_manager.update_equity_watermarks(effective_equity, account_key=acc_key):
                self._persist_watermarks()
        daily_dd, total_dd = self.risk_manager.compute_drawdowns(effective_equity)
        monthly_dd = self.risk_manager.compute_monthly_drawdown(effective_equity)
        eff_risk_pct, dd_throttled = self.risk_manager.get_effective_risk_pct(effective_equity)

        now_utc = datetime.now(timezone.utc)
        today_str = now_utc.strftime("%Y-%m-%d")
        month_str = now_utc.strftime("%Y-%m")
        pnl_mode = "LIVE" if use_live else "PAPER"
        login_filter = acc.login if (use_live and acc.login) else None
        daily_realized = self.db.get_daily_realized_pnl(pnl_mode, today_str, account_login=login_filter)
        monthly_realized = self.db.get_monthly_realized_pnl(pnl_mode, month_str, account_login=login_filter)
        active_floating = float(acc.profit) if use_live else float(paper_floating)
        monthly_total_pnl = round(monthly_realized + active_floating, 2)
        monthly_goal = float(self.risk_manager.config.monthly_goal_usd or 1000.0)
        est_monthly_rate = estimate_oos_monthly_rate(
            float(self.risk_manager.config.risk_per_trade_pct),
            float(self.risk_manager.config.max_monthly_loss_pct),
        )
        est_monthly_power = round(effective_equity * est_monthly_rate, 2)
        req_balance_for_goal = round(monthly_goal / est_monthly_rate, 2)
        goal_pct = round(max(0.0, (monthly_total_pnl / monthly_goal) * 100.0), 1) if monthly_goal > 0 else 0.0
        bal_prog_pct = round(min(100.0, max(0.0, (effective_equity / req_balance_for_goal) * 100.0)), 1) if req_balance_for_goal > 0 else 0.0
        daily_buf = round(max(0.0, self.risk_manager.config.floating_daily_flatten_pct - daily_dd), 2)
        total_buf = round(max(0.0, self.risk_manager.config.floating_total_dd_flatten_pct - total_dd), 2)
        core_syms = ["XAUUSD", "US500", "USTEC", "XAGUSD", "DE40"]
        now_mono = monotonic_time.monotonic()
        if (
            self._symbol_map_cache
            and self._symbol_map_cache_login == acc.login
            and (now_mono - self._symbol_map_cache_mono) < 60.0
        ):
            broker_symbol_map = self._symbol_map_cache
        else:
            broker_symbol_map = self.bridge.get_symbol_map(core_syms)
            if acc.connected:
                self._symbol_map_cache = broker_symbol_map
                self._symbol_map_cache_mono = now_mono
                self._symbol_map_cache_login = acc.login

        news_status = self.news_filter.get_blackout_status(
            before_min=self.risk_manager.config.news_blackout_before_min,
            after_min=self.risk_manager.config.news_blackout_after_min,
        )
        quote_age_sec: Optional[float] = None
        if tick:
            try:
                tdt = datetime.fromisoformat(tick.timestamp_utc.replace("Z", "+00:00"))
                quote_age_sec = round(max(0.0, (now_utc - tdt).total_seconds()), 1)
            except Exception:
                quote_age_sec = None

        return {
            "timestamp_utc": utc_now_iso(),
            "mode": self.mode.value,
            "symbol": self.bridge.symbol,
            "watchlist": watchlist,
            "ticks": {k: v.model_dump() for k, v in ticks_map.items()},
            "account": acc.model_dump(),
            "paper_account": {
                "balance": round(self._paper_balance, 2),
                "equity": paper_equity,
                "floating_pnl": round(paper_floating, 2),
            },
            "tick": tick.model_dump() if tick else None,
            "positions": [p.model_dump() for p in positions],
            "risk_status": {
                "kill_switch_active": self.risk_manager.kill_switch_active,
                "kill_switch_reason": self.risk_manager.kill_switch_reason,
                "daily_drawdown_pct": daily_dd,
                "monthly_drawdown_pct": monthly_dd,
                "total_drawdown_pct": total_dd,
                "daily_realized_pnl": round(daily_realized, 2),
                "monthly_realized_pnl": round(monthly_realized, 2),
                "max_daily_loss_pct": self.risk_manager.config.max_daily_loss_pct,
                "max_monthly_loss_pct": self.risk_manager.config.max_monthly_loss_pct,
                "max_total_drawdown_pct": self.risk_manager.config.max_total_drawdown_pct,
                "base_risk_pct": self.risk_manager.config.risk_per_trade_pct,
                "effective_risk_pct": eff_risk_pct,
                "dd_throttled": dd_throttled,
                "enable_dd_throttling": self.risk_manager.config.enable_dd_throttling,
                "dd_throttle_threshold_pct": self.risk_manager.config.dd_throttle_threshold_pct,
                "enable_floating_equity_guard": self.risk_manager.config.enable_floating_equity_guard,
                "floating_daily_flatten_pct": self.risk_manager.config.floating_daily_flatten_pct,
                "floating_total_dd_flatten_pct": self.risk_manager.config.floating_total_dd_flatten_pct,
                "daily_flatten_buffer_pct": daily_buf,
                "total_flatten_buffer_pct": total_buf,
                "enable_min_lot_risk_cap": self.risk_manager.config.enable_min_lot_risk_cap,
                "max_actual_risk_multiplier": self.risk_manager.config.max_actual_risk_multiplier,
                "auto_resume_demo_live": self.risk_manager.config.auto_resume_demo_live,
            },
            "goal_progress": {
                "monthly_goal_usd": monthly_goal,
                "current_equity": round(effective_equity, 2),
                "monthly_realized_pnl": round(monthly_realized, 2),
                "floating_pnl": round(active_floating, 2),
                "monthly_total_pnl": monthly_total_pnl,
                "goal_pct": goal_pct,
                "estimated_monthly_power_usd": est_monthly_power,
                "required_balance_for_goal_usd": req_balance_for_goal,
                "balance_progress_pct": bal_prog_pct,
                "estimated_monthly_rate_pct": round(est_monthly_rate * 100.0, 2),
            },
            "broker_symbol_map": broker_symbol_map,
            "news_status": {
                "enabled": self.risk_manager.config.enable_news_filter,
                **news_status,
            },
            "health": {
                "uptime_seconds": int(monotonic_time.monotonic() - self._started_mono),
                "reconnect_attempts": self._reconnect_attempts,
                "quote_age_seconds": quote_age_sec,
                "stale_quote": bool(
                    quote_age_sec is not None and quote_age_sec > self.risk_manager.config.max_quote_age_seconds
                ),
            },
        }

    async def close_position(self, ticket: int, mode: str, reason: str = "Manual close") -> tuple[bool, str]:
        if mode == "PAPER":
            open_rows = [r for r in self.db.get_open_paper_trades() if int(r["ticket"]) == ticket]
            if not open_rows:
                return False, f"Paper trade #{ticket} not found"
            row = open_rows[0]
            sym = row["symbol"]
            tick = self.bridge.get_tick(sym)
            spec = self.bridge.get_symbol_spec(sym)
            close_px = row["fill_price"]
            if tick:
                close_px = tick.bid if row["direction"] == "BUY" else tick.ask
            pnl = round(calc_pnl_usd(spec, row["direction"], float(row["fill_price"]), close_px, float(row["volume"])), 2)
            self._paper_balance = round(self._paper_balance + pnl, 2)
            self.db.set_setting("paper_balance", self._paper_balance)
            self.db.close_trade_by_ticket(ticket, "PAPER", close_px, pnl, close_reason=reason)
            await self.telegram.notify_trade_close(
                "PAPER", row["strategy_id"], sym, row["direction"], close_px, pnl, reason, ticket
            )
            return True, f"Paper position #{ticket} ({sym}) closed at {close_px:.2f} (PnL {pnl:+.2f} USD)"

        res = self.bridge.close_position(ticket, deviation=self.risk_manager.config.default_slippage_points)
        if res.success:
            tracked = self._known_live_tickets.pop(ticket, None)
            self._initial_sl_by_ticket.pop(ticket, None)
            deal = self.bridge.get_closed_deal_for_position(ticket)
            if deal.found:
                close_px = deal.close_price
                pnl = deal.profit
                comm = deal.commission
                swap = deal.swap
            else:
                close_px = res.fill_price
                pnl = tracked.profit if tracked else 0.0
                comm = 0.0
                swap = tracked.swap if tracked else 0.0
            strat_id = tracked.strategy_id if tracked else "live"
            direction = tracked.direction if tracked else "BUY"
            sym = tracked.symbol if tracked else self.bridge.symbol
            self.db.close_trade_by_ticket(
                ticket, "LIVE", close_px, pnl, close_reason=reason, commission=comm, swap=swap
            )
            await self.telegram.notify_trade_close(
                "LIVE", strat_id, sym, direction, close_px, pnl, reason, ticket
            )
            return True, f"MT5 position #{ticket} ({sym}) closed at {close_px:.2f} (PnL {pnl:+.2f} USD)"
        return False, res.message

    async def trigger_kill_switch(self, close_positions: bool = True, reason: str = "Manual Kill Switch") -> dict[str, Any]:
        self.risk_manager.trigger_kill_switch(reason)
        self.mode = BotMode.STOPPED
        self.db.set_setting("bot_mode", BotMode.STOPPED.value)

        closed = 0
        errors = []
        if close_positions:
            # Close all PAPER trades
            for row in self.db.get_open_paper_trades():
                ok, msg = await self.close_position(int(row["ticket"]), "PAPER", reason=f"Kill Switch: {reason}")
                if ok:
                    closed += 1
                else:
                    errors.append(msg)
            # Close all LIVE bot-owned positions across ALL symbols
            bot_magics = set(STRATEGY_MAGIC_MAP.values())
            for pos in self.bridge.get_open_positions(symbol=None, magic_filter=bot_magics):
                ok, msg = await self.close_position(pos.ticket, "LIVE", reason=f"Kill Switch: {reason}")
                if ok:
                    closed += 1
                else:
                    errors.append(msg)

        self.db.log_decision(
            {
                "mode": "STOPPED",
                "strategy_id": "SYSTEM",
                "symbol": self.bridge.symbol,
                "action": "KILL_SWITCH",
                "reason": reason,
                "risk_approved": False,
                "risk_reason": f"Closed {closed} positions",
            }
        )
        await self.telegram.notify_kill_switch(reason, closed)
        return {"kill_switch_active": True, "closed_positions": closed, "errors": errors, "reason": reason}

    async def _check_paper_sl_tp(self) -> None:
        for row in self.db.get_open_paper_trades():
            tick = self.bridge.get_tick(row["symbol"])
            if tick is None:
                continue
            sl = row["stop_loss"]
            tp = row["take_profit"]
            direction = row["direction"]
            px = tick.bid if direction == "BUY" else tick.ask
            hit_reason = None
            if direction == "BUY":
                if sl is not None and px <= sl:
                    hit_reason = f"Paper Stop Loss hit ({sl:.2f})"
                elif tp is not None and px >= tp:
                    hit_reason = f"Paper Take Profit hit ({tp:.2f})"
            else:
                if sl is not None and px >= sl:
                    hit_reason = f"Paper Stop Loss hit ({sl:.2f})"
                elif tp is not None and px <= tp:
                    hit_reason = f"Paper Take Profit hit ({tp:.2f})"
            if hit_reason:
                await self.close_position(int(row["ticket"]), "PAPER", reason=hit_reason)

    async def _handle_mt5_health(self, acc: AccountSnapshot) -> bool:
        """Auto-reconnect with exponential backoff if MT5 disconnects, alerting Telegram."""
        if acc.connected:
            if self._reconnect_attempts > 0 or (not self._mt5_was_connected and self._reconnect_attempts > 0):
                await self.telegram.notify_connection_event(
                    True, f"Reconnected to {acc.server} ({acc.trade_mode}) after {self._reconnect_attempts} attempt(s)."
                )
            self._mt5_was_connected = True
            self._reconnect_attempts = 0
            self._next_reconnect_mono = 0.0
            return True

        now_mono = monotonic_time.monotonic()
        if self._mt5_was_connected:
            self._mt5_was_connected = False
            await self.telegram.notify_connection_event(False, acc.last_error or "Lost connection to MT5 terminal")

        if now_mono >= self._next_reconnect_mono:
            self._reconnect_attempts += 1
            backoff = min(60.0, 5.0 * (2 ** min(4, self._reconnect_attempts - 1)))
            self._next_reconnect_mono = now_mono + backoff
            ok, msg = await asyncio.to_thread(self.bridge.connect)
            if ok:
                logger.info("Auto-reconnected to MT5: %s", msg)
                self.invalidate_broker_caches()
                await self.telegram.notify_connection_event(True, msg)
                self._mt5_was_connected = True
                self._reconnect_attempts = 0
                return True
            logger.warning("MT5 reconnect attempt #%d failed (%s); retry in %.0fs", self._reconnect_attempts, msg, backoff)
        return False

    async def sync_closed_live_positions(self) -> int:
        """Reconcile LIVE trades in SQLite that were closed externally in MT5 (SL/TP/Manual) across all symbols."""
        acc = self.bridge.get_account_snapshot()
        open_db_live = self.db.get_open_live_trades(account_login=acc.login if acc.connected else None)
        if not open_db_live:
            return 0
        mt5_open = self.bridge.get_open_positions(symbol=None)
        open_tickets = {p.ticket for p in mt5_open}
        for p in mt5_open:
            self._known_live_tickets[p.ticket] = p

        reconciled = 0
        for row in open_db_live:
            ticket = int(row["ticket"])
            if ticket in open_tickets:
                continue
            deal = self.bridge.get_closed_deal_for_position(ticket)
            if deal.found:
                close_px = deal.close_price
                pnl = deal.profit
                comm = deal.commission
                swap = deal.swap
                reason = deal.close_reason
            else:
                tracked = self._known_live_tickets.get(ticket)
                close_px = tracked.current_price if tracked else float(row["fill_price"])
                pnl = tracked.profit if tracked else 0.0
                comm = 0.0
                swap = tracked.swap if tracked else 0.0
                reason = "Closed in MT5 (synced)"

            self._known_live_tickets.pop(ticket, None)
            self._initial_sl_by_ticket.pop(ticket, None)
            self.db.close_trade_by_ticket(
                ticket=ticket,
                mode="LIVE",
                close_price=close_px,
                pnl=pnl,
                close_reason=reason,
                commission=comm,
                swap=swap,
            )
            self.db.log_decision(
                {
                    "mode": "LIVE",
                    "strategy_id": row["strategy_id"],
                    "symbol": row["symbol"],
                    "action": DecisionAction.EXIT.value,
                    "direction": row["direction"],
                    "reason": f"{reason} (close {close_px:.2f}, PnL {pnl:+.2f} USD)",
                    "risk_approved": True,
                    "metadata": {"ticket": ticket, "commission": comm, "swap": swap},
                }
            )
            await self.telegram.notify_trade_close(
                "LIVE", row["strategy_id"], row["symbol"], row["direction"], close_px, pnl, reason, ticket
            )
            reconciled += 1
        return reconciled

    async def manage_open_positions_sl(self) -> int:
        """Apply Breakeven and Trailing Stop rules to open PAPER and bot-owned LIVE positions across all symbols."""
        if not (self.risk_manager.config.enable_breakeven or self.risk_manager.config.enable_trailing_stop):
            return 0
        bot_magics = set(STRATEGY_MAGIC_MAP.values())
        updated = 0

        for pos in self.get_open_positions():
            if pos.mode == "LIVE" and pos.magic not in bot_magics:
                continue
            tick = self.bridge.get_tick(pos.symbol)
            if tick is None:
                continue
            spec = self.bridge.get_symbol_spec(pos.symbol)
            if pos.ticket not in self._initial_sl_by_ticket and pos.stop_loss is not None:
                self._initial_sl_by_ticket[pos.ticket] = pos.stop_loss
            init_sl = self._initial_sl_by_ticket.get(pos.ticket, pos.stop_loss)

            new_sl, reason = self.risk_manager.compute_managed_sl(pos, tick, spec, initial_sl=init_sl)
            if new_sl is None:
                continue

            if pos.mode == "PAPER":
                self.db.update_trade_sl_tp(pos.ticket, "PAPER", new_sl, pos.take_profit)
                self.db.log_decision(
                    {
                        "mode": "PAPER",
                        "strategy_id": pos.strategy_id or "managed",
                        "symbol": pos.symbol,
                        "action": "SL_MODIFIED",
                        "direction": pos.direction,
                        "bid": tick.bid,
                        "ask": tick.ask,
                        "spread_points": tick.spread_points,
                        "stop_loss": new_sl,
                        "take_profit": pos.take_profit,
                        "reason": f"#{pos.ticket} {reason} -> SL {new_sl:.2f}",
                        "risk_approved": True,
                    }
                )
                updated += 1
            elif pos.mode == "LIVE":
                res = self.bridge.modify_position_sl_tp(pos.ticket, new_sl, pos.take_profit)
                if res.success:
                    self.db.update_trade_sl_tp(pos.ticket, "LIVE", new_sl, pos.take_profit)
                    self.db.log_decision(
                        {
                            "mode": "LIVE",
                            "strategy_id": pos.strategy_id or "managed",
                            "symbol": pos.symbol,
                            "action": "SL_MODIFIED",
                            "direction": pos.direction,
                            "bid": tick.bid,
                            "ask": tick.ask,
                            "spread_points": tick.spread_points,
                            "stop_loss": new_sl,
                            "take_profit": pos.take_profit,
                            "reason": f"#{pos.ticket} {reason} -> SL {new_sl:.2f}",
                            "risk_approved": True,
                        }
                    )
                    updated += 1
        return updated

    async def step_once(self) -> None:
        """Execute one deterministic multi-asset evaluation cycle."""
        acc = self.bridge.get_account_snapshot()
        self._last_account = acc
        if not await self._handle_mt5_health(acc):
            return
        if not acc.connected:
            acc = self.bridge.get_account_snapshot()
            self._last_account = acc
            if not acc.connected:
                return

        # 1. Reconcile any LIVE positions closed externally by MT5 across all symbols
        await self.sync_closed_live_positions()

        # 1b. Optional DEMO-only auto-resume after restart (NEVER runs on REAL accounts!)
        if not self._demo_auto_resume_checked:
            self._demo_auto_resume_checked = True
            if (
                self.risk_manager.config.auto_resume_demo_live
                and self._saved_mode_str == BotMode.LIVE.value
                and self.mode != BotMode.LIVE
                and acc.connected
                and acc.trade_mode == "DEMO"
                and acc.trade_allowed
                and not self.risk_manager.kill_switch_active
            ):
                self.mode = BotMode.LIVE
                logger.info("Auto-resumed LIVE mode on DEMO account #%s (opt-in enabled)", acc.login)

        # 1c. Periodic USD high-impact macro news auto-sync every 12h (live non-mock only, non-blocking)
        if (
            not self.bridge.is_mock
            and self.risk_manager.config.enable_news_filter
            and (monotonic_time.monotonic() - self._last_news_refresh_mono) > 43200.0
        ):
            self._last_news_refresh_mono = monotonic_time.monotonic()
            try:
                await self.news_filter.refresh_from_feed()
            except Exception as exc:
                logger.debug("Background news auto-refresh skipped: %s", exc)

        # 2. Apply Breakeven / Trailing Stop management and virtual Paper SL/TP across all symbols
        await self.manage_open_positions_sl()
        await self._check_paper_sl_tp()

        if self.mode == BotMode.STOPPED or self.risk_manager.kill_switch_active:
            return

        # 2b. Real-time Floating-Equity Auto-Flatten Shield (runs every cycle BEFORE any new entries!)
        if self.mode == BotMode.LIVE and acc.equity > 0:
            live_eq = float(acc.equity)
            wm_key = f"LIVE:{acc.login}" if acc.login else "LIVE"
        else:
            paper_pos_now = [p for p in self.get_open_positions() if p.mode == "PAPER"]
            live_eq = round(self._paper_balance + sum(p.profit for p in paper_pos_now), 2)
            wm_key = "PAPER"
        shield_hit, shield_reason = self.risk_manager.check_floating_equity_guard(live_eq, account_key=wm_key)
        self._persist_watermarks()
        if shield_hit:
            logger.warning("FLOATING EQUITY SHIELD TRIGGERED: %s", shield_reason)
            await self.trigger_kill_switch(close_positions=True, reason=shield_reason)
            return

        all_positions = self.get_open_positions()
        active_positions = [p for p in all_positions if p.mode == self.mode.value]
        if self.mode == BotMode.LIVE:
            bot_magics = set(STRATEGY_MAGIC_MAP.values())
            active_positions = [p for p in active_positions if p.magic in bot_magics]

        news_state = self.news_filter.get_blackout_status(
            before_min=self.risk_manager.config.news_blackout_before_min,
            after_min=self.risk_manager.config.news_blackout_after_min,
        )
        active_news_event = news_state["active_event"] if news_state["in_blackout"] else None

        # Build evaluation pairs: all enabled (strategy, symbol) pairs PLUS any
        # disabled strategy / removed symbol that still owns an open position
        # (exit & Chandelier trail management ONLY — never new entries!).
        eval_targets: list[tuple[Any, str, bool]] = []
        seen_targets: set[tuple[str, str]] = set()
        for strat in self.registry.enabled_strategies():
            for sym in strat.symbols:
                key = (strat.strategy_id, sym)
                if key not in seen_targets:
                    seen_targets.add(key)
                    eval_targets.append((strat, sym, True))

        for pos in active_positions:
            if not pos.strategy_id:
                continue
            pos_canon = self.bridge.to_canonical_symbol(pos.symbol).strip().upper()
            key = (pos.strategy_id, pos_canon)
            if key in seen_targets:
                continue
            orphan_strat = self.registry.get(pos.strategy_id)
            if orphan_strat is not None:
                seen_targets.add(key)
                eval_targets.append((orphan_strat, pos_canon, False))

        for strat, sym, allow_new_entry in eval_targets:
            sym_canon = self.bridge.to_canonical_symbol(sym).strip().upper()
            tick = self.bridge.get_tick(sym_canon)
            if tick is None:
                continue
            spec = self.bridge.get_symbol_spec(sym_canon)

            bars = self.bridge.get_bars(strat.timeframe, count=260, symbol=sym_canon)
            if len(bars) < 3:
                continue
            closed_bars = bars[:-1]
            last_closed_ts = closed_bars[-1].time_utc
            eval_key = f"{strat.strategy_id}@{sym_canon}"
            if self._last_evaluated_bar.get(eval_key) == last_closed_ts:
                continue
            self._last_evaluated_bar[eval_key] = last_closed_ts

            htf_bars = None
            if strat.higher_timeframe:
                raw_htf = self.bridge.get_bars(strat.higher_timeframe, count=260, symbol=sym_canon)
                if len(raw_htf) > 1:
                    htf_bars = raw_htf[:-1]

            strat_pos = next(
                (
                    p for p in active_positions
                    if p.strategy_id == strat.strategy_id
                    and self.bridge.to_canonical_symbol(p.symbol).strip().upper() == sym_canon
                ),
                None,
            )
            if not allow_new_entry and strat_pos is None:
                continue
            decision = strat.evaluate(closed_bars, tick, strat_pos, higher_tf_bars=htf_bars)

            # Apply strategy-native Chandelier ATR trailing stop if open position exists
            if strat_pos is not None and decision.action == DecisionAction.ABSTAIN:
                new_sl = decision.metadata.get("update_stop_loss")
                if new_sl is not None:
                    cur_px = tick.bid if strat_pos.direction == "BUY" else tick.ask
                    min_dist = max(spec.stops_level * spec.point, spec.point * 10)
                    valid_side = (new_sl < cur_px - min_dist) if strat_pos.direction == "BUY" else (new_sl > cur_px + min_dist)
                    if valid_side:
                        if self.mode == BotMode.PAPER:
                            self.db.update_trade_sl_tp(strat_pos.ticket, "PAPER", float(new_sl), strat_pos.take_profit)
                        elif self.mode == BotMode.LIVE:
                            res = self.bridge.modify_position_sl_tp(strat_pos.ticket, float(new_sl), strat_pos.take_profit)
                            if res.success:
                                self.db.update_trade_sl_tp(strat_pos.ticket, "LIVE", float(new_sl), strat_pos.take_profit)
                        self.db.log_decision(
                            {
                                "mode": self.mode.value,
                                "strategy_id": strat.strategy_id,
                                "symbol": sym,
                                "action": "SL_MODIFIED",
                                "direction": strat_pos.direction,
                                "bid": tick.bid,
                                "ask": tick.ask,
                                "spread_points": tick.spread_points,
                                "stop_loss": float(new_sl),
                                "reason": f"#{strat_pos.ticket} ({sym}) Strategy Chandelier Trail -> SL {float(new_sl):.2f}",
                                "risk_approved": True,
                            }
                        )

            if decision.action == DecisionAction.ABSTAIN:
                self.db.log_decision(
                    {
                        "mode": self.mode.value,
                        "strategy_id": strat.strategy_id,
                        "symbol": sym,
                        "action": decision.action.value,
                        "bid": tick.bid,
                        "ask": tick.ask,
                        "spread_points": tick.spread_points,
                        "reason": (
                            f"[Exit-Only/Disabled] {decision.reason}"
                            if not allow_new_entry
                            else decision.reason
                        ),
                        "invalidation_rule": decision.invalidation_rule,
                        "risk_approved": True,
                        "metadata": decision.metadata,
                    }
                )
                continue

            if decision.action == DecisionAction.EXIT and strat_pos is not None:
                await self.close_position(strat_pos.ticket, self.mode.value, reason=decision.reason)
                self.db.log_decision(
                    {
                        "mode": self.mode.value,
                        "strategy_id": strat.strategy_id,
                        "symbol": sym,
                        "action": decision.action.value,
                        "direction": strat_pos.direction,
                        "bid": tick.bid,
                        "ask": tick.ask,
                        "spread_points": tick.spread_points,
                        "reason": decision.reason,
                        "invalidation_rule": decision.invalidation_rule,
                        "risk_approved": True,
                        "metadata": decision.metadata,
                    }
                )
                continue

            if not allow_new_entry:
                continue

            if decision.action in (DecisionAction.ENTER_LONG, DecisionAction.ENTER_SHORT) and strat_pos is None:
                await self.telegram.notify_signal(self.mode.value, strat.strategy_id, f"{decision.action.value} {sym_canon}", decision.reason)

                # Anti-chop per-strategy daily trade cap & post-loss cooldown (configured on strategy params)
                max_daily_tr = int(strat.params.get("max_trades_per_day") or 0)
                cooldown_min = int(strat.params.get("cooldown_minutes_after_loss") or 0)
                if max_daily_tr > 0 or cooldown_min > 0:
                    now_dt = datetime.now(timezone.utc)
                    today_count, last_loss_iso = self.db.get_strategy_today_stats(
                        self.mode.value,
                        strat.strategy_id,
                        sym_canon,
                        now_dt.strftime("%Y-%m-%d"),
                        account_login=acc.login if self.mode == BotMode.LIVE else None,
                    )
                    guard_block: Optional[str] = None
                    if max_daily_tr > 0 and today_count >= max_daily_tr:
                        guard_block = f"Strategy daily trade cap reached ({today_count}/{max_daily_tr} today on {sym_canon})"
                    elif cooldown_min > 0 and last_loss_iso:
                        try:
                            loss_dt = datetime.fromisoformat(last_loss_iso.replace("Z", "+00:00"))
                            if loss_dt.tzinfo is None:
                                loss_dt = loss_dt.replace(tzinfo=timezone.utc)
                            elapsed_min = (now_dt - loss_dt).total_seconds() / 60.0
                            if 0 <= elapsed_min < cooldown_min:
                                guard_block = f"Post-loss cooldown active ({int(elapsed_min)}m/{cooldown_min}m after SL on {sym_canon})"
                        except Exception:
                            pass
                    if guard_block:
                        self.db.log_decision(
                            {
                                "mode": self.mode.value,
                                "strategy_id": strat.strategy_id,
                                "symbol": sym_canon,
                                "action": DecisionAction.RISK_BLOCKED.value,
                                "direction": decision.direction,
                                "bid": tick.bid,
                                "ask": tick.ask,
                                "spread_points": tick.spread_points,
                                "stop_loss": decision.stop_loss,
                                "take_profit": decision.take_profit,
                                "reason": decision.reason,
                                "invalidation_rule": decision.invalidation_rule,
                                "risk_approved": False,
                                "risk_reason": guard_block,
                                "metadata": decision.metadata,
                            }
                        )
                        continue

                risk_account = acc
                if self.mode == BotMode.PAPER:
                    paper_floating = sum(p.profit for p in active_positions)
                    risk_account = acc.model_copy(
                        update={"equity": round(self._paper_balance + paper_floating, 2), "connected": True}
                    )

                risk_eval = self.risk_manager.evaluate_entry(
                    decision=decision,
                    mode=self.mode,
                    account=risk_account,
                    tick=tick,
                    spec=spec,
                    open_positions=active_positions,
                    news_blackout_event=active_news_event,
                    required_margin_fn=self.bridge.estimate_required_margin,
                )

                self.db.log_decision(
                    {
                        "mode": self.mode.value,
                        "strategy_id": strat.strategy_id,
                        "symbol": sym,
                        "action": decision.action.value if risk_eval.approved else DecisionAction.RISK_BLOCKED.value,
                        "direction": decision.direction,
                        "bid": tick.bid,
                        "ask": tick.ask,
                        "spread_points": tick.spread_points,
                        "stop_loss": decision.stop_loss,
                        "take_profit": decision.take_profit,
                        "reason": decision.reason,
                        "invalidation_rule": decision.invalidation_rule,
                        "risk_approved": risk_eval.approved,
                        "risk_reason": risk_eval.reason,
                        "metadata": {**decision.metadata, "volume": risk_eval.volume},
                    }
                )

                if not risk_eval.approved:
                    if self.risk_manager.kill_switch_active:
                        await self.trigger_kill_switch(close_positions=False, reason=self.risk_manager.kill_switch_reason)
                    continue

                assert decision.direction is not None
                if self.mode == BotMode.PAPER:
                    ticket = self._next_paper_ticket()
                    fill_px = tick.ask if decision.direction == "BUY" else tick.bid
                    if decision.stop_loss is not None:
                        self._initial_sl_by_ticket[ticket] = decision.stop_loss
                    self.db.insert_trade(
                        {
                            "mode": "PAPER",
                            "ticket": ticket,
                            "strategy_id": strat.strategy_id,
                            "symbol": sym,
                            "direction": decision.direction,
                            "volume": risk_eval.volume,
                            "requested_price": fill_px,
                            "fill_price": fill_px,
                            "slippage": 0.0,
                            "stop_loss": decision.stop_loss,
                            "take_profit": decision.take_profit,
                            "status": "OPEN",
                            "magic": strat.magic,
                            "account_login": 0,
                        }
                    )
                    active_positions.append(
                        PositionInfo(
                            ticket=ticket, mode="PAPER", symbol=sym, direction=decision.direction,
                            volume=risk_eval.volume, entry_price=fill_px, current_price=fill_px,
                            stop_loss=decision.stop_loss, take_profit=decision.take_profit,
                            strategy_id=strat.strategy_id, magic=strat.magic,
                        )
                    )
                    await self.telegram.notify_trade_open(
                        "PAPER", strat.strategy_id, sym, decision.direction,
                        risk_eval.volume, fill_px, decision.stop_loss, decision.take_profit, ticket,
                    )
                elif self.mode == BotMode.LIVE:
                    res = self.bridge.send_market_order(
                        symbol=sym,
                        direction=decision.direction,
                        volume=risk_eval.volume,
                        stop_loss=decision.stop_loss,
                        take_profit=decision.take_profit,
                        magic=strat.magic,
                        comment=f"GA:{strat.strategy_id}",
                        deviation=self.risk_manager.config.default_slippage_points,
                    )
                    if res.success and res.ticket:
                        if decision.stop_loss is not None:
                            self._initial_sl_by_ticket[res.ticket] = decision.stop_loss
                        self.db.insert_trade(
                            {
                                "mode": "LIVE",
                                "ticket": res.ticket,
                                "strategy_id": strat.strategy_id,
                                "symbol": sym,
                                "direction": decision.direction,
                                "volume": risk_eval.volume,
                                "requested_price": res.requested_price,
                                "fill_price": res.fill_price,
                                "slippage": res.slippage,
                                "stop_loss": decision.stop_loss,
                                "take_profit": decision.take_profit,
                                "status": "OPEN",
                                "magic": strat.magic,
                                "account_login": int(acc.login or 0),
                            }
                        )
                        active_positions.append(
                            PositionInfo(
                                ticket=res.ticket, mode="LIVE", symbol=sym, direction=decision.direction,
                                volume=risk_eval.volume, entry_price=res.fill_price, current_price=res.fill_price,
                                stop_loss=decision.stop_loss, take_profit=decision.take_profit,
                                strategy_id=strat.strategy_id, magic=strat.magic,
                            )
                        )
                        await self.telegram.notify_trade_open(
                            "LIVE", strat.strategy_id, sym, decision.direction,
                            risk_eval.volume, res.fill_price, decision.stop_loss, decision.take_profit, res.ticket,
                        )
                    else:
                        logger.error("LIVE order rejected by MT5 (%s): %s", sym, res.message)

    async def _loop(self) -> None:
        while self._running:
            try:
                await self.step_once()
                if self._subscribers:
                    payload = self.get_status_payload()
                    dead = []
                    for cb in list(self._subscribers):
                        try:
                            await cb(payload)
                        except Exception:
                            dead.append(cb)
                    for cb in dead:
                        self._subscribers.discard(cb)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.exception("Trading engine loop error: %s", exc)
            await asyncio.sleep(ENGINE_POLL_INTERVAL_SECONDS)
