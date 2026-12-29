"""Thread-safe MetaTrader 5 bridge with auto-reconnect and Mock bridge for tests."""

from __future__ import annotations

import logging
import math
import random
import threading
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

from .config import (
    DEFAULT_MT5_LOGIN,
    DEFAULT_MT5_PASSWORD,
    DEFAULT_MT5_PATH,
    DEFAULT_MT5_SERVER,
    DEFAULT_SYMBOL,
    MAGIC_BASE,
    SYMBOL_ALIAS_MAP,
    SYMBOL_CANDIDATES,
    SYMBOL_WILDCARD_MAP,
)
from .models import AccountSnapshot, BarData, ClosedDealInfo, OrderResult, PositionInfo, SymbolSpec, TickData, utc_now_iso

logger = logging.getLogger("gold_atlas.mt5")

try:
    import MetaTrader5 as mt5  # type: ignore
except ImportError:
    mt5 = None


TIMEFRAME_MINUTES = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}


def _mt5_timeframe(tf: str):
    if mt5 is None:
        return None
    mapping = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }
    return mapping.get(tf.upper(), mt5.TIMEFRAME_M5)


def _trade_mode_label(mode_code: int) -> str:
    if mt5 is None:
        return "UNKNOWN"
    if mode_code == mt5.ACCOUNT_TRADE_MODE_DEMO:
        return "DEMO"
    if mode_code == mt5.ACCOUNT_TRADE_MODE_CONTEST:
        return "CONTEST"
    if mode_code == mt5.ACCOUNT_TRADE_MODE_REAL:
        return "REAL"
    return f"MODE_{mode_code}"


def calc_pnl_usd(
    spec: SymbolSpec, direction: str, entry_price: float, exit_price: float, volume: float
) -> float:
    """Universal exact USD PnL across Metals, Equity Indices, and Forex using MT5 tick_size & tick_value."""
    price_diff = (exit_price - entry_price) if direction == "BUY" else (entry_price - exit_price)
    tick_size = max(spec.trade_tick_size, spec.point, 1e-9)
    ticks = price_diff / tick_size
    return ticks * max(spec.trade_tick_value, 1e-9) * float(volume)


class BaseMT5Bridge:
    symbol: str = DEFAULT_SYMBOL
    is_mock: bool = False

    def connect(self) -> tuple[bool, str]:
        raise NotImplementedError

    def disconnect(self) -> None:
        raise NotImplementedError

    def get_account_snapshot(self) -> AccountSnapshot:
        raise NotImplementedError

    def get_symbol_spec(self, symbol: Optional[str] = None) -> SymbolSpec:
        raise NotImplementedError

    def get_tick(self, symbol: Optional[str] = None) -> Optional[TickData]:
        raise NotImplementedError

    def get_ticks(self, symbols: list[str]) -> dict[str, TickData]:
        out: dict[str, TickData] = {}
        for s in symbols:
            t = self.get_tick(s)
            if t is not None:
                out[s] = t
        return out

    def get_bars(self, timeframe: str, count: int = 300, symbol: Optional[str] = None) -> list[BarData]:
        raise NotImplementedError

    def get_bars_range(
        self, timeframe: str, start_utc: datetime, end_utc: datetime, symbol: Optional[str] = None
    ) -> list[BarData]:
        raise NotImplementedError

    def get_open_positions(self, symbol: Optional[str] = None, magic_filter: Optional[set[int]] = None) -> list[PositionInfo]:
        raise NotImplementedError

    def send_market_order(
        self,
        symbol: str,
        direction: Literal["BUY", "SELL"],
        volume: float,
        stop_loss: Optional[float],
        take_profit: Optional[float],
        magic: int,
        comment: str,
        deviation: int = 30,
    ) -> OrderResult:
        raise NotImplementedError

    def close_position(self, ticket: int, deviation: int = 30, comment: str = "GOLD_ATLAS_CLOSE") -> OrderResult:
        raise NotImplementedError

    def modify_position_sl_tp(
        self, ticket: int, stop_loss: Optional[float], take_profit: Optional[float]
    ) -> OrderResult:
        raise NotImplementedError

    def get_closed_deal_for_position(self, position_ticket: int) -> ClosedDealInfo:
        raise NotImplementedError

    def estimate_required_margin(
        self, symbol: str, direction: Literal["BUY", "SELL"], volume: float, price: float
    ) -> Optional[float]:
        raise NotImplementedError

    def resolve_broker_symbol(self, canonical: str) -> str:
        return canonical

    def to_canonical_symbol(self, broker_symbol: str) -> str:
        return broker_symbol

    def get_symbol_map(self, canonical_symbols: list[str]) -> dict[str, dict[str, object]]:
        out: dict[str, dict[str, object]] = {}
        for canon in canonical_symbols:
            broker_sym = self.resolve_broker_symbol(canon)
            spec = self.get_symbol_spec(canon)
            out[canon] = {
                "canonical": canon,
                "broker_symbol": broker_sym,
                "aliased": broker_sym != canon,
                "tradeable": spec.tradeable,
                "trade_mode": spec.trade_mode,
                "volume_min": spec.volume_min,
            }
        return out


class LiveMT5Bridge(BaseMT5Bridge):
    def __init__(
        self,
        terminal_path: str = DEFAULT_MT5_PATH,
        preferred_symbol: str = DEFAULT_SYMBOL,
        login: Optional[int] = DEFAULT_MT5_LOGIN,
        password: Optional[str] = DEFAULT_MT5_PASSWORD,
        server: Optional[str] = DEFAULT_MT5_SERVER,
    ):
        self.terminal_path = terminal_path
        self.symbol = preferred_symbol
        self.login = login
        self.password = password
        self.server = server
        self.is_mock = False
        self._lock = threading.RLock()
        self._connected = False
        self._last_error: Optional[str] = None
        self._canonical_to_broker: dict[str, str] = {}
        self._broker_to_canonical: dict[str, str] = {}

    def connect(self) -> tuple[bool, str]:
        with self._lock:
            if mt5 is None:
                self._last_error = "MetaTrader5 Python package is not installed"
                self._connected = False
                return False, self._last_error

            # Re-check Exness MT5 terminal path if installed after startup
            exness_path = r"C:\Program Files\MetaTrader 5 EXNESS\terminal64.exe"
            from pathlib import Path
            if Path(exness_path).exists() and self.terminal_path == r"C:\Program Files\MetaTrader 5\terminal64.exe":
                self.terminal_path = exness_path

            init_kwargs: dict[str, object] = {"path": self.terminal_path, "timeout": 25000}
            if self.login and self.password and self.server:
                init_kwargs.update(
                    {
                        "login": int(self.login),
                        "password": str(self.password),
                        "server": str(self.server),
                    }
                )

            ok = mt5.initialize(**init_kwargs)
            if not ok:
                err = mt5.last_error()
                # If IPC pipe timed out, don't block another 16s retrying the same unresponsive terminal
                if err and err[0] == -10003:
                    self._last_error = f"MT5 initialize failed: {err}"
                    self._connected = False
                    return False, self._last_error
                if self.login and self.password and self.server:
                    ok = mt5.initialize(path=self.terminal_path, timeout=5000)
                    if not ok:
                        ok = mt5.initialize(timeout=5000)
                else:
                    ok = mt5.initialize(timeout=5000)

            if not ok:
                err = mt5.last_error()
                self._last_error = f"MT5 initialize failed: {err}"
                self._connected = False
                return False, self._last_error

            if self.login and self.password and self.server:
                acc = mt5.account_info()
                if acc is None or int(acc.login) != int(self.login) or str(acc.server) != str(self.server):
                    login_ok = mt5.login(
                        login=int(self.login),
                        password=str(self.password),
                        server=str(self.server),
                        timeout=8000,
                    )
                    if not login_ok:
                        err = mt5.last_error()
                        self._last_error = f"MT5 login failed ({self.login}@{self.server}): {err}"
                        self._connected = False
                        return False, self._last_error

            self._connected = True
            self._last_error = None
            self._canonical_to_broker.clear()
            self._broker_to_canonical.clear()
            self._resolve_symbol()
            return True, f"Connected to MT5 ({self.symbol})"

    def _ensure_connected(self) -> bool:
        if mt5 is None:
            return False
        if not self._connected:
            ok, _ = self.connect()
            return ok
        term = mt5.terminal_info()
        if term is None:
            ok, _ = self.connect()
            return ok
        return True

    def resolve_broker_symbol(self, canonical: str) -> str:
        """Resolve a canonical symbol (e.g. US500, USTEC, XAUUSD) to the connected broker's actual symbol name, preferring tradeable (trade_mode==4) matches."""
        raw = (canonical or self.symbol).strip()
        # Normalize first so passing an already-aliased broker symbol (e.g. "XAUUSDm") NEVER poisons _broker_to_canonical!
        key = self.to_canonical_symbol(raw).strip().upper()
        with self._lock:
            if key in self._canonical_to_broker:
                return self._canonical_to_broker[key]
            if mt5 is None or not self._ensure_connected():
                return raw

            candidates = list(SYMBOL_ALIAS_MAP.get(key, ()))
            if raw not in candidates:
                candidates.insert(0, raw)
            if key not in candidates:
                candidates.insert(0, key)
            for suffix in ("m", ".cash", ".c", "c", ".pro", ".raw", ".r", "_i"):
                c = f"{key}{suffix}"
                if c not in candidates:
                    candidates.append(c)

            fallback_match: Optional[str] = None
            for cand in candidates:
                info = mt5.symbol_info(cand)
                if info is None:
                    continue
                t_mode = int(getattr(info, "trade_mode", 0))
                if t_mode == 4:
                    if not info.visible:
                        mt5.symbol_select(info.name, True)
                    self._canonical_to_broker[key] = info.name
                    self._broker_to_canonical[info.name.upper()] = key
                    return info.name
                if fallback_match is None:
                    fallback_match = info.name

            # Wildcard fallback for unusual broker naming conventions
            for pattern in SYMBOL_WILDCARD_MAP.get(key, ()):
                matches = mt5.symbols_get(pattern)
                if not matches:
                    continue
                tradeable_matches = [m for m in matches if int(getattr(m, "trade_mode", 0)) == 4]
                chosen = tradeable_matches[0] if tradeable_matches else (matches[0] if fallback_match is None else None)
                if chosen is not None:
                    if not chosen.visible:
                        mt5.symbol_select(chosen.name, True)
                    self._canonical_to_broker[key] = chosen.name
                    self._broker_to_canonical[chosen.name.upper()] = key
                    return chosen.name

            if fallback_match is not None:
                mt5.symbol_select(fallback_match, True)
                self._canonical_to_broker[key] = fallback_match
                self._broker_to_canonical[fallback_match.upper()] = key
                return fallback_match

            return raw

    def to_canonical_symbol(self, broker_symbol: str) -> str:
        upper = (broker_symbol or "").strip().upper()
        if not upper:
            return self.symbol
        with self._lock:
            if upper in self._broker_to_canonical:
                return self._broker_to_canonical[upper]
        for canon, aliases in SYMBOL_ALIAS_MAP.items():
            if upper == canon or any(upper == a.upper() for a in aliases):
                return canon
        return broker_symbol

    def _resolve_symbol(self) -> None:
        if mt5 is None:
            return
        resolved = self.resolve_broker_symbol(self.symbol)
        # Keep self.symbol canonical when it resolves to an alias (e.g. XAUUSD -> XAUUSDm)
        if resolved:
            info = mt5.symbol_info(resolved)
            if info is not None and not info.visible:
                mt5.symbol_select(info.name, True)

    def disconnect(self) -> None:
        with self._lock:
            if mt5 is not None and self._connected:
                mt5.shutdown()
            self._connected = False
            self._canonical_to_broker.clear()
            self._broker_to_canonical.clear()

    def get_account_snapshot(self) -> AccountSnapshot:
        with self._lock:
            if mt5 is None or not self._connected:
                return AccountSnapshot(connected=False, last_error=self._last_error)
            term = mt5.terminal_info()
            if term is None:
                self._connected = False
                self._last_error = "MT5 terminal disconnected"
                return AccountSnapshot(connected=False, last_error=self._last_error)
            acc = mt5.account_info()
            if acc is None:
                err = mt5.last_error()
                return AccountSnapshot(connected=False, last_error=f"account_info unavailable: {err}")
            return AccountSnapshot(
                connected=True,
                mock_mode=False,
                login=int(acc.login),
                server=str(acc.server),
                company=str(acc.company),
                currency=str(acc.currency),
                trade_mode=_trade_mode_label(acc.trade_mode),
                balance=float(acc.balance),
                equity=float(acc.equity),
                margin=float(acc.margin),
                margin_free=float(acc.margin_free),
                profit=float(acc.profit),
                leverage=int(acc.leverage),
                trade_allowed=bool(acc.trade_allowed and (term.trade_allowed if term else False)),
                terminal_connected=bool(term.connected if term else False),
                last_error=None,
            )

    def get_symbol_spec(self, symbol: Optional[str] = None) -> SymbolSpec:
        canon = (symbol or self.symbol).strip().upper()
        with self._lock:
            if not self._ensure_connected():
                return SymbolSpec(name=canon, canonical_name=canon)
            sym = self.resolve_broker_symbol(canon)
            info = mt5.symbol_info(sym)
            if info is None:
                mt5.symbol_select(sym, True)
                info = mt5.symbol_info(sym)
            if info is None:
                return SymbolSpec(name=sym, canonical_name=canon, trade_mode=0, tradeable=False)
            t_mode = int(getattr(info, "trade_mode", 0))
            return SymbolSpec(
                name=info.name,
                canonical_name=canon,
                digits=int(info.digits),
                point=float(info.point),
                contract_size=float(info.trade_contract_size or 100.0),
                trade_tick_size=float(info.trade_tick_size or info.point or 0.01),
                trade_tick_value=float(info.trade_tick_value or 1.0),
                volume_min=float(info.volume_min or 0.01),
                volume_max=float(info.volume_max or 100.0),
                volume_step=float(info.volume_step or 0.01),
                stops_level=int(info.trade_stops_level or 0),
                trade_mode=t_mode,
                tradeable=(t_mode == 4),
            )

    def get_tick(self, symbol: Optional[str] = None) -> Optional[TickData]:
        canon = (symbol or self.symbol).strip().upper()
        with self._lock:
            if not self._ensure_connected():
                return None
            sym = self.resolve_broker_symbol(canon)
            info = mt5.symbol_info(sym)
            if info is not None and not info.visible:
                mt5.symbol_select(sym, True)
                info = mt5.symbol_info(sym)
            tick = mt5.symbol_info_tick(sym)
            if tick is None or info is None:
                return None
            bid = float(tick.bid)
            ask = float(tick.ask)
            if bid <= 0 or ask <= 0:
                return None
            point = float(info.point) if info.point else 0.01
            spread_price = max(0.0, ask - bid)
            spread_points = round(spread_price / point, 2)
            ts = datetime.fromtimestamp(tick.time, tz=timezone.utc).isoformat()
            return TickData(
                symbol=canon,
                bid=bid,
                ask=ask,
                mid=round((bid + ask) / 2.0, int(info.digits)),
                spread_price=round(spread_price, int(info.digits)),
                spread_points=spread_points,
                timestamp_utc=ts,
            )

    def get_bars(self, timeframe: str, count: int = 300, symbol: Optional[str] = None) -> list[BarData]:
        canon = (symbol or self.symbol).strip().upper()
        with self._lock:
            if not self._ensure_connected():
                return []
            sym = self.resolve_broker_symbol(canon)
            tf_code = _mt5_timeframe(timeframe)
            rates = mt5.copy_rates_from_pos(sym, tf_code, 0, count)
            if rates is None or len(rates) == 0:
                return []
            return [
                BarData(
                    time_utc=datetime.fromtimestamp(int(r["time"]), tz=timezone.utc).isoformat(),
                    open=float(r["open"]),
                    high=float(r["high"]),
                    low=float(r["low"]),
                    close=float(r["close"]),
                    tick_volume=int(r["tick_volume"]),
                    spread_points=int(r["spread"]),
                )
                for r in rates
            ]

    def get_bars_range(
        self, timeframe: str, start_utc: datetime, end_utc: datetime, symbol: Optional[str] = None
    ) -> list[BarData]:
        canon = (symbol or self.symbol).strip().upper()
        with self._lock:
            if not self._ensure_connected():
                return []
            sym = self.resolve_broker_symbol(canon)
            tf_code = _mt5_timeframe(timeframe)
            rates = mt5.copy_rates_range(sym, tf_code, start_utc, end_utc)
            if rates is None or len(rates) == 0:
                # MT5 copy_rates_range can return None on multi-year windows; fallback to copy_rates_from_pos
                step_min = TIMEFRAME_MINUTES.get(timeframe.upper(), 60)
                est_bars = int(((end_utc - start_utc).total_seconds() / 60.0) / max(1, step_min)) + 500
                cap = min(65000, max(500, est_bars))
                for try_n in (cap, 40000, 20000, 10000, 5000, 2000):
                    rates = mt5.copy_rates_from_pos(sym, tf_code, 0, try_n)
                    if rates is not None and len(rates) > 0:
                        break
            if rates is None or len(rates) == 0:
                return []
            start_ts = int(start_utc.timestamp())
            end_ts = int(end_utc.timestamp())
            return [
                BarData(
                    time_utc=datetime.fromtimestamp(int(r["time"]), tz=timezone.utc).isoformat(),
                    open=float(r["open"]),
                    high=float(r["high"]),
                    low=float(r["low"]),
                    close=float(r["close"]),
                    tick_volume=int(r["tick_volume"]),
                    spread_points=int(r["spread"]),
                )
                for r in rates
                if start_ts <= int(r["time"]) <= end_ts
            ]

    def get_open_positions(self, symbol: Optional[str] = None, magic_filter: Optional[set[int]] = None) -> list[PositionInfo]:
        with self._lock:
            if not self._ensure_connected():
                return []
            broker_filter = self.resolve_broker_symbol(symbol) if symbol else None
            raw = mt5.positions_get(symbol=broker_filter) if broker_filter else mt5.positions_get()
            if not raw:
                return []
            positions = []
            for p in raw:
                if magic_filter is not None and int(p.magic) not in magic_filter:
                    continue
                direction: Literal["BUY", "SELL"] = "BUY" if p.type == mt5.POSITION_TYPE_BUY else "SELL"
                positions.append(
                    PositionInfo(
                        ticket=int(p.ticket),
                        mode="LIVE",
                        symbol=self.to_canonical_symbol(str(p.symbol)),
                        direction=direction,
                        volume=float(p.volume),
                        entry_price=float(p.price_open),
                        current_price=float(p.price_current),
                        stop_loss=float(p.sl) if p.sl else None,
                        take_profit=float(p.tp) if p.tp else None,
                        profit=float(p.profit),
                        swap=float(p.swap),
                        magic=int(p.magic),
                        strategy_id=str(p.comment or ""),
                        comment=str(p.comment or ""),
                        opened_at=datetime.fromtimestamp(int(p.time), tz=timezone.utc).isoformat(),
                    )
                )
            return positions

    def _filling_mode_candidates(self, symbol: str) -> list[int]:
        info = mt5.symbol_info(symbol)
        if info is None:
            return [mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_RETURN]
        filling = int(getattr(info, "filling_mode", 0) or 0)
        ordered: list[int] = []
        if filling & 2:
            ordered.append(mt5.ORDER_FILLING_IOC)
        if filling & 1:
            ordered.append(mt5.ORDER_FILLING_FOK)
        ordered.append(mt5.ORDER_FILLING_RETURN)
        for fallback in (mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_RETURN):
            if fallback not in ordered:
                ordered.append(fallback)
        return ordered

    def _detect_filling_mode(self, symbol: str) -> int:
        return self._filling_mode_candidates(symbol)[0]

    def _order_send_with_filling_fallback(self, request: dict[str, object], broker_sym: str):
        invalid_fill = getattr(mt5, "TRADE_RETCODE_INVALID_FILL", 10030)
        res = None
        for mode in self._filling_mode_candidates(broker_sym):
            req_try = dict(request)
            req_try["type_filling"] = mode
            res = mt5.order_send(req_try)
            if res is None:
                return None
            if res.retcode == mt5.TRADE_RETCODE_DONE or res.retcode != invalid_fill:
                return res
        return res

    def _clamp_sl_tp(
        self,
        direction: Literal["BUY", "SELL"],
        tick,
        info,
        stop_loss: Optional[float],
        take_profit: Optional[float],
    ) -> tuple[Optional[float], Optional[float]]:
        digits = int(info.digits)
        point = float(info.point or 0.01)
        min_dist = max(int(getattr(info, "trade_stops_level", 0) or 0) * point, point * 5)
        sl_out = round(float(stop_loss), digits) if stop_loss is not None else None
        tp_out = round(float(take_profit), digits) if take_profit is not None else None
        if direction == "BUY":
            if sl_out is not None and sl_out >= float(tick.bid) - min_dist:
                sl_out = round(float(tick.bid) - min_dist - point, digits)
            if tp_out is not None and tp_out <= float(tick.ask) + min_dist:
                tp_out = round(float(tick.ask) + min_dist + point, digits)
        else:
            if sl_out is not None and sl_out <= float(tick.ask) + min_dist:
                sl_out = round(float(tick.ask) + min_dist + point, digits)
            if tp_out is not None and tp_out >= float(tick.bid) - min_dist:
                tp_out = round(float(tick.bid) - min_dist - point, digits)
        return sl_out, tp_out

    def _resolve_position_ticket(self, res, broker_sym: str, magic: int) -> Optional[int]:
        order_id = int(res.order) if getattr(res, "order", None) else None
        deal_id = int(res.deal) if getattr(res, "deal", None) else None
        if deal_id:
            deals = mt5.history_deals_get(ticket=deal_id)
            if deals:
                pos_id = int(getattr(deals[0], "position_id", 0) or 0)
                if pos_id > 0:
                    return pos_id
        if order_id:
            pos = mt5.positions_get(ticket=order_id)
            if pos:
                return int(pos[0].ticket)
        open_sym = mt5.positions_get(symbol=broker_sym)
        if open_sym:
            matching = [p for p in open_sym if int(p.magic) == int(magic)]
            if matching:
                matching.sort(key=lambda p: int(p.time), reverse=True)
                return int(matching[0].ticket)
        return order_id

    def send_market_order(
        self,
        symbol: str,
        direction: Literal["BUY", "SELL"],
        volume: float,
        stop_loss: Optional[float],
        take_profit: Optional[float],
        magic: int,
        comment: str,
        deviation: int = 30,
    ) -> OrderResult:
        with self._lock:
            if not self._ensure_connected():
                return OrderResult(success=False, message="MT5 not connected")
            broker_sym = self.resolve_broker_symbol(symbol)
            info = mt5.symbol_info(broker_sym)
            tick = mt5.symbol_info_tick(broker_sym)
            if info is None or tick is None:
                return OrderResult(success=False, message=f"Symbol/tick unavailable for {symbol} ({broker_sym})")

            digits = int(info.digits)
            price = float(tick.ask if direction == "BUY" else tick.bid)
            order_type = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL
            sl_val, tp_val = self._clamp_sl_tp(direction, tick, info, stop_loss, take_profit)
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": broker_sym,
                "volume": float(volume),
                "type": order_type,
                "price": round(price, digits),
                "deviation": int(deviation),
                "magic": int(magic),
                "comment": comment[:31],
                "type_time": mt5.ORDER_TIME_GTC,
            }
            if sl_val is not None:
                request["sl"] = sl_val
            if tp_val is not None:
                request["tp"] = tp_val

            res = self._order_send_with_filling_fallback(request, broker_sym)
            if res is None:
                return OrderResult(success=False, requested_price=price, message=f"order_send returned None: {mt5.last_error()}")
            ok = res.retcode == mt5.TRADE_RETCODE_DONE
            fill_price = float(res.price) if res.price else price
            slippage = round((fill_price - price) if direction == "BUY" else (price - fill_price), digits)
            pos_ticket = self._resolve_position_ticket(res, broker_sym, magic) if ok else (int(res.order) if res.order else None)
            return OrderResult(
                success=ok,
                ticket=pos_ticket,
                requested_price=price,
                fill_price=fill_price,
                slippage=slippage,
                retcode=int(res.retcode),
                message=str(res.comment or ("Filled" if ok else f"Retcode {res.retcode}")),
            )

    def close_position(self, ticket: int, deviation: int = 30, comment: str = "GOLD_ATLAS_CLOSE") -> OrderResult:
        with self._lock:
            if not self._ensure_connected():
                return OrderResult(success=False, message="MT5 not connected")
            raw = mt5.positions_get(ticket=ticket)
            if not raw:
                return OrderResult(success=False, message=f"Position {ticket} not found")
            pos = raw[0]
            tick = mt5.symbol_info_tick(pos.symbol)
            info = mt5.symbol_info(pos.symbol)
            if tick is None or info is None:
                return OrderResult(success=False, message="Tick unavailable for close")
            digits = int(info.digits)
            is_buy = pos.type == mt5.POSITION_TYPE_BUY
            close_type = mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY
            price = float(tick.bid if is_buy else tick.ask)
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": pos.symbol,
                "volume": float(pos.volume),
                "type": close_type,
                "position": int(pos.ticket),
                "price": round(price, digits),
                "deviation": int(deviation),
                "magic": int(pos.magic),
                "comment": comment[:31],
                "type_time": mt5.ORDER_TIME_GTC,
            }
            res = self._order_send_with_filling_fallback(request, pos.symbol)
            if res is None:
                return OrderResult(success=False, requested_price=price, message=f"close failed: {mt5.last_error()}")
            ok = res.retcode == mt5.TRADE_RETCODE_DONE
            fill_price = float(res.price) if res.price else price
            return OrderResult(
                success=ok,
                ticket=int(pos.ticket),
                requested_price=price,
                fill_price=fill_price,
                slippage=round(abs(fill_price - price), digits),
                retcode=int(res.retcode),
                message=str(res.comment or ("Closed" if ok else f"Retcode {res.retcode}")),
            )

    def modify_position_sl_tp(
        self, ticket: int, stop_loss: Optional[float], take_profit: Optional[float]
    ) -> OrderResult:
        with self._lock:
            if not self._ensure_connected():
                return OrderResult(success=False, message="MT5 not connected")
            raw = mt5.positions_get(ticket=ticket)
            if not raw:
                return OrderResult(success=False, message=f"Position {ticket} not found")
            pos = raw[0]
            info = mt5.symbol_info(pos.symbol)
            digits = int(info.digits) if info else 2
            request = {
                "action": mt5.TRADE_ACTION_SLTP,
                "symbol": pos.symbol,
                "position": int(pos.ticket),
                "sl": round(float(stop_loss), digits) if stop_loss is not None else float(pos.sl or 0.0),
                "tp": round(float(take_profit), digits) if take_profit is not None else float(pos.tp or 0.0),
                "magic": int(pos.magic),
            }
            res = mt5.order_send(request)
            if res is None:
                return OrderResult(success=False, message=f"SLTP modify failed: {mt5.last_error()}")
            ok = res.retcode == mt5.TRADE_RETCODE_DONE
            return OrderResult(
                success=ok,
                ticket=int(pos.ticket),
                retcode=int(res.retcode),
                message=str(res.comment or ("SL/TP Modified" if ok else f"Retcode {res.retcode}")),
            )

    def get_closed_deal_for_position(self, position_ticket: int) -> ClosedDealInfo:
        with self._lock:
            if not self._ensure_connected():
                return ClosedDealInfo(found=False, position_ticket=position_ticket)
            deals = mt5.history_deals_get(position=int(position_ticket))
            if not deals:
                return ClosedDealInfo(found=False, position_ticket=position_ticket)
            # Find closing deal(s) (DEAL_ENTRY_OUT or DEAL_ENTRY_INOUT)
            out_deals = [d for d in deals if d.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_INOUT)]
            if not out_deals:
                return ClosedDealInfo(found=False, position_ticket=position_ticket)
            last_deal = out_deals[-1]
            total_profit = sum(float(d.profit) for d in out_deals)
            total_comm = sum(float(d.commission) for d in deals)
            total_swap = sum(float(d.swap) for d in out_deals)
            reason_map = {
                getattr(mt5, "DEAL_REASON_SL", 4): "MT5 Stop Loss Hit",
                getattr(mt5, "DEAL_REASON_TP", 5): "MT5 Take Profit Hit",
                getattr(mt5, "DEAL_REASON_SO", 6): "MT5 Stop Out",
                getattr(mt5, "DEAL_REASON_EXPERT", 3): "Bot Exit",
                getattr(mt5, "DEAL_REASON_CLIENT", 0): "Manual Close in MT5",
                getattr(mt5, "DEAL_REASON_MOBILE", 1): "Closed via MT5 Mobile",
                getattr(mt5, "DEAL_REASON_WEB", 2): "Closed via MT5 Web",
            }
            reason = reason_map.get(int(getattr(last_deal, "reason", -1)), f"Closed in MT5 ({last_deal.comment or 'deal'})")
            close_ts = datetime.fromtimestamp(int(last_deal.time), tz=timezone.utc).isoformat()
            return ClosedDealInfo(
                found=True,
                position_ticket=position_ticket,
                close_price=float(last_deal.price),
                profit=round(total_profit + total_comm + total_swap, 2),
                commission=round(total_comm, 2),
                swap=round(total_swap, 2),
                close_time_utc=close_ts,
                close_reason=reason,
            )

    def estimate_required_margin(
        self, symbol: str, direction: Literal["BUY", "SELL"], volume: float, price: float
    ) -> Optional[float]:
        with self._lock:
            if not self._ensure_connected():
                return None
            broker_sym = self.resolve_broker_symbol(symbol)
            order_type = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL
            margin = mt5.order_calc_margin(order_type, broker_sym, float(volume), float(price))
            return float(margin) if margin is not None else None


class MockMT5Bridge(BaseMT5Bridge):
    """Deterministic synthetic XAUUSD bridge for unit tests and offline mode."""

    def __init__(self, initial_balance: float = 10000.0, trade_mode: str = "DEMO", seed: int = 42):
        self.symbol = DEFAULT_SYMBOL
        self.is_mock = True
        self._balance = initial_balance
        self._trade_mode = trade_mode
        self._rng = random.Random(seed)
        self._price = 2650.00
        self._spread = 0.25
        self._next_ticket = 900001
        self._positions: dict[int, PositionInfo] = {}
        self._closed_deals: dict[int, ClosedDealInfo] = {}
        self._connected = True
        self.disabled_symbols: set[str] = set()
        self.broker_aliases: dict[str, str] = {}

    def resolve_broker_symbol(self, canonical: str) -> str:
        key = self.to_canonical_symbol(canonical or self.symbol).strip().upper()
        return self.broker_aliases.get(key, key)

    def to_canonical_symbol(self, broker_symbol: str) -> str:
        for canon, alias in self.broker_aliases.items():
            if broker_symbol.upper() == alias.upper():
                return canon
        upper = broker_symbol.upper()
        for canon, aliases in SYMBOL_ALIAS_MAP.items():
            if upper == canon or any(upper == a.upper() for a in aliases):
                return canon
        return broker_symbol

    def connect(self) -> tuple[bool, str]:
        self._connected = True
        return True, "Connected to MockMT5Bridge"

    def disconnect(self) -> None:
        self._connected = False

    def set_mock_price(self, bid: float, spread: float = 0.25) -> None:
        self._price = bid
        self._spread = spread

    def get_account_snapshot(self) -> AccountSnapshot:
        floating = sum(p.profit for p in self._positions.values())
        return AccountSnapshot(
            connected=self._connected,
            mock_mode=True,
            login=999999,
            server="Mock-Demo",
            company="GOLD ATLAS Simulator",
            currency="USD",
            trade_mode=self._trade_mode,
            balance=round(self._balance, 2),
            equity=round(self._balance + floating, 2),
            margin=0.0,
            margin_free=round(self._balance + floating, 2),
            profit=round(floating, 2),
            leverage=100,
            trade_allowed=True,
            terminal_connected=self._connected,
        )

    def get_symbol_spec(self, symbol: Optional[str] = None) -> SymbolSpec:
        sym = (symbol or self.symbol).upper()
        presets = {
            "XAUUSD": SymbolSpec(name="XAUUSD", digits=2, point=0.01, contract_size=100.0, trade_tick_size=0.01, trade_tick_value=1.0, volume_min=0.01, volume_max=100.0, volume_step=0.01, stops_level=10),
            "XAGUSD": SymbolSpec(name="XAGUSD", digits=3, point=0.001, contract_size=5000.0, trade_tick_size=0.001, trade_tick_value=5.0, volume_min=0.01, volume_max=100.0, volume_step=0.01, stops_level=10),
            "US500": SymbolSpec(name="US500", digits=2, point=0.01, contract_size=1.0, trade_tick_size=0.01, trade_tick_value=0.01, volume_min=0.1, volume_max=100.0, volume_step=0.1, stops_level=10),
            "USTEC": SymbolSpec(name="USTEC", digits=2, point=0.01, contract_size=1.0, trade_tick_size=0.01, trade_tick_value=0.01, volume_min=0.1, volume_max=100.0, volume_step=0.1, stops_level=10),
            "EURUSD": SymbolSpec(name="EURUSD", digits=5, point=0.00001, contract_size=100000.0, trade_tick_size=0.00001, trade_tick_value=1.0, volume_min=0.01, volume_max=100.0, volume_step=0.01, stops_level=10),
            "USDJPY": SymbolSpec(name="USDJPY", digits=3, point=0.001, contract_size=100000.0, trade_tick_size=0.001, trade_tick_value=0.62, volume_min=0.01, volume_max=100.0, volume_step=0.01, stops_level=10),
        }
        spec = presets.get(sym, SymbolSpec(name=sym, digits=2, point=0.01, contract_size=100.0, trade_tick_size=0.01, trade_tick_value=1.0, volume_min=0.01, volume_max=100.0, volume_step=0.01, stops_level=10))
        broker_name = self.resolve_broker_symbol(sym)
        spec = spec.model_copy(update={"name": broker_name, "canonical_name": sym})
        if sym in self.disabled_symbols or broker_name in self.disabled_symbols:
            return spec.model_copy(update={"trade_mode": 0, "tradeable": False})
        return spec

    def get_tick(self, symbol: Optional[str] = None) -> Optional[TickData]:
        sym = (symbol or self.symbol).upper()
        spec = self.get_symbol_spec(sym)
        if sym == "XAUUSD":
            bid, sp = round(self._price, 2), self._spread
        elif sym == "XAGUSD":
            bid, sp = 42.500, 0.006
        elif sym == "US500":
            bid, sp = 7000.00, 0.50
        elif sym == "USTEC":
            bid, sp = 25800.00, 1.00
        elif sym == "EURUSD":
            bid, sp = 1.08500, 0.00003
        elif sym == "USDJPY":
            bid, sp = 161.200, 0.005
        else:
            bid, sp = round(self._price, spec.digits), self._spread
        ask = round(bid + sp, spec.digits)
        return TickData(
            symbol=sym,
            bid=bid,
            ask=ask,
            mid=round((bid + ask) / 2.0, spec.digits),
            spread_price=round(ask - bid, spec.digits),
            spread_points=round((ask - bid) / spec.point, 2),
            timestamp_utc=utc_now_iso(),
        )

    def _generate_bars(self, timeframe: str, start_utc: datetime, count: int, symbol: str = "XAUUSD") -> list[BarData]:
        step_min = TIMEFRAME_MINUTES.get(timeframe.upper(), 5)
        sym = symbol.upper()
        spec = self.get_symbol_spec(sym)
        base_map = {"XAUUSD": (2600.0, 1.8), "XAGUSD": (42.5, 0.08), "US500": (5500.0, 4.0), "USTEC": (20000.0, 15.0), "EURUSD": (1.08, 0.0008), "USDJPY": (150.0, 0.12)}
        base_px, vol_scale = base_map.get(sym, (2600.0, 1.8))
        rng = random.Random(20261210 + step_min + sum(ord(ch) for ch in sym))
        bars: list[BarData] = []
        price = base_px
        for i in range(count):
            t = start_utc + timedelta(minutes=i * step_min)
            drift = 0.25 * vol_scale * math.sin(i / 18.0) + rng.gauss(0.015 * vol_scale, vol_scale * math.sqrt(step_min / 5.0))
            o = round(price, spec.digits)
            c = round(max(base_px * 0.4, o + drift), spec.digits)
            wick_up = abs(rng.gauss(0.0, 0.5 * vol_scale * math.sqrt(step_min / 5.0)))
            wick_dn = abs(rng.gauss(0.0, 0.5 * vol_scale * math.sqrt(step_min / 5.0)))
            h = round(max(o, c) + wick_up, spec.digits)
            l = round(min(o, c) - wick_dn, spec.digits)
            bars.append(
                BarData(
                    time_utc=t.isoformat(),
                    open=o,
                    high=h,
                    low=l,
                    close=c,
                    tick_volume=rng.randint(80, 900),
                    spread_points=25 if sym == "XAUUSD" else (50 if sym == "US500" else 4),
                )
            )
            price = c
        return bars

    def get_bars(self, timeframe: str, count: int = 300, symbol: Optional[str] = None) -> list[BarData]:
        step_min = TIMEFRAME_MINUTES.get(timeframe.upper(), 5)
        now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
        start = now - timedelta(minutes=count * step_min)
        return self._generate_bars(timeframe, start, count, symbol=symbol or self.symbol)

    def get_bars_range(
        self, timeframe: str, start_utc: datetime, end_utc: datetime, symbol: Optional[str] = None
    ) -> list[BarData]:
        step_min = TIMEFRAME_MINUTES.get(timeframe.upper(), 5)
        total_minutes = max(step_min, int((end_utc - start_utc).total_seconds() // 60))
        count = min(5000, max(120, total_minutes // step_min))
        return self._generate_bars(timeframe, start_utc, count, symbol=symbol or self.symbol)

    def get_open_positions(self, symbol: Optional[str] = None, magic_filter: Optional[set[int]] = None) -> list[PositionInfo]:
        out = []
        for p in self._positions.values():
            if symbol is not None and p.symbol != symbol:
                continue
            if magic_filter is not None and p.magic not in magic_filter:
                continue
            out.append(p)
        return out

    def send_market_order(
        self,
        symbol: str,
        direction: Literal["BUY", "SELL"],
        volume: float,
        stop_loss: Optional[float],
        take_profit: Optional[float],
        magic: int,
        comment: str,
        deviation: int = 30,
    ) -> OrderResult:
        tick = self.get_tick(symbol)
        assert tick is not None
        fill = tick.ask if direction == "BUY" else tick.bid
        ticket = self._next_ticket
        self._next_ticket += 1
        self._positions[ticket] = PositionInfo(
            ticket=ticket,
            mode="LIVE",
            symbol=symbol,
            direction=direction,
            volume=volume,
            entry_price=fill,
            current_price=tick.bid if direction == "BUY" else tick.ask,
            stop_loss=stop_loss,
            take_profit=take_profit,
            profit=0.0,
            magic=magic,
            strategy_id=comment,
            comment=comment,
            opened_at=utc_now_iso(),
        )
        return OrderResult(
            success=True,
            ticket=ticket,
            requested_price=fill,
            fill_price=fill,
            slippage=0.0,
            retcode=10009,
            message="Mock filled",
        )

    def close_position(self, ticket: int, deviation: int = 30, comment: str = "GOLD_ATLAS_CLOSE") -> OrderResult:
        pos = self._positions.pop(ticket, None)
        if pos is None:
            return OrderResult(success=False, message="Mock position not found")
        tick = self.get_tick(pos.symbol)
        assert tick is not None
        price = tick.bid if pos.direction == "BUY" else tick.ask
        oz = pos.volume * 100.0
        pnl = round((price - pos.entry_price) * oz if pos.direction == "BUY" else (pos.entry_price - price) * oz, 2)
        self._balance = round(self._balance + pnl, 2)
        self._closed_deals[ticket] = ClosedDealInfo(
            found=True,
            position_ticket=ticket,
            close_price=price,
            profit=pnl,
            commission=-0.20,
            swap=0.0,
            close_time_utc=utc_now_iso(),
            close_reason=comment,
        )
        return OrderResult(success=True, ticket=ticket, requested_price=price, fill_price=price, retcode=10009, message="Mock closed")

    def simulate_external_close(self, ticket: int, close_price: float, reason: str = "MT5 Stop Loss Hit") -> None:
        """Helper for tests: simulates MT5 closing a LIVE position via SL/TP externally."""
        pos = self._positions.pop(ticket, None)
        if pos is None:
            return
        oz = pos.volume * 100.0
        pnl = round((close_price - pos.entry_price) * oz if pos.direction == "BUY" else (pos.entry_price - close_price) * oz, 2)
        self._balance = round(self._balance + pnl, 2)
        self._closed_deals[ticket] = ClosedDealInfo(
            found=True,
            position_ticket=ticket,
            close_price=close_price,
            profit=pnl,
            commission=-0.20,
            swap=-0.05,
            close_time_utc=utc_now_iso(),
            close_reason=reason,
        )

    def modify_position_sl_tp(
        self, ticket: int, stop_loss: Optional[float], take_profit: Optional[float]
    ) -> OrderResult:
        pos = self._positions.get(ticket)
        if pos is None:
            return OrderResult(success=False, message="Mock position not found")
        if stop_loss is not None:
            pos.stop_loss = round(stop_loss, 2)
        if take_profit is not None:
            pos.take_profit = round(take_profit, 2)
        return OrderResult(success=True, ticket=ticket, retcode=10009, message="Mock SL/TP modified")

    def get_closed_deal_for_position(self, position_ticket: int) -> ClosedDealInfo:
        return self._closed_deals.get(
            position_ticket, ClosedDealInfo(found=False, position_ticket=position_ticket)
        )

    def estimate_required_margin(
        self, symbol: str, direction: Literal["BUY", "SELL"], volume: float, price: float
    ) -> Optional[float]:
        # Contract size 100 oz, leverage 100 -> margin = volume * price
        return round(volume * price, 2)
