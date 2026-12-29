"""New York Opening Range Breakout (ORB) strategy ported from GOLD ATLAS opening_range.py."""

from __future__ import annotations

from datetime import time, timedelta
from typing import Any, Optional
from zoneinfo import ZoneInfo

from ..config import STRATEGY_MAGIC_MAP
from ..models import BarData, DecisionAction, PositionInfo, SignalDecision, TickData
from .base import BaseStrategy, parse_utc

NY_TZ = ZoneInfo("America/New_York")


class OpeningRangeBreakoutStrategy(BaseStrategy):
    strategy_id = "orb_ny"
    name = "NY Opening Range Breakout (ORB)"
    name_ar = "اختراق نطاق افتتاح نيويورك (ORB)"
    description_ar = (
        "تحدد أعلى وأدنى سعر خلال أول 30 دقيقة من افتتاح نيويورك (08:30–09:00 NY)، "
        "وتدخل مع أول إغلاق M5 خارج النطاق مع وقف عند الطرف المقابل وإغلاق زمني عند الساعة 12:00 NY."
    )
    timeframe = "M5"
    magic = STRATEGY_MAGIC_MAP["orb_ny"]
    default_params = {
        "opening_start_hour_ny": 8,
        "opening_start_minute_ny": 30,
        "opening_minutes": 30,
        "entry_cutoff_hour_ny": 11,
        "exit_hour_ny": 12,
        "direction_mode": "breakout",  # "breakout" or "fade"
        "use_range_stop": True,
        "rr_take_profit": 0.0,  # 0 = time exit only (per GOLD ATLAS spec)
        "min_range_usd": 1.5,
        "max_range_usd": 45.0,
    }

    def _compute_today_range(self, bars: list[BarData]) -> Optional[tuple[float, float, Any]]:
        if not bars:
            return None
        last_ny = parse_utc(bars[-1].time_utc).astimezone(NY_TZ)
        today = last_ny.date()
        start_h = int(self.params["opening_start_hour_ny"])
        start_m = int(self.params["opening_start_minute_ny"])
        dur_m = int(self.params["opening_minutes"])

        open_start = last_ny.replace(hour=start_h, minute=start_m, second=0, microsecond=0)
        open_end = open_start + timedelta(minutes=dur_m)

        opening_bars = []
        for b in bars[-100:]:
            dt_ny = parse_utc(b.time_utc).astimezone(NY_TZ)
            if dt_ny.date() == today and open_start <= dt_ny < open_end:
                opening_bars.append(b)

        expected_bars = max(1, dur_m // 5)
        if len(opening_bars) < max(2, expected_bars - 1):
            return None

        low = min(b.low for b in opening_bars)
        high = max(b.high for b in opening_bars)
        return low, high, open_end

    def evaluate(
        self,
        bars: list[BarData],
        current_tick: TickData,
        open_position: Optional[PositionInfo] = None,
        higher_tf_bars: Optional[list[BarData]] = None,
    ) -> SignalDecision:
        if len(bars) < 12:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason="Insufficient M5 bar history for ORB",
            )

        last_bar = bars[-1]
        last_ny = parse_utc(last_bar.time_utc).astimezone(NY_TZ)
        exit_hour = int(self.params["exit_hour_ny"])
        cutoff_hour = int(self.params["entry_cutoff_hour_ny"])

        # Handle exit for an active position at NY cutoff
        if open_position is not None:
            if last_ny.time() >= time(exit_hour, 0):
                return SignalDecision(
                    strategy_id=self.strategy_id,
                    action=DecisionAction.EXIT,
                    direction=open_position.direction,
                    reason=f"ORB time cutoff reached ({exit_hour:02d}:00 NY)",
                    invalidation_rule="Time-based session exit",
                )
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason="Position open; waiting for SL/TP or NY cutoff",
            )

        rng = self._compute_today_range(bars)
        if rng is None:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason="NY opening range not formed yet for current session",
            )

        low, high, open_end = rng
        range_width = round(high - low, 2)
        if last_ny < open_end:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason="Inside NY opening range formation window",
                metadata={"range_low": low, "range_high": high},
            )

        if last_ny.time() >= time(cutoff_hour, 0):
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Past NY entry cutoff ({cutoff_hour:02d}:00 NY)",
                metadata={"range_low": low, "range_high": high},
            )

        if not (float(self.params["min_range_usd"]) <= range_width <= float(self.params["max_range_usd"])):
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Opening range width ${range_width:.2f} outside bounds",
                metadata={"range_low": low, "range_high": high, "range_width": range_width},
            )

        # Ensure this is the FIRST breakout bar after open_end today (no re-entry on later bars)
        today = last_ny.date()
        for prev in bars[-60:-1]:
            dt_ny = parse_utc(prev.time_utc).astimezone(NY_TZ)
            if dt_ny.date() == today and open_end <= dt_ny < last_ny:
                if prev.close > high or prev.close < low:
                    return SignalDecision(
                        strategy_id=self.strategy_id,
                        action=DecisionAction.ABSTAIN,
                        reason="Session ORB breakout already occurred earlier today",
                        metadata={"range_low": low, "range_high": high},
                    )

        raw_dir = 1 if last_bar.close > high else (-1 if last_bar.close < low else 0)
        if raw_dir == 0:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Close {last_bar.close:.2f} inside NY ORB [{low:.2f}, {high:.2f}]",
                metadata={"range_low": low, "range_high": high},
            )

        mode = str(self.params.get("direction_mode", "breakout")).lower()
        trade_dir = raw_dir if mode == "breakout" else -raw_dir
        direction = "BUY" if trade_dir == 1 else "SELL"
        entry = current_tick.ask if direction == "BUY" else current_tick.bid

        stop_loss = None
        if self.params.get("use_range_stop", True):
            stop_loss = round(low if direction == "BUY" else high, 2)
            # Ensure valid stop side relative to entry
            if direction == "BUY" and stop_loss >= entry:
                stop_loss = round(entry - max(range_width, 2.0), 2)
            elif direction == "SELL" and stop_loss <= entry:
                stop_loss = round(entry + max(range_width, 2.0), 2)

        take_profit = None
        rr = float(self.params.get("rr_take_profit", 0.0))
        if rr > 0 and stop_loss is not None:
            risk_dist = abs(entry - stop_loss)
            take_profit = round(entry + rr * risk_dist if direction == "BUY" else entry - rr * risk_dist, 2)

        return SignalDecision(
            strategy_id=self.strategy_id,
            action=DecisionAction.ENTER_LONG if direction == "BUY" else DecisionAction.ENTER_SHORT,
            direction=direction,
            entry_price=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            reason=f"NY ORB {mode} signal: M5 close {last_bar.close:.2f} broke [{low:.2f}, {high:.2f}]",
            invalidation_rule=f"SL at {stop_loss} or time exit at {exit_hour:02d}:00 NY",
            metadata={"range_low": low, "range_high": high, "range_width": range_width, "mode": mode},
        )

    def get_chart_overlays(self, bars: list[BarData]) -> list[dict[str, Any]]:
        rng = self._compute_today_range(bars)
        if rng is None:
            return []
        low, high, _ = rng
        return [
            {"label": "ORB High", "price": high, "color": "#f59e0b"},
            {"label": "ORB Low", "price": low, "color": "#f59e0b"},
        ]
