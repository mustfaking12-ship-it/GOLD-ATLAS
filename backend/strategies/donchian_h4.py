"""Donchian H4 Trend Following (20/10) ported from GOLD ATLAS donchian_h4_execution.py."""

from __future__ import annotations

from typing import Any, Optional

from ..config import STRATEGY_MAGIC_MAP
from ..models import BarData, DecisionAction, PositionInfo, SignalDecision, TickData
from .base import BaseStrategy, compute_atr, parse_utc


class DonchianH4Strategy(BaseStrategy):
    strategy_id = "donchian_h4"
    name = "Donchian H4 Trend (20/10)"
    name_ar = "اتجاه دونشيان على فريم الأربع ساعات (Donchian H4)"
    description_ar = (
        "استراتيجية متابعة الاتجاه من GOLD ATLAS: دخول عند إغلاق H4 خارج قناة 20 شمعة سابقة، "
        "وخروج عند كسر قناة 10 شموع معاكسة أو انتهاء مهلة 20 شمعة مع وقف حماية ATR."
    )
    timeframe = "H4"
    magic = STRATEGY_MAGIC_MAP["donchian_h4"]
    default_params = {
        "entry_length": 20,
        "exit_length": 10,
        "timeout_bars": 20,
        "atr_stop_mult": 2.5,
        "rr_take_profit": 0.0,
    }

    def evaluate(
        self,
        bars: list[BarData],
        current_tick: TickData,
        open_position: Optional[PositionInfo] = None,
        higher_tf_bars: Optional[list[BarData]] = None,
    ) -> SignalDecision:
        entry_len = int(self.params["entry_length"])
        exit_len = int(self.params["exit_length"])
        timeout_bars = int(self.params["timeout_bars"])

        needed = max(entry_len, exit_len) + 2
        if len(bars) < needed:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Warmup incomplete ({len(bars)}/{needed} H4 bars)",
            )

        last_bar = bars[-1]
        close = last_bar.close

        if open_position is not None:
            exit_band = bars[-(exit_len + 1) : -1]
            exit_low = min(b.low for b in exit_band)
            exit_high = max(b.high for b in exit_band)
            crossed = (close < exit_low) if open_position.direction == "BUY" else (close > exit_high)

            bars_held = 0
            if open_position.opened_at:
                opened_dt = parse_utc(open_position.opened_at)
                bars_held = sum(1 for b in bars if parse_utc(b.time_utc) > opened_dt)

            if crossed or bars_held >= timeout_bars:
                why = f"Donchian {exit_len}-bar channel exit" if crossed else f"Timeout ({bars_held}/{timeout_bars} H4 bars)"
                return SignalDecision(
                    strategy_id=self.strategy_id,
                    action=DecisionAction.EXIT,
                    direction=open_position.direction,
                    reason=why,
                    invalidation_rule=why,
                    metadata={"exit_low": exit_low, "exit_high": exit_high, "bars_held": bars_held},
                )
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Holding {open_position.direction}; exit band [{exit_low:.2f}, {exit_high:.2f}]",
            )

        history = bars[-(entry_len + 1) : -1]
        ch_high = max(b.high for b in history)
        ch_low = min(b.low for b in history)

        if close > ch_high:
            direction = "BUY"
        elif close < ch_low:
            direction = "SELL"
        else:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"H4 close {close:.2f} inside Donchian-{entry_len} [{ch_low:.2f}, {ch_high:.2f}]",
                metadata={"channel_high": ch_high, "channel_low": ch_low},
            )

        entry = current_tick.ask if direction == "BUY" else current_tick.bid
        atr = compute_atr(bars, 14)
        sl_dist = max(atr * float(self.params["atr_stop_mult"]), 5.0)
        stop_loss = round(entry - sl_dist if direction == "BUY" else entry + sl_dist, 2)

        take_profit = None
        rr = float(self.params.get("rr_take_profit", 0.0))
        if rr > 0:
            take_profit = round(entry + rr * sl_dist if direction == "BUY" else entry - rr * sl_dist, 2)

        return SignalDecision(
            strategy_id=self.strategy_id,
            action=DecisionAction.ENTER_LONG if direction == "BUY" else DecisionAction.ENTER_SHORT,
            direction=direction,
            entry_price=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            reason=f"H4 close {close:.2f} broke Donchian-{entry_len} ({ch_high:.2f}/{ch_low:.2f})",
            invalidation_rule=f"Opposite {exit_len}-bar channel, {timeout_bars}-bar timeout, or SL {stop_loss:.2f}",
            metadata={"channel_high": ch_high, "channel_low": ch_low, "atr": round(atr, 2)},
        )

    def get_chart_overlays(self, bars: list[BarData]) -> list[dict[str, Any]]:
        entry_len = int(self.params["entry_length"])
        if len(bars) < entry_len + 1:
            return []
        history = bars[-(entry_len + 1) : -1]
        return [
            {"label": f"Donchian High ({entry_len})", "price": max(b.high for b in history), "color": "#38bdf8"},
            {"label": f"Donchian Low ({entry_len})", "price": min(b.low for b in history), "color": "#38bdf8"},
        ]
