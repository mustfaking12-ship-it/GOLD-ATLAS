"""Volatility Compression Breakout M15 ported from GOLD ATLAS volatility_compression_break.py."""

from __future__ import annotations

from typing import Any, Optional

from ..config import STRATEGY_MAGIC_MAP
from ..models import BarData, DecisionAction, PositionInfo, SignalDecision, TickData
from .base import BaseStrategy, compute_atr, parse_utc


class VolatilityCompressionStrategy(BaseStrategy):
    strategy_id = "vol_compression_m15"
    name = "Volatility Compression Breakout (M15)"
    name_ar = "اختراق ضغط التذبذب (M15)"
    description_ar = (
        "ترصد فترات انضغاط النطاق السعري على فريم M15 (أدنى 20% من آخر 120 نطاقاً) "
        "وتدخل مع أول إغلاق يخترق الصندوق المضغوط مع خروج زمني بعد 4 شموع ووقف حماية."
    )
    timeframe = "M15"
    magic = STRATEGY_MAGIC_MAP["vol_compression_m15"]
    default_params = {
        "window_bars": 8,
        "lookback_ranges": 120,
        "compression_percentile": 20.0,
        "hold_bars": 4,
        "stop_atr_mult": 1.5,
        "rr_take_profit": 1.8,
        "require_compression": True,
    }

    def evaluate(
        self,
        bars: list[BarData],
        current_tick: TickData,
        open_position: Optional[PositionInfo] = None,
        higher_tf_bars: Optional[list[BarData]] = None,
    ) -> SignalDecision:
        w = int(self.params["window_bars"])
        lookback = int(self.params["lookback_ranges"])
        hold_bars = int(self.params["hold_bars"])

        if len(bars) < lookback + w + 2:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Warmup incomplete ({len(bars)}/{lookback + w + 2} M15 bars)",
            )

        if open_position is not None:
            bars_held = 0
            if open_position.opened_at:
                opened_dt = parse_utc(open_position.opened_at)
                bars_held = sum(1 for b in bars if parse_utc(b.time_utc) > opened_dt)
            if bars_held >= hold_bars:
                return SignalDecision(
                    strategy_id=self.strategy_id,
                    action=DecisionAction.EXIT,
                    direction=open_position.direction,
                    reason=f"Volatility compression hold horizon reached ({bars_held}/{hold_bars} M15 bars)",
                    invalidation_rule="Fixed-horizon M15 exit",
                )
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Holding M15 breakout ({bars_held}/{hold_bars} bars)",
            )

        # Prior compression box immediately before the current breakout bar
        box = bars[-(w + 1) : -1]
        box_high = max(b.high for b in box)
        box_low = min(b.low for b in box)
        box_width = box_high - box_low

        # Historical rolling widths strictly prior to the box
        widths = []
        end_idx = len(bars) - 1
        start_idx = max(w, end_idx - lookback)
        for idx in range(start_idx, end_idx):
            slice_bars = bars[idx - w : idx]
            widths.append(max(b.high for b in slice_bars) - min(b.low for b in slice_bars))
        widths_sorted = sorted(widths)
        pct = float(self.params["compression_percentile"]) / 100.0
        cutoff_idx = max(0, min(len(widths_sorted) - 1, int(len(widths_sorted) * pct)))
        cutoff = widths_sorted[cutoff_idx]
        is_compressed = box_width <= cutoff

        if self.params.get("require_compression", True) and not is_compressed:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Not compressed (box ${box_width:.2f} > cutoff ${cutoff:.2f})",
                metadata={"box_width": round(box_width, 2), "cutoff": round(cutoff, 2)},
            )

        last_bar = bars[-1]
        if last_bar.close > box_high:
            direction = "BUY"
        elif last_bar.close < box_low:
            direction = "SELL"
        else:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Compressed box [${box_low:.2f}, ${box_high:.2f}] awaiting M15 close break",
                metadata={"box_high": box_high, "box_low": box_low, "cutoff": round(cutoff, 2)},
            )

        entry = current_tick.ask if direction == "BUY" else current_tick.bid
        atr = compute_atr(bars, 14)
        sl_dist = max(box_width, atr * float(self.params["stop_atr_mult"]), 2.0)
        stop_loss = round(entry - sl_dist if direction == "BUY" else entry + sl_dist, 2)
        rr = float(self.params.get("rr_take_profit", 1.8))
        take_profit = (
            round(entry + rr * sl_dist if direction == "BUY" else entry - rr * sl_dist, 2) if rr > 0 else None
        )

        return SignalDecision(
            strategy_id=self.strategy_id,
            action=DecisionAction.ENTER_LONG if direction == "BUY" else DecisionAction.ENTER_SHORT,
            direction=direction,
            entry_price=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            reason=f"Compressed M15 breakout (${box_width:.2f} <= ${cutoff:.2f}); close {last_bar.close:.2f}",
            invalidation_rule=f"SL at {stop_loss:.2f} or {hold_bars}-bar M15 exit",
            metadata={"box_high": box_high, "box_low": box_low, "box_width": round(box_width, 2), "cutoff": round(cutoff, 2)},
        )

    def get_chart_overlays(self, bars: list[BarData]) -> list[dict[str, Any]]:
        w = int(self.params["window_bars"])
        if len(bars) < w + 1:
            return []
        box = bars[-(w + 1) : -1]
        return [
            {"label": "Compression High", "price": max(b.high for b in box), "color": "#a855f7"},
            {"label": "Compression Low", "price": min(b.low for b in box), "color": "#a855f7"},
        ]
