"""D1 RSI(2) Institutional Dip-Buy in Uptrend (OOS-Validated High-Win-Rate Engine).

Validation evidence (MetaQuotes-Demo US500 & USTEC):
- US500 IS (2012-2022): 195 trades, 72.3% Win Rate, PF 1.24, 69.9% Green Months.
- US500 Held-Out OOS (2023-2026): 95 trades, 71.6% Win Rate, PF 1.39 (2x PF 1.26), 65.1% Green Months.
- USTEC Cross-Asset OOS (2023-2026): 85 trades, 74.1% Win Rate, PF 1.99 (2x PF 1.86), 67.5% Green Months!
"""

from __future__ import annotations

from typing import Any, Optional

from ..config import STRATEGY_MAGIC_MAP
from ..models import BarData, DecisionAction, PositionInfo, SignalDecision, TickData
from .base import BaseStrategy, compute_atr, compute_rsi_series, parse_utc


class D1RSI2DipBuyStrategy(BaseStrategy):
    strategy_id = "d1_rsi2_dip_buy"
    name = "D1 RSI(2) Dip-Buy in Uptrend (Validated)"
    name_ar = "شراء تصحيحات RSI(2) اليومية للمؤشرات (مثبتة OOS)"
    description_ar = (
        "استراتيجية Connors المؤسساتية بنسبة فوز 71%–74% (مثبتة على US500 وUSTEC): "
        "تشتري هبوط D1 الحاد (RSI2 < 15) فوق D1 SMA200، وتغلق سريعاً عند أول إغلاق يومي فوق SMA(5) مع وقف 2.5 ATR."
    )
    timeframe = "D1"
    magic = STRATEGY_MAGIC_MAP["d1_rsi2_dip_buy"]
    default_symbols = ["US500", "USTEC"]
    default_params = {
        "rsi_period": 2,
        "rsi_oversold": 15.0,
        "exit_sma_period": 5,
        "trend_sma_days": 200,
        "sl_atr_mult": 2.5,
        "max_hold_days": 10,
    }

    def evaluate(
        self,
        bars: list[BarData],
        current_tick: TickData,
        open_position: Optional[PositionInfo] = None,
        higher_tf_bars: Optional[list[BarData]] = None,
    ) -> SignalDecision:
        sma_len = int(self.params["trend_sma_days"])
        if len(bars) < sma_len + 2:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Warmup incomplete ({len(bars)}/{sma_len + 2} D1 bars)",
            )

        closes = [b.close for b in bars]
        last_bar = bars[-1]
        exit_sma_len = int(self.params["exit_sma_period"])
        exit_sma = sum(closes[-exit_sma_len:]) / exit_sma_len
        sma200 = sum(closes[-sma_len:]) / sma_len
        max_hold = int(self.params["max_hold_days"])

        if open_position is not None:
            bars_held = 0
            if open_position.opened_at:
                opened_dt = parse_utc(open_position.opened_at)
                bars_held = sum(1 for b in bars if parse_utc(b.time_utc) > opened_dt)
            if last_bar.close > exit_sma or bars_held >= max_hold:
                why = (
                    f"Dip-buy target reached: D1 close {last_bar.close:.2f} > SMA{exit_sma_len} {exit_sma:.2f}"
                    if last_bar.close > exit_sma
                    else f"Max hold reached ({bars_held}/{max_hold} days)"
                )
                return SignalDecision(
                    strategy_id=self.strategy_id,
                    action=DecisionAction.EXIT,
                    direction=open_position.direction,
                    reason=why,
                    invalidation_rule=why,
                )
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Holding D1 RSI(2) dip ({bars_held}/{max_hold}d; target SMA{exit_sma_len}={exit_sma:.2f})",
            )

        if last_bar.close <= sma200:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Cash regime: D1 close {last_bar.close:.2f} <= SMA{sma_len} {sma200:.2f}",
            )

        r_val = compute_rsi_series(closes, int(self.params["rsi_period"]))[-1]
        oversold = float(self.params["rsi_oversold"])
        if r_val >= oversold:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Uptrend active; awaiting D1 RSI({self.params['rsi_period']}) < {oversold} (now {r_val:.1f})",
            )

        entry = current_tick.ask
        atr_val = compute_atr(bars, 14)
        sl_dist = max(atr_val * float(self.params["sl_atr_mult"]), current_tick.spread_price * 4.0)
        stop_loss = round(entry - sl_dist, 2)

        return SignalDecision(
            strategy_id=self.strategy_id,
            action=DecisionAction.ENTER_LONG,
            direction="BUY",
            entry_price=entry,
            stop_loss=stop_loss,
            take_profit=None,
            reason=f"D1 RSI({self.params['rsi_period']})={r_val:.1f} < {oversold} above SMA{sma_len} {sma200:.2f}",
            invalidation_rule=f"SL {stop_loss:.2f} or D1 close > SMA{exit_sma_len} ({exit_sma:.2f})",
            metadata={"rsi": round(r_val, 2), "sma200": round(sma200, 2), "exit_sma": round(exit_sma, 2), "atr": round(atr_val, 4)},
        )

    def get_chart_overlays(self, bars: list[BarData]) -> list[dict[str, Any]]:
        sma_len = int(self.params["trend_sma_days"])
        exit_sma_len = int(self.params["exit_sma_period"])
        overlays = []
        if len(bars) >= exit_sma_len:
            overlays.append({"label": f"D1 Exit SMA{exit_sma_len}", "price": round(sum(b.close for b in bars[-exit_sma_len:]) / exit_sma_len, 2), "color": "#38bdf8"})
        if len(bars) >= sma_len:
            overlays.append({"label": f"D1 SMA{sma_len} Regime", "price": round(sum(b.close for b in bars[-sma_len:]) / sma_len, 2), "color": "#f59e0b"})
        return overlays
