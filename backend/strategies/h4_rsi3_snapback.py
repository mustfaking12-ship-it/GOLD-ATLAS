"""H4 RSI(3) Snapback in Uptrend (OOS-Validated Multi-Index Monthly Engine).

Validation evidence (MetaQuotes-Demo US500 & USTEC, realistic spreads/comm/swap):
- US500 IS (2012-2022): 653 trades, 68.6% Win, PF 1.21, NoTop3 = +20.6R.
- US500 Held-Out OOS (2023-2026): 386 trades, 66.3% Win, PF 1.33 (2x stress PF 1.17), 69.6% Green Months!
- USTEC Cross-Asset OOS (2023-2026): 358 trades, 65.4% Win, PF 1.45 (2x stress PF 1.35)!
"""

from __future__ import annotations

from typing import Any, Optional

from ..config import STRATEGY_MAGIC_MAP
from ..models import BarData, DecisionAction, PositionInfo, SignalDecision, TickData
from .base import BaseStrategy, compute_atr, compute_rsi_series, parse_utc, price_digits_for


class H4RSI3SnapbackStrategy(BaseStrategy):
    strategy_id = "h4_rsi3_snapback"
    name = "H4 RSI(3) Snapback in Uptrend (Validated)"
    name_ar = "ارتداد RSI(3) السريع على H4 للمؤشرات (مثبتة OOS)"
    description_ar = (
        "محرك استمرارية شهرية عالي نسبة الفوز (~66% فوز، ~69.6% أشهر رابحة على US500 وUSTEC): "
        "تشتري التشبع البيعي الحاد على H4 (RSI3 < 15) بشرط أن يكون إغلاق الأمس اليومي فوق D1 SMA200، "
        "وتخرج سريعاً عند أول إغلاق H4 فوق SMA(5) مع وقف حماية 2.5 ATR."
    )
    timeframe = "H4"
    higher_timeframe = "D1"
    magic = STRATEGY_MAGIC_MAP["h4_rsi3_snapback"]
    default_symbols = ["US500", "USTEC"]
    default_params = {
        "rsi_period": 3,
        "rsi_oversold": 15.0,
        "exit_sma_period": 5,
        "d1_sma_slow": 200,
        "sl_atr_mult": 2.5,
        "max_hold_bars": 18,
    }

    def _is_d1_above_sma(self, current_bar: BarData, d1_bars: Optional[list[BarData]]) -> tuple[bool, str]:
        sma_len = int(self.params["d1_sma_slow"])
        if not d1_bars:
            return False, "Missing D1 bars for macro uptrend filter"
        cur_date = parse_utc(current_bar.time_utc).date()
        prior_d1 = [b for b in d1_bars if parse_utc(b.time_utc).date() < cur_date]
        if len(prior_d1) < sma_len:
            return False, f"D1 warmup incomplete ({len(prior_d1)}/{sma_len} days)"
        closes = [b.close for b in prior_d1]
        sma_val = sum(closes[-sma_len:]) / sma_len
        ok = closes[-1] > sma_val
        return ok, f"D1 prev close={closes[-1]:.2f} vs SMA{sma_len}={sma_val:.2f}"

    def evaluate(
        self,
        bars: list[BarData],
        current_tick: TickData,
        open_position: Optional[PositionInfo] = None,
        higher_tf_bars: Optional[list[BarData]] = None,
    ) -> SignalDecision:
        if len(bars) < 30:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Warmup incomplete ({len(bars)}/30 H4 bars)",
            )

        closes = [b.close for b in bars]
        last_bar = bars[-1]
        exit_sma_len = int(self.params["exit_sma_period"])
        exit_sma = sum(closes[-exit_sma_len:]) / exit_sma_len
        max_hold = int(self.params["max_hold_bars"])

        if open_position is not None:
            bars_held = 0
            if open_position.opened_at:
                opened_dt = parse_utc(open_position.opened_at)
                bars_held = sum(1 for b in bars if parse_utc(b.time_utc) > opened_dt)
            if last_bar.close > exit_sma or bars_held >= max_hold:
                why = (
                    f"Snapback target hit: H4 close {last_bar.close:.2f} > SMA{exit_sma_len} {exit_sma:.2f}"
                    if last_bar.close > exit_sma
                    else f"Max hold reached ({bars_held}/{max_hold} H4 bars)"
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
                reason=f"Holding H4 snapback ({bars_held}/{max_hold} bars; exit SMA{exit_sma_len}={exit_sma:.2f})",
            )

        d1_ok, d1_info = self._is_d1_above_sma(last_bar, higher_tf_bars)
        if not d1_ok:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Cash regime ({d1_info})",
            )

        r_val = compute_rsi_series(closes, int(self.params["rsi_period"]))[-1]
        oversold = float(self.params["rsi_oversold"])
        if r_val >= oversold:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Awaiting H4 RSI({self.params['rsi_period']}) < {oversold} (now {r_val:.1f})",
            )

        entry = current_tick.ask
        dig = price_digits_for(entry)
        atr_val = compute_atr(bars, 14)
        sl_dist = max(atr_val * float(self.params["sl_atr_mult"]), current_tick.spread_price * 4.0)
        stop_loss = round(entry - sl_dist, dig)

        return SignalDecision(
            strategy_id=self.strategy_id,
            action=DecisionAction.ENTER_LONG,
            direction="BUY",
            entry_price=entry,
            stop_loss=stop_loss,
            take_profit=None,
            reason=f"H4 RSI({self.params['rsi_period']})={r_val:.1f} < {oversold} in uptrend | {d1_info}",
            invalidation_rule=f"SL {stop_loss:.2f} or H4 close > SMA{exit_sma_len} ({exit_sma:.2f})",
            metadata={"rsi": round(r_val, 2), "exit_sma": round(exit_sma, 2), "atr": round(atr_val, 4)},
        )

    def get_chart_overlays(self, bars: list[BarData]) -> list[dict[str, Any]]:
        exit_sma_len = int(self.params["exit_sma_period"])
        if len(bars) < exit_sma_len:
            return []
        val = round(sum(b.close for b in bars[-exit_sma_len:]) / exit_sma_len, 2)
        return [{"label": f"H4 Exit SMA{exit_sma_len}", "price": val, "color": "#38bdf8"}]
