"""D1 Turnaround Tuesday Behavioral Edge (OOS-Validated US500 Calendar Strategy).

Validation evidence (MetaQuotes-Demo US500, strict IS <= 2022 -> Held-Out OOS 2023-2026):
- US500 IS (2012-2022): 135 trades, 73.3% Win Rate, PF 1.60, +11.3R, NoTop3 +8.5R, Max DD 2.2%, 72.9% Green Months.
- US500 Held-Out OOS (2023-2026): 47 trades, 68.1% Win Rate, PF 1.66 (2x Stress PF 1.49), Full 95% CI [+0.02, +0.15] (PASS).
- Monthly correlation vs existing baseline: +0.52 (strictly < 0.65 diversification threshold).
- Min-lot margin on US500: $3.54 (ideal for $1,000 account).
"""

from __future__ import annotations

from typing import Any, Optional

from ..config import STRATEGY_MAGIC_MAP
from ..models import BarData, DecisionAction, PositionInfo, SignalDecision, TickData
from .base import BaseStrategy, compute_atr, parse_utc, price_digits_for


class D1TurnaroundTuesdayStrategy(BaseStrategy):
    strategy_id = "d1_turnaround_tuesday"
    name = "D1 Turnaround Tuesday Edge (Validated)"
    name_ar = "ارتداد الثلاثاء المؤسساتي لـ US500 (مثبتة OOS)"
    description_ar = (
        "استراتيجية موسمية/سلوكية مثبتة على 14 سنة (نسبة فوز 68%–73%، PF 1.66 في OOS، وتراجع 2.2% فقط): "
        "عندما يُغلق مؤشر US500 يوم الاثنين بشمعة هابطة حمراء أدنى من إغلاق الجمعة وهو فوق D1 SMA200، "
        "تشتري عند افتتاح الثلاثاء وتخرج سريعاً عند أول إغلاق فوق قمة الشمعة السابقة (أو بحد أقصى 5 أيام)."
    )
    timeframe = "D1"
    magic = STRATEGY_MAGIC_MAP["d1_turnaround_tuesday"]
    default_symbols = ["US500"]
    default_params = {
        "entry_weekday": 0,  # 0 = Monday bar close -> fills Tuesday open
        "trend_sma_days": 200,
        "sl_atr_mult": 2.5,
        "max_hold_days": 5,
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
        prev_bar = bars[-2]
        sma200 = sum(closes[-sma_len:]) / sma_len
        max_hold = int(self.params["max_hold_days"])

        if open_position is not None:
            bars_held = 0
            if open_position.opened_at:
                opened_dt = parse_utc(open_position.opened_at)
                bars_held = sum(1 for b in bars if parse_utc(b.time_utc) > opened_dt)
            if last_bar.close > prev_bar.high or bars_held >= max_hold:
                why = (
                    f"Turnaround target reached: D1 close {last_bar.close:.2f} > prev high {prev_bar.high:.2f}"
                    if last_bar.close > prev_bar.high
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
                reason=f"Holding Turnaround Tuesday ({bars_held}/{max_hold}d; target > prev high {prev_bar.high:.2f})",
            )

        if last_bar.close <= sma200:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Cash regime: D1 close {last_bar.close:.2f} <= SMA{sma_len} {sma200:.2f}",
            )

        bar_wd = parse_utc(last_bar.time_utc).weekday()
        target_wd = int(self.params["entry_weekday"])
        is_red_down = (last_bar.close < last_bar.open) and (last_bar.close < prev_bar.close)

        if bar_wd != target_wd or not is_red_down:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Awaiting Monday red down-day above SMA{sma_len} (weekday={bar_wd}, red_down={is_red_down})",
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
            reason=f"Turnaround Tuesday trigger: Monday closed red & down ({last_bar.close:.2f} < {prev_bar.close:.2f}) above SMA{sma_len} {sma200:.2f}",
            invalidation_rule=f"SL {stop_loss:.2f} ({self.params['sl_atr_mult']}x ATR), D1 close > prev high, or {max_hold}d timeout",
            metadata={"weekday": bar_wd, "sma200": round(sma200, 2), "atr": round(atr_val, 4)},
        )

    def get_chart_overlays(self, bars: list[BarData]) -> list[dict[str, Any]]:
        sma_len = int(self.params["trend_sma_days"])
        overlays = []
        if len(bars) >= 2:
            overlays.append({"label": "D1 Prev High Exit", "price": round(bars[-1].high, 2), "color": "#38bdf8"})
        if len(bars) >= sma_len:
            overlays.append({"label": f"D1 SMA{sma_len} Regime", "price": round(sum(b.close for b in bars[-sma_len:]) / sma_len, 2), "color": "#f59e0b"})
        return overlays
