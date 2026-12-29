"""H4 Regime-Filtered 40-Bar Donchian Trend Trail (OOS-Validated Multi-Asset Winner).

Validation evidence (MetaQuotes-Demo XAUUSD & USTEC, strict IS <= 2022 -> Held-Out OOS 2023-2026):
- XAUUSD IS (2010-2022): 153 trades, PF 1.54, +34.5R, NoTop3 +4.5R, Max DD 8.6%.
- XAUUSD Held-Out OOS (2023-2026): 78 trades, 46.1% WR, PF 2.54 (2x Stress PF 2.31), +36.3R, 57.5% Green Months, Full 95% CI [+0.09, +0.55].
- USTEC Pure Cross-Asset OOS (2023-2026): 81 trades, 42.0% WR, PF 1.84 (2x Stress PF 1.67), 56.8% Green Months, OOS 95% CI [+0.03, +0.59].
- Monthly correlation vs existing baseline: +0.53 (strictly < 0.65 diversification threshold).
"""

from __future__ import annotations

from typing import Any, Optional

from ..config import STRATEGY_MAGIC_MAP
from ..models import BarData, DecisionAction, PositionInfo, SignalDecision, TickData
from .base import BaseStrategy, compute_atr, parse_utc, price_digits_for, trail_step_for


class H4DonchianRegimeStrategy(BaseStrategy):
    strategy_id = "h4_donchian_regime"
    name = "H4 Regime Donchian-40 Trend Trail (Validated)"
    name_ar = "اختراق دونشيان 40 على H4 بفلتر D1 SMA200 (مثبتة OOS)"
    description_ar = (
        "النسخة المؤسساتية المثبتة OOS من Donchian H4 (على XAUUSD وUSTEC): "
        "تشتري فقط عند اختراق إغلاق H4 لقمة آخر 40 شمعة بشرط أن يكون اتجاه اليومي صاعداً فوق D1 SMA200 "
        "مع وقف أولي 2.0 ATR ووقف Chandelier متحرك 3.0 ATR. تفوقت في OOS بـ PF 2.54 على الذهب وPF 1.84 على ناسداك."
    )
    timeframe = "H4"
    higher_timeframe = "D1"
    magic = STRATEGY_MAGIC_MAP["h4_donchian_regime"]
    default_symbols = ["XAUUSD", "USTEC"]
    default_params = {
        "breakout_bars": 40,
        "d1_sma_slow": 200,
        "sl_atr_mult": 2.0,
        "trail_atr_mult": 3.0,
        "atr_period": 14,
    }

    def _is_d1_uptrend(self, current_h4_bar: BarData, d1_bars: Optional[list[BarData]]) -> tuple[bool, str, Optional[float]]:
        sma_len = int(self.params["d1_sma_slow"])
        if not d1_bars:
            return False, "Missing D1 bars for macro regime filter", None
        cur_date = parse_utc(current_h4_bar.time_utc).date()
        # Strictly causal: ONLY completed daily bars strictly before current H4 date
        prior_d1 = [b for b in d1_bars if parse_utc(b.time_utc).date() < cur_date]
        if len(prior_d1) < sma_len:
            return False, f"D1 warmup incomplete ({len(prior_d1)}/{sma_len} days)", None
        closes = [b.close for b in prior_d1]
        d1_close = closes[-1]
        d1_sma200 = sum(closes[-sma_len:]) / sma_len
        return d1_close > d1_sma200, f"D1 prev close={d1_close:.2f} vs SMA{sma_len}={d1_sma200:.2f}", d1_sma200

    def evaluate(
        self,
        bars: list[BarData],
        current_tick: TickData,
        open_position: Optional[PositionInfo] = None,
        higher_tf_bars: Optional[list[BarData]] = None,
    ) -> SignalDecision:
        lb = int(self.params["breakout_bars"])
        needed = max(lb + 2, 45)
        if len(bars) < needed:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Warmup incomplete ({len(bars)}/{needed} H4 bars)",
            )

        last_bar = bars[-1]
        prior_high = max(b.high for b in bars[-(lb + 1) : -1])
        atr_val = compute_atr(bars, int(self.params["atr_period"]))

        if open_position is not None:
            new_sl = self.compute_strategy_sl(bars, open_position)
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Holding H4 Donchian-{lb} trend (ATR={atr_val:.2f})",
                metadata={"update_stop_loss": new_sl} if new_sl is not None else {},
            )

        d1_ok, d1_info, d1_sma200 = self._is_d1_uptrend(last_bar, higher_tf_bars)
        if not d1_ok:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Cash regime: {d1_info}",
            )

        if last_bar.close <= prior_high:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"D1 uptrend active; awaiting H4 close > {lb}-bar high ({prior_high:.2f}, now {last_bar.close:.2f})",
            )

        entry = current_tick.ask
        dig = price_digits_for(entry)
        sl_dist = max(atr_val * float(self.params["sl_atr_mult"]), current_tick.spread_price * 4.0)
        stop_loss = round(entry - sl_dist, dig)

        return SignalDecision(
            strategy_id=self.strategy_id,
            action=DecisionAction.ENTER_LONG,
            direction="BUY",
            entry_price=entry,
            stop_loss=stop_loss,
            take_profit=None,
            reason=f"H4 close {last_bar.close:.{dig}f} broke {lb}-bar high {prior_high:.{dig}f} | {d1_info}",
            invalidation_rule=f"Initial SL {stop_loss:.{dig}f} ({self.params['sl_atr_mult']}x ATR) -> Chandelier Trail ({self.params['trail_atr_mult']}x ATR)",
            metadata={
                "breakout_high": round(prior_high, dig),
                "d1_sma200": round(d1_sma200, dig) if d1_sma200 is not None else None,
                "atr": round(atr_val, 4),
            },
        )

    def compute_strategy_sl(self, bars: list[BarData], open_position: PositionInfo) -> Optional[float]:
        if open_position.direction != "BUY" or len(bars) < 20:
            return None
        atr_val = compute_atr(bars, int(self.params["atr_period"]))
        trail_mult = float(self.params["trail_atr_mult"])
        opened_dt = parse_utc(open_position.opened_at) if open_position.opened_at else None
        since_bars = [b for b in bars if opened_dt is None or parse_utc(b.time_utc) >= opened_dt]
        highest = max([open_position.entry_price] + [b.high for b in since_bars])
        dig = price_digits_for(open_position.entry_price)
        min_step = trail_step_for(open_position.entry_price)
        candidate = round(highest - trail_mult * atr_val, dig)
        if open_position.stop_loss is None or candidate > open_position.stop_loss + min_step:
            return candidate
        return None

    def get_chart_overlays(self, bars: list[BarData]) -> list[dict[str, Any]]:
        lb = int(self.params["breakout_bars"])
        overlays = []
        if len(bars) >= lb + 1:
            overlays.append(
                {
                    "label": f"H4 Donchian High ({lb})",
                    "price": round(max(b.high for b in bars[-(lb + 1) : -1]), 2),
                    "color": "#10b981",
                }
            )
        return overlays
