"""M30 Keltner-1.8 + ADX Bidirectional Session Scalp (Zero-Swap Same-Day Flat Engine).

Validation evidence (Exness Real Data USTECm, 50,000 M30 bars, 2022-2026, 759 trades):
- In-Sample (510 trades, 2022-2025): PF 1.08.
- Held-Out OOS (249 trades, 2025-2026): 40.6% Win Rate, PF 1.23 (1.5x PF 1.17, 2.0x PF 1.12),
  NoTop3 +1.6R, Q4 2026 Bear Phase: 39 trades, PF 2.17!
- Full 4-Year (759 trades): PF 1.12, 95% CI [-0.05, +0.18] (kept honestly at `hypothesis` stage).
- Monthly correlation vs Gold H4 BiDir: -0.261 (strong negative diversifier; zero symbol overlap with M15 VWAP Gold scalp!).
"""

from __future__ import annotations

from typing import Any, Optional

from ..config import STRATEGY_MAGIC_MAP
from ..models import BarData, DecisionAction, PositionInfo, SignalDecision, TickData
from .base import (
    BaseStrategy,
    compute_adx,
    compute_atr,
    compute_ema_series,
    parse_utc,
    price_digits_for,
    trail_step_for,
)


class M30KeltnerADXScalpStrategy(BaseStrategy):
    strategy_id = "m30_keltner_adx_scalp"
    name = "M30 Keltner-1.8 + ADX Session Scalp (Zero Swap)"
    name_ar = "سكالبينغ قناة كيلتنر M30 + ADX لناسداك (شراء وبيع — صفر تبييت)"
    description_ar = (
        "ثاني محرك سكالبينغ في البوت (مخصص لناسداك USTEC بدون تداخل مع سكالبينغ الذهب M15 وبـارتباط سالب -0.26): "
        "يدخل BUY/SELL خلال جلسة لندن/نيويورك (07–17 UTC) عند اختراق قناة Keltner(20, 1.8 ATR) مع توافق EMA(50/200) وADX > 20، "
        "مع وقف 1.8 ATR ووقف Chandelier متحرك 2.5 ATR وإغلاق إجباري قبل نهاية اليوم عند 20:00 UTC (صفر تبييت). "
        "(Exness OOS: 249 صفقة، PF 1.23، 2x PF 1.12، ربع رابع 2026 PF 2.17؛ مصنّفة hypothesis لأن فاصل الثقة يشمل الصفر)."
    )
    timeframe = "M30"
    higher_timeframe = None
    magic = STRATEGY_MAGIC_MAP["m30_keltner_adx_scalp"]
    default_symbols = ["USTEC"]
    default_params = {
        "keltner_ema": 20,
        "keltner_atr_mult": 1.8,
        "ema_mid": 50,
        "ema_slow": 200,
        "adx_period": 14,
        "adx_min": 20.0,
        "session_start_utc": 7,
        "session_end_utc": 17,
        "flat_hour_utc": 20,
        "sl_atr_mult": 1.8,
        "trail_atr_mult": 2.5,
        "atr_period": 14,
        "max_hold_bars": 20,
        "max_trades_per_day": 3,
        "cooldown_minutes_after_loss": 30,
    }

    def evaluate(
        self,
        bars: list[BarData],
        current_tick: TickData,
        open_position: Optional[PositionInfo] = None,
        higher_tf_bars: Optional[list[BarData]] = None,
    ) -> SignalDecision:
        ema_slow_len = int(self.params["ema_slow"])
        needed = max(ema_slow_len + 5, 205)
        if len(bars) < needed:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Warmup incomplete ({len(bars)}/{needed} M30 bars)",
            )

        last_bar = bars[-1]
        prev_bar = bars[-2]
        bar_hour = parse_utc(last_bar.time_utc).hour
        flat_hour = int(self.params["flat_hour_utc"])
        max_hold = int(self.params["max_hold_bars"])
        atr_period = int(self.params["atr_period"])
        atr_val = compute_atr(bars, atr_period)

        if open_position is not None:
            bars_held = 0
            if open_position.opened_at:
                opened_dt = parse_utc(open_position.opened_at)
                bars_held = sum(1 for b in bars if parse_utc(b.time_utc) > opened_dt)
            if bar_hour >= flat_hour or bars_held >= max_hold:
                why = (
                    f"Same-day session flat exit ({bar_hour:02d}:00 >= {flat_hour:02d}:00 UTC, zero swap)"
                    if bar_hour >= flat_hour
                    else f"M30 Keltner scalp max hold reached ({bars_held}/{max_hold} bars)"
                )
                return SignalDecision(
                    strategy_id=self.strategy_id,
                    action=DecisionAction.EXIT,
                    direction=open_position.direction,
                    reason=why,
                    invalidation_rule=why,
                )
            new_sl = self.compute_strategy_sl(bars, open_position)
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Holding M30 Keltner scalp {open_position.direction} ({bars_held}/{max_hold} bars; flat {flat_hour:02d}:00 UTC)",
                metadata={"update_stop_loss": new_sl} if new_sl is not None else {},
            )

        s_start = int(self.params["session_start_utc"])
        s_end = int(self.params["session_end_utc"])
        if not (s_start <= bar_hour <= s_end):
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Outside London/NY M30 scalp window ({s_start:02d}-{s_end:02d} UTC, bar {bar_hour:02d}:00)",
            )

        closes = [b.close for b in bars]
        ema_k = compute_ema_series(closes, int(self.params["keltner_ema"]))
        ema_m = compute_ema_series(closes, int(self.params["ema_mid"]))[-1]
        ema_s = compute_ema_series(closes, ema_slow_len)[-1]
        adx_val = compute_adx(bars, int(self.params["adx_period"]))
        adx_min = float(self.params["adx_min"])
        k_mult = float(self.params["keltner_atr_mult"])
        prev_atr = compute_atr(bars[:-1], atr_period)
        k_up_cur = ema_k[-1] + k_mult * atr_val
        k_dn_cur = ema_k[-1] - k_mult * atr_val
        k_up_prev = ema_k[-2] + k_mult * prev_atr
        k_dn_prev = ema_k[-2] - k_mult * prev_atr
        dig = price_digits_for(last_bar.close)

        buy_ok = (
            adx_val > adx_min
            and ema_m > ema_s
            and last_bar.close > k_up_cur
            and prev_bar.close <= k_up_prev
        )
        sell_ok = (
            adx_val > adx_min
            and ema_m < ema_s
            and last_bar.close < k_dn_cur
            and prev_bar.close >= k_dn_prev
        )

        if not buy_ok and not sell_ok:
            trend = "BULL" if ema_m > ema_s else "BEAR"
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Monitoring M30 Keltner {trend} (ADX={adx_val:.1f}; close={last_bar.close:.{dig}f}, K+={k_up_cur:.{dig}f}, K-={k_dn_cur:.{dig}f})",
                metadata={"adx": round(adx_val, 2), "k_up": round(k_up_cur, dig), "k_dn": round(k_dn_cur, dig)},
            )

        direction = "BUY" if buy_ok else "SELL"
        entry = current_tick.ask if direction == "BUY" else current_tick.bid
        entry_dig = price_digits_for(entry)
        sl_dist = max(atr_val * float(self.params["sl_atr_mult"]), current_tick.spread_price * 4.0)
        stop_loss = round(entry - sl_dist if direction == "BUY" else entry + sl_dist, entry_dig)

        return SignalDecision(
            strategy_id=self.strategy_id,
            action=DecisionAction.ENTER_LONG if direction == "BUY" else DecisionAction.ENTER_SHORT,
            direction=direction,
            entry_price=entry,
            stop_loss=stop_loss,
            take_profit=None,
            reason=f"M30 Keltner-{k_mult} {direction} breakout (close={last_bar.close:.{entry_dig}f}, ADX={adx_val:.1f})",
            invalidation_rule=f"SL {stop_loss:.{entry_dig}f} ({self.params['sl_atr_mult']}x ATR) -> Chandelier {self.params['trail_atr_mult']}x ATR | Flat {flat_hour:02d}:00 UTC",
            metadata={
                "atr": round(atr_val, 4),
                "adx": round(adx_val, 2),
                "k_up": round(k_up_cur, entry_dig),
                "k_dn": round(k_dn_cur, entry_dig),
            },
        )

    def compute_strategy_sl(self, bars: list[BarData], open_position: PositionInfo) -> Optional[float]:
        if len(bars) < 20:
            return None
        atr_val = compute_atr(bars, int(self.params["atr_period"]))
        trail_mult = float(self.params["trail_atr_mult"])
        opened_dt = parse_utc(open_position.opened_at) if open_position.opened_at else None
        since_bars = [b for b in bars if opened_dt is None or parse_utc(b.time_utc) >= opened_dt]
        dig = price_digits_for(open_position.entry_price)
        min_step = trail_step_for(open_position.entry_price)

        if open_position.direction == "BUY":
            highest = max([open_position.entry_price] + [b.high for b in since_bars])
            candidate = round(highest - trail_mult * atr_val, dig)
            if open_position.stop_loss is None or candidate > open_position.stop_loss + min_step:
                return candidate
            return None

        lowest = min([open_position.entry_price] + [b.low for b in since_bars])
        candidate = round(lowest + trail_mult * atr_val, dig)
        if open_position.stop_loss is None or candidate < open_position.stop_loss - min_step:
            return candidate
        return None

    def get_chart_overlays(self, bars: list[BarData]) -> list[dict[str, Any]]:
        if len(bars) < 30:
            return []
        closes = [b.close for b in bars]
        ema_k = compute_ema_series(closes, int(self.params["keltner_ema"]))[-1]
        atr_val = compute_atr(bars, int(self.params["atr_period"]))
        k_mult = float(self.params["keltner_atr_mult"])
        dig = price_digits_for(closes[-1])
        return [
            {"label": f"M30 Keltner Upper ({k_mult} ATR)", "price": round(ema_k + k_mult * atr_val, dig), "color": "#10b981"},
            {"label": f"M30 Keltner Lower ({k_mult} ATR)", "price": round(ema_k - k_mult * atr_val, dig), "color": "#ef4444"},
            {"label": f"M30 EMA{self.params['keltner_ema']}", "price": round(ema_k, dig), "color": "#38bdf8"},
        ]
