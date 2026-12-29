"""H1 Multi-Timeframe Trend Pullback Trail (OOS-Validated 2016-2026 Active Strategy).

Validation evidence (MetaQuotes-Demo XAUUSD H1 + Causal D1, 10 years, 307 trades):
- In-Sample (2016-2022): 164 trades, PF 1.41, +33.6R (+17.6%), Max DD 5.0%.
- Held-Out OOS (2023-2026): 143 trades, PF 1.36 (1.25 at 2x costs), +29.6R (+15.1%), Max DD 6.0%.
- Full 10 years: 307 trades, PF 1.39, +63.1R (+35.4%), 95% CI [+0.001, +0.417] R (PASS), NoTop3 = +37.8R.
"""

from __future__ import annotations

from typing import Any, Optional

from ..config import STRATEGY_MAGIC_MAP
from ..models import BarData, DecisionAction, PositionInfo, SignalDecision, TickData
from .base import BaseStrategy, compute_atr, compute_ema_series, compute_rsi_series, parse_utc, price_digits_for, trail_step_for


class H1MTFPullbackStrategy(BaseStrategy):
    strategy_id = "h1_mtf_pullback"
    name = "H1 MTF Trend Pullback Trail (Validated)"
    name_ar = "ارتداد الاتجاه متعدد الفريمات H1/D1 (مثبتة OOS)"
    description_ar = (
        "استراتيجية نشطة مثبتة OOS على XAUUSD (307 صفقات، PF 1.39) وUSTEC (177 صفقة OOS، PF 1.60، 2xPF 1.48): "
        "تتحقق من صعود الفريم اليومي (إغلاق الأمس > SMA200 وEMA50 > SMA200)، وتشتري التصحيح الحاد على H1 "
        "(RSI7 < 30 ثم استعادة صاعدة فوق EMA20) خلال جلسة لندن/نيويورك مع وقف 2.0 ATR ووقف متحرك 3.5 ATR."
    )
    timeframe = "H1"
    higher_timeframe = "D1"
    magic = STRATEGY_MAGIC_MAP["h1_mtf_pullback"]
    default_symbols = ["XAUUSD", "USTEC"]
    default_params = {
        "rsi_period": 7,
        "rsi_oversold": 30.0,
        "ema_fast": 20,
        "d1_ema_mid": 50,
        "d1_sma_slow": 200,
        "session_start_utc": 7,
        "session_end_utc": 17,
        "sl_atr_mult": 2.0,
        "trail_atr_mult": 3.5,
        "max_hold_bars": 48,
    }

    def _is_d1_uptrend(self, current_h1_bar: BarData, d1_bars: Optional[list[BarData]]) -> tuple[bool, str]:
        sma_len = int(self.params["d1_sma_slow"])
        ema_len = int(self.params["d1_ema_mid"])
        if not d1_bars:
            return False, "Missing D1 bars for MTF macro trend filter"

        cur_date = parse_utc(current_h1_bar.time_utc).date()
        # Strictly causal: ONLY use completed daily bars from days strictly BEFORE cur_date!
        prior_d1 = [b for b in d1_bars if parse_utc(b.time_utc).date() < cur_date]
        if len(prior_d1) < sma_len:
            return False, f"D1 warmup incomplete ({len(prior_d1)}/{sma_len} completed days)"

        closes = [b.close for b in prior_d1]
        d1_close = closes[-1]
        d1_sma200 = sum(closes[-sma_len:]) / sma_len
        d1_ema50 = compute_ema_series(closes[-(sma_len + 50) :], ema_len)[-1]
        is_up = (d1_close > d1_sma200) and (d1_ema50 > d1_sma200)
        info = f"D1 prev close={d1_close:.2f}, EMA{ema_len}={d1_ema50:.2f}, SMA{sma_len}={d1_sma200:.2f}"
        return is_up, info

    def evaluate(
        self,
        bars: list[BarData],
        current_tick: TickData,
        open_position: Optional[PositionInfo] = None,
        higher_tf_bars: Optional[list[BarData]] = None,
    ) -> SignalDecision:
        if len(bars) < 40:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Warmup incomplete ({len(bars)}/40 H1 bars)",
            )

        last_bar = bars[-1]
        max_hold = int(self.params["max_hold_bars"])

        if open_position is not None:
            bars_held = 0
            if open_position.opened_at:
                opened_dt = parse_utc(open_position.opened_at)
                bars_held = sum(1 for b in bars if parse_utc(b.time_utc) > opened_dt)
            if bars_held >= max_hold:
                return SignalDecision(
                    strategy_id=self.strategy_id,
                    action=DecisionAction.EXIT,
                    direction=open_position.direction,
                    reason=f"H1 MTF Pullback max hold reached ({bars_held}/{max_hold} H1 bars)",
                    invalidation_rule="Time horizon exit",
                )
            new_sl = self.compute_strategy_sl(bars, open_position)
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Holding H1 pullback ({bars_held}/{max_hold} bars)",
                metadata={"update_stop_loss": new_sl} if new_sl is not None else {},
            )

        bar_hour = parse_utc(last_bar.time_utc).hour
        s_start = int(self.params["session_start_utc"])
        s_end = int(self.params["session_end_utc"])
        if not (s_start <= bar_hour <= s_end):
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Outside London/NY H1 entry window ({s_start:02d}-{s_end:02d} UTC, bar {bar_hour:02d}:00)",
            )

        d1_ok, d1_info = self._is_d1_uptrend(last_bar, higher_tf_bars)
        if not d1_ok:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"D1 macro trend filter inactive ({d1_info})",
            )

        closes = [b.close for b in bars]
        ema20 = compute_ema_series(closes, int(self.params["ema_fast"]))
        rsi_vals = compute_rsi_series(closes, int(self.params["rsi_period"]))
        prev_rsi = rsi_vals[-2]
        oversold = float(self.params["rsi_oversold"])

        if not (prev_rsi < oversold and last_bar.close > last_bar.open and last_bar.close > ema20[-1]):
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Awaiting dip reclaim (prev RSI={prev_rsi:.1f} vs <{oversold}, close={last_bar.close:.2f}, EMA20={ema20[-1]:.2f})",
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
            reason=f"H1 dip reclaim (prev RSI={prev_rsi:.1f} < {oversold}, close {last_bar.close:.{dig}f} > EMA20 {ema20[-1]:.{dig}f}) | {d1_info}",
            invalidation_rule=f"SL {stop_loss:.{dig}f} ({self.params['sl_atr_mult']}x ATR), Chandelier {self.params['trail_atr_mult']}x ATR, or {max_hold}h timeout",
            metadata={"prev_rsi": round(prev_rsi, 2), "ema20": round(ema20[-1], dig), "atr": round(atr_val, 4)},
        )

    def compute_strategy_sl(self, bars: list[BarData], open_position: PositionInfo) -> Optional[float]:
        if open_position.direction != "BUY" or len(bars) < 20:
            return None
        atr_val = compute_atr(bars, 14)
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
        if len(bars) < 25:
            return []
        ema20 = compute_ema_series([b.close for b in bars], int(self.params["ema_fast"]))[-1]
        return [{"label": "H1 EMA20 Reclaim", "price": round(ema20, 2), "color": "#10b981"}]
