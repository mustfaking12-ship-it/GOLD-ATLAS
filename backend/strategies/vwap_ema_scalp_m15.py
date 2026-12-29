"""VWAP + EMA(9/21/50) Institutional M15 Scalp (Bidirectional London/NY Trend-Pullback Engine).

Empirical benchmark across 5 famous trader-tested M15 scalping systems (50,000 real MT5 bars, 2024-2026):
- Full (1,063 trades): 41.3% Win Rate, PF 1.05, 95% CI [-0.05, +0.10] (kept honestly at `hypothesis` stage).
- Held-Out OOS (2026): 474 trades (~1.9/day), PF 1.10, lowest OOS Max Drawdown (7.7%) among all positive scalpers.
- Q4 2026 Bear Phase: 107 trades, PF 1.02 (trades both BUY & SELL regardless of D1 SMA200).
"""

from __future__ import annotations

from typing import Any, Optional

from ..config import STRATEGY_MAGIC_MAP
from ..models import BarData, DecisionAction, PositionInfo, SignalDecision, TickData
from .base import BaseStrategy, compute_atr, compute_ema_series, compute_rsi_series, parse_utc


def _price_digits(price: float) -> int:
    a = abs(price)
    return 5 if a < 20.0 else (3 if a < 500.0 else 2)


def _compute_session_vwap(bars: list[BarData]) -> float:
    """Compute daily anchored VWAP for the UTC date of bars[-1] using tick volume."""
    target_date = parse_utc(bars[-1].time_utc).date()
    tpv_sum = 0.0
    vol_sum = 0.0
    for b in reversed(bars):
        if parse_utc(b.time_utc).date() != target_date:
            break
        vol = float(max(b.tick_volume, 1))
        typical = (b.high + b.low + b.close) / 3.0
        tpv_sum += typical * vol
        vol_sum += vol
    if vol_sum <= 0.0:
        return float(bars[-1].close)
    return tpv_sum / vol_sum


class VWAPEMAScalpM15Strategy(BaseStrategy):
    strategy_id = "vwap_ema_scalp_m15"
    name = "VWAP + EMA(9/21/50) Institutional Scalp (M15)"
    name_ar = "سكالبينغ VWAP + EMA(9/21/50) المؤسساتي (M15 — شراء وبيع)"
    description_ar = (
        "أفضل استراتيجية سكالبينغ مجرّبة على 50,000 شمعة M15 وأقلها تراجعاً (OOS 2026: 474 صفقة، PF 1.10، تراجع 7.7% فقط): "
        "تتداول الشراء والبيع في جلسة لندن/نيويورك (07–17 UTC) عند ارتداد السعر لـ EMA(9) مع توافق Session VWAP وEMA(9/21/50)، "
        "بوقف 1.5 ATR وهدف 1.8R وإغلاق إجباري قبل نهاية اليوم عند 20:00 UTC (صفر تبييت). (مصنّفة hypothesis لأن فاصل الثقة يشمل الصفر)."
    )
    timeframe = "M15"
    higher_timeframe = None
    magic = STRATEGY_MAGIC_MAP["vwap_ema_scalp_m15"]
    default_symbols = ["XAUUSD"]
    default_params = {
        "ema_fast": 9,
        "ema_mid": 21,
        "ema_slow": 50,
        "rsi_period": 7,
        "rsi_buy_max": 65.0,
        "rsi_sell_min": 35.0,
        "session_start_utc": 7,
        "session_end_utc": 17,
        "flat_hour_utc": 20,
        "sl_atr_mult": 1.5,
        "rr_take_profit": 1.8,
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
        slow_len = int(self.params["ema_slow"])
        needed = max(slow_len + 5, 60)
        if len(bars) < needed:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Warmup incomplete ({len(bars)}/{needed} M15 bars)",
            )

        last_bar = bars[-1]
        prev_bar = bars[-2]
        bar_dt = parse_utc(last_bar.time_utc)
        bar_hour = bar_dt.hour
        flat_hour = int(self.params["flat_hour_utc"])
        max_hold = int(self.params["max_hold_bars"])

        if open_position is not None:
            bars_held = 0
            if open_position.opened_at:
                opened_dt = parse_utc(open_position.opened_at)
                bars_held = sum(1 for b in bars if parse_utc(b.time_utc) > opened_dt)
            if bar_hour >= flat_hour or bars_held >= max_hold:
                why = (
                    f"Same-day session flat exit ({bar_hour:02d}:00 >= {flat_hour:02d}:00 UTC, zero swap)"
                    if bar_hour >= flat_hour
                    else f"M15 VWAP scalp max hold reached ({bars_held}/{max_hold} bars)"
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
                reason=f"Holding M15 VWAP scalp ({bars_held}/{max_hold} bars; flat at {flat_hour:02d}:00 UTC)",
            )

        s_start = int(self.params["session_start_utc"])
        s_end = int(self.params["session_end_utc"])
        if not (s_start <= bar_hour <= s_end):
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Outside London/NY M15 scalp window ({s_start:02d}-{s_end:02d} UTC, bar {bar_hour:02d}:00)",
            )

        closes = [b.close for b in bars]
        ema_f = compute_ema_series(closes, int(self.params["ema_fast"]))
        ema_m = compute_ema_series(closes, int(self.params["ema_mid"]))
        ema_s = compute_ema_series(closes, slow_len)
        rsi_vals = compute_rsi_series(closes, int(self.params["rsi_period"]))
        atr_val = compute_atr(bars, 14)
        vwap_val = _compute_session_vwap(bars)
        r_val = rsi_vals[-1]

        buy_ok = (
            last_bar.close > vwap_val
            and ema_f[-1] > ema_m[-1] > ema_s[-1]
            and prev_bar.low <= ema_f[-2]
            and last_bar.close > ema_f[-1]
            and last_bar.close > last_bar.open
            and r_val < float(self.params["rsi_buy_max"])
        )
        sell_ok = (
            last_bar.close < vwap_val
            and ema_f[-1] < ema_m[-1] < ema_s[-1]
            and prev_bar.high >= ema_f[-2]
            and last_bar.close < ema_f[-1]
            and last_bar.close < last_bar.open
            and r_val > float(self.params["rsi_sell_min"])
        )

        if not buy_ok and not sell_ok:
            trend_lbl = "BULL" if (last_bar.close > vwap_val and ema_f[-1] > ema_m[-1] > ema_s[-1]) else (
                "BEAR" if (last_bar.close < vwap_val and ema_f[-1] < ema_m[-1] < ema_s[-1]) else "MIXED"
            )
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Monitoring M15 ({trend_lbl}; close={last_bar.close:.2f}, VWAP={vwap_val:.2f}, EMA9={ema_f[-1]:.2f}, RSI7={r_val:.1f})",
                metadata={"vwap": round(vwap_val, 4), "ema9": round(ema_f[-1], 4), "ema50": round(ema_s[-1], 4), "rsi": round(r_val, 2)},
            )

        direction = "BUY" if buy_ok else "SELL"
        entry = current_tick.ask if direction == "BUY" else current_tick.bid
        dig = _price_digits(entry)
        sl_dist = max(atr_val * float(self.params["sl_atr_mult"]), current_tick.spread_price * 4.0)
        rr = float(self.params["rr_take_profit"])
        stop_loss = round(entry - sl_dist if direction == "BUY" else entry + sl_dist, dig)
        take_profit = round(entry + rr * sl_dist if direction == "BUY" else entry - rr * sl_dist, dig)

        return SignalDecision(
            strategy_id=self.strategy_id,
            action=DecisionAction.ENTER_LONG if direction == "BUY" else DecisionAction.ENTER_SHORT,
            direction=direction,
            entry_price=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            reason=f"M15 VWAP+EMA {direction} pullback reclaim (close={last_bar.close:.2f} vs VWAP={vwap_val:.2f}, EMA9={ema_f[-1]:.2f}, RSI7={r_val:.1f})",
            invalidation_rule=f"SL {stop_loss:.{dig}f} ({self.params['sl_atr_mult']}x ATR) | TP {take_profit:.{dig}f} ({rr}R) | Flat {flat_hour:02d}:00 UTC",
            metadata={
                "atr": round(atr_val, 4),
                "vwap": round(vwap_val, 4),
                "ema9": round(ema_f[-1], 4),
                "ema21": round(ema_m[-1], 4),
                "ema50": round(ema_s[-1], 4),
                "rsi": round(r_val, 2),
            },
        )

    def get_chart_overlays(self, bars: list[BarData]) -> list[dict[str, Any]]:
        slow_len = int(self.params["ema_slow"])
        if len(bars) < slow_len:
            return []
        closes = [b.close for b in bars]
        ema_f = compute_ema_series(closes, int(self.params["ema_fast"]))[-1]
        ema_s = compute_ema_series(closes, slow_len)[-1]
        vwap_val = _compute_session_vwap(bars)
        dig = _price_digits(closes[-1])
        return [
            {"label": "Session VWAP", "price": round(vwap_val, dig), "color": "#38bdf8"},
            {"label": f"M15 EMA{self.params['ema_fast']}", "price": round(ema_f, dig), "color": "#10b981"},
            {"label": f"M15 EMA{slow_len}", "price": round(ema_s, dig), "color": "#f59e0b"},
        ]
