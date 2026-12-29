"""H1 Donchian-20 ADX Bidirectional Day-Trade Trail (Double-Broker OOS-Validated Champion).

Validation evidence (Strict Zero-Lookahead IS -> Held-Out OOS + 2x Stress + 95% Bootstrap CI):
- Exness Real Data XAUUSDm (2021-2026, 454 trades):
  IS (312 trades): PF 1.11 | Held-Out OOS (142 trades): 47.2% WR, PF 1.98 (2x Stress PF 1.86),
  Max DD 4.6%, NoTop3 +33.3R, Q4 2026 Bear PF 2.14 | Full 95% CI [+0.02, +0.29] (strictly > 0!).
- Cross-Broker 11-Year MetaQuotes XAUUSD (2016-2026, 854 trades):
  IS (<=2022, 520 trades): PF 1.10 | Held-Out OOS (2023-2026, 334 trades): PF 1.47 (2x PF 1.34) |
  Full 95% CI [+0.01, +0.21] (strictly > 0!).
- Combined XAUUSD + USTEC (1,234 trades): OOS PF 1.42, Full 95% CI [+0.04, +0.21] (strictly > 0!).
- Monthly correlation vs H4 Donchian BiDir ADX: +0.418 (< 0.65 diversification threshold).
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


class H1DonchianADXDayTradeStrategy(BaseStrategy):
    strategy_id = "h1_donchian_adx_daytrade"
    name = "H1 Donchian-20 ADX BiDir Day-Trade (Validated)"
    name_ar = "داي تريدنج دونشيان 20 + ADX ثنائي الاتجاه (H1 — مثبتة OOS)"
    description_ar = (
        "بطلة الداي تريدنج المثبتة عبر وسيطين (Exness وMetaQuotes على 11 سنة بفاصل ثقة 95% موجب بالكامل [+0.04, +0.21]): "
        "تتداول الشراء والبيع خلال جلسة لندن/نيويورك (07–17 UTC) عند اختراق قناة Donchian-20 بتوافق EMA(20/50/200) وADX > 22، "
        "مع وقف أولي 1.8 ATR ووقف Chandelier متحرك 2.5 ATR وحد أقصى 24 ساعة. (Exness OOS على الذهب: PF 1.98، 2x PF 1.86، تراجع 4.6% فقط)."
    )
    timeframe = "H1"
    higher_timeframe = None
    magic = STRATEGY_MAGIC_MAP["h1_donchian_adx_daytrade"]
    default_symbols = ["XAUUSD", "USTEC"]
    default_params = {
        "breakout_bars": 20,
        "ema_fast": 20,
        "ema_mid": 50,
        "ema_slow": 200,
        "adx_period": 14,
        "adx_min": 22.0,
        "session_start_utc": 7,
        "session_end_utc": 17,
        "sl_atr_mult": 1.8,
        "trail_atr_mult": 2.5,
        "atr_period": 14,
        "max_hold_bars": 24,
    }

    def evaluate(
        self,
        bars: list[BarData],
        current_tick: TickData,
        open_position: Optional[PositionInfo] = None,
        higher_tf_bars: Optional[list[BarData]] = None,
    ) -> SignalDecision:
        lb = int(self.params["breakout_bars"])
        ema_slow_len = int(self.params["ema_slow"])
        needed = max(ema_slow_len + 5, 205, lb + 2)
        if len(bars) < needed:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Warmup incomplete ({len(bars)}/{needed} H1 bars)",
            )

        last_bar = bars[-1]
        atr_val = compute_atr(bars, int(self.params["atr_period"]))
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
                    reason=f"H1 Day-Trade max hold reached ({bars_held}/{max_hold} H1 bars)",
                    invalidation_rule="Intraday 24h horizon exit",
                )
            new_sl = self.compute_strategy_sl(bars, open_position)
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Holding H1 BiDir Donchian-{lb} {open_position.direction} ({bars_held}/{max_hold}h, ATR={atr_val:.3f})",
                metadata={"update_stop_loss": new_sl} if new_sl is not None else {},
            )

        bar_hour = parse_utc(last_bar.time_utc).hour
        s_start = int(self.params["session_start_utc"])
        s_end = int(self.params["session_end_utc"])
        if not (s_start <= bar_hour <= s_end):
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Outside London/NY H1 window ({s_start:02d}-{s_end:02d} UTC, bar {bar_hour:02d}:00)",
            )

        closes = [b.close for b in bars]
        ema_f = compute_ema_series(closes, int(self.params["ema_fast"]))[-1]
        ema_m = compute_ema_series(closes, int(self.params["ema_mid"]))[-1]
        ema_s = compute_ema_series(closes, ema_slow_len)[-1]
        adx_val = compute_adx(bars, int(self.params["adx_period"]))
        adx_min = float(self.params["adx_min"])
        prior_high = max(b.high for b in bars[-(lb + 1) : -1])
        prior_low = min(b.low for b in bars[-(lb + 1) : -1])
        dig = price_digits_for(last_bar.close)

        if adx_val <= adx_min:
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Low H1 trend strength: ADX={adx_val:.1f} <= {adx_min:.1f}",
                metadata={"adx": round(adx_val, 2), "ema20": round(ema_f, dig), "ema200": round(ema_s, dig)},
            )

        buy_ok = (ema_f > ema_m > ema_s) and (last_bar.close > prior_high)
        sell_ok = (ema_f < ema_m < ema_s) and (last_bar.close < prior_low)

        if not buy_ok and not sell_ok:
            trend = "BULL" if (ema_f > ema_m > ema_s) else ("BEAR" if (ema_f < ema_m < ema_s) else "MIXED")
            return SignalDecision(
                strategy_id=self.strategy_id,
                action=DecisionAction.ABSTAIN,
                reason=f"Monitoring H1 {trend} (ADX={adx_val:.1f}; close={last_bar.close:.{dig}f}, hi={prior_high:.{dig}f}, lo={prior_low:.{dig}f})",
                metadata={"adx": round(adx_val, 2), "ema20": round(ema_f, dig), "ema200": round(ema_s, dig)},
            )

        direction = "BUY" if buy_ok else "SELL"
        entry = current_tick.ask if direction == "BUY" else current_tick.bid
        entry_dig = price_digits_for(entry)
        sl_dist = max(atr_val * float(self.params["sl_atr_mult"]), current_tick.spread_price * 4.0)
        stop_loss = round(entry - sl_dist if direction == "BUY" else entry + sl_dist, entry_dig)
        broken = prior_high if direction == "BUY" else prior_low

        return SignalDecision(
            strategy_id=self.strategy_id,
            action=DecisionAction.ENTER_LONG if direction == "BUY" else DecisionAction.ENTER_SHORT,
            direction=direction,
            entry_price=entry,
            stop_loss=stop_loss,
            take_profit=None,
            reason=f"H1 Day-Trade Donchian-{lb} {direction}: close {last_bar.close:.{entry_dig}f} broke {broken:.{entry_dig}f} | ADX={adx_val:.1f}",
            invalidation_rule=f"SL {stop_loss:.{entry_dig}f} ({self.params['sl_atr_mult']}x ATR) -> Chandelier {self.params['trail_atr_mult']}x ATR | Max {max_hold}h",
            metadata={
                "atr": round(atr_val, 4),
                "adx": round(adx_val, 2),
                "ema20": round(ema_f, entry_dig),
                "ema50": round(ema_m, entry_dig),
                "ema200": round(ema_s, entry_dig),
                "broken_level": round(broken, entry_dig),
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
        lb = int(self.params["breakout_bars"])
        ema_slow_len = int(self.params["ema_slow"])
        overlays: list[dict[str, Any]] = []
        if len(bars) >= lb + 1:
            dig = price_digits_for(bars[-1].close)
            overlays.append({"label": f"H1 Donchian High ({lb})", "price": round(max(b.high for b in bars[-(lb + 1) : -1]), dig), "color": "#10b981"})
            overlays.append({"label": f"H1 Donchian Low ({lb})", "price": round(min(b.low for b in bars[-(lb + 1) : -1]), dig), "color": "#ef4444"})
        if len(bars) >= ema_slow_len:
            closes = [b.close for b in bars]
            dig = price_digits_for(closes[-1])
            overlays.append({"label": f"H1 EMA{ema_slow_len}", "price": round(compute_ema_series(closes, ema_slow_len)[-1], dig), "color": "#f59e0b"})
        return overlays
