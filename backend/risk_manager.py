"""Pre-trade risk gate, dynamic lot sizing, drawdown guard, and Kill Switch state."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from .models import AccountSnapshot, BotMode, PositionInfo, RiskConfig, SignalDecision, SymbolSpec, TickData


def _parse_utc(iso_str: str) -> Optional[datetime]:
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


@dataclass
class RiskEvaluation:
    approved: bool
    volume: float = 0.0
    reason: str = "OK"


class RiskManager:
    def __init__(self, config: RiskConfig):
        self.config = config
        self.kill_switch_active: bool = False
        self.kill_switch_reason: str = ""
        self.peak_equity: float = 0.0
        self.daily_start_equity: float = 0.0
        self.daily_date_utc: str = ""
        self.monthly_start_equity: float = 0.0
        self.monthly_key_utc: str = ""
        self.watermark_account_key: str = ""

    def update_config(self, config: RiskConfig) -> None:
        self.config = config

    def trigger_kill_switch(self, reason: str) -> None:
        self.kill_switch_active = True
        self.kill_switch_reason = reason

    def reset_kill_switch(self, current_equity: Optional[float] = None, now_utc: Optional[datetime] = None) -> None:
        """Reset Kill Switch and re-anchor breached DD watermarks to current_equity so LIVE does not immediately re-trip."""
        self.kill_switch_active = False
        self.kill_switch_reason = ""
        if current_equity is not None and current_equity > 0:
            now = now_utc or datetime.now(timezone.utc)
            today = now.strftime("%Y-%m-%d")
            month_key = now.strftime("%Y-%m")
            daily_dd, total_dd = self.compute_drawdowns(current_equity)
            monthly_dd = self.compute_monthly_drawdown(current_equity)
            # Re-anchor daily start equity so user can resume after acknowledging a daily stop
            if daily_dd >= min(self.config.max_daily_loss_pct, self.config.floating_daily_flatten_pct) or self.daily_start_equity <= 0:
                self.daily_start_equity = float(current_equity)
                self.daily_date_utc = today
            if monthly_dd >= self.config.max_monthly_loss_pct or self.monthly_start_equity <= 0:
                self.monthly_start_equity = float(current_equity)
                self.monthly_key_utc = month_key
            if total_dd >= min(self.config.max_total_drawdown_pct, self.config.floating_total_dd_flatten_pct) or self.peak_equity <= 0:
                self.peak_equity = float(current_equity)

    def export_watermarks(self) -> dict[str, object]:
        return {
            "account_key": self.watermark_account_key,
            "peak_equity": round(self.peak_equity, 2),
            "daily_start_equity": round(self.daily_start_equity, 2),
            "daily_date_utc": self.daily_date_utc,
            "monthly_start_equity": round(self.monthly_start_equity, 2),
            "monthly_key_utc": self.monthly_key_utc,
        }

    def load_watermarks(self, data: Optional[dict]) -> None:
        if not isinstance(data, dict):
            return
        self.watermark_account_key = str(data.get("account_key") or "")
        self.peak_equity = float(data.get("peak_equity") or 0.0)
        self.daily_start_equity = float(data.get("daily_start_equity") or 0.0)
        self.daily_date_utc = str(data.get("daily_date_utc") or "")
        self.monthly_start_equity = float(data.get("monthly_start_equity") or 0.0)
        self.monthly_key_utc = str(data.get("monthly_key_utc") or "")

    def update_equity_watermarks(
        self,
        equity: float,
        now_utc: Optional[datetime] = None,
        account_key: Optional[str] = None,
    ) -> bool:
        """Update equity watermarks; resets cleanly if switching broker/account so PAPER and LIVE never collide. Returns True if changed."""
        if equity <= 0:
            return False
        now = now_utc or datetime.now(timezone.utc)
        today = now.strftime("%Y-%m-%d")
        month_key = now.strftime("%Y-%m")
        changed = False

        if account_key and self.watermark_account_key and account_key != self.watermark_account_key:
            self.watermark_account_key = account_key
            self.peak_equity = float(equity)
            self.daily_start_equity = float(equity)
            self.daily_date_utc = today
            self.monthly_start_equity = float(equity)
            self.monthly_key_utc = month_key
            return True

        if account_key and not self.watermark_account_key:
            self.watermark_account_key = account_key
            changed = True
        if self.peak_equity <= 0 or equity > self.peak_equity:
            self.peak_equity = float(equity)
            changed = True
        if self.daily_date_utc != today or self.daily_start_equity <= 0:
            self.daily_date_utc = today
            self.daily_start_equity = float(equity)
            changed = True
        if self.monthly_key_utc != month_key or self.monthly_start_equity <= 0:
            self.monthly_key_utc = month_key
            self.monthly_start_equity = float(equity)
            changed = True
        return changed

    def compute_drawdowns(self, current_equity: float) -> tuple[float, float]:
        if current_equity <= 0:
            return 0.0, 0.0
        daily_dd = 0.0
        if self.daily_start_equity > 0:
            daily_dd = max(0.0, (self.daily_start_equity - current_equity) / self.daily_start_equity * 100.0)
        total_dd = 0.0
        if self.peak_equity > 0:
            total_dd = max(0.0, (self.peak_equity - current_equity) / self.peak_equity * 100.0)
        return round(daily_dd, 3), round(total_dd, 3)

    def compute_monthly_drawdown(self, current_equity: float) -> float:
        if current_equity <= 0 or self.monthly_start_equity <= 0:
            return 0.0
        dd = max(0.0, (self.monthly_start_equity - current_equity) / self.monthly_start_equity * 100.0)
        return round(dd, 3)

    def get_effective_risk_pct(self, current_equity: float) -> tuple[float, bool]:
        """Return (effective_risk_per_trade_pct, is_throttled) applying automatic DD throttling."""
        base_risk = float(self.config.risk_per_trade_pct)
        if not self.config.enable_dd_throttling or current_equity <= 0:
            return base_risk, False
        _, total_dd = self.compute_drawdowns(current_equity)
        if total_dd >= self.config.dd_throttle_threshold_pct:
            throttled = round(max(0.05, base_risk * self.config.dd_throttle_multiplier), 4)
            return throttled, True
        return base_risk, False

    def estimate_trade_risk_usd(
        self,
        entry_price: float,
        stop_loss: Optional[float],
        volume: float,
        spec: SymbolSpec,
    ) -> float:
        """Exact dollar loss if Stop Loss is hit at the given lot size."""
        if stop_loss is None or volume <= 0:
            return 0.0
        sl_distance = abs(entry_price - stop_loss)
        if sl_distance <= 0:
            return 0.0
        ticks_at_risk = sl_distance / max(spec.trade_tick_size, spec.point, 1e-9)
        loss_per_lot = ticks_at_risk * max(spec.trade_tick_value, 1e-9)
        return round(loss_per_lot * float(volume), 2)

    def check_floating_equity_guard(
        self,
        current_equity: float,
        now_utc: Optional[datetime] = None,
        account_key: Optional[str] = None,
    ) -> tuple[bool, str]:
        """Real-time floating equity guard: triggers emergency flatten BEFORE catastrophic loss."""
        if not self.config.enable_floating_equity_guard or current_equity <= 0 or self.kill_switch_active:
            return False, ""
        self.update_equity_watermarks(current_equity, now_utc, account_key=account_key)
        daily_dd, total_dd = self.compute_drawdowns(current_equity)
        monthly_dd = self.compute_monthly_drawdown(current_equity)
        if daily_dd >= self.config.floating_daily_flatten_pct:
            return (
                True,
                f"Floating-Equity Daily Shield triggered ({daily_dd:.2f}% >= {self.config.floating_daily_flatten_pct:.2f}% — emergency flatten)",
            )
        if monthly_dd >= self.config.max_monthly_loss_pct:
            return (
                True,
                f"Floating-Equity Monthly Shield triggered ({monthly_dd:.2f}% >= {self.config.max_monthly_loss_pct:.2f}% — emergency flatten)",
            )
        if total_dd >= self.config.floating_total_dd_flatten_pct:
            return (
                True,
                f"Floating-Equity Total DD Shield triggered ({total_dd:.2f}% >= {self.config.floating_total_dd_flatten_pct:.2f}% — emergency flatten)",
            )
        return False, ""

    def calculate_lot_size(
        self,
        equity: float,
        entry_price: float,
        stop_loss: Optional[float],
        spec: SymbolSpec,
        risk_pct_override: Optional[float] = None,
    ) -> float:
        if self.config.fixed_lot_override is not None:
            raw_lot = float(self.config.fixed_lot_override)
        elif stop_loss is None or abs(entry_price - stop_loss) <= spec.point:
            raw_lot = spec.volume_min
        else:
            eff_risk_pct = (
                float(risk_pct_override)
                if risk_pct_override is not None
                else self.get_effective_risk_pct(equity)[0]
            )
            risk_amount = equity * (eff_risk_pct / 100.0)
            sl_distance = abs(entry_price - stop_loss)
            ticks_at_risk = sl_distance / max(spec.trade_tick_size, spec.point, 1e-6)
            loss_per_lot = ticks_at_risk * max(spec.trade_tick_value, 1e-6)
            raw_lot = risk_amount / loss_per_lot if loss_per_lot > 0 else spec.volume_min

        step = max(spec.volume_step, 0.01)
        floored = math.floor(raw_lot / step) * step
        clamped = max(spec.volume_min, min(spec.volume_max, floored))
        return round(clamped, 2)

    def evaluate_entry(
        self,
        decision: SignalDecision,
        mode: BotMode,
        account: AccountSnapshot,
        tick: TickData,
        spec: SymbolSpec,
        open_positions: list[PositionInfo],
        now_utc: Optional[datetime] = None,
        news_blackout_event: Optional[dict] = None,
        required_margin_fn=None,
    ) -> RiskEvaluation:
        now = now_utc or datetime.now(timezone.utc)

        if self.kill_switch_active:
            return RiskEvaluation(False, 0.0, f"Kill switch active: {self.kill_switch_reason}")

        if mode == BotMode.STOPPED:
            return RiskEvaluation(False, 0.0, "Bot is STOPPED")

        if not spec.tradeable:
            return RiskEvaluation(
                False,
                0.0,
                f"Symbol {spec.name} is TRADE_DISABLED on connected broker (trade_mode={spec.trade_mode})",
            )

        # Stale quote protection (detects market closed / frozen feed)
        tick_dt = _parse_utc(tick.timestamp_utc)
        if tick_dt is not None:
            quote_age = (now - tick_dt).total_seconds()
            if quote_age > self.config.max_quote_age_seconds:
                return RiskEvaluation(
                    False,
                    0.0,
                    f"Stale quote rejected ({int(quote_age)}s old > {self.config.max_quote_age_seconds}s limit)",
                )

        # High-impact macro news blackout gate
        if self.config.enable_news_filter and news_blackout_event is not None:
            return RiskEvaluation(
                False,
                0.0,
                f"News blackout active: {news_blackout_event.get('title', 'High-impact USD event')}",
            )

        if mode == BotMode.LIVE:
            if not account.connected:
                return RiskEvaluation(False, 0.0, "MT5 account disconnected")
            if account.trade_mode == "REAL" and not self.config.allow_live_on_real_account:
                return RiskEvaluation(
                    False,
                    0.0,
                    "Safety lock: LIVE trading on REAL account is blocked until explicitly enabled in Risk Settings",
                )
            if not account.trade_allowed:
                return RiskEvaluation(False, 0.0, "AutoTrading is disabled in MetaTrader 5 terminal")
            if account.equity <= 0:
                return RiskEvaluation(False, 0.0, "Invalid LIVE account equity (<= 0); order blocked for safety")

        equity = account.equity if account.equity > 0 else 10000.0
        acc_key = f"LIVE:{account.login}" if (mode == BotMode.LIVE and account.login) else ("PAPER" if mode == BotMode.PAPER else None)
        self.update_equity_watermarks(equity, now, account_key=acc_key)
        daily_dd, total_dd = self.compute_drawdowns(equity)
        monthly_dd = self.compute_monthly_drawdown(equity)

        if daily_dd >= self.config.max_daily_loss_pct:
            self.trigger_kill_switch(f"Daily loss limit reached ({daily_dd:.2f}% >= {self.config.max_daily_loss_pct:.2f}%)")
            return RiskEvaluation(False, 0.0, self.kill_switch_reason)

        if monthly_dd >= self.config.max_monthly_loss_pct:
            self.trigger_kill_switch(
                f"Monthly loss limit reached ({monthly_dd:.2f}% >= {self.config.max_monthly_loss_pct:.2f}%)"
            )
            return RiskEvaluation(False, 0.0, self.kill_switch_reason)

        if total_dd >= self.config.max_total_drawdown_pct:
            self.trigger_kill_switch(f"Max drawdown limit reached ({total_dd:.2f}% >= {self.config.max_total_drawdown_pct:.2f}%)")
            return RiskEvaluation(False, 0.0, self.kill_switch_reason)

        bar_atr = decision.metadata.get("atr")
        if bar_atr is not None and float(bar_atr) > 0:
            spread_atr_pct = (tick.spread_price / float(bar_atr)) * 100.0
            if spread_atr_pct > self.config.max_spread_atr_pct:
                return RiskEvaluation(
                    False,
                    0.0,
                    f"Spread/ATR too wide ({spread_atr_pct:.1f}% > {self.config.max_spread_atr_pct:.1f}%)",
                )
        # Normalize 3-digit Gold/Metals (e.g. Exness XAUUSDm with point=0.001) to 2-digit standard points
        canon_upper = (spec.canonical_name or spec.name or "").upper()
        is_3digit_gold = canon_upper.startswith("XAU") and spec.digits >= 3 and spec.point <= 0.001
        eff_spread_points = tick.spread_points / 10.0 if is_3digit_gold else tick.spread_points
        if eff_spread_points > self.config.max_spread_points:
            return RiskEvaluation(
                False,
                0.0,
                f"Spread too wide ({eff_spread_points:.1f} pts > {self.config.max_spread_points:.1f} pts)",
            )

        if self.config.enable_session_filter:
            hour = now.hour
            start_h, end_h = self.config.session_start_utc, self.config.session_end_utc
            in_session = (start_h <= hour < end_h) if start_h <= end_h else (hour >= start_h or hour < end_h)
            if not in_session:
                return RiskEvaluation(
                    False,
                    0.0,
                    f"Outside allowed UTC session ({start_h:02d}:00 - {end_h:02d}:00 UTC, now {hour:02d}:00)",
                )

        if len(open_positions) >= self.config.max_open_positions:
            return RiskEvaluation(
                False,
                0.0,
                f"Max open positions reached ({len(open_positions)}/{self.config.max_open_positions})",
            )

        sym_keys = {s.upper() for s in (spec.name, spec.canonical_name) if s}
        # Hard per-strategy single-position guard: NO strategy may ever stack 2 open trades on the same symbol!
        dup_strat_pos = [
            p for p in open_positions
            if p.strategy_id == decision.strategy_id and p.symbol.upper() in sym_keys
        ]
        if dup_strat_pos:
            return RiskEvaluation(
                False,
                0.0,
                f"Duplicate position blocked: {decision.strategy_id} already has an open trade on {spec.canonical_name or spec.name}",
            )

        same_sym_count = sum(1 for p in open_positions if p.symbol.upper() in sym_keys)
        if same_sym_count >= self.config.max_positions_per_symbol:
            return RiskEvaluation(
                False,
                0.0,
                f"Max positions for {spec.canonical_name or spec.name} reached ({same_sym_count}/{self.config.max_positions_per_symbol})",
            )

        if self.config.prevent_strategy_overlap and len(open_positions) > 0:
            existing = ", ".join({f"{p.strategy_id or p.magic}@{p.symbol}" for p in open_positions})
            return RiskEvaluation(
                False,
                0.0,
                f"Global overlap guard blocked entry (active exposure: {existing})",
            )

        entry_price = tick.ask if decision.direction == "BUY" else tick.bid
        eff_risk_pct, throttled = self.get_effective_risk_pct(equity)
        volume = self.calculate_lot_size(
            equity, entry_price, decision.stop_loss, spec, risk_pct_override=eff_risk_pct
        )
        if volume < spec.volume_min:
            return RiskEvaluation(False, 0.0, f"Calculated volume {volume} below minimum {spec.volume_min}")

        # Min-Lot Actual Risk Cap: protect small accounts from oversized broker volume_min (e.g. XAGUSD 50oz or 1.0 Index CFD)
        if (
            self.config.enable_min_lot_risk_cap
            and self.config.fixed_lot_override is None
            and decision.stop_loss is not None
        ):
            actual_risk_usd = self.estimate_trade_risk_usd(entry_price, decision.stop_loss, volume, spec)
            target_risk_usd = equity * (eff_risk_pct / 100.0)
            cap_usd = target_risk_usd * self.config.max_actual_risk_multiplier
            if target_risk_usd > 0 and actual_risk_usd > cap_usd:
                return RiskEvaluation(
                    False,
                    0.0,
                    f"Min-lot risk cap blocked {spec.canonical_name or spec.name}: {volume:.2f} lot risks ${actual_risk_usd:.2f} > {self.config.max_actual_risk_multiplier:.1f}x cap (${cap_usd:.2f})",
                )

        # Free margin protection for LIVE orders
        if mode == BotMode.LIVE and self.config.enable_free_margin_check and required_margin_fn is not None:
            req_margin = required_margin_fn(spec.canonical_name or spec.name, decision.direction, volume, entry_price)
            if req_margin is not None and req_margin > 0:
                buffer_ratio = 1.0 + (self.config.min_free_margin_buffer_pct / 100.0)
                needed_free = req_margin * buffer_ratio
                if account.margin_free < needed_free:
                    return RiskEvaluation(
                        False,
                        0.0,
                        f"Insufficient free margin (${account.margin_free:.2f} < ${needed_free:.2f} required for {volume:.2f} lot)",
                    )

        reason = f"Approved (DD-throttled {eff_risk_pct:.2f}%)" if throttled else "Approved"
        return RiskEvaluation(True, volume, reason)

    def compute_managed_sl(
        self,
        pos: PositionInfo,
        tick: TickData,
        spec: SymbolSpec,
        initial_sl: Optional[float] = None,
    ) -> tuple[Optional[float], str]:
        """Compute tightened Stop Loss from Breakeven & Trailing Stop rules (never loosens SL)."""
        if not (self.config.enable_breakeven or self.config.enable_trailing_stop):
            return None, ""

        is_buy = pos.direction == "BUY"
        cur_price = tick.bid if is_buy else tick.ask
        favorable_move = (cur_price - pos.entry_price) if is_buy else (pos.entry_price - cur_price)
        if favorable_move <= 0:
            return None, ""

        min_stop_dist = max(spec.stops_level * spec.point, spec.point * 10)
        candidate_sl: Optional[float] = None
        reason = ""

        # 1. Breakeven rule
        if self.config.enable_breakeven:
            ref_sl = initial_sl if initial_sl is not None else pos.stop_loss
            if ref_sl is not None:
                initial_risk = abs(pos.entry_price - ref_sl)
                if initial_risk > spec.point and favorable_move >= initial_risk * self.config.breakeven_trigger_rr:
                    be_sl = (
                        pos.entry_price + self.config.breakeven_offset_usd
                        if is_buy
                        else pos.entry_price - self.config.breakeven_offset_usd
                    )
                    candidate_sl = round(be_sl, spec.digits)
                    reason = f"Breakeven triggered (+${favorable_move:.2f})"

        # 2. Trailing Stop rule
        if self.config.enable_trailing_stop and favorable_move >= self.config.trailing_start_usd:
            trail_sl = round(
                cur_price - self.config.trailing_distance_usd
                if is_buy
                else cur_price + self.config.trailing_distance_usd,
                spec.digits,
            )
            if candidate_sl is None or (is_buy and trail_sl > candidate_sl) or ((not is_buy) and trail_sl < candidate_sl):
                candidate_sl = trail_sl
                reason = f"Trailing Stop updated (dist ${self.config.trailing_distance_usd:.2f})"

        if candidate_sl is None:
            return None, ""

        # Ensure broker minimum stops distance from current price
        if is_buy and candidate_sl >= cur_price - min_stop_dist:
            return None, ""
        if (not is_buy) and candidate_sl <= cur_price + min_stop_dist:
            return None, ""

        # Strictly tighten only (never widen or no-op), scaled to broker point size (Forex-safe)
        step_tol = max(spec.point * 5, 1e-6)
        if pos.stop_loss is not None:
            if is_buy and candidate_sl <= pos.stop_loss + step_tol:
                return None, ""
            if (not is_buy) and candidate_sl >= pos.stop_loss - step_tol:
                return None, ""

        return candidate_sl, reason
