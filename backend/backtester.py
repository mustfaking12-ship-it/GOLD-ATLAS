"""Zero-lookahead backtesting engine with MT5 history, spread/commission, OOS split, and 95% Bootstrap CI."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from .database import Database
from .models import BacktestRequest, BarData, DecisionAction, PositionInfo, SymbolSpec, TickData, utc_now_iso
from .mt5_bridge import BaseMT5Bridge, calc_pnl_usd
from .strategies.registry import StrategyRegistry


def compute_monthly_breakdown(
    trades: list[dict[str, Any]], initial_balance: float
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not trades:
        return [], {
            "months_active": 0,
            "pos_months": 0,
            "monthly_win_rate_pct": 0.0,
            "avg_month_pct": 0.0,
            "median_month_pct": 0.0,
            "best_month_pct": 0.0,
            "worst_month_pct": 0.0,
            "max_red_streak": 0,
        }
    ordered = sorted(trades, key=lambda t: t.get("closed_at") or t.get("opened_at") or "")
    by_month: dict[str, dict[str, Any]] = {}
    eq = float(initial_balance)
    month_start_eq: dict[str, float] = {}

    for t in ordered:
        ts = str(t.get("closed_at") or t.get("opened_at") or "")
        m = ts[:7]
        if m not in by_month:
            by_month[m] = {"month": m, "trades": 0, "wins": 0, "pnl_usd": 0.0}
            month_start_eq[m] = max(eq, 1.0)
        pnl = float(t["pnl_usd"])
        by_month[m]["trades"] += 1
        if pnl > 0:
            by_month[m]["wins"] += 1
        by_month[m]["pnl_usd"] = round(by_month[m]["pnl_usd"] + pnl, 2)
        eq += pnl

    rows = []
    rets = []
    streak = max_streak = 0
    for m in sorted(by_month.keys()):
        row = by_month[m]
        ret_pct = round(row["pnl_usd"] / month_start_eq[m] * 100.0, 2)
        row["return_pct"] = ret_pct
        rows.append(row)
        rets.append(ret_pct)
        if ret_pct < 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0

    rets_sorted = sorted(rets)
    mid = len(rets_sorted) // 2
    med = rets_sorted[mid] if len(rets_sorted) % 2 == 1 else (rets_sorted[mid - 1] + rets_sorted[mid]) / 2.0
    pos = sum(1 for r in rets if r > 0)
    summary = {
        "months_active": len(rets),
        "pos_months": pos,
        "monthly_win_rate_pct": round(pos / max(1, len(rets)) * 100.0, 1),
        "avg_month_pct": round(sum(rets) / len(rets), 2),
        "median_month_pct": round(med, 2),
        "best_month_pct": round(max(rets), 2),
        "worst_month_pct": round(min(rets), 2),
        "max_red_streak": max_streak,
    }
    return rows, summary


def _bootstrap_ci(values: list[float], n_draws: int = 2000, seed: int = 20261210) -> tuple[float, float, bool]:
    if len(values) < 2:
        v = values[0] if values else 0.0
        return round(v, 2), round(v, 2), True
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_draws):
        sample_sum = sum(values[rng.randrange(n)] for _ in range(n))
        means.append(sample_sum / n)
    means.sort()
    low = means[int(0.025 * (n_draws - 1))]
    high = means[int(0.975 * (n_draws - 1))]
    includes_zero = low <= 0.0 <= high
    return round(low, 2), round(high, 2), includes_zero


def _summarize_trades(trades: list[dict[str, Any]], initial_balance: float) -> dict[str, Any]:
    total = len(trades)
    if total == 0:
        return {
            "total_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0,
            "win_rate_pct": 0.0,
            "net_pnl_usd": 0.0,
            "return_pct": 0.0,
            "gross_profit_usd": 0.0,
            "gross_loss_usd": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_usd": 0.0,
            "max_drawdown_pct": 0.0,
            "avg_trade_usd": 0.0,
            "sharpe_approx": 0.0,
            "ci_95_low_usd": 0.0,
            "ci_95_high_usd": 0.0,
            "ci_includes_zero": True,
        }

    pnls = [float(t["pnl_usd"]) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    net_pnl = sum(pnls)
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    pf = round(gross_profit / gross_loss, 3) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    equity = initial_balance
    peak = initial_balance
    max_dd = 0.0
    max_dd_pct = 0.0
    for p in pnls:
        equity += p
        if equity > peak:
            peak = equity
        dd = peak - equity
        dd_pct = (dd / peak * 100.0) if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

    mean_p = net_pnl / total
    variance = sum((p - mean_p) ** 2 for p in pnls) / max(1, total - 1)
    std_p = math.sqrt(variance) if variance > 0 else 0.0
    sharpe = round((mean_p / std_p) * math.sqrt(total), 2) if std_p > 0 else 0.0
    ci_low, ci_high, ci_zero = _bootstrap_ci(pnls)

    return {
        "total_trades": total,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate_pct": round(len(wins) / total * 100.0, 2),
        "net_pnl_usd": round(net_pnl, 2),
        "return_pct": round(net_pnl / initial_balance * 100.0, 2),
        "gross_profit_usd": round(gross_profit, 2),
        "gross_loss_usd": round(-gross_loss, 2),
        "profit_factor": pf,
        "max_drawdown_usd": round(max_dd, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "avg_trade_usd": round(mean_p, 2),
        "sharpe_approx": sharpe,
        "ci_95_low_usd": ci_low,
        "ci_95_high_usd": ci_high,
        "ci_includes_zero": ci_zero,
    }


class Backtester:
    def __init__(self, bridge: BaseMT5Bridge, registry: StrategyRegistry, db: Database):
        self.bridge = bridge
        self.registry = registry
        self.db = db

    def run(self, req: BacktestRequest, bars_override: Optional[list[BarData]] = None) -> dict[str, Any]:
        strategy = self.registry.instantiate_for_backtest(req.strategy_id, req.params)
        timeframe = (req.timeframe or strategy.timeframe).upper()
        spec = self.bridge.get_symbol_spec(req.symbol)

        end_utc = datetime.now(timezone.utc)
        start_utc = end_utc - timedelta(days=req.days_back)

        bars = bars_override if bars_override is not None else self.bridge.get_bars_range(
            timeframe=timeframe,
            start_utc=start_utc,
            end_utc=end_utc,
            symbol=req.symbol,
        )
        if len(bars) < 30:
            raise ValueError(
                f"Not enough historical bars returned from MT5 for {req.symbol} {timeframe} "
                f"({len(bars)} bars). Make sure the chart history is loaded in MT5."
            )

        higher_bars: list[BarData] = []
        higher_dates: list[Any] = []
        if strategy.higher_timeframe:
            htf_start = start_utc - timedelta(days=360)
            higher_bars = self.bridge.get_bars_range(
                timeframe=strategy.higher_timeframe,
                start_utc=htf_start,
                end_utc=end_utc,
                symbol=req.symbol,
            )
            higher_dates = [datetime.fromisoformat(b.time_utc.replace("Z", "+00:00")).date() for b in higher_bars]

        balance = float(req.initial_balance)
        equity_curve: list[dict[str, Any]] = [{"time": bars[0].time_utc, "equity": round(balance, 2)}]
        trades: list[dict[str, Any]] = []
        open_pos: Optional[PositionInfo] = None
        ticket_seq = 1
        htf_ptr = 0

        def calc_costs(entry_px: float, volume: float, opened_iso: str, closed_iso: str) -> tuple[float, float]:
            d0 = datetime.fromisoformat(opened_iso.replace("Z", "+00:00")).date()
            d1 = datetime.fromisoformat(closed_iso.replace("Z", "+00:00")).date()
            nights = max(0, (d1 - d0).days)
            if spec.name.upper().startswith("XAU"):
                oz_qty = volume * spec.contract_size
                return 2.0 * req.commission_per_oz * oz_qty, nights * req.swap_per_oz_night * oz_qty
            tick_size = max(spec.trade_tick_size, spec.point, 1e-9)
            notional = entry_px * (spec.trade_tick_value / tick_size) * volume
            comm_usd = 2.0 * 0.000035 * notional
            swap_usd = nights * 0.00009 * notional
            return comm_usd, swap_usd

        def slip_price(base_spread_px: float) -> float:
            if spec.name.upper().startswith("XAU"):
                return req.slippage_per_oz
            return max(spec.point, base_spread_px * 0.25)

        # Evaluate bar-by-bar using only bars[:i+1], filling at bar i+1 open (strictly zero lookahead)
        for i in range(20, len(bars) - 1):
            bar = bars[i]
            next_bar = bars[i + 1]

            spread_usd = (
                req.spread_override_usd
                if req.spread_override_usd is not None
                else max(spec.point * 2, bar.spread_points * spec.point)
            )
            bar_slip = slip_price(spread_usd)

            # 1. Check intrabar SL/TP hit on bar i if a position is already open
            if open_pos is not None:
                hit_price: Optional[float] = None
                hit_reason = ""
                if open_pos.direction == "BUY":
                    # Conservative order: check SL before TP if both touched in same bar
                    if open_pos.stop_loss is not None and bar.low <= open_pos.stop_loss:
                        hit_price = open_pos.stop_loss - bar_slip
                        hit_reason = "Stop Loss"
                    elif open_pos.take_profit is not None and bar.high >= open_pos.take_profit:
                        hit_price = open_pos.take_profit
                        hit_reason = "Take Profit"
                else:
                    if open_pos.stop_loss is not None and bar.high >= open_pos.stop_loss:
                        hit_price = open_pos.stop_loss + bar_slip
                        hit_reason = "Stop Loss"
                    elif open_pos.take_profit is not None and bar.low <= open_pos.take_profit:
                        hit_price = open_pos.take_profit
                        hit_reason = "Take Profit"

                if hit_price is not None:
                    gross = calc_pnl_usd(spec, open_pos.direction, open_pos.entry_price, hit_price, open_pos.volume)
                    comm, swap_cost = calc_costs(open_pos.entry_price, open_pos.volume, open_pos.opened_at, bar.time_utc)
                    net = gross - comm - swap_cost
                    balance += net
                    trades.append(
                        {
                            "ticket": open_pos.ticket,
                            "symbol": req.symbol,
                            "direction": open_pos.direction,
                            "volume": open_pos.volume,
                            "opened_at": open_pos.opened_at,
                            "closed_at": bar.time_utc,
                            "entry_price": round(open_pos.entry_price, spec.digits),
                            "exit_price": round(hit_price, spec.digits),
                            "stop_loss": open_pos.stop_loss,
                            "take_profit": open_pos.take_profit,
                            "pnl_usd": round(net, 2),
                            "reason": hit_reason,
                        }
                    )
                    equity_curve.append({"time": bar.time_utc, "equity": round(balance, 2)})
                    open_pos = None
                    continue

            # 2. Evaluate strategy at bar i close using realistic next-bar open tick
            next_spread = (
                req.spread_override_usd
                if req.spread_override_usd is not None
                else max(spec.point * 2, next_bar.spread_points * spec.point)
            )
            next_slip = slip_price(next_spread)
            exec_tick = TickData(
                symbol=req.symbol,
                bid=round(next_bar.open - next_spread / 2.0, spec.digits),
                ask=round(next_bar.open + next_spread / 2.0, spec.digits),
                mid=next_bar.open,
                spread_price=round(next_spread, spec.digits),
                spread_points=round(next_spread / max(spec.point, 1e-9), 2),
                timestamp_utc=next_bar.time_utc,
            )

            window = bars[max(0, i - 250) : i + 1]
            htf_slice = None
            if higher_bars:
                cur_d = datetime.fromisoformat(bar.time_utc.replace("Z", "+00:00")).date()
                while htf_ptr < len(higher_dates) and higher_dates[htf_ptr] < cur_d:
                    htf_ptr += 1
                htf_slice = higher_bars[max(0, htf_ptr - 260) : htf_ptr]

            decision = strategy.evaluate(window, exec_tick, open_pos, higher_tf_bars=htf_slice)

            if open_pos is not None and decision.action == DecisionAction.EXIT:
                exit_px = (
                    exec_tick.bid - next_slip
                    if open_pos.direction == "BUY"
                    else exec_tick.ask + next_slip
                )
                gross = calc_pnl_usd(spec, open_pos.direction, open_pos.entry_price, exit_px, open_pos.volume)
                comm, swap_cost = calc_costs(open_pos.entry_price, open_pos.volume, open_pos.opened_at, next_bar.time_utc)
                net = gross - comm - swap_cost
                balance += net
                trades.append(
                    {
                        "ticket": open_pos.ticket,
                        "symbol": req.symbol,
                        "direction": open_pos.direction,
                        "volume": open_pos.volume,
                        "opened_at": open_pos.opened_at,
                        "closed_at": next_bar.time_utc,
                        "entry_price": round(open_pos.entry_price, spec.digits),
                        "exit_price": round(exit_px, spec.digits),
                        "stop_loss": open_pos.stop_loss,
                        "take_profit": open_pos.take_profit,
                        "pnl_usd": round(net, 2),
                        "reason": decision.reason,
                    }
                )
                equity_curve.append({"time": next_bar.time_utc, "equity": round(balance, 2)})
                open_pos = None

            elif open_pos is not None:
                # Apply strategy-native Chandelier ATR trailing stop strictly after bar i closes
                updated_sl = decision.metadata.get("update_stop_loss")
                if updated_sl is not None:
                    if open_pos.direction == "BUY" and (open_pos.stop_loss is None or updated_sl > open_pos.stop_loss):
                        open_pos.stop_loss = float(updated_sl)
                    elif open_pos.direction == "SELL" and (open_pos.stop_loss is None or updated_sl < open_pos.stop_loss):
                        open_pos.stop_loss = float(updated_sl)

            elif open_pos is None and decision.action in (DecisionAction.ENTER_LONG, DecisionAction.ENTER_SHORT):
                direction = "BUY" if decision.action == DecisionAction.ENTER_LONG else "SELL"
                entry_px = (
                    exec_tick.ask + next_slip
                    if direction == "BUY"
                    else exec_tick.bid - next_slip
                )
                # Universal lot sizing from risk_per_trade_pct using MT5 tick_size & tick_value
                sl_dist = abs(entry_px - decision.stop_loss) if decision.stop_loss else max(spec.point * 100, entry_px * 0.005)
                sl_dist = max(sl_dist, spec.point * 10)
                risk_usd = max(balance, 100.0) * (req.risk_per_trade_pct / 100.0)
                tick_size = max(spec.trade_tick_size, spec.point, 1e-9)
                loss_per_lot = (sl_dist / tick_size) * max(spec.trade_tick_value, 1e-9)
                raw_lots = risk_usd / loss_per_lot if loss_per_lot > 0 else spec.volume_min
                step = max(spec.volume_step, 0.01)
                vol = max(spec.volume_min, min(spec.volume_max, math.floor(raw_lots / step) * step))
                vol = round(vol, 2)

                open_pos = PositionInfo(
                    ticket=ticket_seq,
                    mode="BACKTEST",
                    symbol=req.symbol,
                    direction=direction,
                    volume=vol,
                    entry_price=entry_px,
                    current_price=entry_px,
                    stop_loss=decision.stop_loss,
                    take_profit=decision.take_profit,
                    strategy_id=strategy.strategy_id,
                    opened_at=next_bar.time_utc,
                )
                ticket_seq += 1

        # Close any remaining position at last bar
        if open_pos is not None:
            last_b = bars[-1]
            gross = calc_pnl_usd(spec, open_pos.direction, open_pos.entry_price, last_b.close, open_pos.volume)
            comm, swap_cost = calc_costs(open_pos.entry_price, open_pos.volume, open_pos.opened_at, last_b.time_utc)
            net = gross - comm - swap_cost
            balance += net
            trades.append(
                {
                    "ticket": open_pos.ticket,
                    "symbol": req.symbol,
                    "direction": open_pos.direction,
                    "volume": open_pos.volume,
                    "opened_at": open_pos.opened_at,
                    "closed_at": last_b.time_utc,
                    "entry_price": round(open_pos.entry_price, spec.digits),
                    "exit_price": round(last_b.close, spec.digits),
                    "stop_loss": open_pos.stop_loss,
                    "take_profit": open_pos.take_profit,
                    "pnl_usd": round(net, 2),
                    "reason": "End of Backtest Window",
                }
            )
            equity_curve.append({"time": last_b.time_utc, "equity": round(balance, 2)})

        # Compute full + In-Sample / Out-of-Sample + Monthly metrics
        full_metrics = _summarize_trades(trades, req.initial_balance)
        monthly_rows, monthly_summary = compute_monthly_breakdown(trades, req.initial_balance)
        split_idx = int(len(bars) * (1.0 - req.oos_split_pct))
        split_time = bars[min(len(bars) - 1, split_idx)].time_utc
        is_trades = [t for t in trades if t["opened_at"] < split_time]
        oos_trades = [t for t in trades if t["opened_at"] >= split_time]

        full_metrics["bars_analyzed"] = len(bars)
        full_metrics["final_balance_usd"] = round(balance, 2)
        full_metrics["oos_split_time"] = split_time
        full_metrics["in_sample"] = _summarize_trades(is_trades, req.initial_balance)
        full_metrics["out_of_sample"] = _summarize_trades(oos_trades, req.initial_balance)
        full_metrics["monthly_summary"] = monthly_summary
        full_metrics["monthly_returns"] = monthly_rows

        manifest_src = json.dumps(
            {
                "strategy_id": strategy.strategy_id,
                "symbol": req.symbol,
                "timeframe": timeframe,
                "start": bars[0].time_utc,
                "end": bars[-1].time_utc,
                "params": strategy.params,
                "commission_per_oz": req.commission_per_oz,
                "slippage_per_oz": req.slippage_per_oz,
                "risk_per_trade_pct": req.risk_per_trade_pct,
            },
            sort_keys=True,
        )
        config_sha = hashlib.sha256(manifest_src.encode("utf-8")).hexdigest()
        run_id = f"BT-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{config_sha[:8]}"

        record = {
            "run_id": run_id,
            "created_at": utc_now_iso(),
            "strategy_id": strategy.strategy_id,
            "symbol": req.symbol,
            "timeframe": timeframe,
            "start_date": bars[0].time_utc,
            "end_date": bars[-1].time_utc,
            "params": strategy.params,
            "config_sha256": config_sha,
            "metrics": full_metrics,
            "equity_curve": equity_curve,
            "trades": trades[-250:],  # Keep up to latest 250 trades for UI speed
            "all_trades": trades,     # Full list used internally by PortfolioBacktester
        }
        # Save without duplicating all_trades in SQLite
        db_record = {k: v for k, v in record.items() if k != "all_trades"}
        self.db.save_backtest_run(db_record)
        return record
