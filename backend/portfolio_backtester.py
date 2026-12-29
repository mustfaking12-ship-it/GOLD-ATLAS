"""Multi-Asset, Multi-Strategy Portfolio Backtester with Monthly Consistency Metrics & Overlap Audit."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

from .backtester import Backtester, _summarize_trades, compute_monthly_breakdown
from .models import BacktestRequest, PortfolioBacktestRequest, utc_now_iso


def _parse_dt(iso: str) -> datetime:
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _count_overlap_days(trades: list[dict[str, Any]]) -> tuple[int, int]:
    day_streams: dict[Any, set[str]] = defaultdict(set)
    for t in trades:
        d0 = _parse_dt(t["opened_at"]).date()
        d1 = _parse_dt(t["closed_at"]).date()
        key = f"{t['strategy_id']}@{t['symbol']}"
        cur = d0
        while cur <= d1:
            day_streams[cur].add(key)
            cur += timedelta(days=1)
    active_days = len(day_streams)
    overlap_days = sum(1 for s in day_streams.values() if len(s) >= 2)
    return active_days, overlap_days


class PortfolioBacktester:
    def __init__(self, single_backtester: Backtester):
        self.backtester = single_backtester

    def run(self, req: PortfolioBacktestRequest) -> dict[str, Any]:
        # Build (strategy_id, symbol) pairs list
        if req.pairs:
            pairs = [(p.strategy_id, p.symbol.upper()) for p in req.pairs]
        else:
            pairs = [(sid, req.symbol.upper()) for sid in req.strategy_ids]
        pairs = list(dict.fromkeys(pairs))
        if not pairs:
            raise ValueError("At least one (strategy, symbol) pair is required")

        raw_trades: list[dict[str, Any]] = []
        per_stream_raw: dict[str, dict[str, Any]] = {}

        for sid, sym in pairs:
            stream_key = f"{sid} @ {sym}"
            sub_req = BacktestRequest(
                strategy_id=sid,
                symbol=sym,
                days_back=req.days_back,
                initial_balance=req.initial_balance,
                risk_per_trade_pct=req.risk_per_trade_pct,
                commission_per_oz=req.commission_per_oz,
                slippage_per_oz=req.slippage_per_oz,
                swap_per_oz_night=req.swap_per_oz_night,
                oos_split_pct=0.30,
            )
            res = self.backtester.run(sub_req)
            all_t = res.get("all_trades", res.get("trades", []))
            per_stream_raw[stream_key] = {
                "strategy_id": sid,
                "symbol": sym,
                "timeframe": res["timeframe"],
                "trades": res["metrics"]["total_trades"],
                "net_pnl_usd": res["metrics"]["net_pnl_usd"],
                "win_rate_pct": res["metrics"]["win_rate_pct"],
                "profit_factor": res["metrics"]["profit_factor"],
                "max_drawdown_pct": res["metrics"]["max_drawdown_pct"],
            }
            for t in all_t:
                raw_trades.append({**t, "strategy_id": sid, "symbol": sym, "stream_key": stream_key})

        raw_trades.sort(key=lambda t: t["opened_at"])
        raw_active_days, raw_overlap_days = _count_overlap_days(raw_trades)

        # Apply overlap guards + monthly loss cap simulation
        accepted_trades: list[dict[str, Any]] = []
        skipped_overlap = 0
        skipped_monthly_cap = 0

        global_close_dt: datetime | None = None
        symbol_close_dt: dict[str, datetime] = {}

        # First pass: overlap gating chronologically by entry time
        post_overlap: list[dict[str, Any]] = []
        for t in raw_trades:
            open_dt = _parse_dt(t["opened_at"])
            close_dt = _parse_dt(t["closed_at"])
            sym = t["symbol"]
            if req.prevent_overlap and global_close_dt is not None and open_dt < global_close_dt:
                skipped_overlap += 1
                continue
            if req.prevent_same_symbol_overlap and sym in symbol_close_dt and open_dt < symbol_close_dt[sym]:
                skipped_overlap += 1
                continue
            post_overlap.append(t)
            if global_close_dt is None or close_dt > global_close_dt:
                global_close_dt = close_dt
            if sym not in symbol_close_dt or close_dt > symbol_close_dt[sym]:
                symbol_close_dt[sym] = close_dt

        # Second pass: enforce monthly loss cap chronologically by close time
        post_overlap_sorted = sorted(post_overlap, key=lambda t: t["closed_at"])
        cur_eq = float(req.initial_balance)
        cur_month = ""
        month_start_eq = cur_eq
        halted_month = False
        cap_ratio = -abs(req.monthly_loss_cap_pct) / 100.0

        for t in post_overlap_sorted:
            m = t["closed_at"][:7]
            if m != cur_month:
                cur_month = m
                month_start_eq = max(cur_eq, 1.0)
                halted_month = False
            if halted_month:
                skipped_monthly_cap += 1
                continue
            accepted_trades.append(t)
            cur_eq += float(t["pnl_usd"])
            if (cur_eq / month_start_eq - 1.0) <= cap_ratio:
                halted_month = True

        metrics = _summarize_trades(accepted_trades, req.initial_balance)
        monthly_rows, monthly_summary = compute_monthly_breakdown(accepted_trades, req.initial_balance)
        metrics["final_balance_usd"] = round(req.initial_balance + metrics["net_pnl_usd"], 2)
        metrics["calmar_ratio"] = round(metrics["return_pct"] / max(metrics["max_drawdown_pct"], 0.1), 2)
        metrics["monthly_summary"] = monthly_summary

        # Build equity curve
        balance = float(req.initial_balance)
        equity_curve = []
        if accepted_trades:
            equity_curve.append({"time": accepted_trades[0]["opened_at"], "equity": round(balance, 2)})
        for t in accepted_trades:
            balance += float(t["pnl_usd"])
            equity_curve.append({"time": t["closed_at"], "equity": round(balance, 2)})

        # Yearly breakdown
        yearly_map: dict[int, dict[str, Any]] = {}
        for t in accepted_trades:
            yr = _parse_dt(t["closed_at"]).year
            if yr not in yearly_map:
                yearly_map[yr] = {"year": yr, "trades": 0, "wins": 0, "pnl_usd": 0.0}
            yearly_map[yr]["trades"] += 1
            if float(t["pnl_usd"]) > 0:
                yearly_map[yr]["wins"] += 1
            yearly_map[yr]["pnl_usd"] = round(yearly_map[yr]["pnl_usd"] + float(t["pnl_usd"]), 2)
        yearly_rows = [yearly_map[y] for y in sorted(yearly_map.keys())]

        per_strategy_accepted = {}
        for sid, sym in pairs:
            stream_key = f"{sid} @ {sym}"
            st = [t for t in accepted_trades if t["stream_key"] == stream_key]
            sm = _summarize_trades(st, req.initial_balance)
            per_strategy_accepted[stream_key] = {
                **per_stream_raw[stream_key],
                "accepted_trades": sm["total_trades"],
                "accepted_pnl_usd": sm["net_pnl_usd"],
                "accepted_pf": sm["profit_factor"],
            }

        eff_active_days, eff_overlap_days = _count_overlap_days(accepted_trades)
        manifest = json.dumps(
            {
                "pairs": pairs,
                "days_back": req.days_back,
                "risk_per_trade_pct": req.risk_per_trade_pct,
                "prevent_overlap": req.prevent_overlap,
                "prevent_same_symbol_overlap": req.prevent_same_symbol_overlap,
                "monthly_loss_cap_pct": req.monthly_loss_cap_pct,
            },
            sort_keys=True,
        )
        sha = hashlib.sha256(manifest.encode("utf-8")).hexdigest()
        run_id = f"PF-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{sha[:8]}"

        return {
            "run_id": run_id,
            "created_at": utc_now_iso(),
            "pairs": [{"strategy_id": s, "symbol": sym} for s, sym in pairs],
            "days_back": req.days_back,
            "prevent_overlap": req.prevent_overlap,
            "prevent_same_symbol_overlap": req.prevent_same_symbol_overlap,
            "monthly_loss_cap_pct": req.monthly_loss_cap_pct,
            "config_sha256": sha,
            "metrics": metrics,
            "monthly_returns": monthly_rows,
            "monthly_summary": monthly_summary,
            "overlap_audit": {
                "raw_total_trades": len(raw_trades),
                "accepted_trades": len(accepted_trades),
                "skipped_overlap_trades": skipped_overlap,
                "skipped_monthly_cap_trades": skipped_monthly_cap,
                "raw_active_days": raw_active_days,
                "raw_overlap_days": raw_overlap_days,
                "effective_active_days": eff_active_days,
                "effective_overlap_days": eff_overlap_days,
            },
            "per_strategy": per_strategy_accepted,
            "yearly": yearly_rows,
            "equity_curve": equity_curve,
            "trades": accepted_trades[-250:],
        }
