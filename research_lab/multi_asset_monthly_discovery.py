"""Multi-Asset Monthly Consistency Discovery & Held-Out OOS Validation Lab.

Strictly separated phases:
- Phase 1 (--phase is):  Evaluate 6 low-parameter strategies across all exported MT5 assets ONLY on IS (<= 2022-12-31).
- Phase 2 (--phase oos): Freeze IS winners, validate on Held-Out OOS (2023-2026) + 2x Stress Costs,
                         and construct the Optimal Multi-Asset Monthly Consistency Portfolio!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strategy_discovery import adx, atr, ema, rolling_max_prior, rolling_min_prior, rsi, sma
from phase2_in_sample import align_daily_to_intraday

DATA_DIR = Path(r"C:\Projects\GOLD ATLAS\TradingBot\data\research\multi_asset")


@dataclass
class AssetCostModel:
    point: float
    live_spread_pts: float
    comm_bps_side: float = 0.70   # ~0.7 bps per side (realistic ECN: ~$7/lot FX, ~$0.25/oz Gold)
    swap_bps_night: float = 1.20  # ~4.4% annualized overnight carry cost
    slip_spread_frac: float = 0.25
    stress_mult: float = 1.0      # 1.0 normal, 2.0 stress test


def bootstrap_ci(vals: list[float], n_draws: int = 2000, seed: int = 20261211) -> tuple[float, float]:
    if len(vals) < 2:
        v = vals[0] if vals else 0.0
        return round(v, 4), round(v, 4)
    rng = random.Random(seed)
    n = len(vals)
    means = [sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_draws)]
    means.sort()
    return round(means[int(0.025 * (n_draws - 1))], 4), round(means[int(0.975 * (n_draws - 1))], 4)


def simulate_asset(
    df: pd.DataFrame,
    signals: np.ndarray,
    sl_dist: np.ndarray,
    tp_mult: float | None,
    trail_atr_mult: float | None,
    atr_arr: np.ndarray,
    exit_signals: np.ndarray | None,
    max_hold_bars: int | None,
    cost_model: AssetCostModel,
    start_date: str | None = None,
    end_date: str | None = None,
    symbol: str = "",
    strategy_name: str = "",
) -> list[dict[str, Any]]:
    """Zero-lookahead asset-agnostic simulator returning normalized R-multiple trades."""
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    sp = df["spread"].to_numpy()
    dates = df["dt"].dt.tz_localize(None).to_numpy()

    n = len(df)
    start_ts = pd.Timestamp(start_date).to_datetime64() if start_date else None
    end_ts = pd.Timestamp(end_date).to_datetime64() if end_date else None

    min_sp_px = max(cost_model.live_spread_pts, 1.0) * cost_model.point
    trades: list[dict[str, Any]] = []
    pos_dir = 0
    entry_px = 0.0
    entry_idx = 0
    entry_date = None
    init_risk = 1.0
    sl_px = 0.0
    tp_px = 0.0
    highest_since = 0.0
    lowest_since = 0.0

    for i in range(1, n - 1):
        bar_ts = dates[i]
        in_win = (start_ts is None or bar_ts >= start_ts) and (end_ts is None or bar_ts <= end_ts)

        if pos_dir != 0:
            hit_px = None
            reason = ""
            bar_sp_px = max(min_sp_px, sp[i] * cost_model.point) * cost_model.stress_mult
            slip_px = bar_sp_px * cost_model.slip_spread_frac

            if pos_dir == 1:
                if l[i] <= sl_px:
                    hit_px = sl_px - slip_px
                    reason = "SL"
                elif tp_px > 0 and h[i] >= tp_px:
                    hit_px = tp_px
                    reason = "TP"
            else:
                if h[i] >= sl_px:
                    hit_px = sl_px + slip_px
                    reason = "SL"
                elif tp_px > 0 and l[i] <= tp_px:
                    hit_px = tp_px
                    reason = "TP"

            if hit_px is None:
                sig_exit = False
                if exit_signals is not None:
                    ex = exit_signals[i]
                    if ex == 2 or (pos_dir == 1 and ex == 1) or (pos_dir == -1 and ex == -1):
                        sig_exit = True
                if sig_exit or (max_hold_bars is not None and (i - entry_idx) >= max_hold_bars):
                    next_sp = max(min_sp_px, sp[i + 1] * cost_model.point) * cost_model.stress_mult
                    next_slip = next_sp * cost_model.slip_spread_frac
                    hit_px = (o[i + 1] - next_sp / 2.0 - next_slip) if pos_dir == 1 else (o[i + 1] + next_sp / 2.0 + next_slip)
                    reason = "EXIT" if sig_exit else "TIMEOUT"

            if hit_px is not None:
                d0 = pd.Timestamp(entry_date)
                d1 = pd.Timestamp(dates[i])
                nights = max(0, (d1.date() - d0.date()).days)
                gross = (hit_px - entry_px) if pos_dir == 1 else (entry_px - hit_px)
                comm_px = 2.0 * (cost_model.comm_bps_side / 10000.0) * entry_px * cost_model.stress_mult
                swap_px = nights * (cost_model.swap_bps_night / 10000.0) * entry_px * cost_model.stress_mult
                net = gross - comm_px - swap_px
                r_mult = net / max(init_risk, 1e-9)
                trades.append(
                    {
                        "symbol": symbol,
                        "strategy": strategy_name,
                        "entry_time": d0.strftime("%Y-%m-%dT%H:%M:%S"),
                        "exit_time": d1.strftime("%Y-%m-%dT%H:%M:%S"),
                        "month": d1.strftime("%Y-%m"),
                        "year": d1.year,
                        "dir": pos_dir,
                        "r": float(r_mult),
                        "reason": reason,
                    }
                )
                pos_dir = 0
                continue

            if trail_atr_mult is not None and not np.isnan(atr_arr[i]):
                if pos_dir == 1:
                    highest_since = max(highest_since, h[i])
                    new_sl = highest_since - trail_atr_mult * atr_arr[i]
                    if new_sl > sl_px:
                        sl_px = new_sl
                else:
                    lowest_since = min(lowest_since, l[i])
                    new_sl = lowest_since + trail_atr_mult * atr_arr[i]
                    if new_sl < sl_px:
                        sl_px = new_sl

        if pos_dir == 0 and in_win:
            sig = int(signals[i])
            if sig != 0 and not np.isnan(sl_dist[i]) and sl_dist[i] > cost_model.point * 10:
                next_sp = max(min_sp_px, sp[i + 1] * cost_model.point) * cost_model.stress_mult
                next_slip = next_sp * cost_model.slip_spread_frac
                fill_px = (o[i + 1] + next_sp / 2.0 + next_slip) if sig == 1 else (o[i + 1] - next_sp / 2.0 - next_slip)
                pos_dir = sig
                entry_px = fill_px
                entry_idx = i + 1
                entry_date = dates[i + 1]
                init_risk = float(sl_dist[i])
                sl_px = fill_px - init_risk if sig == 1 else fill_px + init_risk
                tp_px = (fill_px + tp_mult * init_risk if sig == 1 else fill_px - tp_mult * init_risk) if tp_mult else 0.0
                highest_since = fill_px
                lowest_since = fill_px

    return trades


def summarize_monthly(trades: list[dict[str, Any]], risk_pct: float = 0.0075, monthly_cap_pct: float = -0.05) -> dict[str, Any]:
    if not trades:
        return {
            "trades": 0, "win_rate": 0.0, "pf": 0.0, "total_r": 0.0, "return_pct": 0.0,
            "max_dd_pct": 0.0, "ci95": [0.0, 0.0], "ci_pos": False, "no_top3_r": 0.0,
            "months_active": 0, "pos_months": 0, "monthly_win_rate": 0.0,
            "avg_month_pct": 0.0, "median_month_pct": 0.0, "worst_month_pct": 0.0,
            "best_month_pct": 0.0, "max_red_streak": 0, "monthly_map": {},
        }

    ordered = sorted(trades, key=lambda t: t["exit_time"])
    rs = [t["r"] for t in ordered]
    wins = [r for r in rs if r > 0]
    losses = [r for r in rs if r <= 0]
    pf = round(sum(wins) / abs(sum(losses)), 3) if losses else 99.0
    ci_lo, ci_hi = bootstrap_ci(rs)
    no_top3 = sum(sorted(rs, reverse=True)[3:]) if len(rs) > 3 else 0.0

    # Compounded equity & monthly loss cap simulation
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    monthly_r: dict[str, float] = defaultdict(float)
    monthly_ret: dict[str, float] = {}
    cur_month = ""
    month_start_eq = 1.0
    month_halted = False

    for t in ordered:
        m = t["month"]
        if m != cur_month:
            if cur_month:
                monthly_ret[cur_month] = round((equity / month_start_eq - 1.0) * 100.0, 2)
            cur_month = m
            month_start_eq = equity
            month_halted = False
        if month_halted:
            continue
        equity *= max(0.01, 1.0 + t["r"] * risk_pct)
        monthly_r[m] += t["r"]
        if equity > peak:
            peak = equity
        dd = (peak - equity) / peak
        if dd > max_dd:
            max_dd = dd
        if (equity / month_start_eq - 1.0) <= monthly_cap_pct:
            month_halted = True

    if cur_month:
        monthly_ret[cur_month] = round((equity / month_start_eq - 1.0) * 100.0, 2)

    m_vals = [monthly_ret[k] for k in sorted(monthly_ret.keys())]
    pos_m = sum(1 for v in m_vals if v > 0)
    streak = max_streak = 0
    for v in m_vals:
        if v < 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0

    return {
        "trades": len(ordered),
        "win_rate": round(len(wins) / len(ordered) * 100.0, 2),
        "pf": pf,
        "total_r": round(sum(rs), 2),
        "return_pct": round((equity - 1.0) * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "ci95": [ci_lo, ci_hi],
        "ci_pos": ci_lo > 0.0,
        "no_top3_r": round(no_top3, 2),
        "months_active": len(m_vals),
        "pos_months": pos_m,
        "monthly_win_rate": round(pos_m / max(1, len(m_vals)) * 100.0, 1),
        "avg_month_pct": round(float(np.mean(m_vals)), 2) if m_vals else 0.0,
        "median_month_pct": round(float(np.median(m_vals)), 2) if m_vals else 0.0,
        "worst_month_pct": round(float(min(m_vals)), 2) if m_vals else 0.0,
        "best_month_pct": round(float(max(m_vals)), 2) if m_vals else 0.0,
        "max_red_streak": max_streak,
        "monthly_map": monthly_ret,
    }


def load_asset_data(manifest: dict[str, Any]):
    data: dict[str, dict[str, pd.DataFrame]] = {}
    for sym, meta in manifest.items():
        data[sym] = {}
        for tf in ("D1", "H4", "H1"):
            p = DATA_DIR / f"{sym}_{tf}.csv"
            if p.exists():
                df = pd.read_csv(p)
                df["dt"] = pd.to_datetime(df["time_utc"], utc=True)
                data[sym][tf] = df
    return data


def generate_strategy_trades(
    sym: str,
    meta: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    strat_id: str,
    start_date: str | None,
    end_date: str | None,
    stress_mult: float = 1.0,
) -> list[dict[str, Any]]:
    cm = AssetCostModel(
        point=float(meta["point"]),
        live_spread_pts=float(meta["live_spread_pts"]),
        stress_mult=stress_mult,
    )
    d1 = frames.get("D1")
    h4 = frames.get("H4")
    h1 = frames.get("H1")

    if strat_id == "S1_H1_MTF_Pullback_L":
        if h1 is None or d1 is None or len(h1) < 300 or len(d1) < 220:
            return []
        d1_map = align_daily_to_intraday(h1, d1)
        c, h, l, o = h1["close"].to_numpy(), h1["high"].to_numpy(), h1["low"].to_numpy(), h1["open"].to_numpy()
        a14, e20, r7 = atr(h, l, c, 14), ema(c, 20), rsi(c, 7)
        hrs = h1["dt"].dt.hour.to_numpy()
        d1_c, d1_e50, d1_s200 = d1_map["d1_close"], d1_map["d1_ema50"], d1_map["d1_sma200"]
        sig = np.zeros(len(h1), dtype=int)
        for i in range(60, len(h1)):
            if np.isnan(d1_s200[i]) or not (7 <= hrs[i] <= 17):
                continue
            if d1_c[i] > d1_s200[i] and d1_e50[i] > d1_s200[i]:
                if r7[i - 1] < 30.0 and c[i] > o[i] and c[i] > e20[i]:
                    sig[i] = 1
        return simulate_asset(h1, sig, 2.0 * a14, None, 3.5, a14, None, 48, cm, start_date, end_date, sym, strat_id)

    if strat_id == "S2_H1_MTF_Pullback_BiDir":
        if h1 is None or d1 is None or len(h1) < 300 or len(d1) < 220:
            return []
        d1_map = align_daily_to_intraday(h1, d1)
        c, h, l, o = h1["close"].to_numpy(), h1["high"].to_numpy(), h1["low"].to_numpy(), h1["open"].to_numpy()
        a14, e20, r7 = atr(h, l, c, 14), ema(c, 20), rsi(c, 7)
        hrs = h1["dt"].dt.hour.to_numpy()
        d1_c, d1_e50, d1_s200 = d1_map["d1_close"], d1_map["d1_ema50"], d1_map["d1_sma200"]
        sig = np.zeros(len(h1), dtype=int)
        for i in range(60, len(h1)):
            if np.isnan(d1_s200[i]) or not (7 <= hrs[i] <= 17):
                continue
            if d1_c[i] > d1_s200[i] and d1_e50[i] > d1_s200[i]:
                if r7[i - 1] < 30.0 and c[i] > o[i] and c[i] > e20[i]:
                    sig[i] = 1
            elif d1_c[i] < d1_s200[i] and d1_e50[i] < d1_s200[i]:
                if r7[i - 1] > 70.0 and c[i] < o[i] and c[i] < e20[i]:
                    sig[i] = -1
        return simulate_asset(h1, sig, 2.0 * a14, None, 3.5, a14, None, 48, cm, start_date, end_date, sym, strat_id)

    if strat_id == "S3_H4_TrendPullback_BiDir":
        if h4 is None or d1 is None or len(h4) < 300 or len(d1) < 220:
            return []
        d1_map = align_daily_to_intraday(h4, d1)
        c, h, l, o = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy(), h4["open"].to_numpy()
        a14, e20, r14 = atr(h, l, c, 14), ema(c, 20), rsi(c, 14)
        d1_c, d1_e50, d1_s200 = d1_map["d1_close"], d1_map["d1_ema50"], d1_map["d1_sma200"]
        sig = np.zeros(len(h4), dtype=int)
        for i in range(60, len(h4)):
            if np.isnan(d1_s200[i]):
                continue
            if d1_c[i] > d1_s200[i] and d1_e50[i] > d1_s200[i]:
                if (r14[i - 1] < 42.0 or c[i - 1] < e20[i - 1]) and c[i] > e20[i] and c[i] > o[i]:
                    sig[i] = 1
            elif d1_c[i] < d1_s200[i] and d1_e50[i] < d1_s200[i]:
                if (r14[i - 1] > 58.0 or c[i - 1] > e20[i - 1]) and c[i] < e20[i] and c[i] < o[i]:
                    sig[i] = -1
        return simulate_asset(h4, sig, 2.0 * a14, None, 3.0, a14, None, 40, cm, start_date, end_date, sym, strat_id)

    if strat_id == "S4_H1_RangeRevert_BiDir":
        if h1 is None or len(h1) < 300:
            return []
        c, h, l, o = h1["close"].to_numpy(), h1["high"].to_numpy(), h1["low"].to_numpy(), h1["open"].to_numpy()
        a14, e20, r7, adx14 = atr(h, l, c, 14), ema(c, 20), rsi(c, 7), adx(h, l, c, 14)
        hrs = h1["dt"].dt.hour.to_numpy()
        sig = np.zeros(len(h1), dtype=int)
        ex = np.zeros(len(h1), dtype=int)
        for i in range(60, len(h1)):
            if a14[i] <= 0:
                continue
            if c[i] >= e20[i]:
                ex[i] = 1
            if c[i] <= e20[i]:
                ex[i] = -1
            if not (7 <= hrs[i] <= 19) or adx14[i] > 22.0:
                continue
            z = (c[i] - e20[i]) / a14[i]
            if z < -1.8 and r7[i] < 25.0 and c[i] > o[i]:
                sig[i] = 1
            elif z > 1.8 and r7[i] > 75.0 and c[i] < o[i]:
                sig[i] = -1
        return simulate_asset(h1, sig, 1.8 * a14, 1.5, None, a14, ex, 18, cm, start_date, end_date, sym, strat_id)

    if strat_id == "S5_D1_MacroBreakout_L":
        if d1 is None or len(d1) < 250:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200 = atr(h, l, c, 14), sma(c, 200)
        hi30 = rolling_max_prior(h, 30)
        sig = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if not np.isnan(s200[i]) and not np.isnan(hi30[i]) and c[i] > s200[i] and c[i] > hi30[i]:
                sig[i] = 1
        return simulate_asset(d1, sig, 2.0 * a14, None, 3.0, a14, None, None, cm, start_date, end_date, sym, strat_id)

    if strat_id == "S6_D1_MacroBreakout_BiDir":
        if d1 is None or len(d1) < 250:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200, e50 = atr(h, l, c, 14), sma(c, 200), ema(c, 50)
        hi30 = rolling_max_prior(h, 30)
        lo30 = rolling_min_prior(l, 30)
        sig = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]) or np.isnan(hi30[i]):
                continue
            if c[i] > s200[i] and c[i] > hi30[i]:
                sig[i] = 1
            elif c[i] < s200[i] and e50[i] < s200[i] and c[i] < lo30[i]:
                sig[i] = -1
        return simulate_asset(d1, sig, 2.0 * a14, None, 3.0, a14, None, None, cm, start_date, end_date, sym, strat_id)

    return []


STRATEGIES = [
    "S1_H1_MTF_Pullback_L",
    "S2_H1_MTF_Pullback_BiDir",
    "S3_H4_TrendPullback_BiDir",
    "S4_H1_RangeRevert_BiDir",
    "S5_D1_MacroBreakout_L",
    "S6_D1_MacroBreakout_BiDir",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["is", "oos"], default="is")
    args = parser.parse_args()

    manifest = json.loads((DATA_DIR / "multi_asset_manifest.json").read_text(encoding="utf-8"))
    data = load_asset_data(manifest)

    # Phase 1: Strictly screen ONLY on IS (<= 2022-12-31)
    is_winners = []
    print("=" * 130)
    print("MULTI-ASSET PHASE 1 — IN-SAMPLE SCREEN ONLY (<= 2022-12-31) | OOS 2023-2026 LOCKED!")
    print("=" * 130)
    print(f"{'Pair (Strategy x Symbol)':42s} | {'Trd':>4s} | {'Win%':>5s} | {'PF':>5s} | {'TotR':>6s} | {'NoT3':>6s} | {'DD%':>5s} | {'MoWin%':>6s} | {'AvgMo%':>6s}")
    print("-" * 112)

    all_is_rows = []
    for sym, meta in manifest.items():
        for sid in STRATEGIES:
            # Avoid duplicate Long-only on FX when BiDir covers it, and avoid BiDir on Metals/Indices where Long-only fits better? No, test cleanly and let IS decide!
            trades_is = generate_strategy_trades(sym, meta, data[sym], sid, "2010-01-01", "2022-12-31", stress_mult=1.0)
            s_is = summarize_monthly(trades_is, risk_pct=0.0075)
            all_is_rows.append((sid, sym, s_is))

    all_is_rows.sort(key=lambda x: (x[2]["pf"], x[2]["total_r"]), reverse=True)
    for sid, sym, r in all_is_rows:
        min_trd = 18 if "D1_" in sid else 30
        passed_is = (r["trades"] >= min_trd and r["pf"] >= 1.20 and r["no_top3_r"] > 0)
        if passed_is:
            is_winners.append((sid, sym))
        if passed_is or (r["trades"] >= 20 and r["pf"] >= 1.10):
            flag = "*" if passed_is else " "
            print(
                f"{flag}{sid:27s} x {sym:7s}   | {r['trades']:4d} | {r['win_rate']:5.1f} | {r['pf']:5.2f} | "
                f"{r['total_r']:+6.1f} | {r['no_top3_r']:+6.1f} | {r['max_dd_pct']:5.1f} | {r['monthly_win_rate']:5.1f}% | {r['avg_month_pct']:+5.2f}%"
            )

    print(f"\nIS Finalists Frozen for OOS: {len(is_winners)} pairs")
    if args.phase == "is":
        return

    # Phase 2: Unlock Held-Out OOS (2023-2026) + 2x Stress Costs on FROZEN IS Finalists!
    print("\n" + "=" * 135)
    print("MULTI-ASSET PHASE 2 — HELD-OUT OOS VALIDATION (2023-01-01 -> 2026-12-11) + 2x STRESS COSTS")
    print("=" * 135)
    print(f"{'Pair (Strategy x Symbol)':38s} | {'IS PF':>5s} | {'OOS Trd':>7s} | {'OOS PF':>6s} | {'OOS R':>6s} | {'2x PF':>5s} | {'Full CI95':>16s} | {'OOS MoWin':>9s} | {'Gate':>6s}")
    print("-" * 126)

    oos_validated = []
    report_pairs = []
    for sid, sym in is_winners:
        meta = manifest[sym]
        t_is = generate_strategy_trades(sym, meta, data[sym], sid, "2010-01-01", "2022-12-31", 1.0)
        t_oos = generate_strategy_trades(sym, meta, data[sym], sid, "2023-01-01", "2026-12-11", 1.0)
        t_oos2 = generate_strategy_trades(sym, meta, data[sym], sid, "2023-01-01", "2026-12-11", 2.0)
        t_full = t_is + t_oos

        r_is = summarize_monthly(t_is, risk_pct=0.0075)
        r_oos = summarize_monthly(t_oos, risk_pct=0.0075)
        r_oos2 = summarize_monthly(t_oos2, risk_pct=0.0075)
        r_full = summarize_monthly(t_full, risk_pct=0.0075)

        min_oos = 8 if "D1_" in sid else 15
        ok = (
            r_oos["trades"] >= min_oos
            and r_oos["pf"] >= 1.15
            and r_oos2["pf"] >= 1.05
            and r_full["ci_pos"]
            and r_full["no_top3_r"] > 0
        )
        gate = "PASS" if ok else "FAIL"
        ci_s = f"[{r_full['ci95'][0]:+.2f},{r_full['ci95'][1]:+.2f}]"
        print(
            f" {sid:27s} x {sym:7s} | {r_is['pf']:5.2f} | {r_oos['trades']:7d} | {r_oos['pf']:6.2f} | "
            f"{r_oos['total_r']:+6.1f} | {r_oos2['pf']:5.2f} | {ci_s:>16s} | {r_oos['monthly_win_rate']:8.1f}% | {gate:>6s}"
        )
        rec = {
            "strategy": sid, "symbol": sym, "passed": ok,
            "is": r_is, "oos": r_oos, "oos_2x": r_oos2, "full": r_full,
        }
        report_pairs.append(rec)
        if ok:
            oos_validated.append((sid, sym, t_is, t_oos, t_oos2))

    # Deduplicate same (symbol, timeframe family): keep strongest non-redundant pair per (symbol, tf)
    # e.g., if both S1_H1_L and S2_H1_BiDir passed on same symbol, pick higher OOS PF
    best_per_sym_tf: dict[tuple[str, str], tuple] = {}
    for item in oos_validated:
        sid, sym = item[0], item[1]
        tf = "D1" if "D1_" in sid else ("H4" if "H4_" in sid else "H1")
        key = (sym, tf)
        cur_pf = summarize_monthly(item[2])["pf"]  # choose by IS PF so zero OOS peeking!
        if key not in best_per_sym_tf or cur_pf > best_per_sym_tf[key][0]:
            best_per_sym_tf[key] = (cur_pf, item)

    selected = [v[1] for v in best_per_sym_tf.values()]

    print("\n" + "=" * 135)
    print(f"COMBINED MULTI-ASSET MONTHLY PORTFOLIO ({len(selected)} Non-Redundant OOS-Validated Streams)")
    print("=" * 135)
    for sid, sym, _, _, _ in selected:
        print(f"  + {sid} x {sym}")

    comb_is = [t for _, _, tis, _, _ in selected for t in tis]
    comb_oos = [t for _, _, _, toos, _ in selected for t in toos]
    comb_oos2 = [t for _, _, _, _, toos2 in selected for t in toos2]
    comb_full = comb_is + comb_oos

    portfolio_summary = {}
    for risk_label, rpct in [("0.75% risk/trade", 0.0075), ("1.00% risk/trade", 0.010)]:
        print(f"\n--- Portfolio Sizing: {risk_label} (Monthly Loss Cap: -5.0%) ---")
        for tag, trds in [("IS (<=2022)", comb_is), ("OOS (2023-2026)", comb_oos), ("OOS 2x COSTS", comb_oos2), ("FULL (All Yrs)", comb_full)]:
            m = summarize_monthly(trds, risk_pct=rpct, monthly_cap_pct=-0.05)
            print(
                f"  {tag:16s} | Trd={m['trades']:4d} | PF={m['pf']:5.2f} | Ret={m['return_pct']:+7.1f}% | "
                f"DD={m['max_dd_pct']:5.1f}% | MoWin={m['pos_months']:3d}/{m['months_active']:3d} ({m['monthly_win_rate']:5.1f}%) | "
                f"AvgMo={m['avg_month_pct']:+5.2f}% | MedMo={m['median_month_pct']:+5.2f}% | WorstMo={m['worst_month_pct']:+5.2f}% | "
                f"CI95=[{m['ci95'][0]:+.3f},{m['ci95'][1]:+.3f}]"
            )
            if rpct == 0.0075:
                portfolio_summary[tag] = m

    out_path = DATA_DIR / "multi_asset_monthly_report.json"
    out_path.write_text(
        json.dumps(
            {
                "selected_pairs": [{"strategy": s, "symbol": sym} for s, sym, _, _, _ in selected],
                "all_finalists": report_pairs,
                "portfolio_075pct": portfolio_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Multi-Asset Monthly Report to: {out_path}")


if __name__ == "__main__":
    main()
