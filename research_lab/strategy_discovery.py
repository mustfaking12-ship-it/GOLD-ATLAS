"""GOLD ATLAS Multi-Year Gold Strategy Discovery Lab (Strict IS/OOS & Cost Modeling).

Pre-registered temporal split:
- Early Historical Stress: 2010-10-01 -> 2014-12-31 (2011 peak + 2013-2014 bear crash)
- In-Sample (IS):          2015-01-01 -> 2022-12-31 (8 years: bear bottom, chop, COVID bull, 2022 rate chop)
- Out-of-Sample (OOS):     2023-01-01 -> 2026-12-10 (4 years: strictly held out during selection!)
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
import numpy as np
import pandas as pd

DATA_DIR = Path(r"C:\Projects\GOLD ATLAS\TradingBot\data\research")


def load_df(tf: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"XAUUSD_{tf}.csv")
    df["dt"] = pd.to_datetime(df["time_utc"], utc=True)
    return df


# --- Technical Indicators (strictly causal: computed up to bar i only) ---
def ema(arr: np.ndarray, span: int) -> np.ndarray:
    out = np.empty_like(arr, dtype=float)
    alpha = 2.0 / (span + 1.0)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def sma(arr: np.ndarray, period: int) -> np.ndarray:
    s = pd.Series(arr)
    return s.rolling(period, min_periods=period).mean().to_numpy()


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    return ema(tr, period)


def rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    diff = np.diff(close, prepend=close[0])
    gain = np.where(diff > 0, diff, 0.0)
    loss = np.where(diff < 0, -diff, 0.0)
    avg_g = ema(gain, period)
    avg_l = ema(loss, period)
    rs = np.divide(avg_g, np.where(avg_l == 0, 1e-12, avg_l))
    return 100.0 - (100.0 / (1.0 + rs))


def adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    up = np.diff(high, prepend=high[0])
    dn = -np.diff(low, prepend=low[0])
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(high, low, close, period)
    a_safe = np.where(a == 0, 1e-12, a)
    plus_di = 100.0 * ema(plus_dm, period) / a_safe
    minus_di = 100.0 * ema(minus_dm, period) / a_safe
    denom = plus_di + minus_di
    dx = 100.0 * np.abs(plus_di - minus_di) / np.where(denom == 0, 1e-12, denom)
    return ema(dx, period)


def efficiency_ratio(close: np.ndarray, period: int = 20) -> np.ndarray:
    out = np.full(len(close), np.nan)
    abs_diff = np.abs(np.diff(close, prepend=close[0]))
    vol = pd.Series(abs_diff).rolling(period).sum().to_numpy()
    for i in range(period, len(close)):
        if vol[i] > 0:
            out[i] = abs(close[i] - close[i - period]) / vol[i]
        else:
            out[i] = 0.0
    return out


def rolling_max_prior(arr: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(arr).shift(1).rolling(period, min_periods=period).max().to_numpy()


def rolling_min_prior(arr: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(arr).shift(1).rolling(period, min_periods=period).min().to_numpy()


@dataclass
class SimCosts:
    comm_per_oz_side: float = 0.10   # $0.20 round-trip per oz ($20/lot)
    slip_per_oz_side: float = 0.05   # $0.10 round-trip slippage per oz
    swap_per_oz_night: float = 0.25  # overnight carry cost per UTC midnight
    spread_mult: float = 1.0         # 1.0 normal, 2.0 stress test
    min_spread_usd: float = 0.15


def bootstrap_ci_r(r_values: list[float], n_draws: int = 2000, seed: int = 20261210) -> tuple[float, float]:
    if len(r_values) < 2:
        v = r_values[0] if r_values else 0.0
        return round(v, 4), round(v, 4)
    rng = random.Random(seed)
    n = len(r_values)
    means = []
    for _ in range(n_draws):
        means.append(sum(r_values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return round(means[int(0.025 * (n_draws - 1))], 4), round(means[int(0.975 * (n_draws - 1))], 4)


def simulate_signals(
    df: pd.DataFrame,
    signals: np.ndarray,          # +1 buy, -1 sell, 0 none (evaluated at bar i close -> fills at bar i+1 open)
    sl_dist: np.ndarray,          # stop distance in USD (>0)
    tp_mult: float | None,        # TP = tp_mult * sl_dist (None = no fixed TP)
    trail_atr_mult: float | None, # Chandelier trailing stop = trail_atr_mult * atr (None = disabled)
    atr_arr: np.ndarray,
    exit_signals: np.ndarray | None = None,  # +1 exit long, -1 exit short, 2 exit any
    max_hold_bars: int | None = None,
    allow_short: bool = True,
    costs: SimCosts = SimCosts(),
    risk_pct: float = 0.005,      # 0.5% risk per trade
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Strictly zero-lookahead bar-by-bar simulator returning R-multiples & equity stats."""
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    sp = df["spread"].to_numpy()
    dates = df["dt"].dt.tz_localize(None).to_numpy()

    n = len(df)
    start_ts = pd.Timestamp(start_date).to_datetime64() if start_date else None
    end_ts = pd.Timestamp(end_date).to_datetime64() if end_date else None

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
        in_window = (start_ts is None or bar_ts >= start_ts) and (end_ts is None or bar_ts <= end_ts)

        bar_spread = max(costs.min_spread_usd, sp[i] * 0.01) * costs.spread_mult
        half_sp = bar_spread / 2.0

        # 1. Manage open position on bar i
        if pos_dir != 0:
            hit_px = None
            reason = ""
            if pos_dir == 1:
                if l[i] <= sl_px:
                    hit_px = sl_px - costs.slip_per_oz_side
                    reason = "SL"
                elif tp_px > 0 and h[i] >= tp_px:
                    hit_px = tp_px
                    reason = "TP"
            else:
                if h[i] >= sl_px:
                    hit_px = sl_px + costs.slip_per_oz_side
                    reason = "SL"
                elif tp_px > 0 and l[i] <= tp_px:
                    hit_px = tp_px
                    reason = "TP"

            if hit_px is None:
                # Check bar-close exit signal or max hold -> exit at next bar open
                sig_exit = False
                if exit_signals is not None:
                    ex = exit_signals[i]
                    if ex == 2 or (pos_dir == 1 and ex == 1) or (pos_dir == -1 and ex == -1):
                        sig_exit = True
                if sig_exit or (max_hold_bars is not None and (i - entry_idx) >= max_hold_bars):
                    next_sp = max(costs.min_spread_usd, sp[i + 1] * 0.01) * costs.spread_mult
                    hit_px = (o[i + 1] - next_sp / 2.0 - costs.slip_per_oz_side) if pos_dir == 1 else (o[i + 1] + next_sp / 2.0 + costs.slip_per_oz_side)
                    reason = "SIGNAL_EXIT" if sig_exit else "TIMEOUT"

            if hit_px is not None:
                # Compute overnight midnights held
                d0 = pd.Timestamp(entry_date).date()
                d1 = pd.Timestamp(dates[i]).date()
                nights = max(0, (d1 - d0).days)
                gross_oz = (hit_px - entry_px) if pos_dir == 1 else (entry_px - hit_px)
                total_cost_oz = 2.0 * costs.comm_per_oz_side + nights * costs.swap_per_oz_night
                net_oz = gross_oz - total_cost_oz
                r_mult = net_oz / max(init_risk, 1e-6)
                trades.append(
                    {
                        "entry_time": str(entry_date)[:19],
                        "exit_time": str(dates[i])[:19],
                        "year": int(pd.Timestamp(entry_date).year),
                        "dir": pos_dir,
                        "r": float(r_mult),
                        "gross_oz": float(gross_oz),
                        "net_oz": float(net_oz),
                        "nights": nights,
                        "reason": reason,
                    }
                )
                pos_dir = 0
                continue

            # Update trailing stop strictly AFTER bar i closes (for bar i+1)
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

        # 2. Check new entry signal at bar i close -> fills at bar i+1 open
        if pos_dir == 0 and in_window:
            sig = int(signals[i])
            if sig == -1 and not allow_short:
                sig = 0
            if sig != 0 and not np.isnan(sl_dist[i]) and sl_dist[i] > 0.5:
                next_sp = max(costs.min_spread_usd, sp[i + 1] * 0.01) * costs.spread_mult
                fill_px = (o[i + 1] + next_sp / 2.0 + costs.slip_per_oz_side) if sig == 1 else (o[i + 1] - next_sp / 2.0 - costs.slip_per_oz_side)
                pos_dir = sig
                entry_px = fill_px
                entry_idx = i + 1
                entry_date = dates[i + 1]
                init_risk = float(sl_dist[i])
                sl_px = fill_px - init_risk if sig == 1 else fill_px + init_risk
                tp_px = (fill_px + tp_mult * init_risk if sig == 1 else fill_px - tp_mult * init_risk) if tp_mult else 0.0
                highest_since = fill_px
                lowest_since = fill_px

    return summarize_r_trades(trades, risk_pct)


def summarize_r_trades(trades: list[dict[str, Any]], risk_pct: float = 0.005) -> dict[str, Any]:
    total = len(trades)
    if total == 0:
        return {
            "trades": 0, "win_rate": 0.0, "total_r": 0.0, "avg_r": 0.0, "pf": 0.0,
            "return_pct": 0.0, "max_dd_pct": 0.0, "ci95": [0.0, 0.0], "ci_pos": False,
            "no_top3_r": 0.0, "long_r": 0.0, "short_r": 0.0, "yearly_r": {},
        }
    rs = [t["r"] for t in trades]
    wins = [r for r in rs if r > 0]
    losses = [r for r in rs if r <= 0]
    gross_w = sum(wins)
    gross_l = abs(sum(losses))
    pf = round(gross_w / gross_l, 3) if gross_l > 0 else 99.0

    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in rs:
        equity *= max(0.01, 1.0 + r * risk_pct)
        if equity > peak:
            peak = equity
        dd = (peak - equity) / peak
        if dd > max_dd:
            max_dd = dd

    ci_lo, ci_hi = bootstrap_ci_r(rs)
    sorted_r = sorted(rs, reverse=True)
    no_top3 = sum(sorted_r[3:]) if len(sorted_r) > 3 else 0.0

    yearly: dict[int, float] = {}
    for t in trades:
        yearly[t["year"]] = round(yearly.get(t["year"], 0.0) + t["r"], 2)

    long_r = round(sum(t["r"] for t in trades if t["dir"] == 1), 2)
    short_r = round(sum(t["r"] for t in trades if t["dir"] == -1), 2)

    return {
        "trades": total,
        "win_rate": round(len(wins) / total * 100.0, 2),
        "total_r": round(sum(rs), 2),
        "avg_r": round(sum(rs) / total, 4),
        "pf": pf,
        "return_pct": round((equity - 1.0) * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "ci95": [ci_lo, ci_hi],
        "ci_pos": ci_lo > 0.0,
        "no_top3_r": round(no_top3, 2),
        "long_r": long_r,
        "short_r": short_r,
        "pos_years": sum(1 for v in yearly.values() if v > 0),
        "total_years": len(yearly),
        "yearly_r": yearly,
    }


# =====================================================================
# 7 DIVERSE CANDIDATE STRATEGY FAMILIES (Evaluated Strictly on IS First)
# =====================================================================

def build_candidates(dfs: dict[str, pd.DataFrame]) -> list[tuple[str, str, Callable[[str | None, str | None, SimCosts], dict]]]:
    candidates = []

    # Precompute core arrays per timeframe
    cache: dict[str, dict[str, np.ndarray]] = {}
    for tf, df in dfs.items():
        c = df["close"].to_numpy()
        h = df["high"].to_numpy()
        l = df["low"].to_numpy()
        o = df["open"].to_numpy()
        hours = df["dt"].dt.hour.to_numpy()
        cache[tf] = {
            "o": o, "h": h, "l": l, "c": c, "hours": hours,
            "atr14": atr(h, l, c, 14),
            "atr20": atr(h, l, c, 20),
            "ema20": ema(c, 20),
            "ema50": ema(c, 50),
            "ema100": ema(c, 100),
            "ema200": ema(c, 200),
            "rsi14": rsi(c, 14),
            "rsi7": rsi(c, 7),
            "adx14": adx(h, l, c, 14),
            "er20": efficiency_ratio(c, 20),
        }

    # --- Family 1: H4 Trend Pullback + ATR Trail ---
    for rsi_th, sl_m, tr_m, both_sides in [
        (42, 2.0, 2.5, True),
        (42, 2.0, 3.0, False),
        (45, 2.5, 3.5, True),
    ]:
        def make_f1(rsi_th=rsi_th, sl_m=sl_m, tr_m=tr_m, both_sides=both_sides):
            df = dfs["H4"]
            x = cache["H4"]
            c, e20, e50, e200, r14, a14 = x["c"], x["ema20"], x["ema50"], x["ema200"], x["rsi14"], x["atr14"]
            sig = np.zeros(len(df), dtype=int)
            for i in range(205, len(df)):
                # Uptrend pullback rebound: trend up, prior bar dipped RSI < rsi_th or below EMA20, current bar closes back > EMA20
                if e50[i] > e200[i] and c[i] > e200[i]:
                    if (r14[i - 1] < rsi_th or c[i - 1] < e20[i - 1]) and c[i] > e20[i] and c[i] > x["o"][i]:
                        sig[i] = 1
                elif both_sides and e50[i] < e200[i] and c[i] < e200[i]:
                    if (r14[i - 1] > (100 - rsi_th) or c[i - 1] > e20[i - 1]) and c[i] < e20[i] and c[i] < x["o"][i]:
                        sig[i] = -1
            return lambda s, e, costs: simulate_signals(
                df, sig, sl_m * a14, None, tr_m, a14, allow_short=both_sides, costs=costs, start_date=s, end_date=e
            )
        label = f"F1_TrendPullback_H4(rsi={rsi_th},sl={sl_m},tr={tr_m},{'LS' if both_sides else 'L'})"
        candidates.append((label, "H4", make_f1()))

    # --- Family 2: H4 Regime-Filtered Donchian / Keltner Breakout + Chandelier Trail ---
    for lookback, adx_min, sl_m, tr_m, both_sides in [
        (20, 20, 2.0, 3.0, True),
        (30, 18, 2.5, 3.5, True),
        (20, 22, 2.5, 3.5, False),
        (40, 15, 2.5, 4.0, True),
    ]:
        def make_f2(lb=lookback, adx_min=adx_min, sl_m=sl_m, tr_m=tr_m, both_sides=both_sides):
            df = dfs["H4"]
            x = cache["H4"]
            c, h, l, a14, adx14, e200 = x["c"], x["h"], x["l"], x["atr14"], x["adx14"], x["ema200"]
            hi_n = rolling_max_prior(h, lb)
            lo_n = rolling_min_prior(l, lb)
            sig = np.zeros(len(df), dtype=int)
            for i in range(205, len(df)):
                if adx14[i] < adx_min:
                    continue
                if c[i] > hi_n[i] and c[i] > e200[i]:
                    sig[i] = 1
                elif both_sides and c[i] < lo_n[i] and c[i] < e200[i]:
                    sig[i] = -1
            return lambda s, e, costs: simulate_signals(
                df, sig, sl_m * a14, None, tr_m, a14, allow_short=both_sides, costs=costs, start_date=s, end_date=e
            )
        label = f"F2_DonchianADX_H4(lb={lookback},adx={adx_min},tr={tr_m},{'LS' if both_sides else 'L'})"
        candidates.append((label, "H4", make_f2()))

    # --- Family 3: D1 Institutional Time-Series Momentum (TSMOM) + Chandelier Trail ---
    for lookback, sl_m, tr_m, both_sides in [
        (20, 2.0, 3.0, True),
        (40, 2.5, 3.5, True),
        (60, 2.5, 3.5, True),
        (20, 2.5, 3.5, False),
        (50, 2.0, 3.0, False),
    ]:
        def make_f3(lb=lookback, sl_m=sl_m, tr_m=tr_m, both_sides=both_sides):
            df = dfs["D1"]
            x = cache["D1"]
            c, h, l, a14 = x["c"], x["h"], x["l"], x["atr14"]
            hi_n = rolling_max_prior(h, lb)
            lo_n = rolling_min_prior(l, lb)
            sig = np.zeros(len(df), dtype=int)
            ex = np.zeros(len(df), dtype=int)
            lo_ex = rolling_min_prior(l, max(10, lb // 2))
            hi_ex = rolling_max_prior(h, max(10, lb // 2))
            for i in range(lb + 5, len(df)):
                if c[i] > hi_n[i] and c[i] > c[i - lb]:
                    sig[i] = 1
                elif both_sides and c[i] < lo_n[i] and c[i] < c[i - lb]:
                    sig[i] = -1
                if c[i] < lo_ex[i]:
                    ex[i] = 1
                elif c[i] > hi_ex[i]:
                    ex[i] = -1
            return lambda s, e, costs: simulate_signals(
                df, sig, sl_m * a14, None, tr_m, a14, exit_signals=ex, allow_short=both_sides, costs=costs, start_date=s, end_date=e
            )
        label = f"F3_TSMOM_D1(lb={lookback},sl={sl_m},tr={tr_m},{'LS' if both_sides else 'L'})"
        candidates.append((label, "D1", make_f3()))

    # --- Family 4: H1 Low-ADX Mean Reversion (Rubber-Band Snapback) ---
    for z_atr, adx_max, tp_m in [(2.2, 22, 1.5), (2.5, 25, 1.8)]:
        def make_f4(z_atr=z_atr, adx_max=adx_max, tp_m=tp_m):
            df = dfs["H1"]
            x = cache["H1"]
            c, e20, a14, adx14, r7, hrs = x["c"], x["ema20"], x["atr14"], x["adx14"], x["rsi7"], x["hours"]
            sig = np.zeros(len(df), dtype=int)
            for i in range(50, len(df)):
                if not (7 <= hrs[i] <= 19) or adx14[i] > adx_max or a14[i] <= 0:
                    continue
                z = (c[i] - e20[i]) / a14[i]
                if z < -z_atr and r7[i] < 25:
                    sig[i] = 1
                elif z > z_atr and r7[i] > 75:
                    sig[i] = -1
            return lambda s, e, costs: simulate_signals(
                df, sig, 1.5 * a14, tp_m, None, a14, max_hold_bars=18, costs=costs, start_date=s, end_date=e
            )
        label = f"F4_MeanRev_H1(z={z_atr},adx<{adx_max},tp={tp_m}R)"
        candidates.append((label, "H1", make_f4()))

    # --- Family 5: H1 Session Volatility Squeeze Breakout + Trend Alignment ---
    for sl_m, tp_m, tr_m in [(2.0, None, 2.8), (1.8, 2.5, None), (2.0, None, 3.2)]:
        def make_f5(sl_m=sl_m, tp_m=tp_m, tr_m=tr_m):
            df = dfs["H1"]
            x = cache["H1"]
            c, h, l, a14, e50, e200, hrs = x["c"], x["h"], x["l"], x["atr14"], x["ema50"], x["ema200"], x["hours"]
            # Squeeze: ATR14 < 0.85 * SMA(ATR14, 50)
            atr_ma = sma(a14, 50)
            hi12 = rolling_max_prior(h, 12)
            lo12 = rolling_min_prior(l, 12)
            sig = np.zeros(len(df), dtype=int)
            for i in range(210, len(df)):
                if not (7 <= hrs[i] <= 16) or np.isnan(atr_ma[i]):
                    continue
                if a14[i - 1] < 0.90 * atr_ma[i - 1]:
                    if c[i] > hi12[i] and e50[i] > e200[i]:
                        sig[i] = 1
                    elif c[i] < lo12[i] and e50[i] < e200[i]:
                        sig[i] = -1
            return lambda s, e, costs: simulate_signals(
                df, sig, sl_m * a14, tp_m, tr_m, a14, max_hold_bars=48, costs=costs, start_date=s, end_date=e
            )
        label = f"F5_VolSqueeze_H1(sl={sl_m},tp={tp_m},tr={tr_m})"
        candidates.append((label, "H1", make_f5()))

    # --- Family 6: H1 Liquidity Sweep & Reclaim (Wyckoff Spring / Upthrust) ---
    for lb, tp_m in [(20, 2.0), (30, 2.5)]:
        def make_f6(lb=lb, tp_m=tp_m):
            df = dfs["H1"]
            x = cache["H1"]
            c, h, l, o, a14, e200, hrs = x["c"], x["h"], x["l"], x["o"], x["atr14"], x["ema200"], x["hours"]
            hi_n = rolling_max_prior(h, lb)
            lo_n = rolling_min_prior(l, lb)
            sig = np.zeros(len(df), dtype=int)
            for i in range(205, len(df)):
                if not (7 <= hrs[i] <= 18):
                    continue
                # Spring: swept below prior lb low, closed back above it & bullish, aligned with EMA200
                if l[i] < lo_n[i] and c[i] > lo_n[i] and c[i] > o[i] and c[i] > e200[i]:
                    sig[i] = 1
                elif h[i] > hi_n[i] and c[i] < hi_n[i] and c[i] < o[i] and c[i] < e200[i]:
                    sig[i] = -1
            return lambda s, e, costs: simulate_signals(
                df, sig, 1.8 * a14, tp_m, None, a14, max_hold_bars=36, costs=costs, start_date=s, end_date=e
            )
        label = f"F6_SweepReclaim_H1(lb={lb},tp={tp_m}R)"
        candidates.append((label, "H1", make_f6()))

    # --- Family 7: H1 EMA20/50 Trend Pullback + ATR Trail (Higher Frequency than H4) ---
    for rsi_th, sl_m, tr_m, both_sides in [
        (40, 2.0, 3.0, True),
        (38, 2.2, 3.5, True),
        (40, 2.0, 3.5, False),
    ]:
        def make_f7(rsi_th=rsi_th, sl_m=sl_m, tr_m=tr_m, both_sides=both_sides):
            df = dfs["H1"]
            x = cache["H1"]
            c, o, e20, e50, e200, r14, a14, adx14, hrs = (
                x["c"], x["o"], x["ema20"], x["ema50"], x["ema200"], x["rsi14"], x["atr14"], x["adx14"], x["hours"]
            )
            sig = np.zeros(len(df), dtype=int)
            for i in range(205, len(df)):
                if not (7 <= hrs[i] <= 17) or adx14[i] < 18:
                    continue
                if e50[i] > e200[i] and c[i] > e200[i]:
                    if r14[i - 1] < rsi_th and c[i] > e20[i] and c[i] > o[i]:
                        sig[i] = 1
                elif both_sides and e50[i] < e200[i] and c[i] < e200[i]:
                    if r14[i - 1] > (100 - rsi_th) and c[i] < e20[i] and c[i] < o[i]:
                        sig[i] = -1
            return lambda s, e, costs: simulate_signals(
                df, sig, sl_m * a14, None, tr_m, a14, max_hold_bars=72, allow_short=both_sides, costs=costs, start_date=s, end_date=e
            )
        label = f"F7_TrendPullback_H1(rsi={rsi_th},tr={tr_m},{'LS' if both_sides else 'L'})"
        candidates.append((label, "H1", make_f7()))

    return candidates


def main():
    dfs = {tf: load_df(tf) for tf in ("D1", "H4", "H1")}
    candidates = build_candidates(dfs)
    base_costs = SimCosts()

    print("=" * 115)
    print("PHASE 1 — IN-SAMPLE SCREEN ONLY (2015-01-01 -> 2022-12-31; H1 starts 2016-09-28) | OOS 2023-2026 LOCKED!")
    print("=" * 115)
    header = f"{'Strategy':48s} | {'Trd':>4s} | {'Win%':>5s} | {'PF':>5s} | {'TotR':>7s} | {'Ret%':>7s} | {'DD%':>5s} | {'95% CI (R)':>17s} | {'NoTop3':>6s}"
    print(header)
    print("-" * len(header))

    is_results = []
    for name, tf, fn in candidates:
        res = fn("2015-01-01", "2022-12-31", base_costs)
        is_results.append((name, tf, fn, res))

    is_results.sort(key=lambda item: (item[3]["ci_pos"], item[3]["pf"], item[3]["total_r"]), reverse=True)
    for name, tf, _, r in is_results:
        ci_str = f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
        flag = "*" if r["ci_pos"] and r["pf"] >= 1.2 else " "
        print(
            f"{flag}{name:47s} | {r['trades']:4d} | {r['win_rate']:5.1f} | {r['pf']:5.2f} | "
            f"{r['total_r']:+7.1f} | {r['return_pct']:+6.1f}% | {r['max_dd_pct']:5.1f} | {ci_str:>17s} | {r['no_top3_r']:+6.1f}"
        )


if __name__ == "__main__":
    main()
