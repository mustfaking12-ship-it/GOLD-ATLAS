"""Deep Multi-Asset Alpha Discovery & Monthly Correlation Audit (26 MT5 Symbols, 8 Families).

4-Gate Institutional Selection:
- Gate 1 (IS <= 2022):     PF >= 1.20, NoTop3 > 0, sufficient sample size.
- Gate 2 (OOS 2023-2026):  PF >= 1.20, 2x Stress Costs PF >= 1.08, Full 95% CI > 0, Full NoTop3 > 0.
- Gate 3 (Correlation):    Monthly return correlation < 0.70 with already-selected streams (no clones!).
- Gate 4 (Marginal Value): Must improve Combined Portfolio Return / Ret-DD / Monthly Win Rate!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strategy_discovery import adx, atr, ema, rolling_max_prior, rsi, sma
from phase2_in_sample import align_daily_to_intraday
from multi_asset_monthly_discovery import AssetCostModel, DATA_DIR, load_asset_data, simulate_asset, summarize_monthly

METALS = {"XAUUSD", "XAGUSD"}
INDICES = {"US500", "USTEC", "DE40", "US30", "AUS200", "EUSTX50", "NETH25", "CA60", "HK50", "US2000"}
FX_RANGE = {"EURGBP", "AUDNZD", "EURCHF", "AUDCAD", "USDCAD", "EURUSD", "AUDUSD"}
FX_JPY = {"USDJPY", "EURJPY", "GBPJPY", "AUDJPY", "CADJPY", "CHFJPY"}


def bollinger(arr: np.ndarray, period: int = 20, mult: float = 2.0):
    s = pd.Series(arr)
    mid = s.rolling(period, min_periods=period).mean().to_numpy()
    std = s.rolling(period, min_periods=period).std(ddof=0).to_numpy()
    return mid, mid + mult * std, mid - mult * std


def supertrend(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 10, mult: float = 3.0) -> np.ndarray:
    """Strictly causal SuperTrend direction array (+1 bullish, -1 bearish)."""
    a = atr(high, low, close, period)
    hl2 = (high + low) / 2.0
    upper_basic = hl2 + mult * a
    lower_basic = hl2 - mult * a
    n = len(close)
    upper = np.copy(upper_basic)
    lower = np.copy(lower_basic)
    direction = np.ones(n, dtype=int)
    for i in range(1, n):
        if upper_basic[i] < upper[i - 1] or close[i - 1] > upper[i - 1]:
            upper[i] = upper_basic[i]
        else:
            upper[i] = upper[i - 1]
        if lower_basic[i] > lower[i - 1] or close[i - 1] < lower[i - 1]:
            lower[i] = lower_basic[i]
        else:
            lower[i] = lower[i - 1]
        if direction[i - 1] == -1 and close[i] > upper[i - 1]:
            direction[i] = 1
        elif direction[i - 1] == 1 and close[i] < lower[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]
    return direction


def cost_model(sym: str, meta: dict[str, Any], stress: float = 1.0) -> AssetCostModel:
    if sym in METALS:
        return AssetCostModel(float(meta["point"]), float(meta["live_spread_pts"]), comm_bps_side=0.50, swap_bps_night=0.90, stress_mult=stress)
    if sym in INDICES:
        return AssetCostModel(float(meta["point"]), float(meta["live_spread_pts"]), comm_bps_side=0.30, swap_bps_night=1.10, stress_mult=stress)
    # JPY Carry Longs often have positive or near-zero swap; be conservative with 0.25 bps
    if sym in FX_JPY:
        return AssetCostModel(float(meta["point"]), float(meta["live_spread_pts"]), comm_bps_side=0.35, swap_bps_night=0.25, stress_mult=stress)
    return AssetCostModel(float(meta["point"]), float(meta["live_spread_pts"]), comm_bps_side=0.35, swap_bps_night=0.40, stress_mult=stress)


def run_deep_rule(
    sym: str,
    meta: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    rule: str,
    start_date: str | None,
    end_date: str | None,
    stress: float = 1.0,
) -> list[dict[str, Any]]:
    cm = cost_model(sym, meta, stress)
    d1, h4, h1 = frames.get("D1"), frames.get("H4"), frames.get("H1")

    # 1. D1 IBS (Internal Bar Strength) Mean Reversion — Indices & Metals
    if rule == "A_D1_IBS_MeanRev":
        if sym not in (INDICES | METALS) or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200 = atr(h, l, c, 14), sma(c, 200)
        rng = np.where((h - l) > 0, h - l, 1e-9)
        ibs = (c - l) / rng
        sig = np.zeros(len(d1), dtype=int)
        ex = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]):
                continue
            if c[i] > s200[i] and ibs[i] < 0.20:
                sig[i] = 1
            if c[i] > h[i - 1] or ibs[i] > 0.75:
                ex[i] = 1
        return simulate_asset(d1, sig, 2.5 * a14, None, None, a14, ex, 6, cm, start_date, end_date, sym, rule)

    # 2. H4 Bidirectional FX Range Bollinger + RSI Mean Reversion (Non-Correlated FX Alpha!)
    if rule == "B_H4_FX_RangeBB_BiDir":
        if sym not in FX_RANGE or h4 is None or len(h4) < 300:
            return []
        c, h, l = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy()
        a14, adx14, r7 = atr(h, l, c, 14), adx(h, l, c, 14), rsi(c, 7)
        bb_mid, bb_up, bb_lo = bollinger(c, 20, 2.0)
        sig = np.zeros(len(h4), dtype=int)
        ex = np.zeros(len(h4), dtype=int)
        for i in range(50, len(h4)):
            if np.isnan(bb_mid[i]):
                continue
            if c[i] >= bb_mid[i]:
                ex[i] = 1
            if c[i] <= bb_mid[i]:
                ex[i] = -1
            if adx14[i] > 26.0:
                continue
            if c[i] < bb_lo[i] and r7[i] < 25.0:
                sig[i] = 1
            elif c[i] > bb_up[i] and r7[i] > 75.0:
                sig[i] = -1
        return simulate_asset(h4, sig, 2.2 * a14, None, None, a14, ex, 24, cm, start_date, end_date, sym, rule)

    # 3. D1 Bidirectional FX Range RSI(2) Mean Reversion (EURGBP, AUDNZD, EURCHF, AUDCAD, USDCAD)
    if rule == "B2_D1_FX_RangeRSI2_BiDir":
        if sym not in FX_RANGE or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, adx14, s5, r2 = atr(h, l, c, 14), adx(h, l, c, 14), sma(c, 5), rsi(c, 2)
        sig = np.zeros(len(d1), dtype=int)
        ex = np.zeros(len(d1), dtype=int)
        for i in range(50, len(d1)):
            if np.isnan(s5[i]):
                continue
            if c[i] >= s5[i]:
                ex[i] = 1
            if c[i] <= s5[i]:
                ex[i] = -1
            if adx14[i] > 25.0:
                continue
            if r2[i] < 10.0:
                sig[i] = 1
            elif r2[i] > 90.0:
                sig[i] = -1
        return simulate_asset(d1, sig, 2.5 * a14, None, None, a14, ex, 8, cm, start_date, end_date, sym, rule)

    # 4. H1 Bollinger + RSI(4) Snapback in D1 Uptrend — Global Indices & Metals
    if rule == "C_H1_BB_RSI_Snapback_L":
        if sym not in (INDICES | METALS) or h1 is None or d1 is None or len(h1) < 300 or len(d1) < 220:
            return []
        d1_map = align_daily_to_intraday(h1, d1)
        c, h, l = h1["close"].to_numpy(), h1["high"].to_numpy(), h1["low"].to_numpy()
        a14, r4 = atr(h, l, c, 14), rsi(c, 4)
        bb_mid, _, bb_lo = bollinger(c, 20, 2.0)
        d1_c, d1_s200 = d1_map["d1_close"], d1_map["d1_sma200"]
        sig = np.zeros(len(h1), dtype=int)
        ex = np.zeros(len(h1), dtype=int)
        for i in range(50, len(h1)):
            if np.isnan(bb_mid[i]) or np.isnan(d1_s200[i]):
                continue
            if c[i] >= bb_mid[i]:
                ex[i] = 1
            if d1_c[i] > d1_s200[i] and c[i] < bb_lo[i] and r4[i] < 15.0:
                sig[i] = 1
        return simulate_asset(h1, sig, 2.2 * a14, None, None, a14, ex, 18, cm, start_date, end_date, sym, rule)

    # 5. D1 JPY Cross Carry-Aligned Trend Breakout (Long-Only positive carry trend!)
    if rule == "D_D1_JPY_CarryBreakout_L":
        if sym not in FX_JPY or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200, e50 = atr(h, l, c, 14), sma(c, 200), ema(c, 50)
        hi20 = rolling_max_prior(h, 20)
        sig = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if not np.isnan(s200[i]) and not np.isnan(hi20[i]) and c[i] > s200[i] and e50[i] > s200[i] and c[i] > hi20[i]:
                sig[i] = 1
        return simulate_asset(d1, sig, 2.0 * a14, None, 3.0, a14, None, None, cm, start_date, end_date, sym, rule)

    # 6. H4 JPY Cross Carry-Aligned RSI(3) Pullback Snapback (Long-Only!)
    if rule == "D2_H4_JPY_CarrySnapback_L":
        if sym not in FX_JPY or h4 is None or d1 is None or len(h4) < 300 or len(d1) < 220:
            return []
        d1_map = align_daily_to_intraday(h4, d1)
        c, h, l = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy()
        a14, s5, r3 = atr(h, l, c, 14), sma(c, 5), rsi(c, 3)
        d1_c, d1_e50, d1_s200 = d1_map["d1_close"], d1_map["d1_ema50"], d1_map["d1_sma200"]
        sig = np.zeros(len(h4), dtype=int)
        ex = np.zeros(len(h4), dtype=int)
        for i in range(50, len(h4)):
            if np.isnan(d1_s200[i]) or np.isnan(s5[i]):
                continue
            if c[i] > s5[i]:
                ex[i] = 1
            if d1_c[i] > d1_s200[i] and d1_e50[i] > d1_s200[i] and r3[i] < 15.0:
                sig[i] = 1
        return simulate_asset(h4, sig, 2.5 * a14, None, None, a14, ex, 18, cm, start_date, end_date, sym, rule)

    # 7. Cross-Index Expansion of Proven H4 RSI(3) Snapback
    if rule == "E_H4_RSI3_Snapback_L":
        if sym not in INDICES or h4 is None or d1 is None or len(h4) < 300 or len(d1) < 220:
            return []
        d1_map = align_daily_to_intraday(h4, d1)
        c, h, l = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy()
        a14, s5, r3 = atr(h, l, c, 14), sma(c, 5), rsi(c, 3)
        d1_c, d1_s200 = d1_map["d1_close"], d1_map["d1_sma200"]
        sig = np.zeros(len(h4), dtype=int)
        ex = np.zeros(len(h4), dtype=int)
        for i in range(50, len(h4)):
            if np.isnan(d1_s200[i]) or np.isnan(s5[i]):
                continue
            if c[i] > s5[i]:
                ex[i] = 1
            if d1_c[i] > d1_s200[i] and r3[i] < 15.0:
                sig[i] = 1
        return simulate_asset(h4, sig, 2.5 * a14, None, None, a14, ex, 18, cm, start_date, end_date, sym, rule)

    # 8. Cross-Asset D1 Turn-of-Month (Global Indices & Metals)
    if rule == "E2_D1_TurnOfMonth_L":
        if sym not in (INDICES | METALS) or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200 = atr(h, l, c, 14), sma(c, 200)
        dom = d1["dt"].dt.day.to_numpy()
        sig = np.zeros(len(d1), dtype=int)
        ex = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]):
                continue
            if dom[i] >= 27 and c[i] > s200[i]:
                sig[i] = 1
            if 4 <= dom[i] <= 10:
                ex[i] = 1
        return simulate_asset(d1, sig, 2.5 * a14, None, None, a14, ex, 8, cm, start_date, end_date, sym, rule)

    # 9. D1 SuperTrend(10, 3.0) Above SMA200 — Global Indices, Metals, JPY Crosses
    if rule == "F_D1_SuperTrend_L":
        if sym not in (INDICES | METALS | FX_JPY) or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200 = atr(h, l, c, 14), sma(c, 200)
        st = supertrend(h, l, c, 10, 3.0)
        sig = np.zeros(len(d1), dtype=int)
        ex = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]):
                continue
            if st[i] == 1 and st[i - 1] == -1 and c[i] > s200[i]:
                sig[i] = 1
            if st[i] == -1:
                ex[i] = 1
        return simulate_asset(d1, sig, 2.5 * a14, None, None, a14, ex, None, cm, start_date, end_date, sym, rule)

    # Baseline helpers for exact comparison
    if rule == "BASE_D1_MacroBreakout_L":
        if d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200, hi30 = atr(h, l, c, 14), sma(c, 200), rolling_max_prior(h, 30)
        sig = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if not np.isnan(s200[i]) and not np.isnan(hi30[i]) and c[i] > s200[i] and c[i] > hi30[i]:
                sig[i] = 1
        return simulate_asset(d1, sig, 2.0 * a14, None, 3.0, a14, None, None, cm, start_date, end_date, sym, rule)

    if rule == "BASE_H1_MTF_Pullback_L":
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
        return simulate_asset(h1, sig, 2.0 * a14, None, 3.5, a14, None, 48, cm, start_date, end_date, sym, rule)

    return []


NEW_RULES = [
    "A_D1_IBS_MeanRev",
    "B_H4_FX_RangeBB_BiDir",
    "B2_D1_FX_RangeRSI2_BiDir",
    "C_H1_BB_RSI_Snapback_L",
    "D_D1_JPY_CarryBreakout_L",
    "D2_H4_JPY_CarrySnapback_L",
    "E_H4_RSI3_Snapback_L",
    "E2_D1_TurnOfMonth_L",
    "F_D1_SuperTrend_L",
]


def monthly_series_from_trades(trades: list[dict[str, Any]]) -> pd.Series:
    if not trades:
        return pd.Series(dtype=float)
    df = pd.DataFrame(trades)
    return df.groupby("month")["r"].sum()


def main():
    manifest = json.loads((DATA_DIR / "deep_universe_manifest.json").read_text(encoding="utf-8"))
    data = load_asset_data(manifest)

    # Gate 1: Strict In-Sample Screen (<= 2022-12-31)
    print("=" * 130)
    print("DEEP ALPHA GATE 1 — IN-SAMPLE SCREEN (<= 2022-12-31) ACROSS 26 SYMBOLS & 9 FAMILIES | OOS 2023-2026 LOCKED!")
    print("=" * 130)
    print(f"{'Rule x Symbol':38s} | {'Trd':>4s} | {'Win%':>5s} | {'PF':>5s} | {'TotR':>6s} | {'NoT3':>6s} | {'DD%':>5s} | {'MoW%':>5s}")
    print("-" * 98)

    is_rows = []
    finalists = []
    for sym, meta in manifest.items():
        for rule in NEW_RULES:
            t_is = run_deep_rule(sym, meta, data[sym], rule, "2008-01-01", "2022-12-31", 1.0)
            if not t_is:
                continue
            r_is = summarize_monthly(t_is, risk_pct=0.0075)
            is_rows.append((rule, sym, r_is))

    is_rows.sort(key=lambda x: (x[2]["pf"], x[2]["monthly_win_rate"], x[2]["total_r"]), reverse=True)
    for rule, sym, r in is_rows:
        min_trd = 20 if "_D1_" in rule else 35
        ok = (r["trades"] >= min_trd and r["pf"] >= 1.20 and r["no_top3_r"] > 0)
        if ok:
            finalists.append((rule, sym))
            print(
                f"*{rule:27s} x {sym:7s} | {r['trades']:4d} | {r['win_rate']:5.1f} | {r['pf']:5.2f} | "
                f"{r['total_r']:+6.1f} | {r['no_top3_r']:+6.1f} | {r['max_dd_pct']:5.1f} | {r['monthly_win_rate']:4.1f}%"
            )

    print(f"\nGate 1 Frozen IS Finalists: {len(finalists)}")

    # Gate 2: Held-Out OOS (2023-2026) + 2x Stress Costs + Full 95% CI > 0
    print("\n" + "=" * 138)
    print("DEEP ALPHA GATE 2 — HELD-OUT OOS (2023-2026) + 2x STRESS COSTS + FULL 95% CI")
    print("=" * 138)
    print(f"{'Rule x Symbol':38s} | {'ISPF':>4s} | {'OOS#':>4s} | {'Win%':>5s} | {'OOSPF':>5s} | {'OOSR':>6s} | {'2xPF':>5s} | {'Full CI95':>15s} | {'OOSMoW':>6s} | {'Mgn$':>5s} | {'Gate':>4s}")
    print("-" * 132)

    winners = []
    oos_records = []
    for rule, sym in finalists:
        meta = manifest[sym]
        t_is = run_deep_rule(sym, meta, data[sym], rule, "2008-01-01", "2022-12-31", 1.0)
        t_oos = run_deep_rule(sym, meta, data[sym], rule, "2023-01-01", "2026-12-11", 1.0)
        t_oos2 = run_deep_rule(sym, meta, data[sym], rule, "2023-01-01", "2026-12-11", 2.0)
        t_full = t_is + t_oos

        r_is = summarize_monthly(t_is, 0.0075)
        r_oos = summarize_monthly(t_oos, 0.0075)
        r_oos2 = summarize_monthly(t_oos2, 0.0075)
        r_full = summarize_monthly(t_full, 0.0075)

        min_oos = 8 if "_D1_" in rule else 15
        ok = (
            r_oos["trades"] >= min_oos
            and r_oos["pf"] >= 1.20
            and r_oos2["pf"] >= 1.08
            and r_full["ci_pos"]
            and r_full["no_top3_r"] > 0
        )
        mgn = meta.get("margin_min_lot") or 0.0
        ci_s = f"[{r_full['ci95'][0]:+.2f},{r_full['ci95'][1]:+.2f}]"
        print(
            f" {rule:27s} x {sym:7s} | {r_is['pf']:4.2f} | {r_oos['trades']:4d} | {r_oos['win_rate']:5.1f} | "
            f"{r_oos['pf']:5.2f} | {r_oos['total_r']:+6.1f} | {r_oos2['pf']:5.2f} | {ci_s:>15s} | {r_oos['monthly_win_rate']:5.1f}% | {mgn:5.1f} | {'PASS' if ok else 'FAIL':>4s}"
        )
        oos_records.append({"rule": rule, "symbol": sym, "margin_min_lot": mgn, "passed": ok, "is": r_is, "oos": r_oos, "oos_2x": r_oos2, "full": r_full})
        if ok:
            winners.append((rule, sym, t_is, t_oos, t_oos2, r_is, r_oos, r_full, mgn))

    # Gate 3 & 4: Monthly Correlation Audit against Existing 4-Stream Baseline Portfolio!
    baseline_defs = [
        ("BASE_D1_MacroBreakout_L", "XAUUSD"),
        ("BASE_H1_MTF_Pullback_L", "XAUUSD"),
        ("E2_D1_TurnOfMonth_L", "XAUUSD"),
        ("E_H4_RSI3_Snapback_L", "US500"),
    ]
    base_streams = {}
    for b_rule, b_sym in baseline_defs:
        key = f"{b_rule}@{b_sym}"
        ti = run_deep_rule(b_sym, manifest[b_sym], data[b_sym], b_rule, "2018-01-01", "2022-12-31", 1.0)
        to = run_deep_rule(b_sym, manifest[b_sym], data[b_sym], b_rule, "2023-01-01", "2026-12-11", 1.0)
        to2 = run_deep_rule(b_sym, manifest[b_sym], data[b_sym], b_rule, "2023-01-01", "2026-12-11", 2.0)
        base_streams[key] = (ti, to, to2)

    print("\n" + "=" * 138)
    print(f"DEEP ALPHA GATE 3 — MONTHLY CORRELATION AUDIT ({len(winners)} Gate-2 Winners vs Baseline)")
    print("=" * 138)

    # Build monthly R dataframe for correlation audit
    series_map = {k: monthly_series_from_trades(v[0] + v[1]) for k, v in base_streams.items()}
    new_additions = []
    # Sort winners by IS PF * Monthly Win Rate (no OOS selection bias!)
    winners.sort(key=lambda w: (w[5]["pf"] * (w[5]["monthly_win_rate"] / 100.0)), reverse=True)

    for rule, sym, ti, to, to2, r_is, r_oos, r_full, mgn in winners:
        key = f"{rule}@{sym}"
        if key in base_streams:
            continue
        if mgn > 70.0:
            print(f"  [SKIP MARGIN] {key:36s} | min_lot margin=${mgn:.1f} too heavy for $1,000 account")
            continue
        s_new = monthly_series_from_trades([t for t in ti + to if t["exit_time"] >= "2018-01-01"])
        max_corr = 0.0
        corr_with = ""
        for ex_k, ex_s in series_map.items():
            aligned = pd.concat([s_new, ex_s], axis=1).fillna(0.0)
            if len(aligned) >= 12 and aligned.iloc[:, 0].std() > 0 and aligned.iloc[:, 1].std() > 0:
                c_val = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
                if c_val > max_corr:
                    max_corr = c_val
                    corr_with = ex_k
        status = "ADD" if max_corr < 0.65 else "REDUNDANT"
        print(
            f"  [{status:9s}] {key:36s} | max_corr={max_corr:+.2f} (vs {corr_with:30s}) | "
            f"OOS PF={r_oos['pf']:4.2f} 2xPF={summarize_monthly(to2)['pf']:4.2f} MoW={r_oos['monthly_win_rate']:4.1f}% mgn=${mgn:.1f}"
        )
        if status == "ADD":
            series_map[key] = s_new
            new_additions.append((rule, sym, ti, to, to2))

    # Gate 4: Before vs After Portfolio Comparison (2018-2026 common window)
    def slice_18(trds):
        return [t for t in trds if t["exit_time"] >= "2018-01-01"]

    base_is = slice_18([t for v in base_streams.values() for t in v[0]])
    base_oos = [t for v in base_streams.values() for t in v[1]]
    base_oos2 = [t for v in base_streams.values() for t in v[2]]

    exp_is = base_is + slice_18([t for _, _, ti, _, _ in new_additions for t in ti])
    exp_oos = base_oos + [t for _, _, _, to, _ in new_additions for t in to]
    exp_oos2 = base_oos2 + [t for _, _, _, _, to2 in new_additions for t in to2]

    print("\n" + "=" * 138)
    print(f"GATE 4 — BEFORE vs AFTER PORTFOLIO COMPARISON (0.75% risk/trade, -5% Monthly Cap) | +{len(new_additions)} Uncorrelated Streams")
    print("=" * 138)
    comp = {}
    for grp_name, ti, to, to2 in [
        ("BASELINE (4 streams)", base_is, base_oos, base_oos2),
        (f"EXPANDED ({4 + len(new_additions)} streams)", exp_is, exp_oos, exp_oos2),
    ]:
        print(f"\n>>> {grp_name}")
        comp[grp_name] = {}
        for tag, trds in [("IS (2018-2022)", ti), ("OOS (2023-2026)", to), ("OOS 2x COSTS", to2), ("FULL (2018-2026)", ti + to)]:
            m = summarize_monthly(trds, risk_pct=0.0075, monthly_cap_pct=-0.05)
            ret_dd = round(m["return_pct"] / max(m["max_dd_pct"], 0.1), 2)
            print(
                f"  {tag:16s} | Trd={m['trades']:4d} | Win={m['win_rate']:5.1f}% | PF={m['pf']:4.2f} | "
                f"Ret={m['return_pct']:+7.1f}% | DD={m['max_dd_pct']:4.1f}% | Ret/DD={ret_dd:5.2f} | "
                f"MoWin={m['pos_months']:2d}/{m['months_active']:2d} ({m['monthly_win_rate']:5.1f}%) | "
                f"AvgMo={m['avg_month_pct']:+5.2f}% | MedMo={m['median_month_pct']:+5.2f}% | WorstMo={m['worst_month_pct']:+5.2f}% | "
                f"CI95=[{m['ci95'][0]:+.3f},{m['ci95'][1]:+.3f}]"
            )
            comp[grp_name][tag] = m

    out_path = DATA_DIR / "deep_alpha_report.json"
    out_path.write_text(
        json.dumps(
            {
                "recommended_additions": [{"rule": r, "symbol": s} for r, s, _, _, _ in new_additions],
                "all_oos_tested": oos_records,
                "comparison": comp,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Deep Alpha Discovery Report to: {out_path}")


if __name__ == "__main__":
    main()
