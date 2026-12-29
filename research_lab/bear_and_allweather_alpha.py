"""Bear-Regime Shorts & All-Weather Strategy Discovery Across All 26 Live MT5 Symbols.

Specifically tests strategies that CAN trade when XAUUSD, US500, and USTEC are BELOW D1 SMA200:
1. Bear-Regime Dead-Cat Rally Shorts (Close < D1 SMA200):
   - B1_H4_BearRallyShort:     D1 < SMA200, H4 RSI(3) > 85, exit < H4 SMA(5), SL 2.5 ATR
   - B2_D1_BearRallyShort:     D1 < SMA200, D1 RSI(2) > 85 & IBS > 0.80, exit < prev low, SL 2.5 ATR
   - B3_H1_BearPullbackShort:  D1 < SMA200 & EMA50 < SMA200, H1 prev RSI7 > 70 then close < open & < EMA20 (7-17 UTC), 3.0 ATR Trail
   - B4_H4_BearDonchianShort:  D1 < SMA200, H4 close < 40-bar low, 3.0 ATR Trail
   - B5_D1_BearBreakoutShort:  D1 < SMA200, D1 close < 20-day low, 3.0 ATR Trail
2. All-Weather / No-SMA200 Long Mean-Reversion & Seasonality:
   - AW1_D1_TurnOfMonth_NoFilter: D1 day >= 28 -> day 4 (no SMA200 filter)
   - AW2_D1_ExtremePanic_L:       No SMA200 filter, D1 RSI(2) < 5 & IBS < 0.20, exit > prev high, SL 2.5 ATR
   - AW3_H4_ExtremePanic_L:       No SMA200 filter, H4 RSI(3) < 8 & IBS < 0.20, exit > SMA(5), SL 2.5 ATR
   - AW4_D1_SMA50_IBS_RSI2_L:     Faster D1 SMA50 filter + IBS < 0.25 & RSI(2) < 25, exit > prev high
   - AW5_H4_SMA50_RSI3_L:         Faster D1 SMA50 filter + H4 RSI(3) < 15, exit > SMA(5)
3. Also tracks trade count specifically during 2026-09-01..2026-12-14 (current bear phase!).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strategy_discovery import atr, ema, rolling_max_prior, rolling_min_prior, rsi, sma
from phase2_in_sample import align_daily_to_intraday
from multi_asset_monthly_discovery import DATA_DIR, load_asset_data, simulate_asset, summarize_monthly
from deep_alpha_discovery import FX_JPY, FX_RANGE, INDICES, METALS, cost_model

ALL_SYMS = INDICES | METALS | FX_RANGE | FX_JPY | {"GBPUSD"}


def run_rule(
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

    if rule == "B1_H4_BearRallyShort":
        if sym not in ALL_SYMS or h4 is None or d1 is None or len(h4) < 300 or len(d1) < 220:
            return []
        dm = align_daily_to_intraday(h4, d1)
        c, h, l = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy()
        a14, s5, r3 = atr(h, l, c, 14), sma(c, 5), rsi(c, 3)
        dc, ds200 = dm["d1_close"], dm["d1_sma200"]
        sig, ex = np.zeros(len(h4), dtype=int), np.zeros(len(h4), dtype=int)
        for i in range(40, len(h4)):
            if np.isnan(ds200[i]) or np.isnan(s5[i]):
                continue
            if c[i] < s5[i]:
                ex[i] = 1
            if dc[i] < ds200[i] and r3[i] > 85.0:
                sig[i] = -1
        return simulate_asset(h4, sig, 2.5 * a14, None, None, a14, ex, 12, cm, start_date, end_date, sym, rule)

    if rule == "B2_D1_BearRallyShort":
        if sym not in ALL_SYMS or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200, r2 = atr(h, l, c, 14), sma(c, 200), rsi(c, 2)
        ibs = (c - l) / np.where((h - l) > 0, h - l, 1e-9)
        sig, ex = np.zeros(len(d1), dtype=int), np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]):
                continue
            if c[i] < l[i - 1]:
                ex[i] = 1
            if c[i] < s200[i] and r2[i] > 85.0 and ibs[i] > 0.75:
                sig[i] = -1
        return simulate_asset(d1, sig, 2.5 * a14, None, None, a14, ex, 7, cm, start_date, end_date, sym, rule)

    if rule == "B3_H1_BearPullbackShort":
        if sym not in ALL_SYMS or h1 is None or d1 is None or len(h1) < 300 or len(d1) < 220:
            return []
        dm = align_daily_to_intraday(h1, d1)
        c, h, l, o = h1["close"].to_numpy(), h1["high"].to_numpy(), h1["low"].to_numpy(), h1["open"].to_numpy()
        a14, e20, r7 = atr(h, l, c, 14), ema(c, 20), rsi(c, 7)
        hrs = h1["dt"].dt.hour.to_numpy()
        dc, de50, ds200 = dm["d1_close"], dm["d1_ema50"], dm["d1_sma200"]
        sig = np.zeros(len(h1), dtype=int)
        for i in range(60, len(h1)):
            if np.isnan(ds200[i]) or not (7 <= hrs[i] <= 17):
                continue
            if dc[i] < ds200[i] and de50[i] < ds200[i]:
                if r7[i - 1] > 70.0 and c[i] < o[i] and c[i] < e20[i]:
                    sig[i] = -1
        return simulate_asset(h1, sig, 2.0 * a14, None, 3.0, a14, None, 48, cm, start_date, end_date, sym, rule)

    if rule == "B4_H4_BearDonchianShort":
        if sym not in ALL_SYMS or h4 is None or d1 is None or len(h4) < 300 or len(d1) < 220:
            return []
        dm = align_daily_to_intraday(h4, d1)
        c, h, l = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy()
        a14, lo40 = atr(h, l, c, 14), rolling_min_prior(l, 40)
        dc, ds200 = dm["d1_close"], dm["d1_sma200"]
        sig = np.zeros(len(h4), dtype=int)
        for i in range(60, len(h4)):
            if np.isnan(ds200[i]) or np.isnan(lo40[i]):
                continue
            if dc[i] < ds200[i] and c[i] < lo40[i]:
                sig[i] = -1
        return simulate_asset(h4, sig, 2.0 * a14, None, 3.0, a14, None, None, cm, start_date, end_date, sym, rule)

    if rule == "B5_D1_BearBreakoutShort":
        if sym not in ALL_SYMS or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200, lo20 = atr(h, l, c, 14), sma(c, 200), rolling_min_prior(l, 20)
        sig = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]) or np.isnan(lo20[i]):
                continue
            if c[i] < s200[i] and c[i] < lo20[i]:
                sig[i] = -1
        return simulate_asset(d1, sig, 2.0 * a14, None, 3.0, a14, None, None, cm, start_date, end_date, sym, rule)

    if rule == "AW1_D1_TurnOfMonth_NoFilter":
        if sym not in (INDICES | METALS) or d1 is None or len(d1) < 100:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14 = atr(h, l, c, 14)
        days = d1["dt"].dt.day.to_numpy()
        sig, ex = np.zeros(len(d1), dtype=int), np.zeros(len(d1), dtype=int)
        for i in range(20, len(d1)):
            if days[i] >= 28:
                sig[i] = 1
            if 4 <= days[i] <= 10:
                ex[i] = 1
        return simulate_asset(d1, sig, 3.0 * a14, None, None, a14, ex, 8, cm, start_date, end_date, sym, rule)

    if rule == "AW2_D1_ExtremePanic_L":
        if sym not in (INDICES | METALS) or d1 is None or len(d1) < 100:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, r2 = atr(h, l, c, 14), rsi(c, 2)
        ibs = (c - l) / np.where((h - l) > 0, h - l, 1e-9)
        sig, ex = np.zeros(len(d1), dtype=int), np.zeros(len(d1), dtype=int)
        for i in range(25, len(d1)):
            if c[i] > h[i - 1]:
                ex[i] = 1
            if r2[i] < 10.0 and ibs[i] < 0.20:
                sig[i] = 1
        return simulate_asset(d1, sig, 2.5 * a14, None, None, a14, ex, 7, cm, start_date, end_date, sym, rule)

    if rule == "AW3_H4_ExtremePanic_L":
        if sym not in (INDICES | METALS) or h4 is None or len(h4) < 100:
            return []
        c, h, l = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy()
        a14, s5, r3 = atr(h, l, c, 14), sma(c, 5), rsi(c, 3)
        ibs = (c - l) / np.where((h - l) > 0, h - l, 1e-9)
        sig, ex = np.zeros(len(h4), dtype=int), np.zeros(len(h4), dtype=int)
        for i in range(25, len(h4)):
            if np.isnan(s5[i]):
                continue
            if c[i] > s5[i]:
                ex[i] = 1
            if r3[i] < 10.0 and ibs[i] < 0.25:
                sig[i] = 1
        return simulate_asset(h4, sig, 2.5 * a14, None, None, a14, ex, 12, cm, start_date, end_date, sym, rule)

    if rule == "AW4_D1_SMA50_IBS_RSI2_L":
        if sym not in (INDICES | METALS) or d1 is None or len(d1) < 100:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s50, r2 = atr(h, l, c, 14), sma(c, 50), rsi(c, 2)
        ibs = (c - l) / np.where((h - l) > 0, h - l, 1e-9)
        sig, ex = np.zeros(len(d1), dtype=int), np.zeros(len(d1), dtype=int)
        for i in range(60, len(d1)):
            if np.isnan(s50[i]):
                continue
            if c[i] > h[i - 1]:
                ex[i] = 1
            if c[i] > s50[i] and ibs[i] < 0.25 and r2[i] < 25.0:
                sig[i] = 1
        return simulate_asset(d1, sig, 2.5 * a14, None, None, a14, ex, 7, cm, start_date, end_date, sym, rule)

    if rule == "AW5_H4_SMA50_RSI3_L":
        if sym not in (INDICES | METALS) or h4 is None or d1 is None or len(h4) < 300 or len(d1) < 100:
            return []
        dm = align_daily_to_intraday(h4, d1)
        # align_daily_to_intraday gives d1_ema50 causally!
        c, h, l = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy()
        a14, s5, r3 = atr(h, l, c, 14), sma(c, 5), rsi(c, 3)
        dc, de50 = dm["d1_close"], dm["d1_ema50"]
        sig, ex = np.zeros(len(h4), dtype=int), np.zeros(len(h4), dtype=int)
        for i in range(40, len(h4)):
            if np.isnan(de50[i]) or np.isnan(s5[i]):
                continue
            if c[i] > s5[i]:
                ex[i] = 1
            if dc[i] > de50[i] and r3[i] < 15.0:
                sig[i] = 1
        return simulate_asset(h4, sig, 2.5 * a14, None, None, a14, ex, 12, cm, start_date, end_date, sym, rule)

    return []


def main() -> None:
    manifest = json.loads((DATA_DIR / "deep_universe_manifest.json").read_text(encoding="utf-8"))
    all_frames = load_asset_data(manifest)

    rules = [
        "B1_H4_BearRallyShort",
        "B2_D1_BearRallyShort",
        "B3_H1_BearPullbackShort",
        "B4_H4_BearDonchianShort",
        "B5_D1_BearBreakoutShort",
        "AW1_D1_TurnOfMonth_NoFilter",
        "AW2_D1_ExtremePanic_L",
        "AW3_H4_ExtremePanic_L",
        "AW4_D1_SMA50_IBS_RSI2_L",
        "AW5_H4_SMA50_RSI3_L",
    ]

    print("=" * 126)
    print("BEAR & ALL-WEATHER GATE 1 — IN-SAMPLE (<= 2022-12-31) ACROSS ALL 26 SYMBOLS & 10 FAMILIES")
    print("=" * 126)
    is_cands = []
    for sym, meta in manifest.items():
        if sym == "USTEC":
            continue
        frames = all_frames[sym]
        for rule in rules:
            tr = run_rule(sym, meta, frames, rule, None, "2022-12-31", 1.0)
            s = summarize_monthly(tr, 0.0075, -0.05)
            min_tr = 30 if ("_D1_" in rule and not rule.startswith("AW1")) else 20 if rule.startswith("AW1") else 50
            if s["trades"] >= min_tr and s["pf"] >= 1.22 and s["no_top3_r"] > 0 and s["max_dd_pct"] < 15.0:
                is_cands.append((sym, rule, s))
    is_cands.sort(key=lambda x: x[2]["pf"], reverse=True)
    for sym, rule, s in is_cands:
        print(f"*{rule:<28} x {sym:<7} | Trd={s['trades']:4d} | Win={s['win_rate']:5.1f}% | PF={s['pf']:4.2f} | R={s['total_r']:+6.1f} | NoT3={s['no_top3_r']:+6.1f} | DD={s['max_dd_pct']:4.1f}%")
    print(f"\nBear/All-Weather IS Finalists: {len(is_cands)}")

    print("\n" + "=" * 140)
    print("BEAR & ALL-WEATHER GATE 2 — HELD-OUT OOS (2023-2026) + 2x STRESS + FULL CI95 + LATE-2026 BEAR ACTIVITY (Sep-Dec 2026)")
    print("=" * 140)
    print(f"{'Rule x Symbol':<38} | {'ISPF':>4} | {'OOS#':>4} | {'Win%':>5} | {'OOSPF':>5} | {'2xPF':>5} | {'Full CI95':>15} | {'Q4_26#':>6} | {'Mgn$':>5} | Gate")
    print("-" * 130)

    winners = []
    for sym, rule, is_s in is_cands:
        meta, frames = manifest[sym], all_frames[sym]
        tr_oos = run_rule(sym, meta, frames, rule, "2023-01-01", None, 1.0)
        tr_2x = run_rule(sym, meta, frames, rule, "2023-01-01", None, 2.0)
        tr_full = run_rule(sym, meta, frames, rule, None, None, 1.0)
        s_oos = summarize_monthly(tr_oos, 0.0075, -0.05)
        s_2x = summarize_monthly(tr_2x, 0.0075, -0.05)
        s_full = summarize_monthly(tr_full, 0.0075, -0.05)
        q4_26 = sum(1 for t in tr_oos if t["month"] >= "2026-09")
        mgn = float(meta.get("margin_min_lot") or 0.0)
        min_oos = 10 if "_D1_" in rule else 20
        passed = (
            s_oos["trades"] >= min_oos
            and s_oos["pf"] >= 1.18
            and s_2x["pf"] >= 1.10
            and s_full["ci_pos"]
            and mgn <= 70.0
        )
        ci_str = f"[{s_full['ci95'][0]:+.2f},{s_full['ci95'][1]:+.2f}]"
        print(
            f" {rule:<27} x {sym:<7} | {is_s['pf']:4.2f} | {s_oos['trades']:4d} | {s_oos['win_rate']:5.1f} | "
            f"{s_oos['pf']:5.2f} | {s_2x['pf']:5.2f} | {ci_str:>15} | {q4_26:6d} | {mgn:5.1f} | {'PASS' if passed else 'FAIL'}"
        )
        if passed:
            winners.append((sym, rule, is_s, s_oos, s_2x, s_full, q4_26))

    if winners:
        print("\n--- USTEC Cross-Asset Check for Bear/All-Weather Winners ---")
        for _, rule, *_ in winners:
            tr = run_rule("USTEC", manifest["USTEC"], all_frames["USTEC"], rule, "2023-01-01", None, 1.0)
            tr2 = run_rule("USTEC", manifest["USTEC"], all_frames["USTEC"], rule, "2023-01-01", None, 2.0)
            s = summarize_monthly(tr, 0.0075, -0.05)
            s2 = summarize_monthly(tr2, 0.0075, -0.05)
            q4 = sum(1 for t in tr if t["month"] >= "2026-09")
            print(f"  {rule:<27} x USTEC | OOS#={s['trades']:3d} Win={s['win_rate']:5.1f}% PF={s['pf']:.2f} 2xPF={s2['pf']:.2f} Q4_26#={q4} CI95={s['ci95']}")


if __name__ == "__main__":
    main()
