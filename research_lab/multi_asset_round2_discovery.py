"""Round 2 — Asset-Class-Tailored Multi-Asset Monthly Consistency Discovery (Strict IS <= 2022 -> OOS 2023-2026).

Combines complementary payoff engines for high Monthly Win Rate:
- Equity Indices / Metals: High-win-rate RSI(2) Dip-in-Uptrend + Turn-of-Month + D1 Macro Breakout + H1 MTF Pullback
- Forex Majors / Crosses:  Bidirectional H4 Trend Snapback (high win rate to EMA20), D1 Trend Breakout, H1 Range Reversion
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strategy_discovery import adx, atr, ema, rolling_max_prior, rolling_min_prior, rsi, sma
from phase2_in_sample import align_daily_to_intraday
from multi_asset_monthly_discovery import (
    AssetCostModel, DATA_DIR, load_asset_data, simulate_asset, summarize_monthly
)

METALS = {"XAUUSD", "XAGUSD"}
INDICES = {"US500", "USTEC", "DE40"}
FOREX = {"EURUSD", "GBPUSD", "USDJPY", "EURJPY", "AUDUSD"}


def cost_for_symbol(sym: str, meta: dict[str, Any], stress_mult: float = 1.0) -> AssetCostModel:
    if sym in FOREX:
        return AssetCostModel(
            point=float(meta["point"]),
            live_spread_pts=float(meta["live_spread_pts"]),
            comm_bps_side=0.35,   # $7/lot round-trip standard ECN
            swap_bps_night=0.40,
            stress_mult=stress_mult,
        )
    if sym in INDICES:
        return AssetCostModel(
            point=float(meta["point"]),
            live_spread_pts=float(meta["live_spread_pts"]),
            comm_bps_side=0.30,
            swap_bps_night=1.10,
            stress_mult=stress_mult,
        )
    return AssetCostModel(
        point=float(meta["point"]),
        live_spread_pts=float(meta["live_spread_pts"]),
        comm_bps_side=0.50,
        swap_bps_night=0.90,
        stress_mult=stress_mult,
    )


def run_rule(
    sym: str,
    meta: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    rule_id: str,
    start_date: str | None,
    end_date: str | None,
    stress_mult: float = 1.0,
) -> list[dict[str, Any]]:
    cm = cost_for_symbol(sym, meta, stress_mult)
    d1, h4, h1 = frames.get("D1"), frames.get("H4"), frames.get("H1")

    # M1: Classic Institutional RSI(2) Dip-Buy in Uptrend (D1) -> High Win Rate (~65-75%), short 2-5d hold!
    if rule_id == "M1_D1_RSI2_DipBuy_L":
        if sym in FOREX or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200, s5, r2 = atr(h, l, c, 14), sma(c, 200), sma(c, 5), rsi(c, 2)
        sig = np.zeros(len(d1), dtype=int)
        ex = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]) or np.isnan(s5[i]):
                continue
            if c[i] > s200[i] and r2[i] < 15.0:
                sig[i] = 1
            if c[i] > s5[i]:
                ex[i] = 1
        return simulate_asset(d1, sig, 2.5 * a14, None, None, a14, ex, 10, cm, start_date, end_date, sym, rule_id)

    # M2: Turn-of-Month Institutional Rebalancing (D1, Day>=27 -> Day 4, > SMA200) -> Fires every month!
    if rule_id == "M2_D1_TurnOfMonth_L":
        if sym in FOREX or d1 is None or len(d1) < 230:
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
        return simulate_asset(d1, sig, 2.5 * a14, None, None, a14, ex, 8, cm, start_date, end_date, sym, rule_id)

    # M3: D1 Macro Breakout Trail (30d high > SMA200 + 3.0 ATR Trail) for Metals & Indices
    if rule_id == "M3_D1_MacroBreakout_L":
        if sym in FOREX or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200 = atr(h, l, c, 14), sma(c, 200)
        hi30 = rolling_max_prior(h, 30)
        sig = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if not np.isnan(s200[i]) and not np.isnan(hi30[i]) and c[i] > s200[i] and c[i] > hi30[i]:
                sig[i] = 1
        return simulate_asset(d1, sig, 2.0 * a14, None, 3.0, a14, None, None, cm, start_date, end_date, sym, rule_id)

    # M4: H1 MTF Pullback Trail (Long-only for Metals & Indices)
    if rule_id == "M4_H1_MTF_Pullback_L":
        if sym in FOREX or h1 is None or d1 is None or len(h1) < 300 or len(d1) < 220:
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
        return simulate_asset(h1, sig, 2.0 * a14, None, 3.5, a14, None, 48, cm, start_date, end_date, sym, rule_id)

    # M5: H4 RSI(3) Dip-Buy Snapback in Uptrend (Metals & Indices -> higher frequency than D1 RSI2!)
    if rule_id == "M5_H4_RSI3_Snapback_L":
        if sym in FOREX or h4 is None or d1 is None or len(h4) < 300 or len(d1) < 220:
            return []
        d1_map = align_daily_to_intraday(h4, d1)
        c, h, l = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy()
        a14, e20, s5, r3 = atr(h, l, c, 14), ema(c, 20), sma(c, 5), rsi(c, 3)
        d1_c, d1_s200 = d1_map["d1_close"], d1_map["d1_sma200"]
        sig = np.zeros(len(h4), dtype=int)
        ex = np.zeros(len(h4), dtype=int)
        for i in range(60, len(h4)):
            if np.isnan(d1_s200[i]) or np.isnan(s5[i]):
                continue
            if d1_c[i] > d1_s200[i] and r3[i] < 15.0:
                sig[i] = 1
            if c[i] > s5[i]:
                ex[i] = 1
        return simulate_asset(h4, sig, 2.5 * a14, None, None, a14, ex, 18, cm, start_date, end_date, sym, rule_id)

    # M6: Forex Bidirectional H4 Trend Snapback (High Win Rate: enter dip in D1 trend, exit at H4 SMA5 / EMA20!)
    if rule_id == "M6_FX_H4_TrendSnapback_BiDir":
        if sym not in FOREX or h4 is None or d1 is None or len(h4) < 300 or len(d1) < 220:
            return []
        d1_map = align_daily_to_intraday(h4, d1)
        c, h, l = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy()
        a14, s5, e20, r3 = atr(h, l, c, 14), sma(c, 5), ema(c, 20), rsi(c, 3)
        d1_c, d1_e50, d1_s200 = d1_map["d1_close"], d1_map["d1_ema50"], d1_map["d1_sma200"]
        sig = np.zeros(len(h4), dtype=int)
        ex = np.zeros(len(h4), dtype=int)
        for i in range(60, len(h4)):
            if np.isnan(d1_s200[i]) or np.isnan(s5[i]):
                continue
            if d1_c[i] > d1_s200[i] and d1_e50[i] > d1_s200[i] and r3[i] < 15.0:
                sig[i] = 1
            elif d1_c[i] < d1_s200[i] and d1_e50[i] < d1_s200[i] and r3[i] > 85.0:
                sig[i] = -1
            if c[i] > e20[i]:
                ex[i] = 1
            elif c[i] < e20[i]:
                ex[i] = -1
        return simulate_asset(h4, sig, 2.5 * a14, None, None, a14, ex, 24, cm, start_date, end_date, sym, rule_id)

    # M7: Forex Bidirectional D1 Trend Breakout + 2.5 ATR Trail
    if rule_id == "M7_FX_D1_TrendBreakout_BiDir":
        if sym not in FOREX or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200, e50 = atr(h, l, c, 14), sma(c, 200), ema(c, 50)
        hi20, lo20 = rolling_max_prior(h, 20), rolling_min_prior(l, 20)
        sig = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]) or np.isnan(hi20[i]):
                continue
            if c[i] > s200[i] and e50[i] > s200[i] and c[i] > hi20[i]:
                sig[i] = 1
            elif c[i] < s200[i] and e50[i] < s200[i] and c[i] < lo20[i]:
                sig[i] = -1
        return simulate_asset(d1, sig, 2.0 * a14, None, 2.5, a14, None, None, cm, start_date, end_date, sym, rule_id)

    # M8: Forex Bidirectional H4 Momentum Breakout + 2.5 ATR Trail (aligned with D1 trend)
    if rule_id == "M8_FX_H4_Breakout_BiDir":
        if sym not in FOREX or h4 is None or d1 is None or len(h4) < 300 or len(d1) < 220:
            return []
        d1_map = align_daily_to_intraday(h4, d1)
        c, h, l = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy()
        a14, adx14 = atr(h, l, c, 14), adx(h, l, c, 14)
        hi20, lo20 = rolling_max_prior(h, 20), rolling_min_prior(l, 20)
        d1_c, d1_e50, d1_s200 = d1_map["d1_close"], d1_map["d1_ema50"], d1_map["d1_sma200"]
        sig = np.zeros(len(h4), dtype=int)
        for i in range(60, len(h4)):
            if np.isnan(d1_s200[i]) or np.isnan(hi20[i]) or adx14[i] < 20.0:
                continue
            if d1_c[i] > d1_s200[i] and d1_e50[i] > d1_s200[i] and c[i] > hi20[i]:
                sig[i] = 1
            elif d1_c[i] < d1_s200[i] and d1_e50[i] < d1_s200[i] and c[i] < lo20[i]:
                sig[i] = -1
        return simulate_asset(h4, sig, 2.0 * a14, None, 2.8, a14, None, 48, cm, start_date, end_date, sym, rule_id)

    # M9: Forex H1 Mean-Reversion (Low-ADX Oversold/Overbought snapback to EMA20)
    if rule_id == "M9_FX_H1_MeanRevert_BiDir":
        if sym not in FOREX or h1 is None or len(h1) < 300:
            return []
        c, h, l = h1["close"].to_numpy(), h1["high"].to_numpy(), h1["low"].to_numpy()
        a14, e20, r3, adx14 = atr(h, l, c, 14), ema(c, 20), rsi(c, 3), adx(h, l, c, 14)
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
            if not (6 <= hrs[i] <= 20) or adx14[i] > 24.0:
                continue
            z = (c[i] - e20[i]) / a14[i]
            if z < -1.8 and r3[i] < 12.0:
                sig[i] = 1
            elif z > 1.8 and r3[i] > 88.0:
                sig[i] = -1
        return simulate_asset(h1, sig, 2.2 * a14, None, None, a14, ex, 18, cm, start_date, end_date, sym, rule_id)

    return []


RULES = [
    "M1_D1_RSI2_DipBuy_L",
    "M2_D1_TurnOfMonth_L",
    "M3_D1_MacroBreakout_L",
    "M4_H1_MTF_Pullback_L",
    "M5_H4_RSI3_Snapback_L",
    "M6_FX_H4_TrendSnapback_BiDir",
    "M7_FX_D1_TrendBreakout_BiDir",
    "M8_FX_H4_Breakout_BiDir",
    "M9_FX_H1_MeanRevert_BiDir",
]


def main():
    manifest = json.loads((DATA_DIR / "multi_asset_manifest.json").read_text(encoding="utf-8"))
    data = load_asset_data(manifest)

    print("=" * 128)
    print("ROUND 2 PHASE 1 — ASSET-CLASS-TAILORED IN-SAMPLE SCREEN (<= 2022-12-31) | OOS 2023-2026 LOCKED!")
    print("=" * 128)
    print(f"{'Rule x Symbol':42s} | {'Trd':>4s} | {'Win%':>5s} | {'PF':>5s} | {'TotR':>6s} | {'NoT3':>6s} | {'DD%':>5s} | {'MoWin%':>6s}")
    print("-" * 102)

    is_rows = []
    finalists = []
    for sym, meta in manifest.items():
        for rule in RULES:
            t_is = run_rule(sym, meta, data[sym], rule, "2008-01-01", "2022-12-31", 1.0)
            if not t_is:
                continue
            r_is = summarize_monthly(t_is, risk_pct=0.0075)
            is_rows.append((rule, sym, r_is))

    is_rows.sort(key=lambda x: (x[2]["pf"], x[2]["monthly_win_rate"], x[2]["total_r"]), reverse=True)
    for rule, sym, r in is_rows:
        min_trd = 20 if "D1_" in rule else 35
        ok_is = (r["trades"] >= min_trd and r["pf"] >= 1.20 and r["no_top3_r"] > 0)
        if ok_is:
            finalists.append((rule, sym))
        if ok_is or (r["trades"] >= 20 and r["pf"] >= 1.12):
            flag = "*" if ok_is else " "
            print(
                f"{flag}{rule:30s} x {sym:7s} | {r['trades']:4d} | {r['win_rate']:5.1f} | {r['pf']:5.2f} | "
                f"{r['total_r']:+6.1f} | {r['no_top3_r']:+6.1f} | {r['max_dd_pct']:5.1f} | {r['monthly_win_rate']:5.1f}%"
            )

    print(f"\nFrozen IS Finalists: {len(finalists)}")

    print("\n" + "=" * 138)
    print("ROUND 2 PHASE 2 — HELD-OUT OOS VALIDATION (2023-2026) + 2x COST STRESS TEST")
    print("=" * 138)
    print(f"{'Rule x Symbol':41s} | {'IS PF':>5s} | {'OOSTrd':>6s} | {'OOSWin':>6s} | {'OOSPF':>5s} | {'OOS R':>6s} | {'2xPF':>5s} | {'Full CI95':>15s} | {'OOSMoW':>6s} | {'Gate':>4s}")
    print("-" * 130)

    passed = []
    all_oos = []
    for rule, sym in finalists:
        meta = manifest[sym]
        t_is = run_rule(sym, meta, data[sym], rule, "2008-01-01", "2022-12-31", 1.0)
        t_oos = run_rule(sym, meta, data[sym], rule, "2023-01-01", "2026-12-11", 1.0)
        t_oos2 = run_rule(sym, meta, data[sym], rule, "2023-01-01", "2026-12-11", 2.0)
        t_full = t_is + t_oos

        r_is = summarize_monthly(t_is, risk_pct=0.0075)
        r_oos = summarize_monthly(t_oos, risk_pct=0.0075)
        r_oos2 = summarize_monthly(t_oos2, risk_pct=0.0075)
        r_full = summarize_monthly(t_full, risk_pct=0.0075)

        min_oos = 8 if "D1_" in rule else 15
        ok = (
            r_oos["trades"] >= min_oos
            and r_oos["pf"] >= 1.15
            and r_oos2["pf"] >= 1.05
            and r_full["ci_pos"]
            and r_full["no_top3_r"] > 0
        )
        ci_s = f"[{r_full['ci95'][0]:+.2f},{r_full['ci95'][1]:+.2f}]"
        print(
            f" {rule:30s} x {sym:7s} | {r_is['pf']:5.2f} | {r_oos['trades']:6d} | {r_oos['win_rate']:5.1f}% | "
            f"{r_oos['pf']:5.2f} | {r_oos['total_r']:+6.1f} | {r_oos2['pf']:5.2f} | {ci_s:>15s} | {r_oos['monthly_win_rate']:5.1f}% | {'PASS' if ok else 'FAIL':>4s}"
        )
        all_oos.append({"rule": rule, "symbol": sym, "passed": ok, "is": r_is, "oos": r_oos, "oos_2x": r_oos2, "full": r_full})
        if ok:
            passed.append((rule, sym, t_is, t_oos, t_oos2))

    print("\n" + "=" * 138)
    print(f"MULTI-ASSET MONTHLY CONSISTENCY PORTFOLIO ({len(passed)} OOS-Validated Streams Across Asset Classes)")
    print("=" * 138)
    for rule, sym, _, _, _ in passed:
        print(f"  + {rule:30s} x {sym}")

    # Evaluate portfolio on common multi-asset window (2018-07-01 -> 2026-12-11 so all H1/H4/D1 streams active!)
    def filter_from(trds, start_iso):
        return [t for t in trds if t["exit_time"] >= start_iso]

    comb_is_all = [t for _, _, tis, _, _ in passed for t in tis]
    comb_is_recent = filter_from(comb_is_all, "2018-07-01")
    comb_oos = [t for _, _, _, toos, _ in passed for t in toos]
    comb_oos2 = [t for _, _, _, _, toos2 in passed for t in toos2]
    comb_full = filter_from(comb_is_all + comb_oos, "2018-07-01")

    portfolio_out = {}
    for lbl, rpct in [("0.75% risk/trade", 0.0075), ("1.00% risk/trade", 0.010)]:
        print(f"\n--- Multi-Asset Portfolio ({lbl} | Monthly Loss Cap: -5.0%) ---")
        for tag, trds in [
            ("IS  (2018-2022)", comb_is_recent),
            ("OOS (2023-2026)", comb_oos),
            ("OOS 2x COSTS", comb_oos2),
            ("FULL (2018-2026)", comb_full),
        ]:
            m = summarize_monthly(trds, risk_pct=rpct, monthly_cap_pct=-0.05)
            print(
                f"  {tag:16s} | Trd={m['trades']:4d} | Win={m['win_rate']:5.1f}% | PF={m['pf']:5.2f} | "
                f"Ret={m['return_pct']:+7.1f}% | DD={m['max_dd_pct']:5.1f}% | "
                f"MoWin={m['pos_months']:2d}/{m['months_active']:2d} ({m['monthly_win_rate']:5.1f}%) | "
                f"AvgMo={m['avg_month_pct']:+5.2f}% | MedMo={m['median_month_pct']:+5.2f}% | "
                f"WorstMo={m['worst_month_pct']:+5.2f}% | MaxRedStreak={m['max_red_streak']} | "
                f"CI95=[{m['ci95'][0]:+.3f},{m['ci95'][1]:+.3f}]"
            )
            if rpct == 0.010:
                portfolio_out[tag] = m

    out_file = DATA_DIR / "multi_asset_round2_report.json"
    out_file.write_text(
        json.dumps(
            {
                "validated_streams": [{"rule": r, "symbol": s} for r, s, _, _, _ in passed],
                "all_finalists": all_oos,
                "portfolio_1pct": portfolio_out,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Round 2 Multi-Asset Monthly Report to: {out_file}")


if __name__ == "__main__":
    main()
