"""Deep Alpha Round 2 — Exhaustive Test of Remaining Institutional Families Across All 26 Live MT5 Symbols.

Families tested strictly on IS (<= 2022-12-31) -> Held-Out OOS (2023-2026) -> 2x Stress -> Correlation Audit:
1. G1_D1_MacroBreakout_L:  30-day breakout > SMA200 + 3.0 ATR Trail across ALL Indices, Metals, JPY Crosses
2. G2_H1_MTF_Pullback_L:   H1 dip reclaim aligned with D1 uptrend across ALL Indices, Metals, JPY Crosses
3. G3_D1_RSI2_DipBuy_L:    Classic Connors D1 RSI(2) < 15 > SMA200 -> exit SMA(5) across ALL Indices & Metals
4. G4_D1_3RedReversal_L:   3 consecutive red D1 closes above SMA200 -> exit first green close / > prev high
5. G5_D1_IBS_RSI2_Combo_L: Combined IBS < 0.25 & RSI(2) < 25 above SMA200 -> exit > prev high (ultra-high win rate!)
6. G6_D1_DualEMA_Trail_L:  D1 EMA(20) > EMA(60) > SMA(200) pullback to EMA20 + 3.0 ATR Trail (Metals, Indices, JPY)
7. G7_H4_IBS_Snapback_L:   H4 IBS < 0.15 + RSI(3) < 20 above causal D1 SMA200 -> exit > prev H4 high (high monthly frequency!)
8. G8_D1_NR7_Breakout_L:   Narrowest Range of 7 days (NR7) breakout above SMA200 + 3.0 ATR Trail
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strategy_discovery import atr, ema, rolling_max_prior, rsi, sma
from phase2_in_sample import align_daily_to_intraday
from multi_asset_monthly_discovery import DATA_DIR, load_asset_data, simulate_asset, summarize_monthly
from deep_alpha_discovery import (
    FX_JPY, INDICES, METALS, cost_model, monthly_series_from_trades, run_deep_rule
)


def run_r2_rule(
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

    if rule == "G1_D1_MacroBreakout_L":
        if sym not in (INDICES | METALS | FX_JPY) or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200, hi30 = atr(h, l, c, 14), sma(c, 200), rolling_max_prior(h, 30)
        sig = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if not np.isnan(s200[i]) and not np.isnan(hi30[i]) and c[i] > s200[i] and c[i] > hi30[i]:
                sig[i] = 1
        return simulate_asset(d1, sig, 2.0 * a14, None, 3.0, a14, None, None, cm, start_date, end_date, sym, rule)

    if rule == "G2_H1_MTF_Pullback_L":
        if sym not in (INDICES | METALS | FX_JPY) or h1 is None or d1 is None or len(h1) < 300 or len(d1) < 220:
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

    if rule == "G3_D1_RSI2_DipBuy_L":
        if sym not in (INDICES | METALS) or d1 is None or len(d1) < 230:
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
        return simulate_asset(d1, sig, 2.5 * a14, None, None, a14, ex, 10, cm, start_date, end_date, sym, rule)

    if rule == "G4_D1_3RedReversal_L":
        if sym not in (INDICES | METALS) or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200 = atr(h, l, c, 14), sma(c, 200)
        sig = np.zeros(len(d1), dtype=int)
        ex = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]):
                continue
            if c[i] > s200[i] and c[i] < c[i - 1] < c[i - 2] < c[i - 3]:
                sig[i] = 1
            if c[i] > h[i - 1]:
                ex[i] = 1
        return simulate_asset(d1, sig, 2.5 * a14, None, None, a14, ex, 7, cm, start_date, end_date, sym, rule)

    if rule == "G5_D1_IBS_RSI2_Combo_L":
        if sym not in (INDICES | METALS) or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200, r2 = atr(h, l, c, 14), sma(c, 200), rsi(c, 2)
        ibs = (c - l) / np.where((h - l) > 0, h - l, 1e-9)
        sig = np.zeros(len(d1), dtype=int)
        ex = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]):
                continue
            if c[i] > s200[i] and ibs[i] < 0.25 and r2[i] < 25.0:
                sig[i] = 1
            if c[i] > h[i - 1]:
                ex[i] = 1
        return simulate_asset(d1, sig, 2.5 * a14, None, None, a14, ex, 7, cm, start_date, end_date, sym, rule)

    if rule == "G6_D1_DualEMA_Pullback_L":
        if sym not in (INDICES | METALS | FX_JPY) or d1 is None or len(d1) < 230:
            return []
        c, h, l, o = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["open"].to_numpy()
        a14, e20, e60, s200 = atr(h, l, c, 14), ema(c, 20), ema(c, 60), sma(c, 200)
        sig = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]):
                continue
            if e20[i] > e60[i] > s200[i] and l[i - 1] <= e20[i - 1] and c[i] > e20[i] and c[i] > o[i]:
                sig[i] = 1
        return simulate_asset(d1, sig, 2.0 * a14, None, 3.0, a14, None, None, cm, start_date, end_date, sym, rule)

    if rule == "G7_H4_IBS_RSI3_Snapback_L":
        if sym not in (INDICES | METALS) or h4 is None or d1 is None or len(h4) < 300 or len(d1) < 220:
            return []
        d1_map = align_daily_to_intraday(h4, d1)
        c, h, l = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy()
        a14, r3 = atr(h, l, c, 14), rsi(c, 3)
        ibs = (c - l) / np.where((h - l) > 0, h - l, 1e-9)
        d1_c, d1_s200 = d1_map["d1_close"], d1_map["d1_sma200"]
        sig = np.zeros(len(h4), dtype=int)
        ex = np.zeros(len(h4), dtype=int)
        for i in range(50, len(h4)):
            if np.isnan(d1_s200[i]):
                continue
            if c[i] > h[i - 1]:
                ex[i] = 1
            if d1_c[i] > d1_s200[i] and ibs[i] < 0.20 and r3[i] < 20.0:
                sig[i] = 1
        return simulate_asset(h4, sig, 2.5 * a14, None, None, a14, ex, 12, cm, start_date, end_date, sym, rule)

    if rule == "G8_D1_NR7_Breakout_L":
        if sym not in (INDICES | METALS | FX_JPY) or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200 = atr(h, l, c, 14), sma(c, 200)
        rng = h - l
        sig = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]):
                continue
            # Yesterday was NR7 (narrowest range of 7 days), today broke above yesterday's high above SMA200
            if rng[i - 1] <= np.min(rng[i - 7 : i]) + 1e-9 and c[i] > h[i - 1] and c[i] > s200[i]:
                sig[i] = 1
        return simulate_asset(d1, sig, 2.0 * a14, None, 3.0, a14, None, None, cm, start_date, end_date, sym, rule)

    return []


R2_RULES = [
    "G1_D1_MacroBreakout_L",
    "G2_H1_MTF_Pullback_L",
    "G3_D1_RSI2_DipBuy_L",
    "G4_D1_3RedReversal_L",
    "G5_D1_IBS_RSI2_Combo_L",
    "G6_D1_DualEMA_Pullback_L",
    "G7_H4_IBS_RSI3_Snapback_L",
    "G8_D1_NR7_Breakout_L",
]


def main():
    manifest = json.loads((DATA_DIR / "deep_universe_manifest.json").read_text(encoding="utf-8"))
    data = load_asset_data(manifest)

    print("=" * 125)
    print("DEEP ROUND 2 GATE 1 — IN-SAMPLE SCREEN (<= 2022-12-31) ACROSS ALL 26 SYMBOLS & 8 FAMILIES")
    print("=" * 125)
    print(f"{'Rule x Symbol':38s} | {'Trd':>4s} | {'Win%':>5s} | {'PF':>5s} | {'TotR':>6s} | {'NoT3':>6s} | {'DD%':>5s} | {'MoW%':>5s}")
    print("-" * 98)

    rows = []
    finalists = []
    for sym, meta in manifest.items():
        for rule in R2_RULES:
            ti = run_r2_rule(sym, meta, data[sym], rule, "2008-01-01", "2022-12-31", 1.0)
            if not ti:
                continue
            ri = summarize_monthly(ti, 0.0075)
            rows.append((rule, sym, ri))

    rows.sort(key=lambda x: (x[2]["pf"], x[2]["monthly_win_rate"], x[2]["total_r"]), reverse=True)
    for rule, sym, r in rows:
        min_trd = 18 if "_D1_" in rule else 35
        ok = (r["trades"] >= min_trd and r["pf"] >= 1.18 and r["no_top3_r"] > 0)
        if ok:
            finalists.append((rule, sym))
            print(
                f"*{rule:27s} x {sym:7s} | {r['trades']:4d} | {r['win_rate']:5.1f} | {r['pf']:5.2f} | "
                f"{r['total_r']:+6.1f} | {r['no_top3_r']:+6.1f} | {r['max_dd_pct']:5.1f} | {r['monthly_win_rate']:4.1f}%"
            )

    print(f"\nRound 2 Gate 1 Frozen IS Finalists: {len(finalists)}")

    print("\n" + "=" * 138)
    print("DEEP ROUND 2 GATE 2 — HELD-OUT OOS (2023-2026) + 2x STRESS COSTS + FULL 95% CI")
    print("=" * 138)
    print(f"{'Rule x Symbol':38s} | {'ISPF':>4s} | {'OOS#':>4s} | {'Win%':>5s} | {'OOSPF':>5s} | {'OOSR':>6s} | {'2xPF':>5s} | {'Full CI95':>15s} | {'OOSMoW':>6s} | {'Mgn$':>5s} | {'Gate':>4s}")
    print("-" * 132)

    winners = []
    oos_all = []
    for rule, sym in finalists:
        meta = manifest[sym]
        ti = run_r2_rule(sym, meta, data[sym], rule, "2008-01-01", "2022-12-31", 1.0)
        to = run_r2_rule(sym, meta, data[sym], rule, "2023-01-01", "2026-12-11", 1.0)
        to2 = run_r2_rule(sym, meta, data[sym], rule, "2023-01-01", "2026-12-11", 2.0)
        tf = ti + to
        ri, ro, ro2, rf = summarize_monthly(ti, 0.0075), summarize_monthly(to, 0.0075), summarize_monthly(to2, 0.0075), summarize_monthly(tf, 0.0075)
        min_oos = 8 if "_D1_" in rule else 15
        ok = (ro["trades"] >= min_oos and ro["pf"] >= 1.20 and ro2["pf"] >= 1.08 and rf["ci_pos"] and rf["no_top3_r"] > 0)
        mgn = meta.get("margin_min_lot") or 0.0
        ci_s = f"[{rf['ci95'][0]:+.2f},{rf['ci95'][1]:+.2f}]"
        print(
            f" {rule:27s} x {sym:7s} | {ri['pf']:4.2f} | {ro['trades']:4d} | {ro['win_rate']:5.1f} | "
            f"{ro['pf']:5.2f} | {ro['total_r']:+6.1f} | {ro2['pf']:5.2f} | {ci_s:>15s} | {ro['monthly_win_rate']:5.1f}% | {mgn:5.1f} | {'PASS' if ok else 'FAIL':>4s}"
        )
        oos_all.append({"rule": rule, "symbol": sym, "margin_min_lot": mgn, "passed": ok, "is": ri, "oos": ro, "oos_2x": ro2, "full": rf})
        if ok:
            winners.append((rule, sym, ti, to, to2, ri, ro, rf, mgn))

    # Also check USTEC cross-asset OOS (USTEC starts 2022-07 so IS has 0 trades -> pure OOS cross-asset check on winning rules!)
    winning_rules = {w[0] for w in winners}
    if winning_rules and "USTEC" in manifest:
        print("\n--- Cross-Asset Pure OOS Check on USTEC (2023-2026, Winning Rules Only) ---")
        for rule in sorted(winning_rules):
            to = run_r2_rule("USTEC", manifest["USTEC"], data["USTEC"], rule, "2023-01-01", "2026-12-11", 1.0)
            to2 = run_r2_rule("USTEC", manifest["USTEC"], data["USTEC"], rule, "2023-01-01", "2026-12-11", 2.0)
            ro, ro2 = summarize_monthly(to, 0.0075), summarize_monthly(to2, 0.0075)
            print(f"  {rule:27s} x USTEC   | OOS#={ro['trades']:3d} Win={ro['win_rate']:5.1f}% PF={ro['pf']:4.2f} 2xPF={ro2['pf']:4.2f} MoW={ro['monthly_win_rate']:5.1f}% CI95={ro['ci95']}")

    # Gate 3 & 4: Monthly Correlation Audit & Marginal Portfolio Gain vs Existing 4-Stream Baseline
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

    already_covered = {
        ("G1_D1_MacroBreakout_L", "XAUUSD"),
        ("G2_H1_MTF_Pullback_L", "XAUUSD"),
    }
    series_map = {k: monthly_series_from_trades(v[0] + v[1]) for k, v in base_streams.items()}
    winners.sort(key=lambda w: (w[5]["pf"] * (w[5]["monthly_win_rate"] / 100.0)), reverse=True)

    print("\n" + "=" * 138)
    print("GATE 3 — MONTHLY CORRELATION AUDIT (NEW WINNERS vs EXISTING BASELINE)")
    print("=" * 138)
    additions = []
    for rule, sym, ti, to, to2, ri, ro, rf, mgn in winners:
        if (rule, sym) in already_covered:
            continue
        key = f"{rule}@{sym}"
        if mgn > 70.0:
            print(f"  [SKIP MARGIN] {key:36s} | mgn=${mgn:.1f} > $70 cap for $1,000 account")
            continue
        s_new = monthly_series_from_trades([t for t in ti + to if t["exit_time"] >= "2018-01-01"])
        max_corr, corr_with = 0.0, ""
        for ex_k, ex_s in series_map.items():
            aligned = pd.concat([s_new, ex_s], axis=1).fillna(0.0)
            if len(aligned) >= 12 and aligned.iloc[:, 0].std() > 0 and aligned.iloc[:, 1].std() > 0:
                cv = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
                if cv > max_corr:
                    max_corr, corr_with = cv, ex_k
        status = "ADD" if max_corr < 0.65 else "REDUNDANT"
        print(
            f"  [{status:9s}] {key:36s} | max_corr={max_corr:+.2f} (vs {corr_with:28s}) | "
            f"IS PF={ri['pf']:4.2f} OOS PF={ro['pf']:4.2f} 2xPF={summarize_monthly(to2)['pf']:4.2f} MoW={ro['monthly_win_rate']:4.1f}% mgn=${mgn:.1f}"
        )
        if status == "ADD":
            series_map[key] = s_new
            additions.append((rule, sym, ti, to, to2))

    def s18(trds):
        return [t for t in trds if t["exit_time"] >= "2018-01-01"]

    base_is = s18([t for v in base_streams.values() for t in v[0]])
    base_oos = [t for v in base_streams.values() for t in v[1]]
    base_oos2 = [t for v in base_streams.values() for t in v[2]]

    exp_is = base_is + s18([t for _, _, ti, _, _ in additions for t in ti])
    exp_oos = base_oos + [t for _, _, _, to, _ in additions for t in to]
    exp_oos2 = base_oos2 + [t for _, _, _, _, to2 in additions for t in to2]

    print("\n" + "=" * 138)
    print(f"GATE 4 — BEFORE vs AFTER PORTFOLIO COMPARISON (0.75% risk/trade, -5% Monthly Cap) | +{len(additions)} New Streams")
    print("=" * 138)
    comp = {}
    for gname, ti, to, to2 in [
        ("BASELINE (4 streams)", base_is, base_oos, base_oos2),
        (f"EXPANDED ({4 + len(additions)} streams)", exp_is, exp_oos, exp_oos2),
    ]:
        print(f"\n>>> {gname}")
        comp[gname] = {}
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
            comp[gname][tag] = m

    out_path = DATA_DIR / "deep_alpha_round2_report.json"
    out_path.write_text(
        json.dumps(
            {
                "recommended_additions": [{"rule": r, "symbol": s} for r, s, _, _, _ in additions],
                "all_oos_tested": oos_all,
                "comparison": comp,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Round 2 Deep Alpha Report to: {out_path}")


if __name__ == "__main__":
    main()
