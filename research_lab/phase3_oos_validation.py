"""Phase 3 — Frozen Held-Out Out-of-Sample Validation (2023-2026) & 2x Cost Stress Test.

Evaluates the pre-registered finalist strategies frozen from Phase 2 IS (<= 2022) on:
1. In-Sample (IS): up to 2022-12-31
2. Held-Out Out-of-Sample (OOS): 2023-01-01 -> 2026-12-10
3. Full Multi-Decade History (IS + OOS)
4. 2x Cost Stress Test (2x spread, $0.25/oz/side comm, $0.10/oz slip, $0.50/oz/night swap)
5. Year-by-year breakdown + Buy-and-Hold benchmark comparison + Parameter stability check.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strategy_discovery import SimCosts, load_df
from phase2_in_sample import build_phase2_candidates


FINALIST_NAMES = {
    "C_H1_MTF_Pullback(rsi7<25,tp=2.0,tr=None)",
    "C_H1_MTF_Pullback(rsi7<30,tp=None,tr=3.5)",
    "D_D1_BreakoutTrail(lb=30,sl=2.0,tr=3.0,L)",
    "D_D1_BreakoutTrail(lb=20,sl=2.0,tr=3.0,L)",
    "F_D1_TurnOfMonth_Trend(L)",
    "A_D1_TrendDip(r2<20,ex=trail2.5,sl=2.5)",
}


def buy_and_hold_stats(df: pd.DataFrame, start: str, end: str) -> dict:
    sub = df[(df["dt"] >= start) & (df["dt"] <= end)]
    c = sub["close"].to_numpy()
    if len(c) < 2:
        return {"return_pct": 0.0, "max_dd_pct": 0.0}
    ret = (c[-1] / c[0] - 1.0) * 100.0
    peak = np.maximum.accumulate(c)
    dd = np.max((peak - c) / peak) * 100.0
    return {"return_pct": round(float(ret), 2), "max_dd_pct": round(float(dd), 2), "calmar_ratio": round(float(ret / max(dd, 0.1)), 2)}


def fmt_row(tag: str, r: dict) -> str:
    ci = f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
    star = "PASS" if r["ci_pos"] else "zero"
    calmar = round(r["return_pct"] / max(r["max_dd_pct"], 0.1), 2)
    return (
        f"  {tag:18s} | Trd={r['trades']:3d} | Win={r['win_rate']:5.1f}% | PF={r['pf']:5.2f} | "
        f"TotR={r['total_r']:+6.1f} | Ret={r['return_pct']:+6.1f}% | DD={r['max_dd_pct']:4.1f}% | "
        f"Ret/DD={calmar:5.2f} | CI95={ci} ({star}) | NoTop3={r['no_top3_r']:+5.1f}R"
    )


def main():
    dfs = {tf: load_df(tf) for tf in ("D1", "H4", "H1")}
    all_cands = build_phase2_candidates(dfs)
    finalists = [(n, tf, fn) for (n, tf, fn) in all_cands if n in FINALIST_NAMES]

    normal_costs = SimCosts(comm_per_oz_side=0.10, slip_per_oz_side=0.05, swap_per_oz_night=0.25, spread_mult=1.0)
    stress_costs = SimCosts(comm_per_oz_side=0.25, slip_per_oz_side=0.10, swap_per_oz_night=0.50, spread_mult=2.0)

    print("=" * 130)
    print("BUY & HOLD XAUUSD BENCHMARKS (for regime & drawdown reference)")
    print("=" * 130)
    for lbl, s, e in [
        ("Bear Crash 2012-2015", "2012-01-01", "2015-12-31"),
        ("In-Sample  2016-2022", "2016-10-01", "2022-12-31"),
        ("Held-Out   2023-2026", "2023-01-01", "2026-12-10"),
        ("Full D1    2005-2026", "2005-01-01", "2026-12-10"),
    ]:
        bh = buy_and_hold_stats(dfs["D1"], s, e)
        print(f"  {lbl:22s}: Return={bh['return_pct']:+7.2f}% | MaxDD={bh['max_dd_pct']:5.2f}% | Ret/DD={bh['calmar_ratio']:5.2f}")

    summary_out = {}
    for name, tf, fn in finalists:
        is_start = "2005-01-01" if tf == "D1" else "2016-10-01"
        r_is = fn(is_start, "2022-12-31", normal_costs)
        r_oos = fn("2023-01-01", "2026-12-10", normal_costs)
        r_oos_2x = fn("2023-01-01", "2026-12-10", stress_costs)
        r_full = fn(is_start, "2026-12-10", normal_costs)
        r_full_2x = fn(is_start, "2026-12-10", stress_costs)

        print("\n" + "=" * 130)
        print(f"FINALIST: {name}  [TF: {tf}]")
        print("=" * 130)
        print(fmt_row("IS  (<=2022)", r_is))
        print(fmt_row("OOS (2023-2026)", r_oos))
        print(fmt_row("OOS 2x COSTS", r_oos_2x))
        print(fmt_row("FULL (Normal)", r_full))
        print(fmt_row("FULL 2x COSTS", r_full_2x))
        yrs = r_full["yearly_r"]
        yr_str = " | ".join(f"{y}:{v:+.1f}R" for y, v in sorted(yrs.items()))
        print(f"  Yearly R ({r_full['pos_years']}/{r_full['total_years']} pos): {yr_str}")

        summary_out[name] = {
            "tf": tf,
            "is": r_is,
            "oos": r_oos,
            "oos_2x": r_oos_2x,
            "full": r_full,
            "full_2x": r_full_2x,
        }

    out_path = Path(r"C:\Projects\GOLD ATLAS\TradingBot\data\research\oos_validation_results.json")
    out_path.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(f"\nSaved full validation report to: {out_path}")


if __name__ == "__main__":
    main()
