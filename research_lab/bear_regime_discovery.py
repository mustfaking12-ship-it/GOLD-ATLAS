"""Priority 1 — Scientific Bear-Regime Strategy Discovery (Close < D1 SMA200).

Two strictly separated phases:
- Phase 1 (--phase is):  Screen 6 Bear-Regime families ONLY on In-Sample (<= 2022-12-31, 1,625 bear days).
- Phase 2 (--phase oos): Evaluate frozen finalists on Held-Out OOS (2023-2026, 155 bear days) + 2x Stress Costs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strategy_discovery import (
    SimCosts, adx, atr, ema, load_df, rolling_max_prior, rolling_min_prior, rsi, simulate_signals, sma
)
from phase2_in_sample import align_daily_to_intraday


def build_bear_candidates(dfs: dict[str, pd.DataFrame]):
    cands = []
    d1, h4, h1 = dfs["D1"], dfs["H4"], dfs["H1"]

    # D1 indicators
    dc, dh, dl, do = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["open"].to_numpy()
    da14 = atr(dh, dl, dc, 14)
    de20, de50 = ema(dc, 20), ema(dc, 50)
    ds200 = sma(dc, 200)
    ds5 = sma(dc, 5)
    dr2, dr5 = rsi(dc, 2), rsi(dc, 5)
    dadx = adx(dh, dl, dc, 14)

    # --- Bear1: D1 Breakdown + Tight Chandelier Trail ---
    for lb, adx_min, sl_m, tr_m in [
        (15, 20, 2.0, 2.5),
        (20, 20, 2.0, 2.5),
        (30, 18, 2.0, 3.0),
        (20, 25, 2.0, 2.2),
    ]:
        def make_b1(lb=lb, adx_min=adx_min, sl_m=sl_m, tr_m=tr_m):
            lo_n = rolling_min_prior(dl, lb)
            sig = np.zeros(len(d1), dtype=int)
            for i in range(205, len(d1)):
                if np.isnan(ds200[i]) or np.isnan(lo_n[i]):
                    continue
                if dc[i] < ds200[i] and de50[i] < ds200[i] and dadx[i] >= adx_min and dc[i] < lo_n[i]:
                    sig[i] = -1
            return lambda s, e, costs: simulate_signals(
                d1, sig, sl_m * da14, None, tr_m, da14, allow_short=True, costs=costs, start_date=s, end_date=e
            )
        cands.append((f"Bear1_D1_Breakdown(lb={lb},adx>{adx_min},tr={tr_m})", "D1", make_b1()))

    # --- Bear2: D1 Dead-Cat Bounce Rally Rejection (Short) ---
    for r_th, tp_m, tr_m in [
        (65, 1.8, None),
        (70, 2.0, None),
        (65, None, 2.5),
        (70, None, 2.2),
    ]:
        def make_b2(r_th=r_th, tp_m=tp_m, tr_m=tr_m):
            sig = np.zeros(len(d1), dtype=int)
            for i in range(205, len(d1)):
                if np.isnan(ds200[i]):
                    continue
                if dc[i] < ds200[i] and de50[i] < ds200[i]:
                    if (dr5[i - 1] > r_th or dh[i - 1] >= de20[i - 1]) and dc[i] < do[i] and dc[i] < de20[i]:
                        sig[i] = -1
            return lambda s, e, costs: simulate_signals(
                d1, sig, 2.0 * da14, tp_m, tr_m, da14, max_hold_bars=20, allow_short=True, costs=costs, start_date=s, end_date=e
            )
        cands.append((f"Bear2_D1_RallyShort(r5>{r_th},tp={tp_m},tr={tr_m})", "D1", make_b2()))

    # --- Bear6: Contrarian D1 Panic Flush Bounce (Quick Long snapback below SMA200) ---
    for r2_th, exit_kind in [(5, "sma5"), (10, "sma5"), (8, "tp1.5")]:
        def make_b6(r2_th=r2_th, exit_kind=exit_kind):
            sig = np.zeros(len(d1), dtype=int)
            ex = np.zeros(len(d1), dtype=int)
            for i in range(205, len(d1)):
                if np.isnan(ds200[i]):
                    continue
                if dc[i] < ds200[i] and dr2[i] < r2_th:
                    sig[i] = 1
                if exit_kind == "sma5" and not np.isnan(ds5[i]) and dc[i] > ds5[i]:
                    ex[i] = 1
            tp = 1.5 if exit_kind == "tp1.5" else None
            ex_arg = None if exit_kind == "tp1.5" else ex
            return lambda s, e, costs: simulate_signals(
                d1, sig, 2.0 * da14, tp, None, da14, exit_signals=ex_arg, max_hold_bars=6, allow_short=False, costs=costs, start_date=s, end_date=e
            )
        cands.append((f"Bear6_D1_PanicBounce_L(r2<{r2_th},{exit_kind})", "D1", make_b6()))

    # --- Bear3 & Bear5: H4 Bear Strategies with Strictly Causal Yesterday's D1 Bear Filter ---
    h4_d1 = align_daily_to_intraday(h4, d1)
    hc, hh, hl, ho = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy(), h4["open"].to_numpy()
    ha14 = atr(hh, hl, hc, 14)
    he20 = ema(hc, 20)
    hr7 = rsi(hc, 7)
    hadx = adx(hh, hl, hc, 14)

    for r_th, tp_m, tr_m in [(70, 2.0, None), (70, None, 2.8), (75, None, 3.0)]:
        def make_b3(r_th=r_th, tp_m=tp_m, tr_m=tr_m):
            sig = np.zeros(len(h4), dtype=int)
            d1_c, d1_e50, d1_s200 = h4_d1["d1_close"], h4_d1["d1_ema50"], h4_d1["d1_sma200"]
            for i in range(205, len(h4)):
                if np.isnan(d1_s200[i]):
                    continue
                if d1_c[i] < d1_s200[i] and d1_e50[i] < d1_s200[i]:
                    if hr7[i - 1] > r_th and hc[i] < ho[i] and hc[i] < he20[i]:
                        sig[i] = -1
            return lambda s, e, costs: simulate_signals(
                h4, sig, 2.0 * ha14, tp_m, tr_m, ha14, max_hold_bars=40, allow_short=True, costs=costs, start_date=s, end_date=e
            )
        cands.append((f"Bear3_H4_RallyShort(r7>{r_th},tp={tp_m},tr={tr_m})", "H4", make_b3()))

    for lb, adx_min, tr_m in [(20, 22, 2.8), (25, 20, 3.0)]:
        def make_b5(lb=lb, adx_min=adx_min, tr_m=tr_m):
            sig = np.zeros(len(h4), dtype=int)
            d1_c, d1_e50, d1_s200 = h4_d1["d1_close"], h4_d1["d1_ema50"], h4_d1["d1_sma200"]
            lo_n = rolling_min_prior(hl, lb)
            for i in range(205, len(h4)):
                if np.isnan(d1_s200[i]) or np.isnan(lo_n[i]):
                    continue
                if d1_c[i] < d1_s200[i] and d1_e50[i] < d1_s200[i] and hadx[i] >= adx_min and hc[i] < lo_n[i]:
                    sig[i] = -1
            return lambda s, e, costs: simulate_signals(
                h4, sig, 2.0 * ha14, None, tr_m, ha14, max_hold_bars=48, allow_short=True, costs=costs, start_date=s, end_date=e
            )
        cands.append((f"Bear5_H4_Breakdown(lb={lb},adx>{adx_min},tr={tr_m})", "H4", make_b5()))

    # --- Bear4: H1 MTF Rally Short (Exact Mirror of Validated h1_mtf_pullback!) ---
    h1_d1 = align_daily_to_intraday(h1, d1)
    c1, h1h, h1l, h1o = h1["close"].to_numpy(), h1["high"].to_numpy(), h1["low"].to_numpy(), h1["open"].to_numpy()
    a1 = atr(h1h, h1l, c1, 14)
    e20_1 = ema(c1, 20)
    r7_1 = rsi(c1, 7)
    hrs1 = h1["dt"].dt.hour.to_numpy()

    for r_th, tp_m, tr_m in [
        (70, None, 3.5),
        (70, None, 2.8),
        (75, None, 3.0),
        (75, 2.0, None),
        (70, 2.0, None),
    ]:
        def make_b4(r_th=r_th, tp_m=tp_m, tr_m=tr_m):
            sig = np.zeros(len(h1), dtype=int)
            d1_c, d1_e50, d1_s200 = h1_d1["d1_close"], h1_d1["d1_ema50"], h1_d1["d1_sma200"]
            for i in range(205, len(h1)):
                if np.isnan(d1_s200[i]) or not (7 <= hrs1[i] <= 17):
                    continue
                if d1_c[i] < d1_s200[i] and d1_e50[i] < d1_s200[i]:
                    if r7_1[i - 1] > r_th and c1[i] < h1o[i] and c1[i] < e20_1[i]:
                        sig[i] = -1
            return lambda s, e, costs: simulate_signals(
                h1, sig, 2.0 * a1, tp_m, tr_m, a1, max_hold_bars=48, allow_short=True, costs=costs, start_date=s, end_date=e
            )
        cands.append((f"Bear4_H1_MTF_RallyShort(r7>{r_th},tp={tp_m},tr={tr_m})", "H1", make_b4()))

    return cands


def run_is(cands):
    costs = SimCosts()
    print("=" * 124)
    print("BEAR REGIME PHASE 1 — IN-SAMPLE ONLY (D1: 2005-2022 | H4: 2011-2022 | H1: 2016-2022) — OOS 2023-2026 LOCKED!")
    print("=" * 124)
    hdr = f"{'Strategy':50s} | {'TF':>2s} | {'Trd':>4s} | {'Win%':>5s} | {'PF':>5s} | {'TotR':>7s} | {'Ret%':>7s} | {'DD%':>5s} | {'95% CI (R)':>17s} | {'NoTop3':>6s}"
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for name, tf, fn in cands:
        start = "2005-01-01" if tf == "D1" else ("2011-06-01" if tf == "H4" else "2016-10-01")
        r = fn(start, "2022-12-31", costs)
        rows.append((name, tf, r))
    rows.sort(key=lambda x: (x[2]["pf"], x[2]["total_r"]), reverse=True)
    for name, tf, r in rows:
        ci = f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
        flag = "*" if r["pf"] >= 1.25 and r["no_top3_r"] > 0 and r["trades"] >= 20 else " "
        print(
            f"{flag}{name:49s} | {tf:>2s} | {r['trades']:4d} | {r['win_rate']:5.1f} | {r['pf']:5.2f} | "
            f"{r['total_r']:+7.1f} | {r['return_pct']:+6.1f}% | {r['max_dd_pct']:5.1f} | {ci:>17s} | {r['no_top3_r']:+6.1f}"
        )


def run_oos(cands, selected_names: list[str]):
    normal = SimCosts(comm_per_oz_side=0.10, slip_per_oz_side=0.05, swap_per_oz_night=0.25, spread_mult=1.0)
    stress = SimCosts(comm_per_oz_side=0.25, slip_per_oz_side=0.10, swap_per_oz_night=0.50, spread_mult=2.0)
    out = {}
    for name, tf, fn in cands:
        if selected_names and name not in selected_names:
            continue
        start = "2005-01-01" if tf == "D1" else ("2011-06-01" if tf == "H4" else "2016-10-01")
        r_is = fn(start, "2022-12-31", normal)
        r_oos = fn("2023-01-01", "2026-12-10", normal)
        r_oos_2x = fn("2023-01-01", "2026-12-10", stress)
        r_full = fn(start, "2026-12-10", normal)
        r_full_2x = fn(start, "2026-12-10", stress)
        print("\n" + "=" * 124)
        print(f"BEAR FINALIST: {name} [{tf}]")
        print("=" * 124)
        for tag, r in [("IS (<=2022)", r_is), ("OOS (2023-2026)", r_oos), ("OOS 2x COSTS", r_oos_2x), ("FULL (Normal)", r_full), ("FULL 2x COSTS", r_full_2x)]:
            ci = f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
            st = "PASS" if r["ci_pos"] else "zero"
            print(
                f"  {tag:16s} | Trd={r['trades']:3d} | Win={r['win_rate']:5.1f}% | PF={r['pf']:5.2f} | "
                f"TotR={r['total_r']:+6.1f} | Ret={r['return_pct']:+6.1f}% | DD={r['max_dd_pct']:4.1f}% | "
                f"CI95={ci} ({st}) | NoTop3={r['no_top3_r']:+5.1f}R"
            )
        yrs = " | ".join(f"{y}:{v:+.1f}R" for y, v in sorted(r_full["yearly_r"].items()))
        print(f"  Yearly R: {yrs}")
        out[name] = {"tf": tf, "is": r_is, "oos": r_oos, "oos_2x": r_oos_2x, "full": r_full, "full_2x": r_full_2x}
    path = Path(r"C:\Projects\GOLD ATLAS\TradingBot\data\research\bear_oos_validation.json")
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Bear OOS report to: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["is", "oos"], default="is")
    parser.add_argument("--names", nargs="*", default=[])
    args = parser.parse_args()
    dfs = {tf: load_df(tf) for tf in ("D1", "H4", "H1")}
    cands = build_bear_candidates(dfs)
    if args.phase == "is":
        run_is(cands)
    else:
        run_oos(cands, args.names)


if __name__ == "__main__":
    main()
