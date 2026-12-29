"""Phase 2 In-Sample Discovery (Strictly <= 2022-12-31; OOS 2023-2026 remains LOCKED!).

Tests deeper Gold-specific institutional mechanisms across up to 18 years of In-Sample data:
- A: D1 Trend Pullback (RSI2/RSI5 dip in D1 uptrend -> quick snapback exit)
- B: H4 MTF Pullback (Yesterday's D1 Trend Filter + H4 Pullback + ATR Trail / Asymmetric TP)
- C: H1 Session Hour & Day-of-Week Structural Drift Audit (2016-2022)
- D: D1 Multi-Horizon Trend / Chandelier + Crash-Protection Regime
- E: H4 Keltner Dip-in-Trend + Vol-Expansion Filter
- F: D1 Turn-of-Month + Trend Filter
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strategy_discovery import (
    SimCosts, adx, atr, ema, load_df, rolling_max_prior, rolling_min_prior, rsi, simulate_signals, sma
)


def align_daily_to_intraday(df_intra: pd.DataFrame, df_d1: pd.DataFrame) -> dict[str, np.ndarray]:
    """Strictly causal mapping of YESTERDAY'S closed D1 indicators onto each intraday bar (ZERO lookahead!)."""
    d1 = df_d1.copy()
    c = d1["close"].to_numpy()
    h = d1["high"].to_numpy()
    l = d1["low"].to_numpy()
    d1["d1_close"] = c
    d1["d1_ema50"] = ema(c, 50)
    d1["d1_ema100"] = ema(c, 100)
    d1["d1_sma200"] = sma(c, 200)
    d1["d1_atr14"] = atr(h, l, c, 14)
    d1["d1_adx14"] = adx(h, l, c, 14)
    d1["d1_rsi5"] = rsi(c, 5)
    # Shift by 1 day so intraday bars on day T only see day T-1 closed daily bar!
    d1["date_key"] = d1["dt"].dt.date
    cols = ["d1_close", "d1_ema50", "d1_ema100", "d1_sma200", "d1_atr14", "d1_adx14", "d1_rsi5"]
    shifted = d1[["date_key"] + cols].copy()
    shifted[cols] = shifted[cols].shift(1)

    intra_dates = pd.DataFrame({"date_key": df_intra["dt"].dt.date})
    merged = intra_dates.merge(shifted, on="date_key", how="left").ffill()
    return {col: merged[col].to_numpy() for col in cols}


def audit_h1_session_hours(df_h1: pd.DataFrame):
    sub = df_h1[df_h1["dt"] < "2023-01-01"].copy()
    sub["ret_bps"] = (sub["close"] - sub["open"]) / sub["open"] * 10000.0
    sub["hour"] = sub["dt"].dt.hour
    grp = sub.groupby("hour")["ret_bps"].agg(["count", "mean", "std"])
    grp["t_stat"] = grp["mean"] / (grp["std"] / np.sqrt(grp["count"]))
    print("\n--- H1 Session Hour Return Audit (IS 2016-2022, open-to-close bps before spread) ---")
    top = grp.reindex(grp["t_stat"].abs().sort_values(ascending=False).index).head(8)
    for hr, row in top.iterrows():
        print(f"  UTC {hr:02d}:00 | n={int(row['count']):4d} | mean={row['mean']:+6.2f} bps | t={row['t_stat']:+5.2f}")


def build_phase2_candidates(dfs: dict[str, pd.DataFrame]):
    cands = []
    d1 = dfs["D1"]
    h4 = dfs["H4"]
    h1 = dfs["H1"]

    # Precompute D1 indicators
    dc, dh, dl, do = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["open"].to_numpy()
    da14 = atr(dh, dl, dc, 14)
    de20, de50, de100 = ema(dc, 20), ema(dc, 50), ema(dc, 100)
    ds200 = sma(dc, 200)
    ds5 = sma(dc, 5)
    dr2 = rsi(dc, 2)
    dr5 = rsi(dc, 5)
    dadx = adx(dh, dl, dc, 14)
    d_dom = d1["dt"].dt.day.to_numpy()

    # --- A: D1 RSI(2)/RSI(5) Pullback in Confirmed Macro Uptrend (Connors-style on Gold) ---
    for r_mode, r_th, exit_mode, sl_m in [
        ("r2", 15, "sma5", 2.0),
        ("r2", 10, "sma5", 2.5),
        ("r5", 30, "ema20", 2.0),
        ("r5", 35, "trail2.5", 2.0),
        ("r2", 20, "trail2.5", 2.5),
    ]:
        def make_a(r_mode=r_mode, r_th=r_th, exit_mode=exit_mode, sl_m=sl_m):
            r_arr = dr2 if r_mode == "r2" else dr5
            sig = np.zeros(len(d1), dtype=int)
            ex = np.zeros(len(d1), dtype=int)
            for i in range(205, len(d1)):
                if np.isnan(ds200[i]):
                    continue
                if dc[i] > ds200[i] and de50[i] > ds200[i] and r_arr[i] < r_th:
                    sig[i] = 1
                if exit_mode == "sma5" and not np.isnan(ds5[i]) and dc[i] > ds5[i]:
                    ex[i] = 1
                elif exit_mode == "ema20" and dc[i] > de20[i]:
                    ex[i] = 1
            tr = 2.5 if exit_mode == "trail2.5" else None
            ex_arg = None if exit_mode == "trail2.5" else ex
            return lambda s, e, costs: simulate_signals(
                d1, sig, sl_m * da14, None, tr, da14, exit_signals=ex_arg, max_hold_bars=25, allow_short=False, costs=costs, start_date=s, end_date=e
            )
        cands.append((f"A_D1_TrendDip({r_mode}<{r_th},ex={exit_mode},sl={sl_m})", "D1", make_a()))

    # --- D: D1 Trend Following / Breakout + Macro Filter (Long-only & Asymmetric L/S) ---
    for lb, sl_m, tr_m, short_adx in [
        (20, 2.0, 3.0, None),
        (30, 2.0, 3.0, None),
        (40, 2.5, 3.5, None),
        (50, 2.5, 3.5, None),
        (30, 2.0, 3.0, 28),   # Only short when D1 < SMA200 AND ADX > 28 (true bear crash!)
        (40, 2.5, 3.5, 25),
    ]:
        def make_d(lb=lb, sl_m=sl_m, tr_m=tr_m, short_adx=short_adx):
            hi_n = rolling_max_prior(dh, lb)
            lo_n = rolling_min_prior(dl, lb)
            sig = np.zeros(len(d1), dtype=int)
            for i in range(205, len(d1)):
                if np.isnan(ds200[i]) or np.isnan(hi_n[i]):
                    continue
                if dc[i] > hi_n[i] and dc[i] > ds200[i]:
                    sig[i] = 1
                elif short_adx is not None and dc[i] < lo_n[i] and dc[i] < ds200[i] and de50[i] < ds200[i] and dadx[i] >= short_adx:
                    sig[i] = -1
            return lambda s, e, costs: simulate_signals(
                d1, sig, sl_m * da14, None, tr_m, da14, allow_short=(short_adx is not None), costs=costs, start_date=s, end_date=e
            )
        side_lbl = "L" if short_adx is None else f"LS(adx>{short_adx})"
        cands.append((f"D_D1_BreakoutTrail(lb={lb},sl={sl_m},tr={tr_m},{side_lbl})", "D1", make_d()))

    # --- F: D1 Turn-of-Month + Trend Filter ---
    def make_f():
        sig = np.zeros(len(d1), dtype=int)
        ex = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(ds200[i]):
                continue
            if d_dom[i] >= 28 and dc[i] > ds200[i]:
                sig[i] = 1
            if 4 <= d_dom[i] <= 10:
                ex[i] = 1
        return lambda s, e, costs: simulate_signals(
            d1, sig, 2.5 * da14, None, None, da14, exit_signals=ex, max_hold_bars=8, allow_short=False, costs=costs, start_date=s, end_date=e
        )
    cands.append(("F_D1_TurnOfMonth_Trend(L)", "D1", make_f()))

    # --- B & E: H4 MTF Pullback / Keltner Dip using Strictly Causal Yesterday's D1 Trend ---
    h4_d1 = align_daily_to_intraday(h4, d1)
    hc, hh, hl, ho = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy(), h4["open"].to_numpy()
    ha14 = atr(hh, hl, hc, 14)
    he20, he50 = ema(hc, 20), ema(hc, 50)
    hr14, hr7 = rsi(hc, 14), rsi(hc, 7)
    hadx = adx(hh, hl, hc, 14)

    for entry_kind, sl_m, tp_m, tr_m, max_hold in [
        ("rsi14_42", 2.0, None, 3.0, None),
        ("rsi14_42", 2.0, None, 3.5, None),
        ("rsi14_42", 2.0, 2.5, None, 40),
        ("rsi7_30",  2.0, None, 3.0, None),
        ("rsi7_30",  2.0, 2.2, None, 30),
        ("keltner1", 2.0, None, 3.0, None),
        ("keltner1", 2.0, 2.5, None, 36),
        ("keltner1_be", 2.2, None, 3.5, None),
    ]:
        def make_b(ek=entry_kind, sl_m=sl_m, tp_m=tp_m, tr_m=tr_m, mh=max_hold):
            sig = np.zeros(len(h4), dtype=int)
            d1_c = h4_d1["d1_close"]
            d1_e50 = h4_d1["d1_ema50"]
            d1_s200 = h4_d1["d1_sma200"]
            for i in range(205, len(h4)):
                if np.isnan(d1_s200[i]):
                    continue
                # Macro uptrend strictly from yesterday's closed D1 bar!
                macro_up = (d1_c[i] > d1_s200[i]) and (d1_e50[i] > d1_s200[i])
                if not macro_up:
                    continue
                if ek == "rsi14_42":
                    if (hr14[i - 1] < 42 or hc[i - 1] < he20[i - 1]) and hc[i] > he20[i] and hc[i] > ho[i]:
                        sig[i] = 1
                elif ek == "rsi7_30":
                    if hr7[i - 1] < 30 and hc[i] > ho[i] and hc[i] > hc[i - 1]:
                        sig[i] = 1
                elif ek.startswith("keltner1"):
                    # Dip touched or closed below EMA20 - 0.8*ATR, then bullish reclaim
                    lower_k = he20[i - 1] - 0.8 * ha14[i - 1]
                    if hl[i - 1] <= lower_k and hc[i] > ho[i] and hc[i] > hh[i - 1]:
                        sig[i] = 1
            return lambda s, e, costs: simulate_signals(
                h4, sig, sl_m * ha14, tp_m, tr_m, ha14, max_hold_bars=mh, allow_short=False, costs=costs, start_date=s, end_date=e
            )
        cands.append((f"B_H4_MTF_Pullback({entry_kind},sl={sl_m},tp={tp_m},tr={tr_m})", "H4", make_b()))

    # --- B2: H4 MTF Breakout (Yesterday's D1 Uptrend + H4 20-bar Breakout + Chandelier Trail) ---
    for lb, sl_m, tr_m in [(20, 2.0, 3.0), (20, 2.5, 3.5), (30, 2.5, 4.0)]:
        def make_b2(lb=lb, sl_m=sl_m, tr_m=tr_m):
            sig = np.zeros(len(h4), dtype=int)
            d1_c = h4_d1["d1_close"]
            d1_e50 = h4_d1["d1_ema50"]
            d1_s200 = h4_d1["d1_sma200"]
            hi_n = rolling_max_prior(hh, lb)
            for i in range(205, len(h4)):
                if np.isnan(d1_s200[i]) or np.isnan(hi_n[i]):
                    continue
                if d1_c[i] > d1_s200[i] and d1_e50[i] > d1_s200[i] and hc[i] > hi_n[i]:
                    sig[i] = 1
            return lambda s, e, costs: simulate_signals(
                h4, sig, sl_m * ha14, None, tr_m, ha14, allow_short=False, costs=costs, start_date=s, end_date=e
            )
        cands.append((f"B2_H4_MTF_Breakout(lb={lb},sl={sl_m},tr={tr_m},L)", "H4", make_b2()))

    # --- C: H1 MTF Pullback (Yesterday's D1 Uptrend + H1 London/NY Pullback) ---
    h1_d1 = align_daily_to_intraday(h1, d1)
    c1, h1h, h1l, h1o = h1["close"].to_numpy(), h1["high"].to_numpy(), h1["low"].to_numpy(), h1["open"].to_numpy()
    a1 = atr(h1h, h1l, c1, 14)
    e20_1 = ema(c1, 20)
    r7_1 = rsi(c1, 7)
    hrs1 = h1["dt"].dt.hour.to_numpy()

    for r_th, tp_m, tr_m in [(25, 2.0, None), (25, None, 3.0), (30, None, 3.5)]:
        def make_c(r_th=r_th, tp_m=tp_m, tr_m=tr_m):
            sig = np.zeros(len(h1), dtype=int)
            d1_c = h1_d1["d1_close"]
            d1_e50 = h1_d1["d1_ema50"]
            d1_s200 = h1_d1["d1_sma200"]
            for i in range(205, len(h1)):
                if np.isnan(d1_s200[i]) or not (7 <= hrs1[i] <= 17):
                    continue
                if d1_c[i] > d1_s200[i] and d1_e50[i] > d1_s200[i]:
                    if r7_1[i - 1] < r_th and c1[i] > h1o[i] and c1[i] > e20_1[i]:
                        sig[i] = 1
            return lambda s, e, costs: simulate_signals(
                h1, sig, 2.0 * a1, tp_m, tr_m, a1, max_hold_bars=48, allow_short=False, costs=costs, start_date=s, end_date=e
            )
        cands.append((f"C_H1_MTF_Pullback(rsi7<{r_th},tp={tp_m},tr={tr_m})", "H1", make_c()))

    return cands


def main():
    dfs = {tf: load_df(tf) for tf in ("D1", "H4", "H1")}
    audit_h1_session_hours(dfs["H1"])

    cands = build_phase2_candidates(dfs)
    costs = SimCosts()

    print("\n" + "=" * 124)
    print("PHASE 2 — EXTENDED IN-SAMPLE SCREEN (D1: 2005-2022 | H4: 2011-2022 | H1: 2016-2022) — OOS 2023-2026 STILL LOCKED!")
    print("=" * 124)
    hdr = f"{'Strategy':50s} | {'TF':>2s} | {'Trd':>4s} | {'Win%':>5s} | {'PF':>5s} | {'TotR':>7s} | {'Ret%':>7s} | {'DD%':>5s} | {'95% CI (R)':>17s} | {'NoTop3':>6s} | {'Yrs+':>5s}"
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for name, tf, fn in cands:
        start = "2005-01-01" if tf == "D1" else ("2011-06-01" if tf == "H4" else "2016-10-01")
        r = fn(start, "2022-12-31", costs)
        rows.append((name, tf, r))

    rows.sort(key=lambda x: (x[2]["ci_pos"], x[2]["pf"], x[2]["total_r"]), reverse=True)
    for name, tf, r in rows:
        ci_str = f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
        flag = "*" if r["ci_pos"] and r["pf"] >= 1.25 else " "
        yrs = f"{r['pos_years']}/{r['total_years']}"
        print(
            f"{flag}{name:49s} | {tf:>2s} | {r['trades']:4d} | {r['win_rate']:5.1f} | {r['pf']:5.2f} | "
            f"{r['total_r']:+7.1f} | {r['return_pct']:+6.1f}% | {r['max_dd_pct']:5.1f} | {ci_str:>17s} | {r['no_top3_r']:+6.1f} | {yrs:>5s}"
        )


if __name__ == "__main__":
    main()
