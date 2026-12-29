"""Intraday Daily-Active Round 2 — 6 Additional FX/Metals Microstructure Rules x 15 Tradeable Symbols.

Strictly follows IS -> Held-Out OOS -> 1.5x/2.0x Cost Stress -> 95% Bootstrap CI > 0:
1. R2_Overnight_FX_Reversal_H1    (H1: 21:00->06:00 UTC fade after >1.0 ATR NY session move)
2. R2_H4_Donchian20_BiDir_ADX     (H4: ADX>20 + EMA50/200 aligned Donchian-20 BUY/SELL + 3.0 ATR Trail)
3. R2_H1_DualEMA_Pullback_BiDir   (H1: Causal D1 EMA20 + H1 EMA20>EMA50 pullback BUY/SELL + 3.0 ATR Trail)
4. R2_M30_Asian_RSI3_MeanRev      (M30: 21:00-05:00 UTC, ADX<20, RSI3+IBS mean rev BUY/SELL, flat 06:00 UTC)
5. R2_H1_BreakoutPullback_BiDir   (H1: Recent 20-bar breakout -> EMA20 retest BUY/SELL + 3.0 ATR Trail)
6. R2_H4_VolBreakout_BiDir        (H4: ATR5<0.8*ATR20 compression -> 10-bar breakout BUY/SELL + 3.0 ATR Trail)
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
from multi_asset_monthly_discovery import summarize_monthly
from intraday_daily_alpha_lab import (
    DATA_DIR, align_htf_causal, cost_model, daily_series_from_trades, load_intraday_data, simulate_intraday
)

SPLIT_BY_TF = {
    "H4":  ("2022-12-31", "2023-01-01"),
    "H1":  ("2022-12-31", "2023-01-01"),
    "M30": ("2024-12-31", "2025-01-01"),
}


def prepare_ind(df: pd.DataFrame, d1: pd.DataFrame | None) -> dict[str, Any]:
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    hrs = df["dt"].dt.hour.to_numpy()
    rng = h - l
    a5 = atr(h, l, c, 5)
    a14 = atr(h, l, c, 14)
    a20 = atr(h, l, c, 20)
    e20 = ema(c, 20)
    e50 = ema(c, 50)
    e200 = ema(c, 200)
    s5 = sma(c, 5)
    r3 = rsi(c, 3)
    adx14 = adx(h, l, c, 14)
    hi10 = rolling_max_prior(h, 10)
    lo10 = rolling_min_prior(l, 10)
    hi20 = rolling_max_prior(h, 20)
    lo20 = rolling_min_prior(l, 20)
    ibs = (c - l) / np.where(rng > 0, rng, 1e-9)
    out = {
        "o": o, "h": h, "l": l, "c": c, "hrs": hrs,
        "a5": a5, "a14": a14, "a20": a20, "e20": e20, "e50": e50, "e200": e200,
        "s5": s5, "r3": r3, "adx14": adx14, "hi10": hi10, "lo10": lo10, "hi20": hi20, "lo20": lo20, "ibs": ibs,
    }
    if d1 is not None and len(d1) > 30:
        out["d1"] = align_htf_causal(df, d1, 24, 20)
    return out


def build_r2_signals(rule: str, df: pd.DataFrame, ind: dict[str, Any]):
    o, h, l, c, hrs = ind["o"], ind["h"], ind["l"], ind["c"], ind["hrs"]
    a14 = ind["a14"]
    n = len(df)

    if rule == "R2_Overnight_FX_Reversal_H1":
        # Fade NY daytime move (8h lookback ending at 21:00 UTC) -> flat at 06:00 UTC
        c_shift8 = np.roll(c, 8)
        c_shift8[:8] = c[:8]
        move = c - c_shift8
        sig = np.where((hrs == 21) & (move > 1.0 * a14), -1, np.where((hrs == 21) & (move < -1.0 * a14), 1, 0))
        ex = np.where((hrs >= 6) & (hrs <= 10), 2, 0)
        return sig, 2.0 * a14, None, None, ex, 10

    if rule == "R2_H4_Donchian20_BiDir_ADX":
        sig = np.where(
            (ind["adx14"] > 20.0) & (ind["e50"] > ind["e200"]) & (c > ind["hi20"]),
            1,
            np.where((ind["adx14"] > 20.0) & (ind["e50"] < ind["e200"]) & (c < ind["lo20"]), -1, 0),
        )
        return sig, 2.0 * a14, None, 3.0, None, None

    if rule == "R2_H1_DualEMA_Pullback_BiDir":
        d1c, d1e = ind["d1"]["htf_close"], ind["d1"]["htf_ema"]
        prev_l = np.roll(l, 1); prev_h = np.roll(h, 1); prev_e20 = np.roll(ind["e20"], 1)
        win = (hrs >= 7) & (hrs <= 17)
        sig = np.where(
            win & (d1c > d1e) & (ind["e20"] > ind["e50"]) & (prev_l <= prev_e20) & (c > ind["e20"]) & (c > o),
            1,
            np.where(win & (d1c < d1e) & (ind["e20"] < ind["e50"]) & (prev_h >= prev_e20) & (c < ind["e20"]) & (c < o), -1, 0),
        )
        return sig, 2.0 * a14, None, 3.0, None, 36

    if rule == "R2_M30_Asian_RSI3_MeanRev":
        sess = (hrs >= 21) | (hrs <= 4)
        calm = ind["adx14"] < 20.0
        sig = np.where(
            sess & calm & (ind["r3"] < 15.0) & (ind["ibs"] < 0.25),
            1,
            np.where(sess & calm & (ind["r3"] > 85.0) & (ind["ibs"] > 0.75), -1, 0),
        )
        ex = np.where((hrs >= 6) & (hrs <= 10), 2, np.where(c > ind["s5"], 1, np.where(c < ind["s5"], -1, 0)))
        return sig, 2.0 * a14, None, None, ex, 16

    if rule == "R2_H1_BreakoutPullback_BiDir":
        # Recent 20-bar breakout within last 8 bars, now retests EMA20 and closes in breakout direction
        bo_up = (c > ind["hi20"]).astype(float)
        bo_dn = (c < ind["lo20"]).astype(float)
        recent_up = pd.Series(bo_up).shift(2).rolling(7, min_periods=1).max().to_numpy() > 0
        recent_dn = pd.Series(bo_dn).shift(2).rolling(7, min_periods=1).max().to_numpy() > 0
        prev_l = np.roll(l, 1); prev_h = np.roll(h, 1); prev_e20 = np.roll(ind["e20"], 1)
        win = (hrs >= 7) & (hrs <= 17)
        sig = np.where(
            win & recent_up & (prev_l <= prev_e20) & (c > ind["e20"]) & (c > o),
            1,
            np.where(win & recent_dn & (prev_h >= prev_e20) & (c < ind["e20"]) & (c < o), -1, 0),
        )
        return sig, 2.0 * a14, None, 3.0, None, 36

    if rule == "R2_H4_VolBreakout_BiDir":
        prev_a5 = np.roll(ind["a5"], 1)
        prev_a20 = np.roll(ind["a20"], 1)
        comp = (prev_a20 > 0) & ((prev_a5 / prev_a20) < 0.80)
        sig = np.where(comp & (c > ind["hi10"]), 1, np.where(comp & (c < ind["lo10"]), -1, 0))
        return sig, 2.0 * a14, None, 3.0, None, None

    raise ValueError(rule)


R2_SPECS = [
    ("R2_Overnight_FX_Reversal_H1",  "H1"),
    ("R2_H4_Donchian20_BiDir_ADX",   "H4"),
    ("R2_H1_DualEMA_Pullback_BiDir", "H1"),
    ("R2_M30_Asian_RSI3_MeanRev",    "M30"),
    ("R2_H1_BreakoutPullback_BiDir", "H1"),
    ("R2_H4_VolBreakout_BiDir",      "H4"),
]


def main() -> None:
    manifest = json.loads((DATA_DIR / "intraday_manifest.json").read_text(encoding="utf-8"))
    all_frames = load_intraday_data(manifest)

    ind_cache = {}
    for sym, frames in all_frames.items():
        for tf in ("H4", "H1", "M30"):
            if tf in frames and len(frames[tf]) > 300:
                ind_cache[(sym, tf)] = prepare_ind(frames[tf], frames.get("D1"))

    print("=" * 126, flush=True)
    print("ROUND 2 GATE 1 — STRICT IN-SAMPLE SCREEN (H4/H1<=2022 | M30<=2024) | 15 SYMBOLS x 6 MICROSTRUCTURE RULES", flush=True)
    print("=" * 126, flush=True)

    all_is_rows = []
    is_cands = []
    sig_cache = {}
    for sym, meta in manifest.items():
        frames = all_frames[sym]
        for rule, tf in R2_SPECS:
            if (sym, tf) not in ind_cache:
                continue
            df = frames[tf]
            ind = ind_cache[(sym, tf)]
            if "d1" not in ind and rule == "R2_H1_DualEMA_Pullback_BiDir":
                continue
            sig, sl_dist, tp_m, tr_m, ex, max_h = build_r2_signals(rule, df, ind)
            sig_cache[(sym, rule)] = (tf, df, sig, sl_dist, tp_m, tr_m, ex, max_h)

            is_end, _ = SPLIT_BY_TF[tf]
            tr_is = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, cost_model(sym, meta, 1.0), None, is_end, sym, rule)
            s_is = summarize_monthly(tr_is, 0.005, -0.06)
            all_is_rows.append((sym, rule, tf, s_is))
            min_tr = 40 if tf == "H4" else 50
            if s_is["trades"] >= min_tr and s_is["pf"] >= 1.18 and s_is["no_top3_r"] > 0 and s_is["max_dd_pct"] < 15.0:
                is_cands.append((sym, rule, tf, s_is))

    all_is_rows.sort(key=lambda x: x[3]["pf"], reverse=True)
    print("Top 15 In-Sample pairs (diagnostic view, even if < 1.18 PF):", flush=True)
    for sym, rule, tf, s in all_is_rows[:15]:
        mark = "*" if (sym, rule, tf, s) in is_cands else " "
        print(f"{mark}{rule:<29} x {sym:<7} | {tf:>3} | Trd={s['trades']:4d} | Win={s['win_rate']:5.1f}% | PF={s['pf']:5.2f} | R={s['total_r']:+6.1f} | NoT3={s['no_top3_r']:+6.1f} | DD={s['max_dd_pct']:4.1f}%", flush=True)

    print(f"\nRound 2 Gate 1 Frozen IS Finalists: {len(is_cands)}", flush=True)

    winners = []
    oos_rows = []
    if is_cands:
        print("\n" + "=" * 140, flush=True)
        print("ROUND 2 GATE 2 — HELD-OUT OOS + 1.5x & 2.0x STRESS COSTS + FULL CI95 + OCT-DEC 2026", flush=True)
        print("=" * 140, flush=True)
        for sym, rule, tf, is_s in is_cands:
            meta = manifest[sym]
            tf, df, sig, sl_dist, tp_m, tr_m, ex, max_h = sig_cache[(sym, rule)]
            a14 = ind_cache[(sym, tf)]["a14"]
            _, oos_start = SPLIT_BY_TF[tf]

            tr_oos = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, a14, ex, max_h, cost_model(sym, meta, 1.0), oos_start, None, sym, rule)
            tr_15 = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, a14, ex, max_h, cost_model(sym, meta, 1.5), oos_start, None, sym, rule)
            tr_20 = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, a14, ex, max_h, cost_model(sym, meta, 2.0), oos_start, None, sym, rule)
            tr_full = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, a14, ex, max_h, cost_model(sym, meta, 1.0), None, None, sym, rule)

            s_oos = summarize_monthly(tr_oos, 0.005, -0.06)
            s_15 = summarize_monthly(tr_15, 0.005, -0.06)
            s_20 = summarize_monthly(tr_20, 0.005, -0.06)
            s_full = summarize_monthly(tr_full, 0.005, -0.06)
            q4_tr = [t for t in tr_oos if t["month"] >= "2026-10"]
            q4_s = summarize_monthly(q4_tr, 0.005, -0.06)
            oos_days = max(1, int(df.loc[df["dt"] >= pd.Timestamp(oos_start, tz="UTC"), "dt"].dt.strftime("%Y-%m-%d").nunique()))
            tpd = s_oos["trades"] / oos_days
            mgn = float(meta.get("margin_min_lot") or 0.0)

            passed = s_oos["trades"] >= 25 and s_oos["pf"] >= 1.18 and s_15["pf"] >= 1.10 and s_full["ci_pos"] and mgn <= 50.0
            ci_str = f"[{s_full['ci95'][0]:+.2f},{s_full['ci95'][1]:+.2f}]"
            print(
                f" {rule:<29} x {sym:<7} | IS={is_s['pf']:4.2f} | OOS#={s_oos['trades']:4d} | Win={s_oos['win_rate']:5.1f}% | "
                f"PF={s_oos['pf']:5.2f} | 1.5x={s_15['pf']:5.2f} | 2x={s_20['pf']:5.2f} | {ci_str:>15} | Q4_26={q4_s['trades']:3d}(PF {q4_s['pf']:4.2f}) | {'PASS' if passed else 'FAIL'}",
                flush=True,
            )
            row = {"symbol": sym, "rule": rule, "tf": tf, "margin": mgn, "passed": passed, "is": is_s, "oos": s_oos, "oos_15x": s_15, "oos_20x": s_20, "full": s_full, "q4_2026": q4_s, "trades_per_day": round(tpd, 3)}
            oos_rows.append(row)
            if passed:
                winners.append(row)

    out_path = DATA_DIR / "intraday_round2_report.json"
    out_path.write_text(json.dumps({"is_finalists": len(is_cands), "oos_results": oos_rows, "winners": winners}, indent=2), encoding="utf-8")
    print(f"\nSaved Round 2 Report to {out_path} | Strict Gate 2 Winners: {len(winners)}", flush=True)


if __name__ == "__main__":
    main()
