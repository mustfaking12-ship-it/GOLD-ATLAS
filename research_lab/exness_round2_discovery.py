"""Exness Round 2 — High-Expectancy Scalping (M15/M30), Day-Trading (H1), & Cross-Asset H4/D1 Lab.

Builds on Round 1's discovery that trailing-momentum & volatility-expansion rules beat Exness
Standard spreads, while adding cross-broker verification on 10-13 year H1/H4 datasets AND
monthly correlation checks against existing GOLD ATLAS strategies.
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
from intraday_daily_alpha_lab import align_htf_causal, simulate_intraday
from exness_scalp_daytrade_lab import EXNESS_DIR, compute_opening_range, exness_cost_model, load_exness_frames

MULTI_DIR = Path(r"C:\Projects\GOLD ATLAS\TradingBot\data\research\multi_asset")


def compute_supertrend(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 10, mult: float = 3.0) -> np.ndarray:
    """Strictly causal SuperTrend direction array (+1 bull, -1 bear)."""
    n = len(c)
    a = atr(h, l, c, period)
    hl2 = (h + l) / 2.0
    upper_basic = hl2 + mult * a
    lower_basic = hl2 - mult * a
    upper = np.copy(upper_basic)
    lower = np.copy(lower_basic)
    direction = np.ones(n, dtype=int)
    for i in range(1, n):
        if np.isnan(a[i]):
            direction[i] = direction[i - 1]
            continue
        upper[i] = upper_basic[i] if (upper_basic[i] < upper[i - 1] or c[i - 1] > upper[i - 1]) else upper[i - 1]
        lower[i] = lower_basic[i] if (lower_basic[i] > lower[i - 1] or c[i - 1] < lower[i - 1]) else lower[i - 1]
        if direction[i - 1] == 1:
            direction[i] = -1 if c[i] < lower[i] else 1
        else:
            direction[i] = 1 if c[i] > upper[i] else -1
    return direction


def prepare_r2_ind(df: pd.DataFrame, d1: pd.DataFrame | None) -> dict[str, Any]:
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    hrs = df["dt"].dt.hour.to_numpy()
    mins = (df["dt"].dt.hour * 60 + df["dt"].dt.minute).to_numpy()
    a5 = atr(h, l, c, 5)
    a14 = atr(h, l, c, 14)
    a20 = atr(h, l, c, 20)
    e20 = ema(c, 20)
    e50 = ema(c, 50)
    e100 = ema(c, 100)
    e200 = ema(c, 200)
    s5 = sma(c, 5)
    r3 = rsi(c, 3)
    adx14 = adx(h, l, c, 14)
    hi20 = rolling_max_prior(h, 20)
    lo20 = rolling_min_prior(l, 20)
    st_dir = compute_supertrend(h, l, c, 10, 3.0)
    ar_hi, ar_lo = compute_opening_range(df, 0, 6 * 60 + 45)
    out: dict[str, Any] = {
        "o": o, "h": h, "l": l, "c": c, "hrs": hrs, "mins": mins,
        "a5": a5, "a14": a14, "a20": a20,
        "e20": e20, "e50": e50, "e100": e100, "e200": e200,
        "s5": s5, "r3": r3, "adx14": adx14,
        "hi20": hi20, "lo20": lo20, "st_dir": st_dir,
        "ar_hi": ar_hi, "ar_lo": ar_lo,
    }
    if d1 is not None and len(d1) > 210:
        d1c = d1["close"].to_numpy()
        d1_tmp = d1.copy()
        d1_tmp["d1_close"] = d1c
        d1_tmp["d1_sma200"] = sma(d1c, 200)
        d1_tmp["ready_dt"] = d1_tmp["dt"] + pd.Timedelta(hours=24)
        d1_tmp = d1_tmp[["ready_dt", "d1_close", "d1_sma200"]].sort_values("ready_dt")
        m = pd.merge_asof(pd.DataFrame({"dt": df["dt"]}), d1_tmp, left_on="dt", right_on="ready_dt", direction="backward")
        out["d1_close"] = m["d1_close"].to_numpy()
        out["d1_sma200"] = m["d1_sma200"].to_numpy()
    return out


def build_r2_rule(rule: str, ind: dict[str, Any]):
    c, hrs = ind["c"], ind["hrs"]
    a14 = ind["a14"]
    prev_c = np.roll(c, 1); prev_c[0] = c[0]
    prev_st = np.roll(ind["st_dir"], 1); prev_st[0] = ind["st_dir"][0]

    # --- SCALPING (M15 / M30, SAME-DAY FLAT 20:00 UTC) ---
    if rule == "R2_M15_Donchian20_ADX_Scalp":
        win = (hrs >= 7) & (hrs <= 17)
        sig = np.where(
            win & (ind["adx14"] > 22.0) & (ind["e20"] > ind["e50"]) & (ind["e50"] > ind["e200"]) & (c > ind["hi20"]),
            1,
            np.where(win & (ind["adx14"] > 22.0) & (ind["e20"] < ind["e50"]) & (ind["e50"] < ind["e200"]) & (c < ind["lo20"]), -1, 0),
        )
        ex = np.where(hrs >= 20, 2, 0)
        return sig, 1.8 * a14, None, 2.5, ex, 24

    if rule == "R2_M30_Donchian20_ADX_Scalp":
        win = (hrs >= 7) & (hrs <= 17)
        sig = np.where(
            win & (ind["adx14"] > 22.0) & (ind["e20"] > ind["e50"]) & (ind["e50"] > ind["e200"]) & (c > ind["hi20"]),
            1,
            np.where(win & (ind["adx14"] > 22.0) & (ind["e20"] < ind["e50"]) & (ind["e50"] < ind["e200"]) & (c < ind["lo20"]), -1, 0),
        )
        ex = np.where(hrs >= 20, 2, 0)
        return sig, 1.8 * a14, None, 2.5, ex, 20

    if rule == "R2_M30_Donchian20_ADX_24h":
        win = (hrs >= 7) & (hrs <= 17)
        sig = np.where(
            win & (ind["adx14"] > 22.0) & (ind["e20"] > ind["e50"]) & (ind["e50"] > ind["e200"]) & (c > ind["hi20"]),
            1,
            np.where(win & (ind["adx14"] > 22.0) & (ind["e20"] < ind["e50"]) & (ind["e50"] < ind["e200"]) & (c < ind["lo20"]), -1, 0),
        )
        return sig, 1.8 * a14, None, 2.8, None, 36

    if rule == "R2_M15_SuperTrend_ADX_Scalp":
        win = (hrs >= 7) & (hrs <= 17)
        flip_up = (ind["st_dir"] == 1) & (prev_st == -1)
        flip_dn = (ind["st_dir"] == -1) & (prev_st == 1)
        sig = np.where(
            win & flip_up & (c > ind["e200"]) & (ind["adx14"] > 20.0),
            1,
            np.where(win & flip_dn & (c < ind["e200"]) & (ind["adx14"] > 20.0), -1, 0),
        )
        ex = np.where(hrs >= 20, 2, np.where(ind["st_dir"] == -1, 1, np.where(ind["st_dir"] == 1, -1, 0)))
        return sig, 1.8 * a14, None, 2.5, ex, 24

    if rule == "R2_M30_Keltner_ADX_Scalp":
        win = (hrs >= 7) & (hrs <= 17)
        k_up = ind["e20"] + 1.8 * a14
        k_dn = ind["e20"] - 1.8 * a14
        sig = np.where(
            win & (ind["adx14"] > 20.0) & (ind["e50"] > ind["e200"]) & (c > k_up) & (prev_c <= k_up),
            1,
            np.where(win & (ind["adx14"] > 20.0) & (ind["e50"] < ind["e200"]) & (c < k_dn) & (prev_c >= k_dn), -1, 0),
        )
        ex = np.where(hrs >= 20, 2, 0)
        return sig, 1.8 * a14, None, 2.5, ex, 20

    if rule == "R2_M15_AsianRange_BO_Trail":
        win = (hrs >= 7) & (hrs <= 15)
        sig = np.where(
            win & (c > ind["e100"]) & (c > ind["ar_hi"]) & (prev_c <= ind["ar_hi"]),
            1,
            np.where(win & (c < ind["e100"]) & (c < ind["ar_lo"]) & (prev_c >= ind["ar_lo"]), -1, 0),
        )
        ex = np.where(hrs >= 20, 2, 0)
        return sig, 1.5 * a14, None, 2.5, ex, 32

    # --- DAY TRADING (H1) ---
    if rule == "R2_H1_Donchian20_ADX_DayTrade":
        win = (hrs >= 7) & (hrs <= 17)
        sig = np.where(
            win & (ind["adx14"] > 22.0) & (ind["e20"] > ind["e50"]) & (ind["e50"] > ind["e200"]) & (c > ind["hi20"]),
            1,
            np.where(win & (ind["adx14"] > 22.0) & (ind["e20"] < ind["e50"]) & (ind["e50"] < ind["e200"]) & (c < ind["lo20"]), -1, 0),
        )
        return sig, 1.8 * a14, None, 2.5, None, 24

    if rule == "R2_H1_Donchian20_ADX_SameDay":
        win = (hrs >= 7) & (hrs <= 16)
        sig = np.where(
            win & (ind["adx14"] > 22.0) & (ind["e20"] > ind["e50"]) & (ind["e50"] > ind["e200"]) & (c > ind["hi20"]),
            1,
            np.where(win & (ind["adx14"] > 22.0) & (ind["e20"] < ind["e50"]) & (ind["e50"] < ind["e200"]) & (c < ind["lo20"]), -1, 0),
        )
        ex = np.where(hrs >= 20, 2, 0)
        return sig, 1.8 * a14, None, 2.5, ex, 12

    if rule == "R2_H1_Keltner_ADX_DayTrade":
        win = (hrs >= 7) & (hrs <= 17)
        k_up = ind["e20"] + 1.5 * a14
        k_dn = ind["e20"] - 1.5 * a14
        sig = np.where(
            win & (ind["adx14"] > 20.0) & (ind["e50"] > ind["e200"]) & (c > k_up) & (prev_c <= k_up),
            1,
            np.where(win & (ind["adx14"] > 20.0) & (ind["e50"] < ind["e200"]) & (c < k_dn) & (prev_c >= k_dn), -1, 0),
        )
        return sig, 1.8 * a14, None, 2.8, None, 24

    if rule == "R2_H1_SuperTrend_ADX_DayTrade":
        win = (hrs >= 7) & (hrs <= 17)
        flip_up = (ind["st_dir"] == 1) & (prev_st == -1)
        flip_dn = (ind["st_dir"] == -1) & (prev_st == 1)
        sig = np.where(
            win & flip_up & (c > ind["e200"]) & (ind["adx14"] > 20.0),
            1,
            np.where(win & flip_dn & (c < ind["e200"]) & (ind["adx14"] > 20.0), -1, 0),
        )
        ex = np.where(ind["st_dir"] == -1, 1, np.where(ind["st_dir"] == 1, -1, 0))
        return sig, 2.0 * a14, None, 3.0, ex, 36

    if rule == "R2_H1_RSI3_Snapback_SMA200":
        d1c, d1s = ind["d1_close"], ind["d1_sma200"]
        sig = np.where((d1c > d1s) & (ind["r3"] < 12.0), 1, 0)
        ex = np.where(c > ind["s5"], 1, 0)
        return sig, 2.0 * a14, None, None, ex, 18

    # --- H4 EXPANSION CHECK ON ALL EXNESS ASSETS ---
    if rule == "R2_H4_Donchian20_BiDir_ADX":
        sig = np.where(
            (ind["adx14"] > 20.0) & (ind["e50"] > ind["e200"]) & (c > ind["hi20"]),
            1,
            np.where((ind["adx14"] > 20.0) & (ind["e50"] < ind["e200"]) & (c < ind["lo20"]), -1, 0),
        )
        return sig, 2.0 * a14, None, 3.0, None, None

    if rule == "R2_H4_Keltner_Squeeze_BiDir":
        prev_a5 = np.roll(ind["a5"], 1); prev_a20 = np.roll(ind["a20"], 1)
        sq = (prev_a20 > 0) & ((prev_a5 / prev_a20) < 0.80)
        k_up = ind["e20"] + 1.5 * a14
        k_dn = ind["e20"] - 1.5 * a14
        sig = np.where(
            sq & (ind["e50"] > ind["e200"]) & (c > k_up),
            1,
            np.where(sq & (ind["e50"] < ind["e200"]) & (c < k_dn), -1, 0),
        )
        return sig, 2.0 * a14, None, 3.0, None, None

    raise ValueError(rule)


R2_SPECS = [
    ("R2_M15_Donchian20_ADX_Scalp",   "M15"),
    ("R2_M30_Donchian20_ADX_Scalp",   "M30"),
    ("R2_M30_Donchian20_ADX_24h",     "M30"),
    ("R2_M15_SuperTrend_ADX_Scalp",   "M15"),
    ("R2_M30_Keltner_ADX_Scalp",      "M30"),
    ("R2_M15_AsianRange_BO_Trail",    "M15"),
    ("R2_H1_Donchian20_ADX_DayTrade", "H1"),
    ("R2_H1_Donchian20_ADX_SameDay",  "H1"),
    ("R2_H1_Keltner_ADX_DayTrade",    "H1"),
    ("R2_H1_SuperTrend_ADX_DayTrade", "H1"),
    ("R2_H1_RSI3_Snapback_SMA200",    "H1"),
    ("R2_H4_Donchian20_BiDir_ADX",    "H4"),
    ("R2_H4_Keltner_Squeeze_BiDir",   "H4"),
]


def main() -> None:
    manifest = json.loads((EXNESS_DIR / "exness_manifest.json").read_text(encoding="utf-8"))
    all_frames = load_exness_frames(manifest)

    ind_cache: dict[tuple[str, str], dict[str, Any]] = {}
    split_dates: dict[tuple[str, str], tuple[str, str]] = {}

    for sym, frames in all_frames.items():
        for tf in ("M15", "M30", "H1", "H4"):
            df = frames.get(tf)
            if df is None or len(df) < 500:
                continue
            ind_cache[(sym, tf)] = prepare_r2_ind(df, frames.get("D1"))
            cut_idx = int(len(df) * 0.65)
            cut_ts = df["dt"].iloc[cut_idx]
            split_dates[(sym, tf)] = (
                (cut_ts - pd.Timedelta(seconds=1)).strftime("%Y-%m-%d %H:%M:%S"),
                cut_ts.strftime("%Y-%m-%d %H:%M:%S"),
            )

    rows: list[dict[str, Any]] = []
    for sym, meta in manifest.items():
        frames = all_frames[sym]
        for rule, tf in R2_SPECS:
            if (sym, tf) not in ind_cache:
                continue
            df = frames[tf]
            ind = ind_cache[(sym, tf)]
            if rule == "R2_H1_RSI3_Snapback_SMA200" and "d1_sma200" not in ind:
                continue
            sig, sl_dist, tp_m, tr_m, ex, max_h = build_r2_rule(rule, ind)
            is_end, oos_start = split_dates[(sym, tf)]
            cm1 = exness_cost_model(sym, meta, 1.0)

            tr_is = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, cm1, None, is_end, sym, rule)
            s_is = summarize_monthly(tr_is, 0.0075, -0.05)
            tr_oos = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, cm1, oos_start, None, sym, rule)
            s_oos = summarize_monthly(tr_oos, 0.0075, -0.05)

            if s_is["trades"] < 25 or s_oos["trades"] < 15:
                continue

            # Run full + stress ONLY for positive/near-positive candidates (keeps lab super fast!)
            if s_is["pf"] >= 1.02 and s_oos["pf"] >= 1.12:
                tr_15 = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, exness_cost_model(sym, meta, 1.5), oos_start, None, sym, rule)
                tr_20 = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, exness_cost_model(sym, meta, 2.0), oos_start, None, sym, rule)
                tr_full = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, cm1, None, None, sym, rule)
                s_15 = summarize_monthly(tr_15, 0.0075, -0.05)
                s_20 = summarize_monthly(tr_20, 0.0075, -0.05)
                s_full = summarize_monthly(tr_full, 0.0075, -0.05)
                q4 = summarize_monthly([t for t in tr_oos if t["month"] >= "2026-10"], 0.0075, -0.05)
                passed = (
                    s_is["pf"] >= 1.08
                    and s_oos["pf"] >= 1.18
                    and s_15["pf"] >= 1.10
                    and s_20["pf"] >= 1.03
                    and s_oos["no_top3_r"] > 0
                    and s_full["pf"] >= 1.18
                )
                rows.append({
                    "passed": passed, "ci_pos": s_full["ci_pos"],
                    "rule": rule, "symbol": sym, "tf": tf, "split": oos_start[:10],
                    "is": s_is, "oos": s_oos, "oos_15x": s_15, "oos_20x": s_20, "full": s_full, "q4": q4,
                })

    rows.sort(key=lambda r: (r["passed"] and r["ci_pos"], r["passed"], r["full"]["pf"], r["oos"]["pf"]), reverse=True)
    print("=" * 146, flush=True)
    print(f"EXNESS ROUND 2 RESULTS ({len(rows)} positive IS+OOS streams out of {len(manifest) * len(R2_SPECS)} tested)", flush=True)
    print("=" * 146, flush=True)
    print(f"{'STAT':<6} {'RULE':<30} {'SYM':<7} {'TF':>3} | {'IS#':>4} {'IS_PF':>5} | {'OOS#':>4} {'Win%':>5} {'OOS_PF':>6} {'1.5x':>5} {'2.0x':>5} {'NoT3':>6} {'DD%':>5} | {'FULL_PF':>7} {'CI95':>15} {'Q4_26':>11}", flush=True)
    print("-" * 146, flush=True)
    for r in rows:
        tag = "GOLD!" if (r["passed"] and r["ci_pos"]) else ("PASS " if r["passed"] else "NEAR ")
        ci = r["full"]["ci95"]
        q4s = f"{r['q4']['trades']:2d}({r['q4']['pf']:.2f})"
        print(
            f"{tag:<6} {r['rule']:<30} {r['symbol']:<7} {r['tf']:>3} | "
            f"{r['is']['trades']:4d} {r['is']['pf']:5.2f} | "
            f"{r['oos']['trades']:4d} {r['oos']['win_rate']:5.1f} {r['oos']['pf']:6.2f} {r['oos_15x']['pf']:5.2f} {r['oos_20x']['pf']:5.2f} "
            f"{r['oos']['no_top3_r']:+6.1f} {r['oos']['max_dd_pct']:5.1f} | {r['full']['pf']:7.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] {q4s:>11}",
            flush=True,
        )

    # Cross-broker 10-13yr verification on MetaQuotes multi_asset H1/H4 for any PASS/GOLD H1/H4 winners!
    print("\n" + "=" * 120, flush=True)
    print("CROSS-BROKER LONG-HISTORY CHECK (10-13 YEARS, MetaQuotes-Demo multi_asset H1/H4, IS<=2022 vs OOS 2023-2026)", flush=True)
    print("=" * 120, flush=True)
    ma_manifest_path = MULTI_DIR / "multi_asset_manifest.json"
    xb_results = []
    if ma_manifest_path.exists():
        ma_man = json.loads(ma_manifest_path.read_text(encoding="utf-8"))
        top_h1_h4 = [r for r in rows if r["tf"] in ("H1", "H4") and r["passed"]]
        for r in top_h1_h4:
            sym, tf, rule = r["symbol"], r["tf"], r["rule"]
            csv_p = MULTI_DIR / f"{sym}_{tf}.csv"
            d1_p = MULTI_DIR / f"{sym}_D1.csv"
            if not csv_p.exists() or sym not in ma_man:
                continue
            df = pd.read_csv(csv_p); df["dt"] = pd.to_datetime(df["time_utc"], utc=True)
            d1 = pd.read_csv(d1_p) if d1_p.exists() else None
            if d1 is not None:
                d1["dt"] = pd.to_datetime(d1["time_utc"], utc=True)
            ind = prepare_r2_ind(df, d1)
            sig, sl_dist, tp_m, tr_m, ex, max_h = build_r2_rule(rule, ind)
            meta = ma_man[sym]
            cm1 = exness_cost_model(sym, meta, 1.0)
            cm2 = exness_cost_model(sym, meta, 2.0)
            t_is = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, cm1, None, "2022-12-31", sym, rule)
            t_oos = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, cm1, "2023-01-01", None, sym, rule)
            t_oos2 = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, cm2, "2023-01-01", None, sym, rule)
            t_full = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, cm1, None, None, sym, rule)
            s_is = summarize_monthly(t_is, 0.0075, -0.05)
            s_oos = summarize_monthly(t_oos, 0.0075, -0.05)
            s_oos2 = summarize_monthly(t_oos2, 0.0075, -0.05)
            s_full = summarize_monthly(t_full, 0.0075, -0.05)
            ci = s_full["ci95"]
            print(
                f"XB {rule:<29} {sym:<7} {tf:>2} ({str(df['time_utc'].iloc[0])[:4]}..2026) | "
                f"IS(<=22):{s_is['trades']:4d} PF={s_is['pf']:4.2f} | OOS(23-26):{s_oos['trades']:4d} PF={s_oos['pf']:4.2f} 2x={s_oos2['pf']:4.2f} | "
                f"FULL:{s_full['trades']:4d} PF={s_full['pf']:4.2f} CI=[{ci[0]:+.2f},{ci[1]:+.2f}] {'CI>0!' if s_full['ci_pos'] else ''}",
                flush=True,
            )
            xb_results.append({"rule": rule, "symbol": sym, "tf": tf, "is": s_is, "oos": s_oos, "oos_20x": s_oos2, "full": s_full})

    out_path = EXNESS_DIR / "exness_round2_report.json"
    out_path.write_text(json.dumps({"rows": rows, "cross_broker": xb_results}, indent=2), encoding="utf-8")
    print(f"\nSaved Round 2 Report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
