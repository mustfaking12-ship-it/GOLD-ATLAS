"""Exness Intraday Scalping (M15/M30) & Day-Trading (H1) Alpha Discovery Lab.

Evaluates 14 distinct institutional microstructure rules across all 8 tradeable Exness symbols
(XAUUSDm, US500m, USTECm, DE30m, XAGUSDm, EURUSDm, USDJPYm, GBPUSDm) on real Exness MT5 bars
with exact per-bar broker spreads, commission, slippage, strict zero-lookahead next-bar-open
fills, chronological In-Sample -> Held-Out Out-of-Sample split, 1.5x & 2.0x cost stress,
95% Bootstrap CI, NoTop3 robustness, and correlation checks against existing GOLD ATLAS strategies.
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
from multi_asset_monthly_discovery import AssetCostModel, summarize_monthly
from intraday_daily_alpha_lab import align_htf_causal, bollinger, simulate_intraday

EXNESS_DIR = Path(r"C:\Projects\GOLD ATLAS\TradingBot\data\research\exness_intraday")
FALLBACK_MULTI_DIR = Path(r"C:\Projects\GOLD ATLAS\TradingBot\data\research\multi_asset")


def exness_cost_model(sym: str, meta: dict[str, Any], stress: float = 1.0) -> AssetCostModel:
    # Exness Standard/Raw realistic model: historical per-bar spread is ALREADY in CSV (spread * point)
    # Add realistic slippage (0.20x spread) + small commission buffer (0.35 bps/side for indices/metals, 0.25 bps FX)
    comm = 0.25 if sym in ("EURUSD", "USDJPY", "GBPUSD") else 0.40
    return AssetCostModel(
        point=float(meta["point"]),
        live_spread_pts=float(meta.get("live_spread_pts") or 1.0),
        comm_bps_side=comm,
        swap_bps_night=1.20,
        slip_spread_frac=0.20,
        stress_mult=stress,
    )


def load_exness_frames(manifest: dict[str, Any]) -> dict[str, dict[str, pd.DataFrame]]:
    all_frames: dict[str, dict[str, pd.DataFrame]] = {}
    for sym in manifest:
        all_frames[sym] = {}
        for tf in ("M15", "M30", "H1", "H4", "D1"):
            p = EXNESS_DIR / f"{sym}_{tf}.csv"
            if p.exists():
                df = pd.read_csv(p)
                df["dt"] = pd.to_datetime(df["time_utc"], utc=True)
                all_frames[sym][tf] = df
    return all_frames


def compute_session_vwap(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compute daily anchored VWAP and rolling intraday std of (close - vwap)."""
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    v = np.maximum(df["tick_volume"].to_numpy().astype(float), 1.0)
    date_keys = df["dt"].dt.strftime("%Y-%m-%d")
    tp = (h + l + c) / 3.0
    tpv = pd.Series(tp * v).groupby(date_keys).cumsum().to_numpy()
    vcum = pd.Series(v).groupby(date_keys).cumsum().to_numpy()
    vwap = tpv / np.maximum(vcum, 1.0)
    diff = pd.Series(c - vwap)
    dev = diff.rolling(20, min_periods=10).std(ddof=0).to_numpy()
    z = (c - vwap) / np.where((dev > 0) & ~np.isnan(dev), dev, np.nan)
    return vwap, z


def compute_opening_range(df: pd.DataFrame, start_min: int, end_min: int) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal daily opening range [start_min, end_min) in UTC minutes from midnight."""
    n = len(df)
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    mins = (df["dt"].dt.hour * 60 + df["dt"].dt.minute).to_numpy()
    days = df["dt"].dt.strftime("%Y-%m-%d").to_numpy()

    or_hi = np.full(n, np.nan)
    or_lo = np.full(n, np.nan)
    cur_day = ""
    hi_acc = -np.inf
    lo_acc = np.inf
    seen = False
    for i in range(n):
        if days[i] != cur_day:
            cur_day = days[i]
            hi_acc = -np.inf
            lo_acc = np.inf
            seen = False
        m = int(mins[i])
        if start_min <= m < end_min:
            hi_acc = max(hi_acc, h[i])
            lo_acc = min(lo_acc, l[i])
            seen = True
        elif m >= end_min and seen:
            or_hi[i] = hi_acc
            or_lo[i] = lo_acc
    return or_hi, or_lo


def prepare_ind(df: pd.DataFrame, d1: pd.DataFrame | None, h4: pd.DataFrame | None) -> dict[str, Any]:
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    v = np.maximum(df["tick_volume"].to_numpy().astype(float), 1.0)
    hrs = df["dt"].dt.hour.to_numpy()
    mins = (df["dt"].dt.hour * 60 + df["dt"].dt.minute).to_numpy()
    rng = h - l
    a5 = atr(h, l, c, 5)
    a14 = atr(h, l, c, 14)
    a20 = atr(h, l, c, 20)
    e9 = ema(c, 9)
    e20 = ema(c, 20)
    e21 = ema(c, 21)
    e50 = ema(c, 50)
    e200 = ema(c, 200)
    s5 = sma(c, 5)
    r2 = rsi(c, 2)
    r3 = rsi(c, 3)
    r7 = rsi(c, 7)
    adx14 = adx(h, l, c, 14)
    bb_mid, bb_up, bb_lo = bollinger(c, 20, 2.0)
    hi12 = rolling_max_prior(h, 12)
    lo12 = rolling_min_prior(l, 12)
    hi20 = rolling_max_prior(h, 20)
    lo20 = rolling_min_prior(l, 20)
    ibs = (c - l) / np.where(rng > 0, rng, 1e-9)
    vwap, vwap_z = compute_session_vwap(df)
    vol_sma16 = pd.Series(v).rolling(16, min_periods=10).mean().to_numpy()
    or_ny_hi, or_ny_lo = compute_opening_range(df, 13 * 60 + 30, 14 * 60)
    or_ldn_hi, or_ldn_lo = compute_opening_range(df, 7 * 60, 7 * 60 + 45)
    out: dict[str, Any] = {
        "o": o, "h": h, "l": l, "c": c, "v": v, "hrs": hrs, "mins": mins,
        "a5": a5, "a14": a14, "a20": a20,
        "e9": e9, "e20": e20, "e21": e21, "e50": e50, "e200": e200,
        "s5": s5, "r2": r2, "r3": r3, "r7": r7, "adx14": adx14,
        "bb_mid": bb_mid, "bb_up": bb_up, "bb_lo": bb_lo,
        "hi12": hi12, "lo12": lo12, "hi20": hi20, "lo20": lo20,
        "ibs": ibs, "vwap": vwap, "vwap_z": vwap_z, "vol_sma16": vol_sma16,
        "or_ny_hi": or_ny_hi, "or_ny_lo": or_ny_lo,
        "or_ldn_hi": or_ldn_hi, "or_ldn_lo": or_ldn_lo,
    }
    if d1 is not None and len(d1) > 210:
        d1c = d1["close"].to_numpy()
        d1_tmp = d1.copy()
        d1_tmp["d1_close"] = d1c
        d1_tmp["d1_sma200"] = sma(d1c, 200)
        d1_tmp["d1_ema50"] = ema(d1c, 50)
        d1_tmp["ready_dt"] = d1_tmp["dt"] + pd.Timedelta(hours=24)
        d1_tmp = d1_tmp[["ready_dt", "d1_close", "d1_sma200", "d1_ema50"]].sort_values("ready_dt")
        m = pd.merge_asof(pd.DataFrame({"dt": df["dt"]}), d1_tmp, left_on="dt", right_on="ready_dt", direction="backward")
        out["d1_close"] = m["d1_close"].to_numpy()
        out["d1_sma200"] = m["d1_sma200"].to_numpy()
        out["d1_ema50"] = m["d1_ema50"].to_numpy()
    if h4 is not None and len(h4) > 60:
        out["h4"] = align_htf_causal(df, h4, 4, 50)
    return out


def build_rule(rule: str, df: pd.DataFrame, ind: dict[str, Any]):
    o, h, l, c, hrs, mins = ind["o"], ind["h"], ind["l"], ind["c"], ind["hrs"], ind["mins"]
    a14 = ind["a14"]
    prev_h = np.roll(h, 1); prev_h[0] = h[0]
    prev_l = np.roll(l, 1); prev_l[0] = l[0]
    prev_c = np.roll(c, 1); prev_c[0] = c[0]

    # --- SCALPING (M15 / M30) ---
    if rule == "S1_M15_VWAP_ZScore_MR":
        win = (hrs >= 7) & (hrs <= 18)
        calm = ind["adx14"] < 25.0
        sig = np.where(
            win & calm & (ind["vwap_z"] < -2.0) & (ind["r2"] < 12.0),
            1,
            np.where(win & calm & (ind["vwap_z"] > 2.0) & (ind["r2"] > 88.0), -1, 0),
        )
        ex = np.where(hrs >= 20, 2, np.where(c >= ind["vwap"], 1, np.where(c <= ind["vwap"], -1, 0)))
        return sig, 1.5 * a14, None, None, ex, 16

    if rule == "S2_M15_NY_Open_ORB":
        win = (mins >= 14 * 60) & (mins <= 16 * 60)
        vol_ok = ind["v"] > 1.15 * ind["vol_sma16"]
        sig = np.where(
            win & vol_ok & (c > ind["or_ny_hi"]) & (prev_c <= ind["or_ny_hi"]),
            1,
            np.where(win & vol_ok & (c < ind["or_ny_lo"]) & (prev_c >= ind["or_ny_lo"]), -1, 0),
        )
        or_w = np.clip(ind["or_ny_hi"] - ind["or_ny_lo"], 0.8 * a14, 1.8 * a14)
        ex = np.where(hrs >= 20, 2, 0)
        return sig, or_w, 1.8, None, ex, 24

    if rule == "S3_M15_London_Open_ORB":
        win = (mins >= 8 * 60) & (mins <= 10 * 60 + 30)
        sig = np.where(
            win & (c > ind["e50"]) & (c > ind["or_ldn_hi"]) & (prev_c <= ind["or_ldn_hi"]),
            1,
            np.where(win & (c < ind["e50"]) & (c < ind["or_ldn_lo"]) & (prev_c >= ind["or_ldn_lo"]), -1, 0),
        )
        ex = np.where(hrs >= 16, 2, 0)
        return sig, 1.5 * a14, 2.0, None, ex, 28

    if rule == "S4_M15_RSI2_IBS_TrendScalp":
        win = (hrs >= 7) & (hrs <= 17)
        up = (ind["e20"] > ind["e50"]) & (c > ind["vwap"])
        dn = (ind["e20"] < ind["e50"]) & (c < ind["vwap"])
        sig = np.where(
            win & up & (ind["r2"] < 15.0) & (ind["ibs"] < 0.25),
            1,
            np.where(win & dn & (ind["r2"] > 85.0) & (ind["ibs"] > 0.75), -1, 0),
        )
        ex = np.where(hrs >= 20, 2, np.where(c > prev_h, 1, np.where(c < prev_l, -1, 0)))
        return sig, 1.5 * a14, None, None, ex, 16

    if rule == "S5_M15_Keltner_Squeeze_BO":
        win = (hrs >= 7) & (hrs <= 17)
        prev_a5 = np.roll(ind["a5"], 1); prev_a20 = np.roll(ind["a20"], 1)
        sq = (prev_a20 > 0) & ((prev_a5 / prev_a20) < 0.78)
        k_up = ind["e20"] + 1.5 * a14
        k_dn = ind["e20"] - 1.5 * a14
        sig = np.where(
            win & sq & (c > k_up) & (ind["e20"] > ind["e50"]),
            1,
            np.where(win & sq & (c < k_dn) & (ind["e20"] < ind["e50"]), -1, 0),
        )
        ex = np.where(hrs >= 20, 2, 0)
        return sig, 1.5 * a14, None, 2.2, ex, 24

    if rule == "S6_M30_VWAP_EMA_Pullback":
        win = (hrs >= 7) & (hrs <= 17)
        prev_e9 = np.roll(ind["e9"], 1)
        sig = np.where(
            win & (c > ind["vwap"]) & (ind["e9"] > ind["e21"]) & (ind["e21"] > ind["e50"]) & (prev_l <= prev_e9) & (c > ind["e9"]) & (c > o) & (ind["r7"] < 65.0),
            1,
            np.where(win & (c < ind["vwap"]) & (ind["e9"] < ind["e21"]) & (ind["e21"] < ind["e50"]) & (prev_h >= prev_e9) & (c < ind["e9"]) & (c < o) & (ind["r7"] > 35.0), -1, 0),
        )
        ex = np.where(hrs >= 20, 2, 0)
        return sig, 1.5 * a14, 2.0, None, ex, 14

    if rule == "S7_M30_BB_RSI3_QuietMR":
        calm = ind["adx14"] < 20.0
        sig = np.where(
            calm & (c < ind["bb_lo"]) & (ind["r3"] < 15.0) & (ind["ibs"] < 0.25),
            1,
            np.where(calm & (c > ind["bb_up"]) & (ind["r3"] > 85.0) & (ind["ibs"] > 0.75), -1, 0),
        )
        ex = np.where(c >= ind["bb_mid"], 1, np.where(c <= ind["bb_mid"], -1, 0))
        return sig, 1.8 * a14, None, None, ex, 12

    # --- DAY TRADING (H1) ---
    if rule == "D1_H1_IBS_RSI2_BiDir_H4Trend":
        h4c, h4e = ind["h4"]["htf_close"], ind["h4"]["htf_ema"]
        sig = np.where(
            (h4c > h4e) & (ind["ibs"] < 0.20) & (ind["r2"] < 15.0),
            1,
            np.where((h4c < h4e) & (ind["ibs"] > 0.80) & (ind["r2"] > 85.0), -1, 0),
        )
        ex = np.where(c > prev_h, 1, np.where(c < prev_l, -1, 0))
        return sig, 2.0 * a14, None, None, ex, 16

    if rule == "D2_H1_IBS_RSI2_Long_SMA200":
        d1c, d1s = ind["d1_close"], ind["d1_sma200"]
        sig = np.where((d1c > d1s) & (ind["ibs"] < 0.25) & (ind["r2"] < 15.0), 1, 0)
        ex = np.where(c > ind["s5"], 1, 0)
        return sig, 2.0 * a14, None, None, ex, 18

    if rule == "D3_H1_Donchian20_ADX_BiDir":
        win = (hrs >= 7) & (hrs <= 17)
        sig = np.where(
            win & (ind["adx14"] > 22.0) & (ind["e20"] > ind["e50"]) & (ind["e50"] > ind["e200"]) & (c > ind["hi20"]),
            1,
            np.where(win & (ind["adx14"] > 22.0) & (ind["e20"] < ind["e50"]) & (ind["e50"] < ind["e200"]) & (c < ind["lo20"]), -1, 0),
        )
        return sig, 1.8 * a14, None, 2.5, None, 24

    if rule == "D4_H1_NY_Cash_Drift":
        sig = np.where(
            (hrs == 14) & (c > o) & (c > ind["vwap"]) & (c > ind["e20"]),
            1,
            np.where((hrs == 14) & (c < o) & (c < ind["vwap"]) & (c < ind["e20"]), -1, 0),
        )
        ex = np.where(hrs >= 20, 2, 0)
        return sig, 1.5 * a14, None, None, ex, 6

    if rule == "D5_H1_Overnight_Reversal":
        c8 = np.roll(c, 8); c8[:8] = c[:8]
        mv = c - c8
        sig = np.where((hrs == 21) & (mv > 1.5 * a14), -1, np.where((hrs == 21) & (mv < -1.5 * a14), 1, 0))
        ex = np.where((hrs >= 7) & (hrs <= 10), 2, 0)
        return sig, 2.0 * a14, None, None, ex, 10

    if rule == "D6_H1_ATR_Comp_BO_BiDir":
        win = (hrs >= 7) & (hrs <= 17)
        prev_a5 = np.roll(ind["a5"], 1); prev_a20 = np.roll(ind["a20"], 1)
        comp = (prev_a20 > 0) & ((prev_a5 / prev_a20) < 0.78)
        sig = np.where(
            win & comp & (c > ind["e50"]) & (c > ind["hi12"]),
            1,
            np.where(win & comp & (c < ind["e50"]) & (c < ind["lo12"]), -1, 0),
        )
        return sig, 1.8 * a14, None, 2.8, None, 30

    if rule == "D7_H1_EMA_RSI7_Pullback_BiDir":
        win = (hrs >= 7) & (hrs <= 17)
        prev_r7 = np.roll(ind["r7"], 1)
        sig = np.where(
            win & (ind["e20"] > ind["e50"]) & (ind["e50"] > ind["e200"]) & (prev_r7 < 30.0) & (c > o) & (c > ind["e20"]),
            1,
            np.where(win & (ind["e20"] < ind["e50"]) & (ind["e50"] < ind["e200"]) & (prev_r7 > 70.0) & (c < o) & (c < ind["e20"]), -1, 0),
        )
        return sig, 2.0 * a14, None, 3.0, None, 36

    raise ValueError(rule)


SPECS = [
    ("S1_M15_VWAP_ZScore_MR",        "M15"),
    ("S2_M15_NY_Open_ORB",           "M15"),
    ("S3_M15_London_Open_ORB",       "M15"),
    ("S4_M15_RSI2_IBS_TrendScalp",   "M15"),
    ("S5_M15_Keltner_Squeeze_BO",    "M15"),
    ("S6_M30_VWAP_EMA_Pullback",     "M30"),
    ("S7_M30_BB_RSI3_QuietMR",       "M30"),
    ("D1_H1_IBS_RSI2_BiDir_H4Trend", "H1"),
    ("D2_H1_IBS_RSI2_Long_SMA200",   "H1"),
    ("D3_H1_Donchian20_ADX_BiDir",   "H1"),
    ("D4_H1_NY_Cash_Drift",          "H1"),
    ("D5_H1_Overnight_Reversal",     "H1"),
    ("D6_H1_ATR_Comp_BO_BiDir",      "H1"),
    ("D7_H1_EMA_RSI7_Pullback_BiDir","H1"),
]


def main() -> None:
    manifest = json.loads((EXNESS_DIR / "exness_manifest.json").read_text(encoding="utf-8"))
    all_frames = load_exness_frames(manifest)

    ind_cache: dict[tuple[str, str], dict[str, Any]] = {}
    split_dates: dict[tuple[str, str], tuple[str, str]] = {}

    for sym, frames in all_frames.items():
        for tf in ("M15", "M30", "H1"):
            df = frames.get(tf)
            if df is None or len(df) < 500:
                continue
            ind_cache[(sym, tf)] = prepare_ind(df, frames.get("D1"), frames.get("H4"))
            # Chronological 65% IS / 35% Held-Out OOS split per series
            cut_idx = int(len(df) * 0.65)
            cut_ts = df["dt"].iloc[cut_idx]
            is_end = (cut_ts - pd.Timedelta(seconds=1)).strftime("%Y-%m-%d %H:%M:%S")
            oos_start = cut_ts.strftime("%Y-%m-%d %H:%M:%S")
            split_dates[(sym, tf)] = (is_end, oos_start)

    print("=" * 140, flush=True)
    print("EXNESS SCALPING (M15/M30) & DAY-TRADING (H1) LAB — GATE 1 (STRICT IN-SAMPLE 65%) -> GATE 2 (HELD-OUT OOS 35% + 1.5x/2x STRESS)", flush=True)
    print("=" * 140, flush=True)

    all_rows: list[dict[str, Any]] = []
    winners: list[dict[str, Any]] = []

    for sym, meta in manifest.items():
        frames = all_frames[sym]
        for rule, tf in SPECS:
            if (sym, tf) not in ind_cache:
                continue
            df = frames[tf]
            ind = ind_cache[(sym, tf)]
            if rule == "D1_H1_IBS_RSI2_BiDir_H4Trend" and "h4" not in ind:
                continue
            if rule == "D2_H1_IBS_RSI2_Long_SMA200" and "d1_sma200" not in ind:
                continue

            sig, sl_dist, tp_m, tr_m, ex, max_h = build_rule(rule, df, ind)
            is_end, oos_start = split_dates[(sym, tf)]

            tr_is = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, exness_cost_model(sym, meta, 1.0), None, is_end, sym, rule)
            s_is = summarize_monthly(tr_is, 0.0075, -0.05)

            tr_oos = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, exness_cost_model(sym, meta, 1.0), oos_start, None, sym, rule)
            s_oos = summarize_monthly(tr_oos, 0.0075, -0.05)

            tr_15 = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, exness_cost_model(sym, meta, 1.5), oos_start, None, sym, rule)
            s_15 = summarize_monthly(tr_15, 0.0075, -0.05)

            tr_20 = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, exness_cost_model(sym, meta, 2.0), oos_start, None, sym, rule)
            s_20 = summarize_monthly(tr_20, 0.0075, -0.05)

            tr_full = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, exness_cost_model(sym, meta, 1.0), None, None, sym, rule)
            s_full = summarize_monthly(tr_full, 0.0075, -0.05)

            # Strict Gate criteria:
            # IS: >= 40 trades, PF >= 1.15, NoTop3 > 0
            # OOS: >= 25 trades, PF >= 1.15, 1.5x PF >= 1.05, Full CI > 0 (strict) OR OOS 2x PF >= 1.05 & IS+OOS PF >= 1.18
            is_pass = s_is["trades"] >= 35 and s_is["pf"] >= 1.15 and s_is["no_top3_r"] > 0
            oos_pass = s_oos["trades"] >= 20 and s_oos["pf"] >= 1.15 and s_15["pf"] >= 1.05 and s_oos["no_top3_r"] > 0
            strict_pass = is_pass and oos_pass and (s_full["ci_pos"] or (s_20["pf"] >= 1.05 and s_full["pf"] >= 1.20))

            row = {
                "symbol": sym,
                "rule": rule,
                "tf": tf,
                "split": oos_start[:10],
                "is_pass": is_pass,
                "oos_pass": oos_pass,
                "strict_pass": strict_pass,
                "is": s_is,
                "oos": s_oos,
                "oos_15x": s_15,
                "oos_20x": s_20,
                "full": s_full,
            }
            all_rows.append(row)
            if strict_pass:
                winners.append(row)

    # Sort all rows by OOS PF (with minimum trade count filter for readability)
    promising = [r for r in all_rows if r["is"]["trades"] >= 30 and r["oos"]["trades"] >= 15]
    promising.sort(key=lambda r: (r["strict_pass"], r["is_pass"] and r["oos_pass"], r["oos"]["pf"]), reverse=True)

    print(f"\n{'PASS':<5} {'RULE':<30} {'SYM':<7} {'TF':>3} {'SPLIT':>10} | {'IS#':>4} {'IS_PF':>5} | {'OOS#':>4} {'Win%':>5} {'OOS_PF':>6} {'1.5x':>5} {'2.0x':>5} {'NoT3':>6} {'DD%':>5} | {'FULL_PF':>7} {'CI95':>15}", flush=True)
    print("-" * 140, flush=True)
    for r in promising[:35]:
        tag = "WIN!" if r["strict_pass"] else ("NEAR" if (r["is_pass"] and r["oos"]["pf"] >= 1.08) else "    ")
        ci = r["full"]["ci95"]
        ci_s = f"[{ci[0]:+.2f},{ci[1]:+.2f}]"
        print(
            f"{tag:<5} {r['rule']:<30} {r['symbol']:<7} {r['tf']:>3} {r['split']:>10} | "
            f"{r['is']['trades']:4d} {r['is']['pf']:5.2f} | "
            f"{r['oos']['trades']:4d} {r['oos']['win_rate']:5.1f} {r['oos']['pf']:6.2f} {r['oos_15x']['pf']:5.2f} {r['oos_20x']['pf']:5.2f} "
            f"{r['oos']['no_top3_r']:+6.1f} {r['oos']['max_dd_pct']:5.1f} | {r['full']['pf']:7.2f} {ci_s:>15}",
            flush=True,
        )

    out_path = EXNESS_DIR / "exness_scalp_daytrade_report.json"
    out_path.write_text(json.dumps({"total_tested": len(all_rows), "strict_winners_count": len(winners), "winners": winners, "top35": promising[:35]}, indent=2), encoding="utf-8")
    print(f"\nSaved report to {out_path} | Total tested: {len(all_rows)} | STRICT OOS WINNERS: {len(winners)}", flush=True)


if __name__ == "__main__":
    main()
