"""Intraday Daily-Active All-Weather Alpha Lab (10 Bidirectional Families x 15 Tradeable MT5 Symbols).

Tests fast intraday rules (M15, M30, H1) that work BOTH BUY and SELL without D1 SMA200 lock:
- Same-day or short-hold exits (zero overnight swap for same-day exits).
- Strict zero-lookahead chronological splits:
    * H1:  IS <= 2022-12-31 -> Held-Out OOS 2023-2026
    * M30: IS <= 2024-12-31 -> Held-Out OOS 2025-2026
    * M15: IS <= 2025-12-31 -> Held-Out OOS 2026
- Stress-tested at 1.0x, 1.5x, and 2.0x costs + 95% Bootstrap CI > 0 + Oct-Dec 2026 activity check.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strategy_discovery import adx, atr, ema, rolling_max_prior, rolling_min_prior, rsi
from multi_asset_monthly_discovery import AssetCostModel, bootstrap_ci, summarize_monthly

DATA_DIR = Path(r"C:\Projects\GOLD ATLAS\TradingBot\data\research\intraday")


def bollinger(arr: np.ndarray, period: int = 20, mult: float = 2.0):
    s = pd.Series(arr)
    mid = s.rolling(period, min_periods=period).mean().to_numpy()
    std = s.rolling(period, min_periods=period).std(ddof=0).to_numpy()
    return mid, mid + mult * std, mid - mult * std


def cost_model(sym: str, meta: dict[str, Any], stress: float = 1.0) -> AssetCostModel:
    # Realistic ECN/Demo FX & Metals cost model: ~0.60 bps/side commission + spread + 0.25x spread slippage
    comm = 0.60 if sym not in ("XAUUSD", "XAGUSD") else 0.70
    return AssetCostModel(
        point=float(meta["point"]),
        live_spread_pts=float(meta.get("live_spread_pts") or 1.0),
        comm_bps_side=comm,
        swap_bps_night=1.20,
        slip_spread_frac=0.25,
        stress_mult=stress,
    )


def load_intraday_data(manifest: dict[str, Any]) -> dict[str, dict[str, pd.DataFrame]]:
    all_frames: dict[str, dict[str, pd.DataFrame]] = {}
    for sym in manifest:
        all_frames[sym] = {}
        for tf in ("M15", "M30", "H1", "H4", "D1"):
            p = DATA_DIR / f"{sym}_{tf}.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            df["dt"] = pd.to_datetime(df["time_utc"], utc=True)
            all_frames[sym][tf] = df
    return all_frames


def align_htf_causal(df_ltf: pd.DataFrame, df_htf: pd.DataFrame, htf_hours: int, ema_len: int = 50) -> dict[str, np.ndarray]:
    """Strictly causal HTF alignment: an HTF bar starting at t is visible only when dt >= t + htf_hours."""
    htf = df_htf.copy()
    c = htf["close"].to_numpy()
    h = htf["high"].to_numpy()
    l = htf["low"].to_numpy()
    htf["htf_close"] = c
    htf["htf_ema"] = ema(c, ema_len)
    htf["htf_atr"] = atr(h, l, c, 14)
    htf["ready_dt"] = htf["dt"] + pd.Timedelta(hours=htf_hours)
    htf = htf[["ready_dt", "htf_close", "htf_ema", "htf_atr"]].sort_values("ready_dt")

    ltf = pd.DataFrame({"dt": df_ltf["dt"]})
    # Note: both sorted; merge_asof backward selects latest completed HTF bar where ready_dt <= dt
    merged = pd.merge_asof(ltf, htf, left_on="dt", right_on="ready_dt", direction="backward")
    return {
        "htf_close": merged["htf_close"].to_numpy(),
        "htf_ema": merged["htf_ema"].to_numpy(),
        "htf_atr": merged["htf_atr"].to_numpy(),
    }


def simulate_intraday(
    df: pd.DataFrame,
    signals: np.ndarray,
    sl_dist: np.ndarray,
    tp_mult: float | None,
    trail_atr_mult: float | None,
    atr_arr: np.ndarray,
    exit_signals: np.ndarray | None,
    max_hold_bars: int | None,
    cm: AssetCostModel,
    start_date: str | None = None,
    end_date: str | None = None,
    symbol: str = "",
    strategy_name: str = "",
) -> list[dict[str, Any]]:
    """Fast zero-lookahead intraday simulator using next-bar open fills & exact per-bar spread."""
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    sp = df["spread"].to_numpy()
    dates = df["dt"].dt.tz_localize(None).to_numpy()
    date_days = dates.astype("datetime64[D]")

    n = len(df)
    start_ts = pd.Timestamp(start_date).to_datetime64() if start_date else None
    end_ts = pd.Timestamp(end_date).to_datetime64() if end_date else None

    min_sp_px = max(cm.live_spread_pts, 1.0) * cm.point
    min_sl_px = max(cm.point * 10.0, min_sp_px * 2.5)
    trades: list[dict[str, Any]] = []
    pos_dir = 0
    entry_px = 0.0
    entry_idx = 0
    entry_ts = None
    entry_day = None
    init_risk = 1.0
    sl_px = 0.0
    tp_px = 0.0
    highest_since = 0.0
    lowest_since = 0.0

    for i in range(1, n - 1):
        bar_ts = dates[i]
        in_win = (start_ts is None or bar_ts >= start_ts) and (end_ts is None or bar_ts <= end_ts)

        if pos_dir != 0:
            hit_px = None
            reason = ""
            bar_sp_px = max(min_sp_px, sp[i] * cm.point) * cm.stress_mult
            slip_px = bar_sp_px * cm.slip_spread_frac

            if pos_dir == 1:
                if l[i] <= sl_px:
                    hit_px = sl_px - slip_px
                    reason = "SL"
                elif tp_px > 0 and h[i] >= tp_px:
                    hit_px = tp_px
                    reason = "TP"
            else:
                if h[i] >= sl_px:
                    hit_px = sl_px + slip_px
                    reason = "SL"
                elif tp_px > 0 and l[i] <= tp_px:
                    hit_px = tp_px
                    reason = "TP"

            if hit_px is None:
                sig_exit = False
                if exit_signals is not None:
                    ex = int(exit_signals[i])
                    if ex == 2 or (pos_dir == 1 and ex == 1) or (pos_dir == -1 and ex == -1):
                        sig_exit = True
                if sig_exit or (max_hold_bars is not None and (i - entry_idx) >= max_hold_bars):
                    next_sp = max(min_sp_px, sp[i + 1] * cm.point) * cm.stress_mult
                    next_slip = next_sp * cm.slip_spread_frac
                    hit_px = (o[i + 1] - next_sp / 2.0 - next_slip) if pos_dir == 1 else (o[i + 1] + next_sp / 2.0 + next_slip)
                    reason = "EXIT" if sig_exit else "TIMEOUT"

            if hit_px is not None:
                nights = max(0, int((date_days[i] - entry_day).astype(int)))
                gross = (hit_px - entry_px) if pos_dir == 1 else (entry_px - hit_px)
                comm_px = 2.0 * (cm.comm_bps_side / 10000.0) * entry_px * cm.stress_mult
                swap_px = nights * (cm.swap_bps_night / 10000.0) * entry_px * cm.stress_mult
                net = gross - comm_px - swap_px
                r_mult = net / max(init_risk, 1e-9)
                exit_str = str(dates[i])[:19]
                entry_str = str(entry_ts)[:19]
                trades.append(
                    {
                        "symbol": symbol,
                        "strategy": strategy_name,
                        "entry_time": entry_str,
                        "exit_time": exit_str,
                        "day": str(dates[i])[:10],
                        "month": str(dates[i])[:7],
                        "year": int(str(dates[i])[:4]),
                        "dir": pos_dir,
                        "r": float(r_mult),
                        "reason": reason,
                    }
                )
                pos_dir = 0
                continue

            if trail_atr_mult is not None and not np.isnan(atr_arr[i]):
                if pos_dir == 1:
                    highest_since = max(highest_since, h[i])
                    new_sl = highest_since - trail_atr_mult * atr_arr[i]
                    if new_sl > sl_px:
                        sl_px = new_sl
                else:
                    lowest_since = min(lowest_since, l[i])
                    new_sl = lowest_since + trail_atr_mult * atr_arr[i]
                    if new_sl < sl_px:
                        sl_px = new_sl

        if pos_dir == 0 and in_win:
            sig = int(signals[i])
            if sig != 0 and not np.isnan(sl_dist[i]) and sl_dist[i] >= min_sl_px:
                next_sp = max(min_sp_px, sp[i + 1] * cm.point) * cm.stress_mult
                next_slip = next_sp * cm.slip_spread_frac
                fill_px = (o[i + 1] + next_sp / 2.0 + next_slip) if sig == 1 else (o[i + 1] - next_sp / 2.0 - next_slip)
                pos_dir = sig
                entry_px = fill_px
                entry_idx = i + 1
                entry_ts = dates[i + 1]
                entry_day = date_days[i + 1]
                init_risk = float(sl_dist[i])
                sl_px = fill_px - init_risk if sig == 1 else fill_px + init_risk
                tp_px = (fill_px + tp_mult * init_risk if sig == 1 else fill_px - tp_mult * init_risk) if tp_mult else 0.0
                highest_since = fill_px
                lowest_since = fill_px

    return trades


def compute_indicators(df: pd.DataFrame, h4: pd.DataFrame | None, h1: pd.DataFrame | None, d1: pd.DataFrame | None) -> dict[str, Any]:
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    v = np.maximum(df["tick_volume"].to_numpy().astype(float), 1.0)
    hrs = df["dt"].dt.hour.to_numpy()
    date_keys = df["dt"].dt.strftime("%Y-%m-%d")

    a14 = atr(h, l, c, 14)
    a20 = atr(h, l, c, 20)
    e20 = ema(c, 20)
    r2 = rsi(c, 2)
    r5 = rsi(c, 5)
    r7 = rsi(c, 7)
    adx14 = adx(h, l, c, 14)
    bb_mid, bb_up, bb_lo = bollinger(c, 20, 2.0)
    rng = h - l
    hi12 = rolling_max_prior(h, 12)
    lo12 = rolling_min_prior(l, 12)
    hi20 = rolling_max_prior(h, 20)
    lo20 = rolling_min_prior(l, 20)
    prev_h = pd.Series(h).shift(1).to_numpy()
    prev_l = pd.Series(l).shift(1).to_numpy()
    ibs = (c - l) / np.where(rng > 0, rng, 1e-9)

    # Intraday daily anchored VWAP
    tp = (h + l + c) / 3.0
    tpv = pd.Series(tp * v).groupby(date_keys).cumsum().to_numpy()
    vol_cum = pd.Series(v).groupby(date_keys).cumsum().to_numpy()
    vwap = tpv / np.where(vol_cum > 0, vol_cum, 1.0)

    # Asian session cumulative box (hours 0..6 expanding causally up to bar i, frozen for hours >= 7)
    asian_mask = hrs < 7
    asian_hi_s = pd.Series(np.where(asian_mask, h, -np.inf)).groupby(date_keys).cummax().to_numpy()
    asian_lo_s = pd.Series(np.where(asian_mask, l, np.inf)).groupby(date_keys).cummin().to_numpy()

    out: dict[str, Any] = {
        "o": o, "h": h, "l": l, "c": c, "hrs": hrs, "date_keys": date_keys.to_numpy(),
        "a14": a14, "a20": a20, "e20": e20, "r2": r2, "r5": r5, "r7": r7, "adx14": adx14,
        "bb_mid": bb_mid, "bb_up": bb_up, "bb_lo": bb_lo, "rng": rng, "ibs": ibs,
        "hi12": hi12, "lo12": lo12, "hi20": hi20, "lo20": lo20,
        "prev_h": prev_h, "prev_l": prev_l, "vwap": vwap,
        "asian_hi": asian_hi_s, "asian_lo": asian_lo_s,
    }
    if h4 is not None and len(h4) > 60:
        out["h4"] = align_htf_causal(df, h4, 4, 50)
    if h1 is not None and len(h1) > 40:
        out["h1"] = align_htf_causal(df, h1, 1, 20)
    if d1 is not None and len(d1) > 30:
        out["d1"] = align_htf_causal(df, d1, 24, 20)
    return out


def build_signals(rule: str, df: pd.DataFrame, ind: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float | None, float | None, np.ndarray | None, int | None]:
    o, h, l, c, hrs = ind["o"], ind["h"], ind["l"], ind["c"], ind["hrs"]
    a14 = ind["a14"]
    n = len(df)
    sig = np.zeros(n, dtype=int)
    ex = np.zeros(n, dtype=int)

    if rule.startswith("I1_AsianSession_RangeFade"):
        sess = (hrs >= 21) | (hrs <= 4)
        bb_up, bb_lo, bb_mid, r5 = ind["bb_up"], ind["bb_lo"], ind["bb_mid"], ind["r5"]
        sig = np.where(sess & (c < bb_lo) & (r5 < 20.0), 1, np.where(sess & (c > bb_up) & (r5 > 80.0), -1, 0))
        ex = np.where((hrs >= 6) & (hrs <= 10), 2, np.where(c >= bb_mid, 1, np.where(c <= bb_mid, -1, 0)))
        return sig, 2.0 * a14, None, None, ex, 24

    if rule.startswith("I2_LondonOpen_BoxBreakout"):
        d1_atr = ind["d1"]["htf_atr"] if "d1" in ind else a14 * 6.0
        box_rng = ind["asian_hi"] - ind["asian_lo"]
        valid_box = (box_rng > 0) & (box_rng < 0.75 * d1_atr) & np.isfinite(ind["asian_hi"]) & np.isfinite(ind["asian_lo"])
        prev_c = np.roll(c, 1)
        prev_c[0] = c[0]
        win = (hrs >= 7) & (hrs <= 10)
        sig = np.where(
            win & valid_box & (c > ind["asian_hi"]) & (prev_c <= ind["asian_hi"]),
            1,
            np.where(win & valid_box & (c < ind["asian_lo"]) & (prev_c >= ind["asian_lo"]), -1, 0),
        )
        ex = np.where(hrs >= 19, 2, 0)
        return sig, 1.5 * a14, None, 2.5, ex, None

    if rule == "I3_FastRegime_H1_Pullback_BiDir":
        h4c, h4e = ind["h4"]["htf_close"], ind["h4"]["htf_ema"]
        prev_r7 = np.roll(ind["r7"], 1)
        prev_r7[0] = 50.0
        win = (hrs >= 7) & (hrs <= 17)
        sig = np.where(
            win & (h4c > h4e) & (prev_r7 < 30.0) & (c > o) & (c > ind["e20"]),
            1,
            np.where(win & (h4c < h4e) & (prev_r7 > 70.0) & (c < o) & (c < ind["e20"]), -1, 0),
        )
        return sig, 2.0 * a14, None, 3.0, None, 36

    if rule.startswith("I4_SessionVWAP_MeanRev"):
        win = (hrs >= 6) & (hrs <= 18) & (ind["adx14"] < 22.0)
        vw = ind["vwap"]
        sig = np.where(win & (c < vw - 2.0 * a14), 1, np.where(win & (c > vw + 2.0 * a14), -1, 0))
        ex = np.where(hrs >= 20, 2, np.where(c >= vw, 1, np.where(c <= vw, -1, 0)))
        return sig, 2.0 * a14, None, None, ex, 24

    if rule.startswith("I5_NY_Open_Momentum"):
        h1c, h1e = ind["h1"]["htf_close"], ind["h1"]["htf_ema"]
        win = (hrs >= 13) & (hrs <= 15)
        sig = np.where(
            win & (c > ind["hi12"]) & (h1c > h1e),
            1,
            np.where(win & (c < ind["lo12"]) & (h1c < h1e), -1, 0),
        )
        ex = np.where(hrs >= 20, 2, 0)
        return sig, 1.5 * a14, None, 2.0, ex, None

    if rule.startswith("I6_LiquiditySweep_Reversal"):
        win = (hrs >= 6) & (hrs <= 18)
        sig = np.where(
            win & (l < ind["lo20"]) & (c > ind["lo20"]) & (c > o),
            1,
            np.where(win & (h > ind["hi20"]) & (c < ind["hi20"]) & (c < o), -1, 0),
        )
        return sig, 1.5 * a14, 2.0, None, None, 16

    if rule.startswith("I7_Intraday_RSI2_IBS_BiDir"):
        h4c, h4e = ind["h4"]["htf_close"], ind["h4"]["htf_ema"]
        sig = np.where(
            (h4c > h4e) & (ind["ibs"] < 0.20) & (ind["r2"] < 15.0),
            1,
            np.where((h4c < h4e) & (ind["ibs"] > 0.80) & (ind["r2"] > 85.0), -1, 0),
        )
        ex = np.where(c > ind["prev_h"], 1, np.where(c < ind["prev_l"], -1, 0))
        return sig, 2.2 * a14, None, None, ex, 10

    if rule == "I8a_LondonNY_RegimeDrift_H1":
        h4c, h4e = ind["h4"]["htf_close"], ind["h4"]["htf_ema"]
        prev_up = c > o
        sig = np.where((hrs == 7) & (h4c > h4e) & prev_up, 1, np.where((hrs == 7) & (h4c < h4e) & (~prev_up), -1, 0))
        ex = np.where(hrs >= 15, 2, 0)
        return sig, 1.5 * a14, None, None, ex, 9

    if rule == "I8b_PostFix_Reversal_H1":
        # Measure 08:00..15:00 move causally at hrs==15
        c_shift7 = np.roll(c, 7)
        c_shift7[:7] = c[:7]
        move = c - c_shift7
        sig = np.where((hrs == 15) & (move > 1.2 * a14), -1, np.where((hrs == 15) & (move < -1.2 * a14), 1, 0))
        ex = np.where((hrs >= 21) | (hrs <= 2), 2, 0)
        return sig, 1.5 * a14, None, None, ex, 7

    if rule == "I9_M30_NR4_VolExpansion_BiDir":
        rng = ind["rng"]
        p1 = np.roll(rng, 1); p2 = np.roll(rng, 2); p3 = np.roll(rng, 3); p4 = np.roll(rng, 4)
        nr4_prev = (p1 < p2) & (p1 < p3) & (p1 < p4)
        win = (hrs >= 7) & (hrs <= 16)
        sig = np.where(win & nr4_prev & (c > ind["prev_h"]), 1, np.where(win & nr4_prev & (c < ind["prev_l"]), -1, 0))
        ex = np.where(hrs >= 20, 2, 0)
        return sig, 1.5 * a14, None, 2.5, ex, None

    if rule == "I10_H1_Keltner_Trend_BiDir":
        d1c, d1e = ind["d1"]["htf_close"], ind["d1"]["htf_ema"]
        a20, e20 = ind["a20"], ind["e20"]
        up_band = e20 + 1.5 * a20
        dn_band = e20 - 1.5 * a20
        prev_c = np.roll(c, 1); prev_up = np.roll(up_band, 1); prev_dn = np.roll(dn_band, 1)
        sig = np.where(
            (d1c > d1e) & (c > up_band) & (prev_c <= prev_up),
            1,
            np.where((d1c < d1e) & (c < dn_band) & (prev_c >= prev_dn), -1, 0),
        )
        return sig, 2.0 * a14, None, 3.0, None, 48

    raise ValueError(f"Unknown rule: {rule}")


SPECS: list[tuple[str, str]] = [
    ("I1_AsianSession_RangeFade_M30", "M30"),
    ("I1_AsianSession_RangeFade_M15", "M15"),
    ("I2_LondonOpen_BoxBreakout_M30", "M30"),
    ("I2_LondonOpen_BoxBreakout_M15", "M15"),
    ("I3_FastRegime_H1_Pullback_BiDir", "H1"),
    ("I4_SessionVWAP_MeanRev_M30", "M30"),
    ("I4_SessionVWAP_MeanRev_M15", "M15"),
    ("I5_NY_Open_Momentum_M30", "M30"),
    ("I5_NY_Open_Momentum_M15", "M15"),
    ("I6_LiquiditySweep_Reversal_H1", "H1"),
    ("I6_LiquiditySweep_Reversal_M30", "M30"),
    ("I7_Intraday_RSI2_IBS_BiDir_H1", "H1"),
    ("I7_Intraday_RSI2_IBS_BiDir_M30", "M30"),
    ("I8a_LondonNY_RegimeDrift_H1", "H1"),
    ("I8b_PostFix_Reversal_H1", "H1"),
    ("I9_M30_NR4_VolExpansion_BiDir", "M30"),
    ("I10_H1_Keltner_Trend_BiDir", "H1"),
]

SPLIT_BY_TF = {
    "H1":  ("2022-12-31", "2023-01-01"),
    "M30": ("2024-12-31", "2025-01-01"),
    "M15": ("2025-12-31", "2026-01-01"),
}


def daily_series_from_trades(trades: list[dict[str, Any]]) -> pd.Series:
    if not trades:
        return pd.Series(dtype=float)
    d: dict[str, float] = defaultdict(float)
    for t in trades:
        d[t["day"]] += t["r"]
    return pd.Series(d).sort_index()


def main() -> None:
    manifest = json.loads((DATA_DIR / "intraday_manifest.json").read_text(encoding="utf-8"))
    all_frames = load_intraday_data(manifest)

    # Precompute indicators per (sym, tf)
    ind_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for sym, frames in all_frames.items():
        for tf in ("M15", "M30", "H1"):
            if tf in frames and len(frames[tf]) > 300:
                ind_cache[(sym, tf)] = compute_indicators(frames[tf], frames.get("H4"), frames.get("H1"), frames.get("D1"))

    print("=" * 130, flush=True)
    print("GATE 1 — STRICT IN-SAMPLE INTRADAY SCREEN (H1<=2022 | M30<=2024 | M15<=2025) | 15 TRADEABLE SYMBOLS x 17 SPECS", flush=True)
    print("=" * 130, flush=True)
    print(f"{'Rule x Symbol':<42} | {'TF':>3} | {'Trd':>4} | {'Win%':>5} | {'PF':>5} | {'TotR':>6} | {'NoT3':>6} | {'DD%':>5} | {'MoW%':>5}", flush=True)
    print("-" * 105, flush=True)

    is_cands = []
    sig_cache: dict[tuple[str, str], tuple] = {}
    for sym, meta in manifest.items():
        frames = all_frames[sym]
        for rule, tf in SPECS:
            if (sym, tf) not in ind_cache:
                continue
            df = frames[tf]
            ind = ind_cache[(sym, tf)]
            if "h4" not in ind and ("H4" in rule or rule.startswith(("I3", "I7", "I8a"))):
                continue
            if "h1" not in ind and rule.startswith("I5"):
                continue
            if "d1" not in ind and rule.startswith(("I2", "I10")):
                continue
            sig, sl_dist, tp_m, tr_m, ex, max_h = build_signals(rule, df, ind)
            sig_cache[(sym, rule)] = (tf, df, sig, sl_dist, tp_m, tr_m, ex, max_h)

            is_end, _ = SPLIT_BY_TF[tf]
            cm1 = cost_model(sym, meta, 1.0)
            tr_is = simulate_intraday(df, sig, sl_dist, tp_m, tr_m, ind["a14"], ex, max_h, cm1, None, is_end, sym, rule)
            s_is = summarize_monthly(tr_is, 0.005, -0.06)
            min_tr = 40 if rule.startswith("I8") else 50
            if s_is["trades"] >= min_tr and s_is["pf"] >= 1.18 and s_is["no_top3_r"] > 0 and s_is["max_dd_pct"] < 15.0:
                is_cands.append((sym, rule, tf, s_is))

    is_cands.sort(key=lambda x: x[3]["pf"], reverse=True)
    for sym, rule, tf, s in is_cands[:45]:
        print(
            f"*{rule:<31} x {sym:<7} | {tf:>3} | {s['trades']:4d} | {s['win_rate']:5.1f} | {s['pf']:5.2f} | "
            f"{s['total_r']:+6.1f} | {s['no_top3_r']:+6.1f} | {s['max_dd_pct']:5.1f} | {s['monthly_win_rate']:4.1f}%",
            flush=True,
        )
    print(f"\nGate 1 Frozen IS Finalists: {len(is_cands)}", flush=True)

    print("\n" + "=" * 144, flush=True)
    print("GATE 2 — HELD-OUT OOS + 1.5x & 2.0x STRESS COSTS + FULL 95% CI + OCT-DEC 2026 BEAR ACTIVITY", flush=True)
    print("=" * 144, flush=True)
    print(f"{'Rule x Symbol':<42} | {'ISPF':>4} | {'OOS#':>4} | {'Win%':>5} | {'OOSPF':>5} | {'1.5xPF':>6} | {'2xPF':>5} | {'Full CI95':>15} | {'Q4_26#':>6} | {'Q4_PF':>5} | {'Trd/D':>5} | Gate", flush=True)
    print("-" * 144, flush=True)

    winners = []
    oos_rows = []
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
        # Trading days in OOS
        oos_df_days = max(1, int(df.loc[df["dt"] >= pd.Timestamp(oos_start, tz="UTC"), "dt"].dt.strftime("%Y-%m-%d").nunique()))
        trd_per_day = s_oos["trades"] / oos_df_days

        mgn = float(meta.get("margin_min_lot") or 0.0)
        passed = (
            s_oos["trades"] >= 25
            and s_oos["pf"] >= 1.18
            and s_15["pf"] >= 1.10
            and s_full["ci_pos"]
            and mgn <= 50.0
        )
        ci_str = f"[{s_full['ci95'][0]:+.2f},{s_full['ci95'][1]:+.2f}]"
        row_obj = {
            "symbol": sym, "rule": rule, "tf": tf, "margin_min_lot": mgn, "passed": passed,
            "is": is_s, "oos": s_oos, "oos_15x": s_15, "oos_20x": s_20, "full": s_full,
            "q4_2026": q4_s, "trades_per_day": round(trd_per_day, 3),
        }
        oos_rows.append(row_obj)
        print(
            f" {rule:<31} x {sym:<7} | {is_s['pf']:4.2f} | {s_oos['trades']:4d} | {s_oos['win_rate']:5.1f} | "
            f"{s_oos['pf']:5.2f} | {s_15['pf']:6.2f} | {s_20['pf']:5.2f} | {ci_str:>15} | "
            f"{q4_s['trades']:6d} | {q4_s['pf']:5.2f} | {trd_per_day:5.2f} | {'PASS' if passed else 'FAIL'}",
            flush=True,
        )
        if passed:
            winners.append((row_obj, tr_oos, tr_15, tr_20, tr_full))

    # Gate 3 Correlation Audit & Gate 4 Portfolio Construction on 2025-2026 / 2026 common OOS
    selected = []
    if winners:
        print("\n" + "=" * 126, flush=True)
        print("GATE 3 — CORRELATION FILTER (< 0.55 DAILY RETURN CORRELATION) ACROSS WINNERS", flush=True)
        print("=" * 126, flush=True)
        # Rank by (1.5x OOS PF * sqrt(trades/day))
        winners.sort(key=lambda w: w[0]["oos_15x"]["pf"] * np.sqrt(max(w[0]["trades_per_day"], 0.01)), reverse=True)
        sel_daily: list[tuple[str, pd.Series]] = []
        for w, tr_oos, tr_15, tr_20, tr_full in winners:
            ds = daily_series_from_trades(tr_oos)
            max_c = 0.0
            max_ref = "none"
            for ref_name, ref_s in sel_daily:
                joined = pd.concat([ds, ref_s], axis=1).fillna(0.0)
                cv = float(joined.iloc[:, 0].corr(joined.iloc[:, 1])) if len(joined) >= 10 else 0.0
                if np.isnan(cv):
                    cv = 0.0
                if abs(cv) > abs(max_c):
                    max_c, max_ref = cv, ref_name
            tag = "ADD" if abs(max_c) < 0.55 else "SKIP_CORR"
            print(
                f"  [{tag:<9}] {w['rule']:<31}@{w['symbol']:<7} | OOS PF={w['oos']['pf']:.2f} 1.5x={w['oos_15x']['pf']:.2f} "
                f"Trd/D={w['trades_per_day']:.2f} Q4_26={w['q4_2026']['trades']}trd(PF {w['q4_2026']['pf']:.2f}) | max_corr={max_c:+.2f} vs {max_ref}",
                flush=True,
            )
            if tag == "ADD":
                sel_daily.append((f"{w['rule']}@{w['symbol']}", ds))
                selected.append((w, tr_oos, tr_15, tr_20, tr_full))

    portfolio_summary = {}
    if selected:
        print("\n" + "=" * 126, flush=True)
        print(f"GATE 4 — DAILY-ACTIVE ALL-WEATHER PORTFOLIO ({len(selected)} VALIDATED STREAMS | 0.5% RISK/TRADE | -6% MONTHLY CAP)", flush=True)
        print("=" * 126, flush=True)
        all_tr_oos = [t for _, tr_oos, _, _, _ in selected for t in tr_oos if t["day"] >= "2026-01-01"]
        all_tr_15  = [t for _, _, tr_15, _, _ in selected for t in tr_15 if t["day"] >= "2026-01-01"]
        all_tr_20  = [t for _, _, _, tr_20, _ in selected for t in tr_20 if t["day"] >= "2026-01-01"]
        all_tr_2526 = [t for _, tr_oos, _, _, _ in selected for t in tr_oos if t["day"] >= "2025-01-01"]
        all_tr_q4  = [t for _, tr_oos, _, _, _ in selected for t in tr_oos if t["month"] >= "2026-10"]

        for lbl, trs, days_div in [
            ("2025-2026 OOS (1x)", all_tr_2526, 510),
            ("2026 Pure OOS (1x)", all_tr_oos, 250),
            ("2026 Pure OOS (1.5x)", all_tr_15, 250),
            ("2026 Pure OOS (2.0x)", all_tr_20, 250),
            ("Oct-Dec 2026 Bear (1x)", all_tr_q4, 55),
        ]:
            sm = summarize_monthly(trs, 0.005, -0.06)
            tpd = sm["trades"] / max(days_div, 1)
            portfolio_summary[lbl] = {**sm, "trades_per_day": round(tpd, 2)}
            print(
                f"  {lbl:<24} | Trd={sm['trades']:4d} ({tpd:4.2f}/d) | Win={sm['win_rate']:5.1f}% | PF={sm['pf']:4.2f} | "
                f"Ret={sm['return_pct']:+6.1f}% | DD={sm['max_dd_pct']:4.1f}% | MoWin={sm['pos_months']}/{sm['months_active']} ({sm['monthly_win_rate']:5.1f}%) | "
                f"CI95=[{sm['ci95'][0]:+.3f},{sm['ci95'][1]:+.3f}]",
                flush=True,
            )

    out_json = {
        "gate1_count": len(is_cands),
        "oos_results": oos_rows,
        "selected_streams": [{"symbol": w["symbol"], "rule": w["rule"], "tf": w["tf"]} for w, *_ in selected],
        "portfolio_summary": portfolio_summary,
    }
    out_path = DATA_DIR / "intraday_alpha_report.json"
    out_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nSaved Intraday Alpha Report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
