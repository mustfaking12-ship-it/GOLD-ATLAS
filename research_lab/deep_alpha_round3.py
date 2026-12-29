"""Deep Alpha Round 3 — Additional Institutional Families + Complete Portfolio Marginal Audit.

Tests 6 additional distinct institutional rule families across all 26 live MT5 symbols
strictly on IS (<= 2022-12-31) -> Held-Out OOS (2023-2026) -> 2x Stress -> Full 95% CI,
AND runs a rigorous Gate 3 (Monthly Correlation) + Gate 4 (Before vs After Portfolio
Marginal Improvement & Margin Stress on a $1,000 account) across all validated winners
from Rounds 1, 2, and 3 (including USTEC cross-asset OOS validation).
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
from deep_alpha_round2 import run_r2_rule


def run_r3_rule(
    sym: str,
    meta: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    rule: str,
    start_date: str | None,
    end_date: str | None,
    stress: float = 1.0,
) -> list[dict[str, Any]]:
    cm = cost_model(sym, meta, stress)
    d1, h4 = frames.get("D1"), frames.get("H4")

    if rule == "H1_D1_VCP_Breakout_L":
        if sym not in (INDICES | METALS | FX_JPY) or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a5, a20, a14 = atr(h, l, c, 5), atr(h, l, c, 20), atr(h, l, c, 14)
        s200, hi10 = sma(c, 200), rolling_max_prior(h, 10)
        sig = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]) or np.isnan(hi10[i]) or np.isnan(a20[i]) or a20[i] <= 0:
                continue
            # Volatility contraction (5d ATR < 80% of 20d ATR prior bar) then 10-day breakout > SMA200
            if c[i] > s200[i] and (a5[i - 1] / a20[i - 1]) < 0.80 and c[i] > hi10[i]:
                sig[i] = 1
        return simulate_asset(d1, sig, 2.0 * a14, None, 3.0, a14, None, None, cm, start_date, end_date, sym, rule)

    if rule == "H2_D1_TurnaroundTue_L":
        if sym not in INDICES or d1 is None or len(d1) < 230:
            return []
        c, h, l, o = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy(), d1["open"].to_numpy()
        a14, s200 = atr(h, l, c, 14), sma(c, 200)
        wd = d1["dt"].dt.day_of_week.to_numpy()  # 0=Mon, 1=Tue
        sig = np.zeros(len(d1), dtype=int)
        ex = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]):
                continue
            if c[i] > h[i - 1]:
                ex[i] = 1
            if c[i] > s200[i] and wd[i] == 0 and c[i] < o[i] and c[i] < c[i - 1]:
                sig[i] = 1
        return simulate_asset(d1, sig, 2.5 * a14, None, None, a14, ex, 5, cm, start_date, end_date, sym, rule)

    if rule == "H3_H4_MTF_Pullback_L":
        if sym not in (INDICES | METALS | FX_JPY) or h4 is None or d1 is None or len(h4) < 300 or len(d1) < 220:
            return []
        d1_map = align_daily_to_intraday(h4, d1)
        c, h, l, o = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy(), h4["open"].to_numpy()
        a14, e20, r7 = atr(h, l, c, 14), ema(c, 20), rsi(c, 7)
        d1_c, d1_e50, d1_s200 = d1_map["d1_close"], d1_map["d1_ema50"], d1_map["d1_sma200"]
        sig = np.zeros(len(h4), dtype=int)
        for i in range(60, len(h4)):
            if np.isnan(d1_s200[i]):
                continue
            if d1_c[i] > d1_s200[i] and d1_e50[i] > d1_s200[i]:
                if r7[i - 1] < 35.0 and l[i - 1] <= e20[i - 1] and c[i] > e20[i] and c[i] > o[i]:
                    sig[i] = 1
        return simulate_asset(h4, sig, 2.0 * a14, None, 3.0, a14, None, 30, cm, start_date, end_date, sym, rule)

    if rule == "H4_D1_Keltner_Trend_L":
        if sym not in (INDICES | METALS | FX_JPY) or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a20, a14, e20, s200 = atr(h, l, c, 20), atr(h, l, c, 14), ema(c, 20), sma(c, 200)
        sig = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]) or np.isnan(a20[i]):
                continue
            if c[i] > s200[i] and c[i] > (e20[i] + 1.5 * a20[i]) and c[i - 1] <= (e20[i - 1] + 1.5 * a20[i - 1]):
                sig[i] = 1
        return simulate_asset(d1, sig, 2.0 * a14, None, 3.0, a14, None, None, cm, start_date, end_date, sym, rule)

    if rule == "H5_D1_50d_Momentum_L":
        if sym not in (INDICES | METALS | FX_JPY) or d1 is None or len(d1) < 230:
            return []
        c, h, l = d1["close"].to_numpy(), d1["high"].to_numpy(), d1["low"].to_numpy()
        a14, s200, hi50 = atr(h, l, c, 14), sma(c, 200), rolling_max_prior(h, 50)
        sig = np.zeros(len(d1), dtype=int)
        for i in range(205, len(d1)):
            if np.isnan(s200[i]) or np.isnan(hi50[i]):
                continue
            if c[i] > s200[i] and c[i] > hi50[i]:
                sig[i] = 1
        return simulate_asset(d1, sig, 2.0 * a14, None, 3.5, a14, None, None, cm, start_date, end_date, sym, rule)

    if rule == "H6_H4_Donchian40_Trend_L":
        if sym not in (INDICES | METALS | FX_JPY) or h4 is None or d1 is None or len(h4) < 300 or len(d1) < 220:
            return []
        d1_map = align_daily_to_intraday(h4, d1)
        c, h, l = h4["close"].to_numpy(), h4["high"].to_numpy(), h4["low"].to_numpy()
        a14, hi40 = atr(h, l, c, 14), rolling_max_prior(h, 40)
        d1_c, d1_s200 = d1_map["d1_close"], d1_map["d1_sma200"]
        sig = np.zeros(len(h4), dtype=int)
        for i in range(60, len(h4)):
            if np.isnan(d1_s200[i]) or np.isnan(hi40[i]):
                continue
            if d1_c[i] > d1_s200[i] and c[i] > hi40[i]:
                sig[i] = 1
        return simulate_asset(h4, sig, 2.0 * a14, None, 3.0, a14, None, None, cm, start_date, end_date, sym, rule)

    return []


def run_any_rule(sym: str, meta: dict[str, Any], frames: dict[str, pd.DataFrame], rule: str, start: str | None, end: str | None, stress: float = 1.0) -> list[dict[str, Any]]:
    if rule.startswith("G"):
        return run_r2_rule(sym, meta, frames, rule, start, end, stress)
    if rule.startswith("H"):
        return run_r3_rule(sym, meta, frames, rule, start, end, stress)
    return run_deep_rule(sym, meta, frames, rule, start, end, stress)


def main() -> None:
    manifest = json.loads((DATA_DIR / "deep_universe_manifest.json").read_text(encoding="utf-8"))
    all_frames = load_asset_data(manifest)

    r3_rules = [
        "H1_D1_VCP_Breakout_L",
        "H2_D1_TurnaroundTue_L",
        "H3_H4_MTF_Pullback_L",
        "H4_D1_Keltner_Trend_L",
        "H5_D1_50d_Momentum_L",
        "H6_H4_Donchian40_Trend_L",
    ]

    print("=" * 125)
    print("DEEP ROUND 3 GATE 1 — IN-SAMPLE SCREEN (<= 2022-12-31) ACROSS ALL 26 SYMBOLS & 6 FAMILIES")
    print("=" * 125)
    print(f"{'Rule x Symbol':<38} | {'Trd':>4} | {'Win%':>5} | {'PF':>5} | {'TotR':>6} | {'NoT3':>6} | {'DD%':>5} | {'MoW%':>5}")
    print("-" * 98)

    is_cands = []
    for sym, meta in manifest.items():
        if sym == "USTEC":
            continue
        frames = all_frames[sym]
        for rule in r3_rules:
            tr = run_r3_rule(sym, meta, frames, rule, None, "2022-12-31", stress=1.0)
            s = summarize_monthly(tr, 0.0075)
            min_tr = 35 if "_D1_" in rule else 60
            passed_is = (s["trades"] >= min_tr and s["pf"] >= 1.22 and s["no_top3_r"] > 0 and s["max_dd_pct"] < 15.0)
            if passed_is:
                is_cands.append((sym, rule, s))
    is_cands.sort(key=lambda x: x[2]["pf"], reverse=True)
    for sym, rule, s in is_cands:
        print(f"*{rule:<27} x {sym:<7} | {s['trades']:4d} | {s['win_rate']:5.1f} | {s['pf']:5.2f} | {s['total_r']:+6.1f} | {s['no_top3_r']:+6.1f} | {s['max_dd_pct']:5.1f} | {s['monthly_win_rate']:4.1f}%")
    print(f"\nRound 3 Gate 1 Frozen IS Finalists: {len(is_cands)}")

    print("\n" + "=" * 138)
    print("DEEP ROUND 3 GATE 2 — HELD-OUT OOS (2023-2026) + 2x STRESS COSTS + FULL 95% CI")
    print("=" * 138)
    print(f"{'Rule x Symbol':<38} | {'ISPF':>4} | {'OOS#':>4} | {'Win%':>5} | {'OOSPF':>5} | {'OOSR':>6} | {'2xPF':>5} | {'Full CI95':>15} | {'OOSMoW':>6} | {'Mgn$':>5} | Gate")
    print("-" * 132)

    r3_winners = []
    for sym, rule, is_s in is_cands:
        meta = manifest[sym]
        frames = all_frames[sym]
        tr_oos = run_r3_rule(sym, meta, frames, rule, "2023-01-01", None, stress=1.0)
        tr_2x = run_r3_rule(sym, meta, frames, rule, "2023-01-01", None, stress=2.0)
        tr_full = run_r3_rule(sym, meta, frames, rule, None, None, stress=1.0)
        s_oos = summarize_monthly(tr_oos, 0.0075)
        s_2x = summarize_monthly(tr_2x, 0.0075)
        s_full = summarize_monthly(tr_full, 0.0075)
        mgn = float(meta.get("margin_min_lot") or 0.0)
        min_oos = 12 if "_D1_" in rule else 25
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
            f"{s_oos['pf']:5.2f} | {s_oos['total_r']:+6.1f} | {s_2x['pf']:5.2f} | {ci_str:>15} | "
            f"{s_oos['monthly_win_rate']:5.1f}% | {mgn:5.1f} | {'PASS' if passed else 'FAIL'}"
        )
        if passed:
            r3_winners.append((sym, rule, is_s, s_oos, s_2x, s_full, tr_full))

    # =========================================================================
    # COMPLETE GATE 3 & GATE 4 PORTFOLIO AUDIT (2023-2026 PURE OOS + 2018-2026)
    # =========================================================================
    # Baseline v2.0 active streams (exact 5 strategies currently in TradingBot)
    baseline_streams = [
        ("XAUUSD", "G1_D1_MacroBreakout_L"),
        ("XAUUSD", "G2_H1_MTF_Pullback_L"),
        ("XAUUSD", "E2_D1_TurnOfMonth_L"),
        ("US500", "E_H4_RSI3_Snapback_L"),
        ("USTEC", "E_H4_RSI3_Snapback_L"),
        ("US500", "G3_D1_RSI2_DipBuy_L"),
        ("USTEC", "G3_D1_RSI2_DipBuy_L"),
    ]

    # Candidate additions that passed strict validation
    candidate_additions = [
        ("US500", "G5_D1_IBS_RSI2_Combo_L"),
        ("USTEC", "G5_D1_IBS_RSI2_Combo_L"),
        ("USTEC", "G2_H1_MTF_Pullback_L"),
        ("USTEC", "G1_D1_MacroBreakout_L"),
    ]
    for sym, rule, *_ in r3_winners:
        if (sym, rule) not in baseline_streams and (sym, rule) not in candidate_additions:
            candidate_additions.append((sym, rule))

    # Check USTEC pure OOS for any new Round 3 winners
    if r3_winners:
        print("\n--- Cross-Asset Pure OOS Check on USTEC (Round 3 Winners) ---")
        for _, rule, *_ in r3_winners:
            tr = run_r3_rule("USTEC", manifest["USTEC"], all_frames["USTEC"], rule, "2023-01-01", None, 1.0)
            tr2 = run_r3_rule("USTEC", manifest["USTEC"], all_frames["USTEC"], rule, "2023-01-01", None, 2.0)
            s = summarize_monthly(tr, 0.0075)
            s2 = summarize_monthly(tr2, 0.0075)
            print(f"  {rule:<27} x USTEC   | OOS#={s['trades']:3d} Win={s['win_rate']:5.1f}% PF={s['pf']:.2f} 2xPF={s2['pf']:.2f} MoW={s['monthly_win_rate']:5.1f}% CI95={s['ci95']}")

    print("\n" + "=" * 138)
    print("GATE 3 — MONTHLY CORRELATION MATRIX ON OOS (2023-2026): CANDIDATES vs BASELINE v2.0")
    print("=" * 138)
    base_m = {}
    for sym, rule in baseline_streams:
        tr = run_any_rule(sym, manifest[sym], all_frames[sym], rule, "2023-01-01", None, 1.0)
        base_m[f"{rule}@{sym}"] = monthly_series_from_trades(tr)

    for sym, rule in candidate_additions:
        tr = run_any_rule(sym, manifest[sym], all_frames[sym], rule, "2023-01-01", None, 1.0)
        tr2 = run_any_rule(sym, manifest[sym], all_frames[sym], rule, "2023-01-01", None, 2.0)
        s = summarize_monthly(tr, 0.0075)
        s2 = summarize_monthly(tr2, 0.0075)
        ms = monthly_series_from_trades(tr)
        corrs = {}
        for bk, bms in base_m.items():
            df_m = pd.concat([ms, bms], axis=1).fillna(0.0)
            cval = float(df_m.iloc[:, 0].corr(df_m.iloc[:, 1])) if len(df_m) >= 6 else 0.0
            if np.isnan(cval):
                cval = 0.0
            corrs[bk] = cval
        max_k = max(corrs, key=lambda k: abs(corrs[k]))
        max_v = corrs[max_k]
        mgn = float(manifest[sym].get("margin_min_lot") or 0.0)
        print(
            f"  {rule:<27}@{sym:<7} | OOS#={s['trades']:3d} Win={s['win_rate']:5.1f}% PF={s['pf']:4.2f} 2xPF={s2['pf']:4.2f} "
            f"MoW={s['monthly_win_rate']:5.1f}% Mgn=${mgn:4.1f} | max_corr={max_v:+.2f} (vs {max_k})"
        )

    # Gate 4 Portfolio Comparisons on Pure Held-Out OOS (2023-2026) + 2x Stress Costs
    def eval_portfolio(name: str, streams: list[tuple[str, str]], risk_pct: float = 0.0075) -> dict[str, Any]:
        out = {}
        for label, s_dt, e_dt, st in [
            ("OOS 2023-2026 (1x)", "2023-01-01", None, 1.0),
            ("OOS 2023-2026 (2x)", "2023-01-01", None, 2.0),
            ("FULL 2018-2026 (1x)", "2018-01-01", None, 1.0),
        ]:
            all_tr = []
            for sym, rule in streams:
                all_tr.extend(run_any_rule(sym, manifest[sym], all_frames[sym], rule, s_dt, e_dt, st))
            sm = summarize_monthly(all_tr, risk_pct=risk_pct, monthly_cap_pct=-0.05)
            out[label] = sm
        # Compute peak margin if 1 trade per stream open simultaneously (worst-case margin stress)
        worst_margin = sum(float(manifest[sym].get("margin_min_lot") or 0.0) for sym, _ in streams)
        out["worst_case_all_open_margin_usd"] = round(worst_margin, 2)
        print(f"\n>>> {name} ({len(streams)} streams | Max All-Open Margin=${worst_margin:.2f})")
        for lbl in ("OOS 2023-2026 (1x)", "OOS 2023-2026 (2x)", "FULL 2018-2026 (1x)"):
            sm = out[lbl]
            rdd = sm["return_pct"] / max(sm["max_dd_pct"], 0.01)
            print(
                f"  {lbl:<20} | Trd={sm['trades']:4d} | Win={sm['win_rate']:5.1f}% | PF={sm['pf']:4.2f} | "
                f"Ret={sm['return_pct']:+7.1f}% | DD={sm['max_dd_pct']:4.1f}% | Ret/DD={rdd:5.2f} | "
                f"MoWin={sm['pos_months']:2d}/{sm['months_active']:2d} ({sm['monthly_win_rate']:5.1f}%) | "
                f"AvgMo={sm['avg_month_pct']:+5.2f}% | WorstMo={sm['worst_month_pct']:+5.2f}% | "
                f"CI95=[{sm['ci95'][0]:+.3f},{sm['ci95'][1]:+.3f}]"
            )
        return out

    print("\n" + "=" * 138)
    print("GATE 4 — PORTFOLIO ABLATION & UPGRADE COMPARISON (0.75% risk/trade, -5% Monthly Cap)")
    print("=" * 138)

    # A. Current v2.0 deployed (only 4 core streams: MacroBreakout+MTFPullback+ToM on XAUUSD, H4 RSI3 on US500+USTEC)
    p_v2_current = [
        ("XAUUSD", "G1_D1_MacroBreakout_L"),
        ("XAUUSD", "G2_H1_MTF_Pullback_L"),
        ("XAUUSD", "E2_D1_TurnOfMonth_L"),
        ("US500", "E_H4_RSI3_Snapback_L"),
        ("USTEC", "E_H4_RSI3_Snapback_L"),
    ]
    # B. v2.0 + G3 RSI2 (what was already in TradingBot with d1_rsi2_dip_buy)
    p_v2_all5 = p_v2_current + [
        ("US500", "G3_D1_RSI2_DipBuy_L"),
        ("USTEC", "G3_D1_RSI2_DipBuy_L"),
    ]
    # C. v2.1 Upgrade: Replace weak RSI2 with superior IBS+RSI2 Combo on US500+USTEC + add H1 MTF Pullback on USTEC (+ R3 winners)
    p_v21_clean = p_v2_current + [
        ("US500", "G5_D1_IBS_RSI2_Combo_L"),
        ("USTEC", "G5_D1_IBS_RSI2_Combo_L"),
        ("USTEC", "G2_H1_MTF_Pullback_L"),
    ]
    # D. v2.1 Full (+ MacroBreakout on USTEC + any R3 winners)
    p_v21_full = p_v21_clean + [("USTEC", "G1_D1_MacroBreakout_L")]
    for sym, rule, *_ in r3_winners:
        if (sym, rule) not in p_v21_full:
            p_v21_full.append((sym, rule))

    res = {
        "r3_winners": [
            {"symbol": sym, "rule": rule, "is": is_s, "oos": s_oos, "oos_2x": s_2x, "full": s_full}
            for sym, rule, is_s, s_oos, s_2x, s_full, _ in r3_winners
        ],
        "portfolios": {
            "A_v2_core": eval_portfolio("A. v2.0 Core (5 streams: Gold 3 + US500/USTEC H4 RSI3)", p_v2_current),
            "B_v2_with_rsi2": eval_portfolio("B. v2.0 + D1 RSI2 (7 streams)", p_v2_all5),
            "C_v21_upgraded_clean": eval_portfolio("C. v2.1 Clean Upgrade (+IBS-RSI2 US500/USTEC + H1 MTF Pullback USTEC)", p_v21_clean),
            "D_v21_with_ustec_bo_and_r3": eval_portfolio("D. v2.1 Full (+MacroBreakout USTEC + R3 Winners)", p_v21_full),
        },
    }

    out_path = DATA_DIR / "deep_alpha_round3_report.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Round 3 Report to: {out_path}")


if __name__ == "__main__":
    main()
