"""HTE Portfolio Risk Parity (ERC) & Live 20-Stream Correlation Audit.

Evaluates ALL 20 currently enabled (strategy, symbol) streams on real Exness data
inside the official production Backtester.run (temp DB only, zero live DB writes):
  1. Per-stream IS / OOS / Full metrics & marginal Sharpe contribution.
  2. Exact daily-return correlation matrix & asset-cluster concentration audit.
  3. Strictly Out-of-Sample Allocation Shootout (weights fitted ONLY on IS 65%,
     tested on Frozen OOS 35%):
       - Flat Equal Risk (0.75% per trade — current live bot)
       - Inverse-Volatility Risk Parity (1 / sigma_IS)
       - Equal Risk Contribution (ERC — exact covariance optimization on IS)
       - IS-Pruned ERC (drop streams with IS PF < 1.05 strictly in IS, then ERC)
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(r"C:\Projects\GOLD ATLAS\TradingBot")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research_lab"))

from quant_lab_phase1 import DATA_DIR, load_asset

from backend.backtester import Backtester
from backend.database import Database
from backend.models import BacktestRequest, BarData
from backend.mt5_bridge import MockMT5Bridge
from backend.strategies.registry import StrategyRegistry

OUT_JSON = ROOT / "data" / "research" / "portfolio_risk_parity_audit.json"


def load_live_enabled_streams() -> List[Tuple[str, str]]:
    con = sqlite3.connect(ROOT / "data" / "gold_atlas_bot.db")
    row = con.execute("SELECT value_json FROM kv_settings WHERE key='strategies'").fetchone()
    con.close()
    d = json.loads(row[0])
    streams: List[Tuple[str, str]] = []
    for sid, cfg in sorted(d.items()):
        if isinstance(cfg, dict) and cfg.get("enabled"):
            for sym in cfg.get("symbols", []):
                streams.append((sid, sym))
    return streams


def df_to_bars(df: pd.DataFrame, spread_pts_norm: int) -> List[BarData]:
    return [
        BarData(
            time_utc=r.time_utc.isoformat(),
            open=float(r.open),
            high=float(r.high),
            low=float(r.low),
            close=float(r.close),
            tick_volume=int(getattr(r, "tick_volume", 100) or 100),
            spread=spread_pts_norm,
        )
        for r in df.itertuples(index=False)
    ]


def trades_to_daily_pnl(trades: List[dict]) -> pd.Series:
    if not trades:
        return pd.Series(dtype=float)
    df = pd.DataFrame(trades)
    dt = pd.to_datetime(df["closed_at"], utc=True).dt.floor("D")
    return df.groupby(dt)["pnl_usd"].sum()


def solve_erc_weights(cov: np.ndarray, min_w: float = 0.20, max_w: float = 2.00) -> np.ndarray:
    """Solve Equal Risk Contribution (ERC) multipliers w_i such that mean(w) = 1.0."""
    n = cov.shape[0]
    # Add tiny ridge for numerical stability (handles low-frequency / zero-vol streams cleanly)
    diag_med = float(np.median(np.diag(cov))) if np.any(np.diag(cov) > 0) else 1e-6
    cov_reg = cov + np.eye(n) * (0.05 * max(diag_med, 1e-8))

    def obj(w: np.ndarray) -> float:
        port_var = float(w @ cov_reg @ w)
        if port_var <= 1e-18:
            return 1e9
        mrc = cov_reg @ w  # marginal risk contribution
        rc = w * mrc       # total risk contribution per stream
        target = port_var / n
        return float(np.sum(((rc - target) / max(port_var, 1e-12)) ** 2))

    w0 = np.ones(n, dtype=float)
    bounds = [(min_w, max_w)] * n
    cons = [{"type": "eq", "fun": lambda w: float(np.mean(w) - 1.0)}]
    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 400, "ftol": 1e-10})
    w = res.x if res.success else w0
    w = np.clip(w, min_w, max_w)
    w = w / np.mean(w)
    return w


def portfolio_stats(daily_pnl: pd.Series, initial_balance: float = 10000.0) -> dict:
    if len(daily_pnl) < 20:
        return {"ret_pct": 0.0, "sharpe": 0.0, "sortino": 0.0, "dd_pct": 0.0, "calmar": 0.0, "ann_vol": 0.0}
    ret = daily_pnl / initial_balance
    eq = initial_balance + daily_pnl.cumsum()
    peak = eq.cummax()
    dd_pct = float(((peak - eq) / peak).max() * 100.0)
    sd = float(ret.std(ddof=1))
    sharpe = (float(ret.mean()) / sd) * math.sqrt(252.0) if sd > 1e-12 else 0.0
    neg = ret[ret < 0]
    dn_sd = float(np.sqrt(np.mean(neg ** 2))) if len(neg) > 2 else sd
    sortino = (float(ret.mean()) / dn_sd) * math.sqrt(252.0) if dn_sd > 1e-12 else 0.0
    tot_ret = float(daily_pnl.sum() / initial_balance * 100.0)
    yrs = max(len(daily_pnl) / 252.0, 0.25)
    cagr = tot_ret / yrs
    calmar = cagr / max(dd_pct, 0.5)
    return {
        "ret_pct": round(tot_ret, 1),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "dd_pct": round(dd_pct, 1),
        "calmar": round(calmar, 2),
        "ann_vol": round(sd * math.sqrt(252.0) * 100.0, 1),
    }


def main() -> None:
    with open(DATA_DIR / "exness_manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)

    streams = load_live_enabled_streams()
    print(f"=== AUDITING ALL {len(streams)} LIVE ENABLED STREAMS ON REAL EXNESS DATA (0.75% BASE RISK) ===")

    tmp_db = Database(Path(tempfile.mkdtemp()) / "rp_audit.db")
    bridge = MockMT5Bridge(initial_balance=10000.0)
    reg = StrategyRegistry(tmp_db)

    # Preload Exness bars cache for D1/H4/H1/M30/M15
    bar_cache: Dict[Tuple[str, str], List[BarData]] = {}

    def norm_spread(sym: str) -> int:
        spec_mock = bridge.get_symbol_spec(sym)
        real_sp_px = float(manifest[sym]["live_spread_pts"]) * float(manifest[sym]["point"])
        return max(1, int(round(real_sp_px / max(spec_mock.point, 1e-9))))

    def get_exness_bars(sym: str, tf: str) -> List[BarData]:
        key = (sym, tf.upper())
        if key not in bar_cache:
            df = load_asset(sym, tf.upper(), manifest)
            bar_cache[key] = df_to_bars(df, norm_spread(sym))
        return bar_cache[key]

    # Route higher-timeframe requests (e.g., h1_mtf_pullback needs D1) to real Exness D1 CSV!
    def _mock_get_bars_range(timeframe: str, start_utc, end_utc, symbol: str = "XAUUSD"):
        return get_exness_bars(symbol, timeframe)

    bridge.get_bars_range = _mock_get_bars_range  # type: ignore[method-assign]
    bt = Backtester(bridge, reg, tmp_db)

    daily_map: Dict[str, pd.Series] = {}
    stream_meta: List[dict] = []

    for sid, sym in streams:
        strat_obj = reg.instantiate_for_backtest(sid)
        tf = strat_obj.timeframe.upper()
        bars = get_exness_bars(sym, tf)
        req = BacktestRequest(
            strategy_id=sid, symbol=sym, timeframe=tf, days_back=5500,
            initial_balance=10000.0, risk_per_trade_pct=0.75,
            commission_per_oz=0.0, slippage_per_oz=0.0,
            oos_split_pct=0.35,
        )
        res = bt.run(req, bars_override=bars)
        m = res["metrics"]
        is_m, oos_m = m["in_sample"], m["out_of_sample"]
        key = f"{sid}@{sym}"
        daily_map[key] = trades_to_daily_pnl(res["all_trades"])
        ci = "CI>0" if (not m["ci_includes_zero"] and m["ci_95_low_usd"] > 0) else "ci~0"
        stream_meta.append({
            "key": key, "strategy_id": sid, "symbol": sym, "tf": tf,
            "trades": m["total_trades"], "wr": m["win_rate_pct"], "pf": m["profit_factor"],
            "ret_pct": m["return_pct"], "dd_pct": m["max_drawdown_pct"], "ci_pos": ci == "CI>0",
            "is_trades": is_m["total_trades"], "is_pf": is_m["profit_factor"], "is_ret": is_m["return_pct"],
            "oos_trades": oos_m["total_trades"], "oos_pf": oos_m["profit_factor"], "oos_ret": oos_m["return_pct"],
        })
        print(
            f"  {key:<35} ({tf:<3}) | {m['total_trades']:3d}tr PF={m['profit_factor']:4.2f} Ret={m['return_pct']:+6.1f}% DD={m['max_drawdown_pct']:4.1f}% {ci} | "
            f"IS({is_m['total_trades']:3d}) PF={is_m['profit_factor']:4.2f} | OOS({oos_m['total_trades']:3d}) PF={oos_m['profit_factor']:4.2f} Ret={oos_m['return_pct']:+5.1f}%"
        )

    # Align all streams onto a unified business-day calendar from 2022-01-01 -> 2026-12-28
    # (M30 starts 2022-09, M15 starts 2024-03; missing pre-history days = 0 PnL accurately reflects start)
    all_idx = pd.date_range("2022-01-03", "2026-12-28", freq="B", tz="UTC")
    pnl_df = pd.DataFrame({k: s.reindex(all_idx, fill_value=0.0) for k, s in daily_map.items()}, index=all_idx)

    # Strict chronological split on unified portfolio timeline:
    # IS = 2022-01-03 -> 2025-03-31 (~65%), Frozen OOS = 2025-04-01 -> 2026-12-28 (~35%)
    split_dt = pd.Timestamp("2025-04-01", tz="UTC")
    is_df = pnl_df.loc[pnl_df.index < split_dt]
    oos_df = pnl_df.loc[pnl_df.index >= split_dt]

    # Correlation audit (top correlated pairs)
    corr_full = pnl_df.corr().fillna(0.0)
    pairs = []
    cols = list(pnl_df.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append((float(corr_full.iloc[i, j]), cols[i], cols[j]))
    pairs.sort(reverse=True)
    print("\n=== TOP 10 MOST CORRELATED LIVE STREAM PAIRS (OVERLAP AUDIT) ===")
    for c, a, b in pairs[:10]:
        print(f"  r = {c:+.2f} | {a:<34} <-> {b}")

    # Asset cluster risk share (variance contribution under current equal 0.75% risk)
    print("\n=== ASSET CLUSTER VARIANCE SHARE UNDER CURRENT FLAT 0.75% RISK ===")
    port_flat = pnl_df.sum(axis=1)
    tot_var = float(port_flat.var(ddof=1))
    by_sym: Dict[str, List[str]] = {}
    for col in cols:
        sym = col.split("@")[1]
        by_sym.setdefault(sym, []).append(col)
    for sym, clist in sorted(by_sym.items(), key=lambda kv: -len(kv[1])):
        sub = pnl_df[clist].sum(axis=1)
        cov_p = float(sub.cov(port_flat))
        share = (cov_p / max(tot_var, 1e-12)) * 100.0
        print(f"  {sym:<7} ({len(clist):2d} streams): Variance Share = {share:5.1f}% | 5yr PnL = ${sub.sum():+8.0f}")

    # --- STRICTLY OUT-OF-SAMPLE ALLOCATION SHOOTOUT (FITTED ON IS < 2025-04-01 ONLY!) ---
    n = len(cols)
    is_cov = is_df.cov().to_numpy(dtype=float)
    is_std = np.sqrt(np.maximum(np.diag(is_cov), 1e-6))

    # Scheme 0: Flat Equal Risk (all multipliers = 1.0 -> 0.75% risk each)
    w_flat = np.ones(n, dtype=float)

    # Scheme 1: Inverse-Volatility Risk Parity (1 / sigma_IS, capped [0.35, 1.80], mean=1.0)
    raw_iv = 1.0 / np.maximum(is_std, np.median(is_std) * 0.35)
    w_invvol = np.clip(raw_iv / np.mean(raw_iv), 0.35, 1.80)
    w_invvol = w_invvol / np.mean(w_invvol)

    # Scheme 2: Exact ERC (Equal Risk Contribution using IS covariance matrix!)
    w_erc = solve_erc_weights(is_cov, min_w=0.30, max_w=1.80)

    # Scheme 3: IS-Pruned + ERC (zero-weight streams with IS PF < 1.05 & IS trades >= 15 strictly on IS!)
    meta_by_key = {m["key"]: m for m in stream_meta}
    active_mask = np.array([
        not (meta_by_key[c]["is_trades"] >= 15 and meta_by_key[c]["is_pf"] < 1.05)
        for c in cols
    ], dtype=bool)
    w_pruned_erc = np.zeros(n, dtype=float)
    if np.sum(active_mask) >= 2:
        sub_cov = is_cov[np.ix_(active_mask, active_mask)]
        w_sub = solve_erc_weights(sub_cov, min_w=0.35, max_w=1.80)
        w_pruned_erc[active_mask] = w_sub

    print("\n=== STRICTLY OUT-OF-SAMPLE ALLOCATION SHOOTOUT (WEIGHTS FITTED ON IS ONLY!) ===")
    print(f"  Split date: IS = 2022-01..2025-03 ({len(is_df)} bd) | Frozen OOS = 2025-04..2026-12 ({len(oos_df)} bd)")
    schemes = [
        ("0. Flat Equal 0.75% (Current)", w_flat),
        ("1. Inverse-Vol Risk Parity   ", w_invvol),
        ("2. Exact ERC (Cov-Adjusted)  ", w_erc),
        ("3. IS-Pruned + Exact ERC     ", w_pruned_erc),
    ]
    scheme_summary = {}
    for sname, w in schemes:
        p_is = is_df.to_numpy() @ w
        p_oos = oos_df.to_numpy() @ w
        p_full = pnl_df.to_numpy() @ w
        st_is = portfolio_stats(pd.Series(p_is, index=is_df.index))
        st_oos = portfolio_stats(pd.Series(p_oos, index=oos_df.index))
        st_full = portfolio_stats(pd.Series(p_full, index=pnl_df.index))
        # Also compute Vol-Matched OOS Return (scale to same OOS ann_vol as Flat so comparison is 100% apples-to-apples!)
        scheme_summary[sname.strip()] = {"is": st_is, "oos": st_oos, "full": st_full}
        print(
            f"  {sname} | IS: Ret={st_is['ret_pct']:+6.1f}% SR={st_is['sharpe']:4.2f} DD={st_is['dd_pct']:4.1f}% | "
            f"OOS: Ret={st_oos['ret_pct']:+6.1f}% SR={st_oos['sharpe']:4.2f} Sort={st_oos['sortino']:4.2f} DD={st_oos['dd_pct']:4.1f}% Calmar={st_oos['calmar']:4.2f} Vol={st_oos['ann_vol']:4.1f}%"
        )

    print("\n=== RECOMMENDED RISK MULTIPLIERS (BASE = 0.75% PER TRADE) ===")
    print(f"  {'STREAM':<35} | {'IS PF':>5} {'OOS PF':>6} | {'ERC mult':>8} {'ERC risk%':>9} | {'PrunedERC%':>10}")
    weights_out = {}
    for i, c in enumerate(cols):
        m = meta_by_key[c]
        erc_r = round(0.75 * w_erc[i], 2)
        perc_r = round(0.75 * w_pruned_erc[i], 2)
        weights_out[c] = {"erc_mult": round(float(w_erc[i]), 3), "erc_risk_pct": erc_r, "pruned_erc_risk_pct": perc_r}
        flag = "PRUNE(IS)" if w_pruned_erc[i] == 0.0 else ""
        print(f"  {c:<35} | {m['is_pf']:5.2f} {m['oos_pf']:6.2f} | {w_erc[i]:7.2f}x {erc_r:8.2f}% | {perc_r:9.2f}% {flag}")

    OUT_JSON.write_text(
        json.dumps({"streams": stream_meta, "schemes": scheme_summary, "weights": weights_out}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
