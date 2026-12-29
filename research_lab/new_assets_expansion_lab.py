"""HTE Uncorrelated Asset Expansion Lab (18 New Assets x Top 5 Proven Strategies).

Tests our 5 proven production strategies across 18 additional assets not in the current
Exness 8-asset watchlist (US30, US2000, HK50, AUS200, EUSTX50, CA60, NETH25, AUDJPY,
EURJPY, GBPJPY, CADJPY, CHFJPY, AUDUSD, USDCAD, USDCHF, AUDNZD, EURGBP, EURCHF, AUDCAD)
using conservative Exness-equivalent spreads + strict IS/OOS + 95% CI > 0.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import pandas as pd

ROOT = Path(r"C:\Projects\GOLD ATLAS\TradingBot")
sys.path.insert(0, str(ROOT))

from backend.backtester import Backtester
from backend.database import Database
from backend.models import BacktestRequest, BarData, SymbolSpec
from backend.mt5_bridge import MockMT5Bridge
from backend.strategies.registry import StrategyRegistry

MA_DIR = ROOT / "data" / "research" / "multi_asset"
OUT_JSON = ROOT / "data" / "research" / "new_assets_expansion_audit.json"

NEW_INDICES = ["US30", "US2000", "HK50", "AUS200", "EUSTX50", "CA60", "NETH25"]
NEW_FX = ["AUDJPY", "EURJPY", "GBPJPY", "CADJPY", "CHFJPY", "AUDUSD", "USDCAD", "USDCHF", "AUDNZD", "EURGBP", "EURCHF", "AUDCAD"]

# Conservative Exness-Standard-equivalent spread in price units (intentionally strict!)
CONSERVATIVE_SPREAD_PX = {
    "US30": 3.5, "US2000": 0.60, "HK50": 8.0, "AUS200": 2.0, "EUSTX50": 1.8, "CA60": 0.80, "NETH25": 0.40,
    "AUDJPY": 0.025, "EURJPY": 0.025, "GBPJPY": 0.035, "CADJPY": 0.025, "CHFJPY": 0.030,
    "AUDUSD": 0.00018, "USDCAD": 0.00020, "USDCHF": 0.00020, "AUDNZD": 0.00028,
    "EURGBP": 0.00018, "EURCHF": 0.00022, "AUDCAD": 0.00025,
}


def make_spec(sym: str) -> SymbolSpec:
    if sym in NEW_INDICES:
        return SymbolSpec(
            name=sym, canonical_name=sym, digits=2, point=0.01,
            contract_size=1.0, trade_tick_size=0.01, trade_tick_value=0.01,
            volume_min=0.01, volume_max=500.0, volume_step=0.01,
        )
    if sym.endswith("JPY"):
        return SymbolSpec(
            name=sym, canonical_name=sym, digits=3, point=0.001,
            contract_size=100000.0, trade_tick_size=0.001, trade_tick_value=0.67,
            volume_min=0.01, volume_max=200.0, volume_step=0.01,
        )
    return SymbolSpec(
        name=sym, canonical_name=sym, digits=5, point=0.00001,
        contract_size=100000.0, trade_tick_size=0.00001, trade_tick_value=1.0,
        volume_min=0.01, volume_max=200.0, volume_step=0.01,
    )


def load_bars(sym: str, tf: str, point: float) -> List[BarData]:
    path = MA_DIR / f"{sym}_{tf}.csv"
    df = pd.read_csv(path)
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    df = df.sort_values("time_utc").reset_index(drop=True)
    # Keep last ~6 years (2020-2026) for speed & modern spread realism on H1; full history on H4/D1
    if tf == "H1" and len(df) > 36000:
        df = df.iloc[-36000:].reset_index(drop=True)
    sp_pts = max(1, int(round(CONSERVATIVE_SPREAD_PX[sym] / point)))
    return [
        BarData(
            time_utc=r.time_utc.isoformat(),
            open=float(r.open), high=float(r.high), low=float(r.low), close=float(r.close),
            tick_volume=int(getattr(r, "tick_volume", 100) or 100),
            spread=sp_pts,
        )
        for r in df.itertuples(index=False)
    ]


def main() -> None:
    tmp_db = Database(Path(tempfile.mkdtemp()) / "exp_assets.db")
    bridge = MockMT5Bridge(initial_balance=10000.0)
    reg = StrategyRegistry(tmp_db)
    specs = {s: make_spec(s) for s in NEW_INDICES + NEW_FX}
    bridge.get_symbol_spec = lambda sym="XAUUSD": specs.get(sym, make_spec("US30"))  # type: ignore[method-assign]
    bt = Backtester(bridge, reg, tmp_db)

    # Test top proven strategies on matching asset classes:
    # - Indices: d1_ibs_rsi2_combo (D1), h4_rsi3_snapback (H4), h1_donchian_adx_daytrade (H1), h1_supertrend_adx_daytrade (H1)
    # - FX Crosses: h4_donchian_bidir_adx (H4), h1_donchian_adx_daytrade (H1), h1_supertrend_adx_daytrade (H1)
    jobs = []
    for sym in NEW_INDICES:
        for sid, tf in [
            ("d1_ibs_rsi2_combo", "D1"),
            ("h4_rsi3_snapback", "H4"),
            ("h1_donchian_adx_daytrade", "H1"),
            ("h1_supertrend_adx_daytrade", "H1"),
        ]:
            jobs.append((sid, sym, tf))
    for sym in NEW_FX:
        for sid, tf in [
            ("h4_donchian_bidir_adx", "H4"),
            ("h1_donchian_adx_daytrade", "H1"),
            ("h1_supertrend_adx_daytrade", "H1"),
        ]:
            jobs.append((sid, sym, tf))

    bar_cache: Dict[tuple[str, str], List[BarData]] = {}
    results: List[dict] = []

    print(f"=== TESTING {len(jobs)} NEW ASSET x PROVEN STRATEGY STREAMS (CONSERVATIVE EXNESS SPREADS) ===")
    for sid, sym, tf in jobs:
        if not (MA_DIR / f"{sym}_{tf}.csv").exists():
            continue
        key = (sym, tf)
        if key not in bar_cache:
            bar_cache[key] = load_bars(sym, tf, specs[sym].point)
        bars = bar_cache[key]
        req = BacktestRequest(
            strategy_id=sid, symbol=sym, timeframe=tf, days_back=5500,
            initial_balance=10000.0, risk_per_trade_pct=0.75,
            commission_per_oz=0.0, slippage_per_oz=0.0, oos_split_pct=0.35,
        )
        res = bt.run(req, bars_override=bars)
        m = res["metrics"]
        is_m, oos_m = m["in_sample"], m["out_of_sample"]
        ci_pos = (not m["ci_includes_zero"]) and (m["ci_95_low_usd"] > 0)
        passed = (
            ci_pos
            and m["total_trades"] >= 40
            and is_m["profit_factor"] >= 1.20
            and oos_m["profit_factor"] >= 1.20
            and m["max_drawdown_pct"] <= 18.0
        )
        row = {
            "strategy_id": sid, "symbol": sym, "tf": tf, "passed": passed, "ci_pos": ci_pos,
            "trades": m["total_trades"], "wr": m["win_rate_pct"], "pf": m["profit_factor"],
            "ret_pct": m["return_pct"], "dd_pct": m["max_drawdown_pct"],
            "is_tr": is_m["total_trades"], "is_pf": is_m["profit_factor"],
            "oos_tr": oos_m["total_trades"], "oos_pf": oos_m["profit_factor"], "oos_ret": oos_m["return_pct"],
        }
        results.append(row)

    results.sort(key=lambda r: (r["passed"], r["ci_pos"], min(r["is_pf"], r["oos_pf"]), r["pf"]), reverse=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    passed_rows = [r for r in results if r["passed"]]
    print(f"\n=== PASSED STRICT GATE (CI>0, >=40tr, IS PF>=1.20, OOS PF>=1.20, DD<=18%): {len(passed_rows)} / {len(results)} ===")
    for r in results[:20]:
        tag = "PASS" if r["passed"] else ("CI>0" if r["ci_pos"] else "    ")
        print(
            f"  {tag} {r['strategy_id']:<27} {r['symbol']:<7} ({r['tf']}) | "
            f"{r['trades']:3d}tr WR={r['wr']:4.1f}% PF={r['pf']:4.2f} Ret={r['ret_pct']:+6.1f}% DD={r['dd_pct']:4.1f}% | "
            f"IS({r['is_tr']:3d}) PF={r['is_pf']:4.2f} | OOS({r['oos_tr']:3d}) PF={r['oos_pf']:4.2f} Ret={r['oos_ret']:+5.1f}%"
        )


if __name__ == "__main__":
    main()
