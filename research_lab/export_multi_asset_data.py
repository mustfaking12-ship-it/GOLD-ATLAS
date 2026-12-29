"""Export multi-year D1, H4, H1 bars + live SymbolSpecs for 10 MT5 assets with SHA-256 manifests."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
import pandas as pd
import MetaTrader5 as mt5

OUT_DIR = Path(r"C:\Projects\GOLD ATLAS\TradingBot\data\research\multi_asset")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYMBOLS = [
    "XAUUSD",
    "XAGUSD",
    "US500",
    "USTEC",
    "DE40",
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "EURJPY",
    "AUDUSD",
]

TF_TARGETS = [
    ("D1", mt5.TIMEFRAME_D1, (5500, 3000, 1500)),
    ("H4", mt5.TIMEFRAME_H4, (22000, 12000, 6000)),
    ("H1", mt5.TIMEFRAME_H1, (50000, 30000, 15000, 8000)),
]


def main():
    assert mt5.initialize(path=r"C:\Program Files\MetaTrader 5\terminal64.exe") or mt5.initialize()
    for sym in SYMBOLS:
        mt5.symbol_select(sym, True)
    time.sleep(1.0)

    manifest = {}
    for sym in SYMBOLS:
        info = mt5.symbol_info(sym)
        tick = mt5.symbol_info_tick(sym)
        if info is None or tick is None or tick.bid <= 0:
            print(f"[SKIP] {sym}: unavailable", flush=True)
            continue

        mgn = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, sym, info.volume_min, tick.ask)
        sym_meta = {
            "symbol": sym,
            "path": info.path,
            "digits": int(info.digits),
            "point": float(info.point),
            "trade_tick_size": float(info.trade_tick_size or info.point),
            "trade_tick_value": float(info.trade_tick_value or 1.0),
            "contract_size": float(info.trade_contract_size or 1.0),
            "volume_min": float(info.volume_min),
            "volume_max": float(info.volume_max),
            "volume_step": float(info.volume_step),
            "live_spread_pts": round((tick.ask - tick.bid) / info.point, 2) if info.point else 0.0,
            "margin_min_lot": round(float(mgn), 2) if mgn else None,
            "frames": {},
        }

        for tf_name, tf_code, counts in TF_TARGETS:
            csv_path = OUT_DIR / f"{sym}_{tf_name}.csv"
            # Reuse existing XAUUSD files if present in parent research dir
            old_xau = OUT_DIR.parent / f"{sym}_{tf_name}.csv"
            if sym == "XAUUSD" and old_xau.exists() and not csv_path.exists():
                csv_path.write_bytes(old_xau.read_bytes())

            if csv_path.exists() and csv_path.stat().st_size > 10000:
                df = pd.read_csv(csv_path)
            else:
                rates = None
                for n in counts:
                    rates = mt5.copy_rates_from_pos(sym, tf_code, 0, n)
                    if rates is not None and len(rates) > 200:
                        break
                if rates is None or len(rates) == 0:
                    print(f"  {sym} {tf_name}: NO DATA", flush=True)
                    continue
                df = pd.DataFrame(rates)
                df["time_utc"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
                df = df[["time_utc", "open", "high", "low", "close", "tick_volume", "spread"]].drop_duplicates(
                    subset=["time_utc"]
                ).sort_values("time_utc")
                df.to_csv(csv_path, index=False)

            sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
            med_sp = int(df["spread"].median())
            sym_meta["frames"][tf_name] = {
                "bars": int(len(df)),
                "start": str(df["time_utc"].iloc[0]),
                "end": str(df["time_utc"].iloc[-1]),
                "median_spread_pts": med_sp,
                "sha256": sha,
            }
            print(
                f"  {sym:7s} {tf_name:2s}: {len(df):5d} bars | {df['time_utc'].iloc[0][:10]} -> {df['time_utc'].iloc[-1][:10]} | med_sp={med_sp:3d}pt",
                flush=True,
            )

        manifest[sym] = sym_meta

    (OUT_DIR / "multi_asset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nExported {len(manifest)} symbols to {OUT_DIR}", flush=True)
    mt5.shutdown()


if __name__ == "__main__":
    main()
