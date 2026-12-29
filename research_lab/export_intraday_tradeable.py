"""Export fresh intraday (M15, M30, H1, H4, D1) MT5 history for all 15 trade_mode == 4 symbols."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
import pandas as pd
import MetaTrader5 as mt5

OUT_DIR = Path(r"C:\Projects\GOLD ATLAS\TradingBot\data\research\intraday")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRADEABLE_UNIVERSE = [
    "XAUUSD",
    "XAGUSD",
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "USDCAD",
    "AUDUSD",
    "USDCHF",
    "NZDUSD",
    "EURGBP",
    "EURJPY",
    "GBPJPY",
    "AUDJPY",
    "CADJPY",
    "AUDNZD",
]

TF_TARGETS = [
    ("M15", mt5.TIMEFRAME_M15, (50000, 30000, 15000)),
    ("M30", mt5.TIMEFRAME_M30, (50000, 30000, 15000)),
    ("H1", mt5.TIMEFRAME_H1, (80000, 45000, 20000)),
    ("H4", mt5.TIMEFRAME_H4, (25000, 15000, 8000)),
    ("D1", mt5.TIMEFRAME_D1, (4000, 2500, 1000)),
]


def main() -> None:
    assert mt5.initialize(path=r"C:\Program Files\MetaTrader 5\terminal64.exe") or mt5.initialize()
    for sym in TRADEABLE_UNIVERSE:
        if mt5.symbol_info(sym):
            mt5.symbol_select(sym, True)
    time.sleep(1.0)

    manifest: dict = {}
    for sym in TRADEABLE_UNIVERSE:
        info = mt5.symbol_info(sym)
        tick = mt5.symbol_info_tick(sym)
        if info is None or tick is None or tick.bid <= 0 or tick.ask <= 0:
            print(f"[SKIP] {sym}: unavailable", flush=True)
            continue
        assert int(info.trade_mode) == 4, f"{sym} trade_mode={info.trade_mode} != 4"

        mgn = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, sym, info.volume_min, tick.ask)
        sym_meta = {
            "symbol": sym,
            "path": info.path,
            "trade_mode": int(info.trade_mode),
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
            rates = None
            for n in counts:
                rates = mt5.copy_rates_from_pos(sym, tf_code, 0, n)
                if rates is not None and len(rates) > 200:
                    break
            if rates is None or len(rates) == 0:
                print(f"  [WARN] {sym} {tf_name}: no bars returned", flush=True)
                continue

            df = pd.DataFrame(rates)
            df["time_utc"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
            df = (
                df[["time_utc", "open", "high", "low", "close", "tick_volume", "spread"]]
                .drop_duplicates(subset=["time_utc"])
                .sort_values("time_utc")
            )
            df.to_csv(csv_path, index=False)
            sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
            sym_meta["frames"][tf_name] = {
                "bars": int(len(df)),
                "start": str(df["time_utc"].iloc[0]),
                "end": str(df["time_utc"].iloc[-1]),
                "median_spread_pts": int(df["spread"].median()),
                "sha256": sha,
            }

        print(
            f"  {sym:7s} | tm={sym_meta['trade_mode']} | mgn=${str(sym_meta['margin_min_lot']):>5s} | "
            f"sp={sym_meta['live_spread_pts']:5.1f}pt | "
            + " ".join(f"{k}={v['bars']}({v['start'][:4]}..{v['end'][:4]})" for k, v in sym_meta["frames"].items()),
            flush=True,
        )
        manifest[sym] = sym_meta

    mt5.shutdown()
    out_manifest = OUT_DIR / "intraday_manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved {len(manifest)} tradeable symbols to {out_manifest}")


if __name__ == "__main__":
    main()
