"""Central configuration for GOLD ATLAS MT5 Auto-Trading Bot."""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent.parent
if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env", override=False)

DATA_DIR = BASE_DIR / "data"
FRONTEND_DIR = BASE_DIR / "frontend"
DB_PATH = DATA_DIR / "gold_atlas_bot.db"

_EXNESS_MT5_PATH = Path(r"C:\Program Files\MetaTrader 5 EXNESS\terminal64.exe")
_GENERIC_MT5_PATH = Path(r"C:\Program Files\MetaTrader 5\terminal64.exe")
DEFAULT_MT5_PATH = os.environ.get(
    "GOLD_ATLAS_MT5_PATH",
    str(_EXNESS_MT5_PATH if _EXNESS_MT5_PATH.exists() else _GENERIC_MT5_PATH),
)
_raw_login = os.environ.get("GOLD_ATLAS_MT5_LOGIN", "").strip()
DEFAULT_MT5_LOGIN: int | None = int(_raw_login) if _raw_login.isdigit() else None
DEFAULT_MT5_PASSWORD: str | None = os.environ.get("GOLD_ATLAS_MT5_PASSWORD") or None
DEFAULT_MT5_SERVER: str | None = os.environ.get("GOLD_ATLAS_MT5_SERVER", "").strip() or None
DEFAULT_SYMBOL = "XAUUSD"
SYMBOL_CANDIDATES = (
    "XAUUSD", "XAUUSDm", "XAUUSD.c", "XAUUSDc", "XAUUSD.pro", "XAUUSD.raw", "XAUUSD.r", "GOLD", "GOLDm",
)

# Universal Broker Symbol Alias Map (canonical -> ordered broker candidates across Exness, IC Markets, Pepperstone, Vantage, XM, Tickmill, FTMO)
SYMBOL_ALIAS_MAP: dict[str, tuple[str, ...]] = {
    "XAUUSD": ("XAUUSD", "XAUUSDm", "XAUUSD.c", "XAUUSDc", "XAUUSD.pro", "XAUUSD.raw", "XAUUSD.r", "XAUUSD.cash", "XAUUSD_i", "GOLD", "GOLDm", "GOLD.pro", "GOLD.cash"),
    "XAGUSD": ("XAGUSD", "XAGUSDm", "XAGUSD.c", "XAGUSDc", "XAGUSD.pro", "XAGUSD.raw", "XAGUSD.r", "XAGUSD_i", "SILVER", "SILVERm", "SILVER.pro"),
    "US500": ("US500", "US500m", "US500.cash", "US500.pro", "US500.c", "US500c", "US500_i", "SPX500", "SPX500m", "SPX500.cash", "SP500", "SP500m", "SP500.cash", "SP500ft", "USA500", "USA500.IDX"),
    "USTEC": ("USTEC", "USTECm", "USTEC.cash", "USTEC.pro", "USTEC.c", "USTEC_i", "US100", "US100m", "US100.cash", "US100.pro", "NAS100", "NAS100m", "NAS100.cash", "NAS100.pro", "NDX100", "USTECH100", "USA100", "USA100.IDX"),
    "DE40": ("DE40", "DE40m", "DE40.cash", "DE40.pro", "DE30m", "DE30", "GER40", "GER40m", "GER40.cash", "DAX40", "GER30"),
    "EURUSD": ("EURUSD", "EURUSDm", "EURUSD.c", "EURUSDc", "EURUSD.pro", "EURUSD.raw", "EURUSD.r", "EURUSD_i"),
    "USDJPY": ("USDJPY", "USDJPYm", "USDJPY.c", "USDJPYc", "USDJPY.pro", "USDJPY.raw", "USDJPY.r", "USDJPY_i"),
    "GBPUSD": ("GBPUSD", "GBPUSDm", "GBPUSD.c", "GBPUSDc", "GBPUSD.pro", "GBPUSD.raw", "GBPUSD.r", "GBPUSD_i"),
}

SYMBOL_WILDCARD_MAP: dict[str, tuple[str, ...]] = {
    "XAUUSD": ("*XAUUSD*", "*GOLD*"),
    "XAGUSD": ("*XAGUSD*", "*SILVER*"),
    "US500": ("*US500*", "*SPX500*", "*SP500*"),
    "USTEC": ("*USTEC*", "*US100*", "*NAS100*"),
    "DE40": ("*DE40*", "*DE30*", "*GER40*", "*DAX40*"),
}

DEFAULT_WATCHLIST = (
    "XAUUSD",
    "US500",
    "USTEC",
    "XAGUSD",
    "EURUSD",
    "USDJPY",
    "GBPUSD",
    "DE40",
)

MAGIC_BASE = 202600
STRATEGY_MAGIC_MAP = {
    "orb_ny": 202601,
    "donchian_h4": 202602,
    "vol_compression_m15": 202603,
    "d1_macro_breakout": 202604,
    "h1_mtf_pullback": 202605,
    "d1_turn_of_month": 202606,
    "h4_rsi3_snapback": 202607,
    "d1_rsi2_dip_buy": 202608,
    "h4_donchian_regime": 202609,
    "d1_ibs_rsi2_combo": 202610,
    "d1_turnaround_tuesday": 202611,
    "vwap_ema_scalp_m15": 202612,
    "h4_donchian_bidir_adx": 202613,
    "h1_donchian_adx_daytrade": 202614,
    "h1_supertrend_adx_daytrade": 202615,
    "m30_keltner_adx_scalp": 202616,
    "h1_keltner_adx_daytrade": 202617,
}

ENGINE_POLL_INTERVAL_SECONDS = 2.0
WS_BROADCAST_INTERVAL_SECONDS = 1.0
