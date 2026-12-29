"""HTE Quant Research Lab — MT5 Prototype Validation & Portfolio Synergy (Read-Only).

Validates 3 clean, zero-leakage, pure-NumPy MT5-executable candidates translated from
Quant Lab Tracks A & B inside the official production Backtester.run (temp DB only):
  1. d1_regime_tsmom_ou   (Q5: Dual-Regime TSMOM + Ornstein-Uhlenbeck Mean Reversion)
  2. h4_regime_tsmom      (Q1+Q5: Multi-Horizon Vol-Normalized TSMOM + ER/ADX/EMA Regime Gate)
  3. h4_ou_regime_dip     (Q2: Regime-Filtered Ornstein-Uhlenbeck Dip Reversion)

Tests on:
  - Real Exness 5-Year data across XAUUSD, USTEC, US500, DE40, USDJPY
  - Cross-Broker 16-22 Year Gold data (2004-2026 D1, 2010-2026 H4)
  - Portfolio Synergy (Return, Sharpe, Max DD, Correlation) vs existing live HTE strategies.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Projects\GOLD ATLAS\TradingBot")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research_lab"))

from quant_lab_phase1 import DATA_DIR, load_asset
from quant_lab_forensic_benchmark import load_cross_broker_csv

from backend.backtester import Backtester
from backend.database import Database
from backend.models import BacktestRequest, BarData, DecisionAction, PositionInfo, SignalDecision, SymbolSpec, TickData
from backend.mt5_bridge import MockMT5Bridge
from backend.strategies.base import BaseStrategy, compute_adx, compute_atr, compute_ema_series, price_digits_for
from backend.strategies.registry import StrategyRegistry


def _atr14_ema(bars: List[BarData]) -> float:
    if len(bars) < 16:
        return 0.0
    trs = [
        max(bars[i].high - bars[i].low, abs(bars[i].high - bars[i - 1].close), abs(bars[i].low - bars[i - 1].close))
        for i in range(1, len(bars))
    ]
    alpha = 2.0 / 15.0
    val = trs[0]
    for v in trs[1:]:
        val = alpha * v + (1.0 - alpha) * val
    return float(val)


def _kaufman_er(log_p: np.ndarray, win: int = 20) -> float:
    if len(log_p) <= win:
        return 0.0
    net = abs(float(log_p[-1] - log_p[-1 - win]))
    tot = float(np.sum(np.abs(np.diff(log_p[-1 - win :]))))
    return net / tot if tot > 1e-12 else 0.0


def _tsmom_blend(log_p: np.ndarray, lbs: List[int], vol_win: int = 40) -> float:
    r1 = np.diff(log_p)
    if len(r1) < max(max(lbs), vol_win):
        return 0.0
    vol = float(np.std(r1[-vol_win:], ddof=1))
    if vol <= 1e-12:
        return 0.0
    total = 0.0
    for lb in lbs:
        z = float(log_p[-1] - log_p[-1 - lb]) / (vol * math.sqrt(lb))
        total += math.tanh(z)
    return total / len(lbs)


def _ou_z_and_beta(log_p: np.ndarray, win: int = 30) -> tuple[float, float]:
    if len(log_p) < win + 2:
        return 0.0, 0.0
    seg = log_p[-win:]
    sd = float(np.std(seg, ddof=1))
    z = (float(seg[-1]) - float(np.mean(seg))) / sd if sd > 1e-12 else 0.0
    y_lag = log_p[-win - 1 : -1]
    dy = np.diff(log_p[-win - 1 :])
    var = float(np.var(y_lag, ddof=1))
    if var <= 1e-18:
        return z, 0.0
    cov = float(np.cov(dy, y_lag, ddof=1)[0, 1])
    return z, cov / var


# ---------------------------------------------------------------------------
# Candidate 1: Q5 D1 Causal Dual-Regime Router (TSMOM + Ornstein-Uhlenbeck)
# ---------------------------------------------------------------------------
class Cand1D1RegimeTSMOMOU(BaseStrategy):
    strategy_id = "d1_regime_tsmom_ou"
    name = "D1 Causal Regime Router (TSMOM + OU)"
    name_ar = "موجّه النظام السببي اليومي (زخم + ارتداد OU)"
    description_ar = "يبدّل تلقائياً بين زخم السلاسل الزمنية في الترند والارتداد الإحصائي OU في التذبذب."
    timeframe = "D1"
    magic = 202630
    default_params = {
        "lbs": [10, 20, 60],
        "vol_win": 40,
        "er_win": 20,
        "trend_er_thresh": 0.28,
        "tsmom_long_thresh": 0.35,
        "tsmom_short_thresh": 0.45,
        "ou_win": 30,
        "ou_z_entry": 1.75,
        "atr_sl_mult": 2.5,
        "trail_atr_mult": 3.0,
    }

    def compute_strategy_sl(self, bars: List[BarData], open_position: PositionInfo) -> Optional[float]:
        if len(bars) < 40:
            return None
        atr = _atr14_ema(bars)
        if atr <= 0:
            return None
        digits = price_digits_for(bars[-1].close)
        # Only trail momentum trades (comment/reason or wide trail still safe for OU too!)
        mult = float(self.params["trail_atr_mult"])
        if open_position.direction.upper() == "BUY":
            hh = max(b.high for b in bars[-10:])
            return round(hh - mult * atr, digits)
        ll = min(b.low for b in bars[-10:])
        return round(ll + mult * atr, digits)

    def evaluate(
        self,
        bars: List[BarData],
        current_tick: TickData,
        open_position: Optional[PositionInfo] = None,
        higher_tf_bars: Optional[List[BarData]] = None,
    ) -> SignalDecision:
        p = self.params
        if len(bars) < 205:
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="Warmup")
        closes = np.array([b.close for b in bars], dtype=float)
        log_p = np.log(np.maximum(closes, 1e-12))
        ema200 = compute_ema_series(closes.tolist(), 200)[-1]
        er = _kaufman_er(log_p, int(p["er_win"]))
        blend = _tsmom_blend(log_p, list(p["lbs"]), int(p["vol_win"]))
        z_ou, beta_ou = _ou_z_and_beta(log_p, int(p["ou_win"]))
        atr = _atr14_ema(bars)
        if atr <= 0:
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="No ATR")
        digits = price_digits_for(current_tick.mid)

        if open_position is not None:
            d = open_position.direction.upper()
            is_ou = "OU_DIP" in (open_position.comment or "")
            if is_ou:
                if z_ou >= 0.0:
                    return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.EXIT, reason=f"OU mean reached Z={z_ou:+.2f}")
                return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="Hold OU reversion")
            if d == "BUY" and blend <= -0.15:
                return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.EXIT, reason=f"TSMOM flipped {blend:+.2f}")
            if d == "SELL" and blend >= 0.15:
                return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.EXIT, reason=f"TSMOM flipped {blend:+.2f}")
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="Ride TSMOM")

        # Regime 1: Trending (high Kaufman Efficiency Ratio) -> Multi-Horizon TSMOM
        if er >= float(p["trend_er_thresh"]):
            if blend >= float(p["tsmom_long_thresh"]) and closes[-1] > ema200:
                sl = round(current_tick.ask - float(p["atr_sl_mult"]) * atr, digits)
                return SignalDecision(
                    strategy_id=self.strategy_id, action=DecisionAction.ENTER_LONG, direction="BUY",
                    stop_loss=sl, reason=f"TREND_LONG TSMOM={blend:+.2f} ER={er:.2f}", metadata={"atr": atr, "leg": "TSMOM"},
                )
            if blend <= -float(p["tsmom_short_thresh"]) and closes[-1] < ema200:
                sl = round(current_tick.bid + float(p["atr_sl_mult"]) * atr, digits)
                return SignalDecision(
                    strategy_id=self.strategy_id, action=DecisionAction.ENTER_SHORT, direction="SELL",
                    stop_loss=sl, reason=f"TREND_SHORT TSMOM={blend:+.2f} ER={er:.2f}", metadata={"atr": atr, "leg": "TSMOM"},
                )
        # Regime 2: Range / Mean-Reverting -> Ornstein-Uhlenbeck Dip Buy above macro EMA200
        else:
            if (-0.6 < beta_ou < -0.005) and z_ou <= -float(p["ou_z_entry"]) and closes[-1] > ema200:
                sl = round(current_tick.ask - float(p["atr_sl_mult"]) * atr, digits)
                return SignalDecision(
                    strategy_id=self.strategy_id, action=DecisionAction.ENTER_LONG, direction="BUY",
                    stop_loss=sl, reason=f"OU_DIP Z={z_ou:+.2f} beta={beta_ou:.3f}", metadata={"atr": atr, "leg": "OU_DIP"},
                )
        return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="No regime signal")


# ---------------------------------------------------------------------------
# Candidate 2: Q1+Q5 H4 Regime-Filtered Multi-Horizon TSMOM + ADX/EMA Gate
# ---------------------------------------------------------------------------
class Cand2H4RegimeTSMOM(BaseStrategy):
    strategy_id = "h4_regime_tsmom"
    name = "H4 Regime-Filtered Multi-Horizon TSMOM"
    name_ar = "زخم السلاسل الزمنية المفلتر بالنظام (H4)"
    description_ar = "زخم متعدد الآفاق مقيّس بالتقلب مع بوابة نظام ER + ADX + EMA100 ووقف متحرك ATR."
    timeframe = "H4"
    magic = 202631
    default_params = {
        "lbs": [12, 30, 60],
        "vol_win": 40,
        "er_win": 20,
        "min_er": 0.25,
        "min_adx": 22.0,
        "ema_len": 100,
        "entry_thresh": 0.35,
        "atr_sl_mult": 2.4,
        "trail_atr_mult": 2.8,
    }

    def compute_strategy_sl(self, bars: List[BarData], open_position: PositionInfo) -> Optional[float]:
        if len(bars) < 30:
            return None
        atr = _atr14_ema(bars)
        if atr <= 0:
            return None
        digits = price_digits_for(bars[-1].close)
        mult = float(self.params["trail_atr_mult"])
        if open_position.direction.upper() == "BUY":
            hh = max(b.high for b in bars[-12:])
            return round(hh - mult * atr, digits)
        ll = min(b.low for b in bars[-12:])
        return round(ll + mult * atr, digits)

    def evaluate(
        self,
        bars: List[BarData],
        current_tick: TickData,
        open_position: Optional[PositionInfo] = None,
        higher_tf_bars: Optional[List[BarData]] = None,
    ) -> SignalDecision:
        p = self.params
        if len(bars) < 120:
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="Warmup")
        closes = np.array([b.close for b in bars], dtype=float)
        log_p = np.log(np.maximum(closes, 1e-12))
        er = _kaufman_er(log_p, int(p["er_win"]))
        blend = _tsmom_blend(log_p, list(p["lbs"]), int(p["vol_win"]))
        adx = compute_adx(bars, 14)
        ema = compute_ema_series(closes.tolist(), int(p["ema_len"]))[-1]
        atr = _atr14_ema(bars)
        if atr <= 0:
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="No ATR")
        digits = price_digits_for(current_tick.mid)

        if open_position is not None:
            d = open_position.direction.upper()
            if d == "BUY" and blend <= -0.15:
                return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.EXIT, reason=f"TSMOM flipped {blend:+.2f}")
            if d == "SELL" and blend >= 0.15:
                return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.EXIT, reason=f"TSMOM flipped {blend:+.2f}")
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="Ride H4 TSMOM")

        if er < float(p["min_er"]) or adx < float(p["min_adx"]):
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason=f"Choppy ER={er:.2f} ADX={adx:.1f}")
        if blend >= float(p["entry_thresh"]) and closes[-1] > ema:
            sl = round(current_tick.ask - float(p["atr_sl_mult"]) * atr, digits)
            return SignalDecision(
                strategy_id=self.strategy_id, action=DecisionAction.ENTER_LONG, direction="BUY",
                stop_loss=sl, reason=f"H4_TSMOM={blend:+.2f} ER={er:.2f} ADX={adx:.1f}", metadata={"atr": atr},
            )
        if blend <= -float(p["entry_thresh"]) and closes[-1] < ema:
            sl = round(current_tick.bid + float(p["atr_sl_mult"]) * atr, digits)
            return SignalDecision(
                strategy_id=self.strategy_id, action=DecisionAction.ENTER_SHORT, direction="SELL",
                stop_loss=sl, reason=f"H4_TSMOM={blend:+.2f} ER={er:.2f} ADX={adx:.1f}", metadata={"atr": atr},
            )
        return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="Neutral")


# ---------------------------------------------------------------------------
# Candidate 3: Q2 H4 Regime-Filtered Ornstein-Uhlenbeck Dip Reversion (Indices)
# ---------------------------------------------------------------------------
class Cand3H4OUDip(BaseStrategy):
    strategy_id = "h4_ou_regime_dip"
    name = "H4 Regime OU Statistical Dip Reversion"
    name_ar = "ارتداد OU الإحصائي المفلتر بالنظام (H4)"
    description_ar = "شراء الانحرافات الإحصائية OU (Z <= -1.75) مع معامل انحدار سالب فوق EMA200."
    timeframe = "H4"
    magic = 202632
    default_params = {
        "ou_win": 40,
        "z_entry": 1.75,
        "atr_sl_mult": 2.5,
    }

    def evaluate(
        self,
        bars: List[BarData],
        current_tick: TickData,
        open_position: Optional[PositionInfo] = None,
        higher_tf_bars: Optional[List[BarData]] = None,
    ) -> SignalDecision:
        p = self.params
        if len(bars) < 205:
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="Warmup")
        closes = np.array([b.close for b in bars], dtype=float)
        log_p = np.log(np.maximum(closes, 1e-12))
        ema200 = compute_ema_series(closes.tolist(), 200)[-1]
        z_ou, beta_ou = _ou_z_and_beta(log_p, int(p["ou_win"]))
        atr = _atr14_ema(bars)
        if atr <= 0:
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="No ATR")
        digits = price_digits_for(current_tick.mid)

        if open_position is not None:
            if z_ou >= 0.0:
                return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.EXIT, reason=f"OU mean Z={z_ou:+.2f}")
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="Hold OU dip")

        if (-0.6 < beta_ou < -0.005) and z_ou <= -float(p["z_entry"]) and closes[-1] > ema200:
            sl = round(current_tick.ask - float(p["atr_sl_mult"]) * atr, digits)
            return SignalDecision(
                strategy_id=self.strategy_id, action=DecisionAction.ENTER_LONG, direction="BUY",
                stop_loss=sl, reason=f"H4_OU_DIP Z={z_ou:+.2f} beta={beta_ou:.3f}", metadata={"atr": atr},
            )
        return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="No OU dip")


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


def trades_to_daily_series(trades: List[dict]) -> pd.Series:
    if not trades:
        return pd.Series(dtype=float)
    df = pd.DataFrame(trades)
    dt = pd.to_datetime(df["closed_at"], utc=True).dt.floor("D")
    return df.groupby(dt)["pnl_usd"].sum()


def portfolio_metrics(daily_pnl: pd.Series, initial_balance: float = 10000.0) -> dict:
    if len(daily_pnl) < 10:
        return {"ret_pct": 0.0, "sharpe": 0.0, "dd_pct": 0.0, "calmar": 0.0}
    idx = pd.date_range(daily_pnl.index.min(), daily_pnl.index.max(), freq="B", tz="UTC")
    s = daily_pnl.reindex(idx, fill_value=0.0)
    ret = s / initial_balance
    eq = initial_balance + s.cumsum()
    peak = eq.cummax()
    dd_pct = float(((peak - eq) / peak).max() * 100.0)
    sd = float(ret.std(ddof=1))
    sharpe = (float(ret.mean()) / sd) * math.sqrt(252.0) if sd > 1e-12 else 0.0
    tot_ret = float(s.sum() / initial_balance * 100.0)
    yrs = max(len(idx) / 252.0, 0.5)
    cagr = tot_ret / yrs
    calmar = cagr / max(dd_pct, 0.5)
    return {"ret_pct": round(tot_ret, 1), "sharpe": round(sharpe, 2), "dd_pct": round(dd_pct, 1), "calmar": round(calmar, 2)}


def main() -> None:
    with open(DATA_DIR / "exness_manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)

    tmp_db = Database(Path(tempfile.mkdtemp()) / "q5_val.db")
    bridge = MockMT5Bridge(initial_balance=10000.0)
    reg = StrategyRegistry(tmp_db)
    orig_inst = reg.instantiate_for_backtest

    def _inst(sid: str, params=None):
        if sid == "d1_regime_tsmom_ou":
            return Cand1D1RegimeTSMOMOU(params=params)
        if sid == "h4_regime_tsmom":
            return Cand2H4RegimeTSMOM(params=params)
        if sid == "h4_ou_regime_dip":
            return Cand3H4OUDip(params=params)
        return orig_inst(sid, params)

    reg.instantiate_for_backtest = _inst  # type: ignore[method-assign]
    bt = Backtester(bridge, reg, tmp_db)

    # Realistic Exness spread in MockMT5Bridge point units for each symbol
    def norm_spread(sym: str) -> int:
        spec_mock = bridge.get_symbol_spec(sym)
        real_sp_px = float(manifest[sym]["live_spread_pts"]) * float(manifest[sym]["point"])
        return max(1, int(round(real_sp_px / max(spec_mock.point, 1e-9))))

    def run_bt(label: str, sid: str, sym: str, tf: str, bars: List[BarData]) -> dict:
        req = BacktestRequest(
            strategy_id=sid, symbol=sym, timeframe=tf, days_back=5500,
            initial_balance=10000.0, risk_per_trade_pct=1.0,
            commission_per_oz=0.0, slippage_per_oz=0.0,
            oos_split_pct=0.35,
        )
        res = bt.run(req, bars_override=bars)
        m = res["metrics"]
        is_m, oos_m = m["in_sample"], m["out_of_sample"]
        ci = "CI>0" if (not m["ci_includes_zero"] and m["ci_95_low_usd"] > 0) else "ci~0"
        print(
            f"  {label:<34} | {m['total_trades']:3d}tr WR={m['win_rate_pct']:4.1f}% PF={m['profit_factor']:4.2f} "
            f"Ret={m['return_pct']:+6.1f}% DD={m['max_drawdown_pct']:4.1f}% {ci} | "
            f"IS PF={is_m['profit_factor']:4.2f} | OOS {oos_m['total_trades']:3d}tr PF={oos_m['profit_factor']:4.2f} Ret={oos_m['return_pct']:+5.1f}% DD={oos_m['max_drawdown_pct']:4.1f}%"
        )
        return res

    print("=== PART 1: CANDIDATE 1 (d1_regime_tsmom_ou) — EXNESS 5YR + CROSS-BROKER 22YR ===")
    cb_d1 = load_cross_broker_csv(ROOT / "data" / "research" / "XAUUSD_D1.csv")
    ex_d1 = {s: df_to_bars(load_asset(s, "D1", manifest), norm_spread(s)) for s in ("XAUUSD", "USTEC", "US500", "DE40", "USDJPY")}
    r_c1_cb = run_bt("Cand1 D1 XAUUSD (22yr CB 2004-26)", "d1_regime_tsmom_ou", "XAUUSD", "D1", df_to_bars(cb_d1, 25))
    r_c1_ex = run_bt("Cand1 D1 XAUUSD (Exness 5yr)", "d1_regime_tsmom_ou", "XAUUSD", "D1", ex_d1["XAUUSD"])
    for s in ("USTEC", "US500", "DE40", "USDJPY"):
        run_bt(f"Cand1 D1 {s:<6} (Exness 5yr)", "d1_regime_tsmom_ou", s, "D1", ex_d1[s])

    print("\n=== PART 2: CANDIDATE 2 (h4_regime_tsmom) — EXNESS 5YR + CROSS-BROKER 16YR ===")
    cb_h4 = load_cross_broker_csv(ROOT / "data" / "research" / "XAUUSD_H4.csv")
    ex_h4 = {s: df_to_bars(load_asset(s, "H4", manifest), norm_spread(s)) for s in ("XAUUSD", "USTEC", "US500", "DE40", "USDJPY")}
    r_c2_cb = run_bt("Cand2 H4 XAUUSD (16yr CB 2010-26)", "h4_regime_tsmom", "XAUUSD", "H4", df_to_bars(cb_h4, 25))
    r_c2_ex = run_bt("Cand2 H4 XAUUSD (Exness 5yr)", "h4_regime_tsmom", "XAUUSD", "H4", ex_h4["XAUUSD"])
    for s in ("USTEC", "US500", "DE40", "USDJPY"):
        run_bt(f"Cand2 H4 {s:<6} (Exness 5yr)", "h4_regime_tsmom", s, "H4", ex_h4[s])

    print("\n=== PART 3: CANDIDATE 3 (h4_ou_regime_dip) — EXNESS 5YR ===")
    r_c3_sp = run_bt("Cand3 H4 US500  (Exness 5yr)", "h4_ou_regime_dip", "US500", "H4", ex_h4["US500"])
    r_c3_nq = run_bt("Cand3 H4 USTEC  (Exness 5yr)", "h4_ou_regime_dip", "USTEC", "H4", ex_h4["USTEC"])
    run_bt("Cand3 H4 DE40   (Exness 5yr)", "h4_ou_regime_dip", "DE40", "H4", ex_h4["DE40"])
    run_bt("Cand3 H4 XAUUSD (Exness 5yr)", "h4_ou_regime_dip", "XAUUSD", "H4", ex_h4["XAUUSD"])

    print("\n=== PART 4: PORTFOLIO SYNERGY CHECK (EXNESS 5YR LIVE CORE VS +CANDIDATES) ===")
    ex_h1_xau = df_to_bars(load_asset("XAUUSD", "H1", manifest), norm_spread("XAUUSD"))
    ex_h1_nq = df_to_bars(load_asset("USTEC", "H1", manifest), norm_spread("USTEC"))
    live_streams = {
        "d1_macro_xau": trades_to_daily_series(run_bt("LIVE d1_macro_breakout XAU", "d1_macro_breakout", "XAUUSD", "D1", ex_d1["XAUUSD"])["all_trades"]),
        "h4_don_xau": trades_to_daily_series(run_bt("LIVE h4_donchian_bidir XAU", "h4_donchian_bidir_adx", "XAUUSD", "H4", ex_h4["XAUUSD"])["all_trades"]),
        "h1_don_xau": trades_to_daily_series(run_bt("LIVE h1_donchian_adx   XAU", "h1_donchian_adx_daytrade", "XAUUSD", "H1", ex_h1_xau)["all_trades"]),
        "h1_st_nq": trades_to_daily_series(run_bt("LIVE h1_supertrend_adx NQ ", "h1_supertrend_adx_daytrade", "USTEC", "H1", ex_h1_nq)["all_trades"]),
        "d1_ibs_sp": trades_to_daily_series(run_bt("LIVE d1_ibs_rsi2_combo SP ", "d1_ibs_rsi2_combo", "US500", "D1", ex_d1["US500"])["all_trades"]),
    }
    base_df = pd.DataFrame(live_streams).fillna(0.0)
    base_port = base_df.sum(axis=1)
    pm_base = portfolio_metrics(base_port)
    print(f"\n  BASELINE LIVE CORE (5 streams): Ret={pm_base['ret_pct']:+5.1f}% | Sharpe={pm_base['sharpe']:4.2f} | MaxDD={pm_base['dd_pct']:4.1f}% | Calmar={pm_base['calmar']:4.2f}")

    for cname, res_obj in [
        ("+ Cand1 d1_regime_tsmom_ou (XAU)", r_c1_ex),
        ("+ Cand2 h4_regime_tsmom    (XAU)", r_c2_ex),
        ("+ Cand3 h4_ou_regime_dip (US500)", r_c3_sp),
    ]:
        s_new = trades_to_daily_series(res_obj["all_trades"])
        comb = pd.concat([base_port.rename("base"), s_new.rename("cand")], axis=1).fillna(0.0)
        corr = float(comb["base"].corr(comb["cand"])) if comb["cand"].std() > 0 else 0.0
        pm = portfolio_metrics(comb["base"] + comb["cand"])
        print(f"  {cname:<34} | Ret={pm['ret_pct']:+5.1f}% | Sharpe={pm['sharpe']:4.2f} | MaxDD={pm['dd_pct']:4.1f}% | Calmar={pm['calmar']:4.2f} | Corr={corr:+.2f}")


if __name__ == "__main__":
    main()
