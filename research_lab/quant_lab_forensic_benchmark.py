"""HTE Quant Research Lab — Forensic Audit & Production Benchmark Comparison.

Ruthlessly checks Track A & Track B survivors for:
1. Buy-and-Hold disguise (especially Q6 LightGBM on US indices & Q5 on Gold bull market).
2. Strictly causal Expanding-Window GMM (zero IS overlap) on 15-year cross-broker XAUUSD data.
3. Component attribution of Q5_GMM_ROUTER (Momentum leg vs OU leg vs Regime Gating).
4. Head-to-head comparison against existing production HTE strategies via official Backtester.run (read-only).
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore")

ROOT = Path(r"C:\Projects\GOLD ATLAS\TradingBot")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research_lab"))

from quant_lab_phase1 import DATA_DIR, TF_BARS_PER_YEAR, evaluate_weights, load_asset
from quant_lab_track_a import strategy_q1_multi_tsmom, strategy_q1_discrete_mt5, strategy_q2_regime_ou_mr, walk_forward_sharpes
from quant_lab_track_b import strategy_q5_regime_router, strategy_q6_lgbm_wf

from backend.backtester import Backtester
from backend.database import Database
from backend.models import BacktestRequest, BarData, DecisionAction, PositionInfo, SignalDecision, TickData
from backend.mt5_bridge import MockMT5Bridge
from backend.strategies.base import BaseStrategy, price_digits_for, trail_step_for
from backend.strategies.registry import StrategyRegistry


def load_cross_broker_csv(path: Path, spread_px: float = 0.25) -> pd.DataFrame:
    df = pd.read_csv(path)
    tcol = "time_utc" if "time_utc" in df.columns else ("time" if "time" in df.columns else df.columns[0])
    df["time_utc"] = pd.to_datetime(df[tcol], utc=True)
    df = df.sort_values("time_utc").reset_index(drop=True)
    if "spread" in df.columns and df["spread"].median() > 0:
        # MetaQuotes 2-digit XAUUSD point=0.01
        pt = 0.001 if df["spread"].median() > 80 else 0.01
        df["spread_px"] = df["spread"].astype(float) * pt
    else:
        df["spread_px"] = spread_px
    return df


def causal_expanding_q5_weights(df: pd.DataFrame, sym: str, lbs: Tuple[int, int, int], mr_win: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """100% strictly causal expanding-window GMM (never peeks even at IS future)."""
    close = df["close"].to_numpy(dtype=float)
    log_p = np.log(np.maximum(close, 1e-12))
    ret1 = np.diff(log_p, prepend=log_p[0])
    n = len(close)

    er_win = 20
    net_move = np.abs(pd.Series(log_p).diff(er_win).to_numpy())
    sum_move = pd.Series(np.abs(ret1)).rolling(er_win).sum().to_numpy()
    er = np.where(sum_move > 1e-12, net_move / sum_move, 0.0)
    vol20 = pd.Series(ret1).rolling(20).std().to_numpy()
    vol100 = pd.Series(ret1).rolling(100).std().to_numpy()
    vrat = np.where(vol100 > 1e-12, vol20 / vol100, 1.0)
    X = np.column_stack([np.nan_to_num(er, nan=0.0), np.nan_to_num(vrat, nan=1.0)])

    p_trend = np.full(n, 0.5, dtype=float)
    refit_step = 125
    start_fit = 250
    t = start_fit
    while t < n:
        t_next = min(n, t + refit_step)
        gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=42, n_init=3)
        gmm.fit(X[100:t])
        trend_state = int(np.argmax(gmm.means_[:, 0]))
        p_trend[t:t_next] = gmm.predict_proba(X[t:t_next])[:, trend_state]
        t = t_next

    w_mom = strategy_q1_multi_tsmom(df, lbs)
    lo = sym in ("US500", "USTEC", "DE40", "XAUUSD", "XAGUSD")
    w_mr = strategy_q2_regime_ou_mr(df, win=mr_win, long_only_trend=lo)

    raw_w = p_trend * w_mom + (1.0 - p_trend) * w_mr
    w = np.zeros(n, dtype=float)
    cur = 0.0
    for i in range(start_fit, n):
        if abs(raw_w[i] - cur) >= 0.15:
            cur = raw_w[i]
        w[i] = cur
    return w, p_trend, w_mom


def exposure_audit(name: str, df: pd.DataFrame, w: np.ndarray, tf: str) -> None:
    res = evaluate_weights(df, w, tf, cost_mult=1.0)
    bh = evaluate_weights(df, np.ones(len(df), dtype=float), tf, cost_mult=1.0)
    split = int(len(df) * 0.65)
    wo = w[split:]
    pct_l = float(np.mean(wo > 0.05)) * 100.0
    pct_s = float(np.mean(wo < -0.05)) * 100.0
    pct_f = 100.0 - pct_l - pct_s
    avg_abs = float(np.mean(np.abs(wo)))
    # Alpha = regression of OOS strategy return on OOS Buy-and-Hold return
    ro = res["oos_ret"]
    rbh = bh["oos_ret"]
    beta = float(np.cov(ro, rbh)[0, 1] / max(np.var(rbh), 1e-18))
    alpha_ann = (float(np.mean(ro)) - beta * float(np.mean(rbh))) * TF_BARS_PER_YEAR[tf] * 100.0
    print(
        f"  {name:<26} | OOS SR={res['oos']['sharpe']:+5.2f} (B&H={bh['oos']['sharpe']:+5.2f}) "
        f"DD={res['oos']['dd']:4.1f}% (B&H={bh['oos']['dd']:4.1f}%) | "
        f"L/S/F={pct_l:4.1f}/{pct_s:4.1f}/{pct_f:4.1f}% | Beta={beta:+.2f} Alpha={alpha_ann:+5.1f}%/yr"
    )


class ProtoRegimeTSMOMStrategy(BaseStrategy):
    """Prototype MT5-executable Discrete Regime-Filtered Multi-Horizon TSMOM + Chandelier ATR Trail."""

    strategy_id = "proto_regime_tsmom"
    name = "Prototype Regime-Filtered TSMOM"
    name_ar = "زخم السلاسل الزمنية المفلتر بالنظام"
    description_ar = "Multi-horizon vol-normalized momentum gated by Kaufman Efficiency Ratio + ATR trail."
    timeframe = "D1"
    magic = 202699
    default_params = {
        "lbs": [10, 20, 60],
        "vol_win": 40,
        "er_win": 20,
        "min_er": 0.22,
        "entry_thresh": 0.30,
        "atr_sl_mult": 2.2,
        "trail_atr_mult": 2.5,
    }

    @staticmethod
    def _atr14(bars: List[BarData]) -> float:
        if len(bars) < 16:
            return 0.0
        trs = []
        for i in range(1, len(bars)):
            h, l, pc = bars[i].high, bars[i].low, bars[i - 1].close
            trs.append(max(h - l, abs(h - pc), abs(l - pc)))
        # Wilder/EMA ATR-14
        alpha = 2.0 / 15.0
        val = trs[0]
        for v in trs[1:]:
            val = alpha * v + (1.0 - alpha) * val
        return float(val)

    def compute_strategy_sl(self, bars: List[BarData], open_position: PositionInfo) -> float | None:
        if len(bars) < 30:
            return None
        atr = self._atr14(bars)
        if atr <= 0:
            return None
        p = self.params
        digits = price_digits_for(bars[-1].close)
        if open_position.direction.upper() == "BUY":
            hh = max(b.high for b in bars[-10:])
            return round(hh - p["trail_atr_mult"] * atr, digits)
        ll = min(b.low for b in bars[-10:])
        return round(ll + p["trail_atr_mult"] * atr, digits)

    def evaluate(
        self,
        bars: List[BarData],
        current_tick: TickData,
        open_position: PositionInfo | None = None,
        higher_tf_bars: List[BarData] | None = None,
    ) -> SignalDecision:
        p = self.params
        if len(bars) < 80:
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="Warmup")
        closes = np.array([b.close for b in bars], dtype=float)
        log_p = np.log(np.maximum(closes, 1e-12))
        r1 = np.diff(log_p)
        vol = float(np.std(r1[-p["vol_win"]:], ddof=1))
        if vol <= 1e-12:
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="Zero vol")

        blend = 0.0
        for lb in p["lbs"]:
            z = (log_p[-1] - log_p[-1 - lb]) / (vol * math.sqrt(lb))
            blend += math.tanh(z) / len(p["lbs"])

        er_w = p["er_win"]
        net = abs(log_p[-1] - log_p[-1 - er_w])
        tot = float(np.sum(np.abs(r1[-er_w:])))
        er = net / tot if tot > 1e-12 else 0.0

        atr = self._atr14(bars)
        if atr <= 0:
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="No ATR")
        digits = price_digits_for(current_tick.mid)

        if open_position is not None:
            direction = open_position.direction.upper()
            if direction == "BUY" and blend <= -0.10:
                return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.EXIT, reason=f"Momentum flipped ({blend:+.2f})")
            if direction == "SELL" and blend >= 0.10:
                return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.EXIT, reason=f"Momentum flipped ({blend:+.2f})")
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="Ride trend")

        if er < p["min_er"]:
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason=f"Choppy regime ER={er:.2f}")
        if blend >= p["entry_thresh"]:
            sl = round(current_tick.ask - p["atr_sl_mult"] * atr, digits)
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ENTER_LONG, direction="BUY", stop_loss=sl, reason=f"TSMOM={blend:+.2f} ER={er:.2f}", metadata={"atr": atr})
        if blend <= -p["entry_thresh"]:
            sl = round(current_tick.bid + p["atr_sl_mult"] * atr, digits)
            return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ENTER_SHORT, direction="SELL", stop_loss=sl, reason=f"TSMOM={blend:+.2f} ER={er:.2f}", metadata={"atr": atr})
        return SignalDecision(strategy_id=self.strategy_id, action=DecisionAction.ABSTAIN, reason="Neutral")


def df_to_bars(df: pd.DataFrame) -> List[BarData]:
    return [
        BarData(
            time_utc=r.time_utc.isoformat(),
            open=float(r.open),
            high=float(r.high),
            low=float(r.low),
            close=float(r.close),
            tick_volume=int(getattr(r, "tick_volume", 100) or 100),
            spread=25,  # $0.25 realistic Exness XAUUSD spread at MockMT5Bridge point=0.01
        )
        for r in df.itertuples(index=False)
    ]


def main() -> None:
    with open(DATA_DIR / "exness_manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)

    print("=== CHECK 1: BUY-AND-HOLD & ALPHA AUDIT (EXNESS FROZEN OOS 2025-2026) ===")
    df_xau_d1 = load_asset("XAUUSD", "D1", manifest)
    df_xau_h4 = load_asset("XAUUSD", "H4", manifest)
    df_xau_h1 = load_asset("XAUUSD", "H1", manifest)
    df_sp_h4 = load_asset("US500", "H4", manifest)
    df_nq_h1 = load_asset("USTEC", "H1", manifest)

    w_q5_ex, p_tr_ex, w_mom_ex = causal_expanding_q5_weights(df_xau_d1, "XAUUSD", (10, 20, 60), 30)
    exposure_audit("Q5_EXPANDING D1 XAUUSD", df_xau_d1, w_q5_ex, "D1")
    exposure_audit("Q5_MOM_ONLY  D1 XAUUSD", df_xau_d1, p_tr_ex * w_mom_ex, "D1")
    exposure_audit("Q1_RAW_MOM   D1 XAUUSD", df_xau_d1, w_mom_ex, "D1")
    exposure_audit("Q1_MULTI_MT5 H4 XAUUSD", df_xau_h4, strategy_q1_discrete_mt5(df_xau_h4, (12, 30, 60)), "H4")
    exposure_audit("Q1_MULTI_CNT H1 XAUUSD", df_xau_h1, strategy_q1_multi_tsmom(df_xau_h1, (24, 72, 168)), "H1")
    exposure_audit("Q2_REG_OU_LO H4 US500", df_sp_h4, strategy_q2_regime_ou_mr(df_sp_h4, win=40, long_only_trend=True), "H4")
    w_q6_nq, _ = strategy_q6_lgbm_wf(df_nq_h1, "H1")
    w_q6_sp, _ = strategy_q6_lgbm_wf(df_sp_h4, "H4")
    exposure_audit("Q6_LGBM_WF   H1 USTEC", df_nq_h1, w_q6_nq, "H1")
    exposure_audit("Q6_LGBM_WF   H4 US500", df_sp_h4, w_q6_sp, "H4")

    print("\n=== CHECK 2: 11-15 YEAR CROSS-BROKER GOLD AUDIT (INCLUDES 2015-2018 CHOP & 2022 BEAR!) ===")
    cb_d1 = load_cross_broker_csv(ROOT / "data" / "research" / "XAUUSD_D1.csv")
    cb_h4 = load_cross_broker_csv(ROOT / "data" / "research" / "XAUUSD_H4.csv")
    print(f"  Cross-Broker D1: {len(cb_d1)} bars ({cb_d1['time_utc'].iloc[0].date()} -> {cb_d1['time_utc'].iloc[-1].date()})")
    print(f"  Cross-Broker H4: {len(cb_h4)} bars ({cb_h4['time_utc'].iloc[0].date()} -> {cb_h4['time_utc'].iloc[-1].date()})")

    w_q5_cb, p_tr_cb, w_mom_cb = causal_expanding_q5_weights(cb_d1, "XAUUSD", (10, 20, 60), 30)
    for label, df_c, w_c, tf in [
        ("CB_Q5_EXPANDING D1", cb_d1, w_q5_cb, "D1"),
        ("CB_Q5_MOM_GATED D1", cb_d1, p_tr_cb * w_mom_cb, "D1"),
        ("CB_Q1_MULTI_CNT D1", cb_d1, w_mom_cb, "D1"),
        ("CB_Q1_MULTI_MT5 D1", cb_d1, strategy_q1_discrete_mt5(cb_d1, (10, 20, 60)), "D1"),
        ("CB_Q1_MULTI_MT5 H4", cb_h4, strategy_q1_discrete_mt5(cb_h4, (12, 30, 60)), "H4"),
        ("CB_BUY_AND_HOLD D1", cb_d1, np.ones(len(cb_d1)), "D1"),
    ]:
        r = evaluate_weights(df_c, w_c, tf, cost_mult=1.0)
        wf = walk_forward_sharpes(r["full_ret"][250:], tf, n_folds=5)
        print(
            f"  {label:<20} | IS SR={r['is']['sharpe']:+5.2f} DD={r['is']['dd']:5.1f}% | "
            f"OOS SR={r['oos']['sharpe']:+5.2f} DD={r['oos']['dd']:5.1f}% | "
            f"FULL SR={r['full']['sharpe']:+5.2f} | WF5={wf} ({sum(x>0 for x in wf)}/5)"
        )

    print("\n=== CHECK 3: OFFICIAL PRODUCTION Backtester.run HEAD-TO-HEAD (TEMP DB ONLY, ZERO LIVE DB WRITES) ===")
    import tempfile
    tmp_db = Database(Path(tempfile.mkdtemp()) / "forensic_tmp.db")
    bridge = MockMT5Bridge(initial_balance=10000.0)
    reg = StrategyRegistry(tmp_db)
    # Monkey-patch instantiate_for_backtest for our prototype strategies (in-memory only!)
    orig_inst = reg.instantiate_for_backtest
    def _inst(sid: str, params=None):
        if sid == "proto_tsmom_d1":
            s = ProtoRegimeTSMOMStrategy(params=params)
            s.timeframe = "D1"
            return s
        if sid == "proto_tsmom_h4":
            s = ProtoRegimeTSMOMStrategy(params=params)
            s.timeframe = "H4"
            return s
        return orig_inst(sid, params)
    reg.instantiate_for_backtest = _inst  # type: ignore[method-assign]
    bt = Backtester(bridge, reg, tmp_db)

    def run_prod(label: str, sid: str, tf: str, bars: List[BarData], spread: float, params: dict | None = None):
        req = BacktestRequest(
            strategy_id=sid, symbol="XAUUSD", timeframe=tf, days_back=5000,
            initial_balance=10000.0, risk_per_trade_pct=1.0,
            commission_per_oz=0.0, slippage_per_oz=0.05,
            oos_split_pct=0.35, params=params or {},
        )
        res = bt.run(req, bars_override=bars)
        s = res["metrics"]
        is_s = s["in_sample"]
        oos_s = s["out_of_sample"]
        ci_flag = "CI>0" if not s["ci_includes_zero"] and s["ci_95_low_usd"] > 0 else "ci~0"
        print(
            f"  {label:<30} | FULL: {s['total_trades']:3d}tr WR={s['win_rate_pct']:4.1f}% PF={s['profit_factor']:4.2f} "
            f"Ret={s['return_pct']:+6.1f}% DD={s['max_drawdown_pct']:4.1f}% {ci_flag} | "
            f"IS PF={is_s['profit_factor']:4.2f} | OOS: {oos_s['total_trades']:3d}tr PF={oos_s['profit_factor']:4.2f} Ret={oos_s['return_pct']:+5.1f}% DD={oos_s['max_drawdown_pct']:4.1f}%"
        )

    ex_d1_bars = df_to_bars(df_xau_d1)
    ex_h4_bars = df_to_bars(df_xau_h4)
    cb_d1_bars = df_to_bars(cb_d1)
    cb_h4_bars = df_to_bars(cb_h4)

    run_prod("LIVE  d1_macro_breakout  (Ex5y)", "d1_macro_breakout", "D1", ex_d1_bars, 0.25)
    run_prod("NEW   proto_tsmom_D1     (Ex5y)", "proto_tsmom_d1", "D1", ex_d1_bars, 0.25, {"lbs": [10, 20, 60], "min_er": 0.20})
    run_prod("LIVE  d1_macro_breakout (CB15y)", "d1_macro_breakout", "D1", cb_d1_bars, 0.25)
    run_prod("NEW   proto_tsmom_D1    (CB15y)", "proto_tsmom_d1", "D1", cb_d1_bars, 0.25, {"lbs": [10, 20, 60], "min_er": 0.20})
    run_prod("LIVE  h4_donchian_bidir  (Ex5y)", "h4_donchian_bidir_adx", "H4", ex_h4_bars, 0.25)
    run_prod("NEW   proto_tsmom_H4     (Ex5y)", "proto_tsmom_h4", "H4", ex_h4_bars, 0.25, {"lbs": [12, 30, 60], "min_er": 0.20, "atr_sl_mult": 2.0, "trail_atr_mult": 2.5})
    run_prod("LIVE  h4_donchian_bidir (CB11y)", "h4_donchian_bidir_adx", "H4", cb_h4_bars, 0.25)
    run_prod("NEW   proto_tsmom_H4    (CB11y)", "proto_tsmom_h4", "H4", cb_h4_bars, 0.25, {"lbs": [12, 30, 60], "min_er": 0.20, "atr_sl_mult": 2.0, "trail_atr_mult": 2.5})


if __name__ == "__main__":
    main()
