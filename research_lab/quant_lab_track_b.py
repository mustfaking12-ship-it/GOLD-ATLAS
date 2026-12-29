"""HTE Quant Research Lab — Track B: Q3 (GARCH Volatility), Q5 (Regime Router), Q6 (LightGBM Purged Walk-Forward).

Strict zero-leakage protocol on real Exness H1 / H4 / D1 data:
- GARCH(1,1) MLE and Regime GMM parameters fitted strictly on IS (first 65%) ONLY.
- LightGBM trained via Purged Expanding Walk-Forward (embargo gap = horizon H) with Platt probability calibration.
- All trades executed at next-bar open with real Exness spreads + 1.5x cost stress.
- Cumulative multiple-testing DSR + CSCV PBO logged to JSON.
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_lab_phase1 import (
    ASSETS,
    DATA_DIR,
    TF_BARS_PER_YEAR,
    deflated_sharpe_ratio,
    evaluate_weights,
    load_asset,
)
from quant_lab_track_a import (
    compute_cscv_pbo,
    strategy_q1_multi_tsmom,
    strategy_q2_regime_ou_mr,
    walk_forward_sharpes,
)

OUT_LOG = Path(r"C:\Projects\GOLD ATLAS\TradingBot\data\research\quant_lab_track_b_log.json")


# ---------------------------------------------------------------------------
# Q3: Causal GARCH(1,1) Volatility Forecasting (fitted on IS only!)
# ---------------------------------------------------------------------------
def fit_garch11_is(returns_is: np.ndarray) -> Tuple[float, float, float]:
    """Fit GARCH(1,1) via quasi-MLE strictly on IS returns (scaled x100 for numerical stability)."""
    r = returns_is[np.isfinite(returns_is)] * 100.0
    var0 = max(float(np.var(r)), 1e-6)

    def nll(params: np.ndarray) -> float:
        omega, alpha, beta = params
        if omega <= 1e-8 or alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 0.995:
            return 1e12
        sig2 = np.empty(len(r), dtype=float)
        sig2[0] = var0
        for i in range(1, len(r)):
            sig2[i] = omega + alpha * (r[i - 1] ** 2) + beta * sig2[i - 1]
        sig2 = np.maximum(sig2, 1e-8)
        return 0.5 * float(np.sum(np.log(sig2) + (r ** 2) / sig2))

    res = minimize(
        nll,
        x0=np.array([0.05 * var0, 0.08, 0.87]),
        method="Nelder-Mead",
        options={"maxiter": 300},
    )
    omega, alpha, beta = res.x
    if omega <= 1e-8 or alpha < 0 or beta < 0 or (alpha + beta) >= 0.995:
        return 0.05 * var0, 0.08, 0.88
    return float(omega), float(alpha), float(beta)


def forecast_garch_sigma(returns: np.ndarray, split_idx: int) -> np.ndarray:
    """Strictly causal 1-step-ahead GARCH(1,1) volatility series (params from IS only)."""
    omega, alpha, beta = fit_garch11_is(returns[:split_idx])
    r = np.nan_to_num(returns, nan=0.0) * 100.0
    var0 = max(float(np.var(r[:split_idx])), 1e-6)
    sig2 = np.empty(len(r), dtype=float)
    sig2[0] = var0
    for i in range(1, len(r)):
        sig2[i] = omega + alpha * (r[i - 1] ** 2) + beta * sig2[i - 1]
    return np.sqrt(np.maximum(sig2, 1e-10)) / 100.0


def strategy_q3_garch_tsmom(df: pd.DataFrame, lookbacks: Tuple[int, int, int]) -> np.ndarray:
    """Q3A: Multi-Horizon TSMOM scaled by causal GARCH(1,1) vol + panic-vol throttle."""
    close = df["close"].to_numpy(dtype=float)
    log_p = np.log(np.maximum(close, 1e-12))
    ret1 = np.diff(log_p, prepend=log_p[0])
    split = int(len(close) * 0.65)
    garch_vol = forecast_garch_sigma(ret1, split)
    med_vol = float(np.nanmedian(garch_vol[:split]))  # strictly from IS!
    vol_ratio = garch_vol / np.maximum(pd.Series(garch_vol).rolling(100, min_periods=30).median().to_numpy(), 1e-12)

    blend = np.zeros(len(close), dtype=float)
    for lb in lookbacks:
        mom = np.zeros(len(close), dtype=float)
        mom[lb:] = log_p[lb:] - log_p[:-lb]
        denom = garch_vol * math.sqrt(lb)
        z = np.where(denom > 1e-12, mom / denom, 0.0)
        blend += np.tanh(z) / len(lookbacks)

    # Throttle exposure during extreme GARCH panic spikes (>2.2x normal vol)
    throttle = np.where(vol_ratio > 2.2, 0.35, np.where(vol_ratio < 0.75, 1.15, 1.0))
    raw_w = np.clip(blend * (med_vol / np.maximum(garch_vol, 1e-12)) * throttle, -1.5, 1.5)
    raw_w = np.nan_to_num(raw_w, nan=0.0)

    w = np.zeros_like(raw_w)
    cur = 0.0
    for i in range(max(max(lookbacks), 50), len(raw_w)):
        if abs(raw_w[i] - cur) >= 0.15:
            cur = raw_w[i]
        w[i] = cur
    return w


def strategy_q3_vol_squeeze(df: pd.DataFrame, lookback: int = 20) -> np.ndarray:
    """Q3B: GARCH Vol Compression -> Expansion Breakout (discrete +1/-1/0)."""
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    log_p = np.log(np.maximum(close, 1e-12))
    ret1 = np.diff(log_p, prepend=log_p[0])
    split = int(len(close) * 0.65)
    garch_vol = forecast_garch_sigma(ret1, split)
    vol_pct = pd.Series(garch_vol).rolling(100, min_periods=50).rank(pct=True).to_numpy()
    was_compressed = pd.Series(vol_pct < 0.30).rolling(5).max().to_numpy() > 0.5
    hh = pd.Series(high).shift(1).rolling(lookback).max().to_numpy()
    ll = pd.Series(low).shift(1).rolling(lookback).min().to_numpy()
    mid = 0.5 * (hh + ll)

    w = np.zeros(len(close), dtype=float)
    pos = 0.0
    for i in range(105, len(close)):
        if pos == 0.0:
            if was_compressed[i] and vol_pct[i] >= 0.30:
                if close[i] > hh[i]:
                    pos = 1.0
                elif close[i] < ll[i]:
                    pos = -1.0
        elif pos > 0.0 and close[i] < mid[i]:
            pos = 0.0
        elif pos < 0.0 and close[i] > mid[i]:
            pos = 0.0
        w[i] = pos
    return w


# ---------------------------------------------------------------------------
# Q5: Market Regime Detection (Causal 2-State GMM + Efficiency Ratio Router)
# ---------------------------------------------------------------------------
def strategy_q5_regime_router(
    df: pd.DataFrame,
    sym: str,
    tf: str,
    lbs: Tuple[int, int, int],
    mr_win: int,
) -> np.ndarray:
    """Q5: Fit 2-state GMM on IS (Efficiency Ratio + Realized Vol) -> route between Q1 TSMOM & Q2 OU MR."""
    close = df["close"].to_numpy(dtype=float)
    log_p = np.log(np.maximum(close, 1e-12))
    ret1 = np.diff(log_p, prepend=log_p[0])
    n = len(close)
    split = int(n * 0.65)

    # Kaufman Efficiency Ratio (trend purity in [0, 1]) + vol ratio
    er_win = 20
    net_move = np.abs(pd.Series(log_p).diff(er_win).to_numpy())
    sum_move = pd.Series(np.abs(ret1)).rolling(er_win).sum().to_numpy()
    er = np.where(sum_move > 1e-12, net_move / sum_move, 0.0)
    vol20 = pd.Series(ret1).rolling(20).std().to_numpy()
    vol100 = pd.Series(ret1).rolling(100).std().to_numpy()
    vrat = np.where(vol100 > 1e-12, vol20 / vol100, 1.0)

    X = np.column_stack([np.nan_to_num(er, nan=0.0), np.nan_to_num(vrat, nan=1.0)])
    # Fit 2-state GMM strictly on IS (bars 100..split)
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=42, n_init=3)
    gmm.fit(X[100:split])
    # Identify which component has higher mean Efficiency Ratio (= Trending state)
    trend_state = int(np.argmax(gmm.means_[:, 0]))
    p_trend = gmm.predict_proba(X)[:, trend_state]

    w_mom = strategy_q1_multi_tsmom(df, lbs)
    lo = sym in ("US500", "USTEC", "DE40", "XAUUSD", "XAGUSD")
    w_mr = strategy_q2_regime_ou_mr(df, win=mr_win, long_only_trend=lo)

    # Smooth regime probability blend
    raw_w = p_trend * w_mom + (1.0 - p_trend) * w_mr
    w = np.zeros(n, dtype=float)
    cur = 0.0
    for i in range(100, n):
        if abs(raw_w[i] - cur) >= 0.15:
            cur = raw_w[i]
        w[i] = cur
    return w


# ---------------------------------------------------------------------------
# Q6: LightGBM Alpha Discovery (Purged Expanding Walk-Forward + Calibration)
# ---------------------------------------------------------------------------
def build_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    log_p = np.log(np.maximum(close, 1e-12))
    r1 = log_p.diff()
    vol10 = r1.rolling(10).std()
    vol40 = r1.rolling(40).std()
    park = np.sqrt((np.log(np.maximum(high / np.maximum(low, 1e-12), 1e-12)) ** 2) / (4.0 * math.log(2.0))).rolling(14).mean()

    feats = pd.DataFrame(index=df.index)
    for k in (1, 3, 6, 12, 24, 48):
        feats[f"zret_{k}"] = log_p.diff(k) / (vol40 * math.sqrt(k) + 1e-12)
    feats["vol_ratio"] = vol10 / (vol40 + 1e-12)
    feats["park_ratio"] = park / (vol40 + 1e-12)
    feats["zscore_30"] = (log_p - log_p.rolling(30).mean()) / (log_p.rolling(30).std() + 1e-12)
    feats["ema_dist_100"] = (log_p - log_p.ewm(span=100, adjust=False).mean()) / (vol40 * 10.0 + 1e-12)
    # RSI 14
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    feats["rsi14"] = 100.0 - 100.0 / (1.0 + up / (dn + 1e-12))
    # Efficiency ratio 20
    feats["er20"] = log_p.diff(20).abs() / (r1.abs().rolling(20).sum() + 1e-12)
    # Rolling AR(1) slope 40
    ylag = log_p.shift(1)
    feats["ar1_beta"] = r1.rolling(40).cov(ylag) / (ylag.rolling(40).var() + 1e-18)
    # Hour / Day cyclic context (strictly known at bar close)
    feats["dow"] = df["time_utc"].dt.dayofweek.astype(float)
    return feats


def strategy_q6_lgbm_wf(df: pd.DataFrame, tf: str) -> Tuple[np.ndarray, dict]:
    """Purged Walk-Forward LightGBM with Platt calibration (zero leakage!)."""
    horizon = {"H1": 12, "H4": 6, "D1": 5}[tf]
    feats = build_ml_features(df)
    op = df["open"].to_numpy(dtype=float)
    n = len(df)
    # Forward executable open-to-open return from open[t+1] to open[t+1+horizon]
    fwd_ret = np.full(n, np.nan, dtype=float)
    fwd_ret[: n - horizon - 1] = (op[horizon + 1 :] - op[1 : n - horizon]) / np.maximum(op[1 : n - horizon], 1e-12)
    y_bin = (fwd_ret > 0.0).astype(int)

    X_all = feats.to_numpy(dtype=float)
    valid_feat = np.all(np.isfinite(X_all), axis=1)

    # Expanding Walk-Forward: retrain 5 times across timeline (including strictly out-of-sample blocks)
    # First 35% is initial warm-up training; predictions start at bar 35% (so IS=35%..65%, Frozen OOS=65%..100%)
    start_pred = int(n * 0.35)
    step = max(80, int((n - start_pred) / 6))
    probs = np.full(n, 0.5, dtype=float)
    embargo = horizon + 2

    t0 = start_pred
    brier_scores = []
    while t0 < n:
        t1 = min(n, t0 + step)
        # Strictly purged training set: only bars <= t0 - embargo (so their forward label ended BEFORE t0!)
        tr_end = t0 - embargo
        if tr_end < 150:
            t0 = t1
            continue
        # Split training into 80% core fit + 20% calibration slice (with embargo between them)
        cal_start = int(tr_end * 0.80)
        core_end = cal_start - embargo
        m_core = valid_feat[:core_end] & np.isfinite(fwd_ret[:core_end])
        m_cal = valid_feat[cal_start:tr_end] & np.isfinite(fwd_ret[cal_start:tr_end])
        if np.sum(m_core) < 100 or np.sum(m_cal) < 30:
            t0 = t1
            continue

        X_core, y_core = X_all[:core_end][m_core], y_bin[:core_end][m_core]
        X_cal, y_cal = X_all[cal_start:tr_end][m_cal], y_bin[cal_start:tr_end][m_cal]

        model = lgb.LGBMClassifier(
            n_estimators=120,
            learning_rate=0.04,
            max_depth=3,
            num_leaves=7,
            min_child_samples=max(25, len(X_core) // 30),
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=5.0,
            random_state=42,
            verbose=-1,
            n_jobs=2,
        )
        model.fit(X_core, y_core)

        # Platt sigmoid calibration on held-out calibration slice
        raw_cal = model.predict_proba(X_cal)[:, 1].reshape(-1, 1)
        if len(np.unique(y_cal)) == 2:
            cal = LogisticRegression(C=1.0)
            cal.fit(raw_cal, y_cal)
            p_pred = cal.predict_proba(model.predict_proba(X_all[t0:t1])[:, 1].reshape(-1, 1))[:, 1]
        else:
            p_pred = model.predict_proba(X_all[t0:t1])[:, 1]

        probs[t0:t1] = p_pred
        # Track Brier score on this forward fold
        m_ev = np.isfinite(fwd_ret[t0:t1])
        if np.sum(m_ev) > 10:
            brier_scores.append(float(np.mean((p_pred[m_ev] - y_bin[t0:t1][m_ev]) ** 2)))
        t0 = t1

    # Convert calibrated probability into position weight with conviction threshold (0.55 / 0.45) and hysteresis
    w = np.zeros(n, dtype=float)
    pos = 0.0
    for i in range(start_pred, n):
        p = probs[i]
        if p >= 0.55:
            pos = 1.0
        elif p <= 0.45:
            pos = -1.0
        elif 0.48 <= p <= 0.52:
            pos = 0.0
        w[i] = pos

    meta = {"brier": round(float(np.mean(brier_scores)), 4) if brier_scores else 0.25}
    return w, meta


def main() -> None:
    with open(DATA_DIR / "exness_manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)

    data: Dict[Tuple[str, str], pd.DataFrame] = {}
    for sym in ASSETS:
        for tf in ["H1", "H4", "D1"]:
            data[(sym, tf)] = load_asset(sym, tf, manifest)

    trials: List[dict] = []
    q6_ret_streams: List[np.ndarray] = []

    tf_lbs = {"H1": (24, 72, 168), "H4": (12, 30, 60), "D1": (10, 20, 60)}
    tf_mr = {"H1": 60, "H4": 40, "D1": 30}

    # --- Q3A: GARCH(1,1) Volatility-Scaled TSMOM & Q3B: GARCH Vol Squeeze ---
    for tf in ["H4", "D1"]:
        for sym in ASSETS:
            df = data[(sym, tf)]
            for fam, w in [
                ("Q3A_GARCH_TSMOM", strategy_q3_garch_tsmom(df, tf_lbs[tf])),
                ("Q3B_VOL_SQUEEZE", strategy_q3_vol_squeeze(df, lookback=20)),
            ]:
                r1 = evaluate_weights(df, w, tf, cost_mult=1.0)
                r15 = evaluate_weights(df, w, tf, cost_mult=1.5)
                wf = walk_forward_sharpes(r1["full_ret"], tf, n_folds=4)
                trials.append({
                    "family": fam, "tf": tf, "asset": sym,
                    "is": r1["is"], "oos": r1["oos"], "oos_15x_sr": r15["oos"]["sharpe"],
                    "full": r1["full"], "wf4": wf, "wf_pos": sum(1 for x in wf if x > 0),
                    "_oos_ret": r1["oos_ret"],
                })

    # --- Q5: 2-State GMM Regime Router (Momentum vs OU Mean Reversion) ---
    for tf in ["H4", "D1"]:
        for sym in ASSETS:
            df = data[(sym, tf)]
            w = strategy_q5_regime_router(df, sym, tf, tf_lbs[tf], tf_mr[tf])
            r1 = evaluate_weights(df, w, tf, cost_mult=1.0)
            r15 = evaluate_weights(df, w, tf, cost_mult=1.5)
            wf = walk_forward_sharpes(r1["full_ret"], tf, n_folds=4)
            trials.append({
                "family": "Q5_GMM_ROUTER", "tf": tf, "asset": sym,
                "is": r1["is"], "oos": r1["oos"], "oos_15x_sr": r15["oos"]["sharpe"],
                "full": r1["full"], "wf4": wf, "wf_pos": sum(1 for x in wf if x > 0),
                "_oos_ret": r1["oos_ret"],
            })

    # --- Q6: LightGBM Purged Expanding Walk-Forward + Calibration (H4 & D1 across all 8 assets, plus H1 on top 4 liquid) ---
    q6_jobs = [(tf, sym) for tf in ("H4", "D1") for sym in ASSETS] + [("H1", s) for s in ("XAUUSD", "USTEC", "USDJPY", "EURUSD")]
    for tf, sym in q6_jobs:
        df = data[(sym, tf)]
        w, meta = strategy_q6_lgbm_wf(df, tf)
        r1 = evaluate_weights(df, w, tf, cost_mult=1.0)
        r15 = evaluate_weights(df, w, tf, cost_mult=1.5)
        # Note: LightGBM predictions start at bar 35%, so evaluate IS strictly on [35%..65%]!
        n = len(df)
        s0, s1 = int(n * 0.35), int(n * 0.65)
        is_slice = r1["full_ret"][s0:s1]
        sd = float(np.std(is_slice, ddof=1))
        is_sr = round((float(np.mean(is_slice)) / sd) * math.sqrt(TF_BARS_PER_YEAR[tf]), 3) if sd > 1e-12 else 0.0
        r1["is"]["sharpe"] = is_sr
        wf = walk_forward_sharpes(r1["full_ret"][s0:], tf, n_folds=3)
        if tf == "H4":
            q6_ret_streams.append(r1["full_ret"][s0:])
        trials.append({
            "family": "Q6_LGBM_WF", "tf": tf, "asset": sym,
            "brier": meta["brier"],
            "is": r1["is"], "oos": r1["oos"], "oos_15x_sr": r15["oos"]["sharpe"],
            "full": r1["full"], "wf4": wf, "wf_pos": sum(1 for x in wf if x > 0),
            "_oos_ret": r1["oos_ret"],
        })

    # Cumulative trials across Phase 1 (81) + Track A (67) + Track B
    n_cum = 148 + len(trials)
    for t in trials:
        t["oos_dsr"] = round(deflated_sharpe_ratio(t["_oos_ret"], n_trials=n_cum), 3)
        del t["_oos_ret"]

    # CSCV PBO for Q6 LightGBM on H4
    min_len = min(len(a) for a in q6_ret_streams)
    pbo_q6_h4 = compute_cscv_pbo(np.column_stack([a[-min_len:] for a in q6_ret_streams]), n_blocks=8)

    OUT_LOG.write_text(json.dumps({"cumulative_trials": n_cum, "pbo_q6_h4": pbo_q6_h4, "trials": trials}, indent=2), encoding="utf-8")

    print(f"=== TRACK B SUMMARY | Cumulative Trials={n_cum} | CSCV PBO(Q6 LightGBM H4)={pbo_q6_h4:.3f} ===")
    for fam in ["Q3A_GARCH_TSMOM", "Q3B_VOL_SQUEEZE", "Q5_GMM_ROUTER", "Q6_LGBM_WF"]:
        sub = [t for t in trials if t["family"] == fam]
        sub.sort(key=lambda x: (x["oos"]["sharpe"] if x["is"]["sharpe"] > 0.2 else -9.0, x["full"]["sharpe"]), reverse=True)
        print(f"\n--- {fam} (Top 6 of {len(sub)}) ---")
        for r in sub[:6]:
            extra = f" Brier={r['brier']:.4f}" if "brier" in r else ""
            flag = "PASS" if (r["is"]["sharpe"] >= 0.45 and r["oos"]["sharpe"] >= 0.65 and r["oos_15x_sr"] >= 0.55 and r["oos_dsr"] >= 0.70) else "    "
            print(
                f"  {flag} {r['tf']:<2} {r['asset']:<8} | "
                f"IS={r['is']['sharpe']:+5.2f} OOS={r['oos']['sharpe']:+5.2f} 1.5x={r['oos_15x_sr']:+5.2f} DD={r['oos']['dd']:4.1f}% | "
                f"WF={r['wf4']} | DSR={r['oos_dsr']:4.2f}{extra}"
            )


if __name__ == "__main__":
    main()
