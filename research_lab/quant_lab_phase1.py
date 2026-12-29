"""HTE Quant Research Lab — Phase 1 (Q1 TSMOM, Q2 OU Mean Reversion, Q4 StatArb Pairs).

Strict institutional validation on real Exness H1 / H4 / D1 data:
- Zero lookahead: signal at bar t close -> executed at bar t+1 open.
- Real per-bar Exness spreads (and 1.5x cost stress).
- Chronological 65% IS / 35% Frozen OOS split.
- Full experiment logging (no silent cherry-picking) + Deflated Sharpe Ratio (DSR).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

DATA_DIR = Path(r"C:\Projects\GOLD ATLAS\TradingBot\data\research\exness_intraday")
OUT_LOG = Path(r"C:\Projects\GOLD ATLAS\TradingBot\data\research\quant_lab_phase1_log.json")

ASSETS = ["XAUUSD", "XAGUSD", "US500", "USTEC", "DE40", "EURUSD", "USDJPY", "GBPUSD"]
TF_BARS_PER_YEAR = {"H1": 252 * 23, "H4": 252 * 6, "D1": 252}


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf_approx(p: float) -> float:
    """Acklam's rational approximation for inverse standard normal CDF."""
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)


def deflated_sharpe_ratio(returns: np.ndarray, n_trials: int, sr_var_trials: float = 0.25) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) probability in [0, 1]."""
    r = returns[np.isfinite(returns)]
    t = len(r)
    if t < 30:
        return 0.0
    std = float(np.std(r, ddof=1))
    if std <= 1e-12:
        return 0.0
    sr = float(np.mean(r)) / std  # per-bar Sharpe
    z = (r - np.mean(r)) / std
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))  # raw kurtosis (3 for normal)
    # Expected max per-bar Sharpe under null across n_trials
    gamma = 0.5772156649
    if n_trials <= 1:
        sr0 = 0.0
    else:
        e_max_z = (1.0 - gamma) * norm_ppf_approx(1.0 - 1.0 / n_trials) + gamma * norm_ppf_approx(1.0 - 1.0 / (n_trials * math.e))
        sr0 = math.sqrt(sr_var_trials / t) * e_max_z
    denom_sq = max(1e-9, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2))
    z_stat = (sr - sr0) * math.sqrt(t - 1.0) / math.sqrt(denom_sq)
    return float(norm_cdf(z_stat))


def load_asset(sym: str, tf: str, manifest: dict) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"{sym}_{tf}.csv")
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    df = df.sort_values("time_utc").reset_index(drop=True)
    point = float(manifest[sym]["point"])
    df["spread_px"] = df["spread"].astype(float) * point
    return df


def hurst_rs(log_prices: np.ndarray) -> float:
    """Estimate Hurst exponent via multi-lag variance scaling (log-std vs log-lag)."""
    lags = [2, 4, 8, 16, 32, 64]
    lags = [l for l in lags if l < len(log_prices) // 4]
    if len(lags) < 3:
        return float("nan")
    tau = [float(np.std(log_prices[l:] - log_prices[:-l])) for l in lags]
    tau = [max(v, 1e-12) for v in tau]
    slope = np.polyfit(np.log(lags), np.log(tau), 1)[0]
    return float(slope)


def ou_half_life(log_prices: np.ndarray) -> Tuple[float, float]:
    """Full-sample AR(1) / Ornstein-Uhlenbeck half-life and ADF-like t-stat."""
    y = log_prices
    dy = np.diff(y)
    ylag = y[:-1]
    X = np.column_stack([np.ones(len(ylag)), ylag])
    coef, _, _, _ = np.linalg.lstsq(X, dy, rcond=None)
    beta = float(coef[1])
    resid = dy - X @ coef
    s2 = float(np.sum(resid ** 2) / max(1, len(dy) - 2))
    cov = s2 * np.linalg.inv(X.T @ X)
    se_beta = math.sqrt(max(cov[1, 1], 1e-18))
    t_stat = beta / se_beta
    if beta >= -1e-9:
        return float("inf"), float(t_stat)
    hl = -math.log(2.0) / math.log(max(1e-9, 1.0 + beta))
    return float(hl), float(t_stat)


def evaluate_weights(
    df: pd.DataFrame,
    raw_weights: np.ndarray,
    tf: str,
    cost_mult: float = 1.0,
) -> dict:
    """Evaluate continuous/discrete position weights w[t] decided at close[t], applied to open[t+1]->open[t+2]."""
    op = df["open"].to_numpy(dtype=float)
    sp = df["spread_px"].to_numpy(dtype=float)
    n = len(op)
    # Position held during bar t+1 (from open[t+1] to open[t+2]) is w[t]
    w = np.zeros(n, dtype=float)
    w[1:] = raw_weights[:-1]
    # Forward open-to-open return for bar i is (op[i+1] - op[i]) / op[i]
    ret_oo = np.zeros(n, dtype=float)
    ret_oo[:-1] = (op[1:] - op[:-1]) / np.maximum(op[:-1], 1e-12)
    # Turnover at open[i] = |w[i] - w[i-1]|; half-spread per unit turnover
    dw = np.abs(np.diff(w, prepend=0.0))
    cost = 0.5 * cost_mult * (sp / np.maximum(op, 1e-12)) * dw
    net_ret = w * ret_oo - cost

    split = int(n * 0.65)
    bars_yr = TF_BARS_PER_YEAR[tf]

    def stats(r: np.ndarray, w_slice: np.ndarray) -> dict:
        r = r[np.isfinite(r)]
        if len(r) < 30:
            return {"sharpe": 0.0, "pf": 0.0, "dd": 0.0, "ann_ret": 0.0, "turnover_trades": 0}
        mean = float(np.mean(r))
        std = float(np.std(r, ddof=1))
        sharpe = (mean / std) * math.sqrt(bars_yr) if std > 1e-12 else 0.0
        pos = float(np.sum(r[r > 0]))
        neg = float(-np.sum(r[r < 0]))
        pf = pos / neg if neg > 1e-12 else (9.99 if pos > 0 else 0.0)
        eq = np.cumsum(r)
        peak = np.maximum.accumulate(eq)
        dd = float(np.max(peak - eq)) * 100.0
        ann_ret = mean * bars_yr * 100.0
        # Approximate sign-change/entry count
        entries = int(np.sum((np.abs(np.diff(np.sign(w_slice), prepend=0.0)) > 0) & (np.abs(w_slice) > 1e-6)))
        return {
            "sharpe": round(sharpe, 3),
            "pf": round(pf, 3),
            "dd": round(dd, 2),
            "ann_ret": round(ann_ret, 2),
            "entries": entries,
        }

    is_s = stats(net_ret[:split], w[:split])
    oos_s = stats(net_ret[split:], w[split:])
    full_s = stats(net_ret, w)
    return {
        "is": is_s,
        "oos": oos_s,
        "full": full_s,
        "oos_ret": net_ret[split:],
        "full_ret": net_ret,
    }


def strategy_q1_tsmom(df: pd.DataFrame, lookback: int, vol_win: int = 40, deadband: float = 0.15) -> np.ndarray:
    """Q1: Volatility-scaled Time-Series Momentum (Moskowitz, Ooi & Pedersen)."""
    close = df["close"].to_numpy(dtype=float)
    log_p = np.log(np.maximum(close, 1e-12))
    ret1 = np.diff(log_p, prepend=log_p[0])
    # Rolling realized volatility (strictly backward)
    vol = pd.Series(ret1).rolling(vol_win, min_periods=vol_win).std().to_numpy()
    mom = np.zeros(len(close), dtype=float)
    mom[lookback:] = log_p[lookback:] - log_p[:-lookback]
    # Risk-normalized momentum signal (t-stat style)
    denom = vol * math.sqrt(lookback)
    z_mom = np.where(denom > 1e-12, mom / denom, 0.0)
    # Target volatility scaling (target 1% per-bar normalized to median vol so weights ~ [-1, +1])
    med_vol = float(np.nanmedian(vol[vol > 0])) if np.any(vol > 0) else 0.01
    raw_w = np.clip(np.tanh(z_mom) * (med_vol / np.maximum(vol, 1e-12)), -1.5, 1.5)
    raw_w = np.nan_to_num(raw_w, nan=0.0)
    # Turnover dampening band (rebalance only when weight changes by > deadband)
    w = np.zeros_like(raw_w)
    cur = 0.0
    for i in range(max(lookback, vol_win), len(raw_w)):
        if abs(raw_w[i] - cur) >= deadband:
            cur = raw_w[i]
        w[i] = cur
    return w


def strategy_q2_ou_mr(df: pd.DataFrame, win: int = 60, z_entry: float = 2.0, z_stop: float = 4.0) -> np.ndarray:
    """Q2: Rolling Ornstein-Uhlenbeck / AR(1) Statistical Mean Reversion."""
    close = df["close"].to_numpy(dtype=float)
    y = np.log(np.maximum(close, 1e-12))
    n = len(y)
    w = np.zeros(n, dtype=float)
    pos = 0.0
    # Compute rolling mean/std and AR(1) beta strictly backward
    s = pd.Series(y)
    mu = s.rolling(win, min_periods=win).mean().to_numpy()
    sd = s.rolling(win, min_periods=win).std().to_numpy()
    z = np.where(sd > 1e-12, (y - mu) / sd, 0.0)

    # Fast rolling AR(1) slope beta = cov(dy, ylag) / var(ylag)
    dy = np.diff(y, prepend=y[0])
    ylag = np.roll(y, 1)
    ylag[0] = y[0]
    s_dy = pd.Series(dy)
    s_yl = pd.Series(ylag)
    cov = s_dy.rolling(win, min_periods=win).cov(s_yl).to_numpy()
    var = s_yl.rolling(win, min_periods=win).var().to_numpy()
    beta = np.where(var > 1e-18, cov / var, 0.0)

    for i in range(win + 2, n):
        zi = z[i]
        bi = beta[i]
        # Half-life check: require mean-reverting regime (beta < -0.008 -> HL < ~86 bars)
        mr_ok = (-0.5 < bi < -0.008)
        if pos == 0.0:
            if mr_ok and zi <= -z_entry:
                pos = 1.0
            elif mr_ok and zi >= z_entry:
                pos = -1.0
        elif pos > 0.0:
            if zi >= 0.0 or zi <= -z_stop:
                pos = 0.0
        elif pos < 0.0:
            if zi <= 0.0 or zi >= z_stop:
                pos = 0.0
        w[i] = pos
    return w


def strategy_q4_pair(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    tf: str,
    win: int = 120,
    z_entry: float = 2.0,
    z_stop: float = 4.0,
    cost_mult: float = 1.0,
) -> dict:
    """Q4: Dynamic Rolling-OLS Cointegration Statistical Arbitrage Pair."""
    m = pd.merge(
        df_a[["time_utc", "open", "close", "spread_px"]],
        df_b[["time_utc", "open", "close", "spread_px"]],
        on="time_utc",
        suffixes=("_a", "_b"),
    ).sort_values("time_utc").reset_index(drop=True)
    n = len(m)
    ya = np.log(np.maximum(m["close_a"].to_numpy(dtype=float), 1e-12))
    yb = np.log(np.maximum(m["close_b"].to_numpy(dtype=float), 1e-12))
    sa = pd.Series(ya)
    sb = pd.Series(yb)
    beta = (sa.rolling(win, min_periods=win).cov(sb) / sb.rolling(win, min_periods=win).var()).to_numpy()
    beta = np.clip(np.nan_to_num(beta, nan=1.0), 0.2, 3.0)
    alpha = (sa.rolling(win, min_periods=win).mean() - beta * sb.rolling(win, min_periods=win).mean()).to_numpy()
    spread = ya - (alpha + beta * yb)
    ss = pd.Series(spread)
    z = ((ss - ss.rolling(win, min_periods=win).mean()) / ss.rolling(win, min_periods=win).std()).to_numpy()
    z = np.nan_to_num(z, nan=0.0)

    # Half-life of pair spread (full-sample diagnostic)
    hl, adf_t = ou_half_life(spread[win:])

    pos = np.zeros(n, dtype=float)
    cur = 0.0
    for i in range(win + 2, n):
        zi = z[i]
        if cur == 0.0:
            if zi <= -z_entry:
                cur = 1.0   # long A, short beta*B
            elif zi >= z_entry:
                cur = -1.0  # short A, long beta*B
        elif cur > 0.0:
            if zi >= 0.0 or zi <= -z_stop:
                cur = 0.0
        elif cur < 0.0:
            if zi <= 0.0 or zi >= z_stop:
                cur = 0.0
        pos[i] = cur

    # Execute next-bar open on BOTH legs with real Exness spreads
    opa = m["open_a"].to_numpy(dtype=float)
    opb = m["open_b"].to_numpy(dtype=float)
    spa = m["spread_px_a"].to_numpy(dtype=float)
    spb = m["spread_px_b"].to_numpy(dtype=float)

    wa = np.zeros(n, dtype=float)
    wb = np.zeros(n, dtype=float)
    # Normalize gross exposure = 1.0: |wa| + |wb| = 1
    norm = 1.0 + np.abs(beta)
    wa[1:] = pos[:-1] / norm[:-1]
    wb[1:] = (-pos[:-1] * beta[:-1]) / norm[:-1]

    ra = np.zeros(n, dtype=float)
    rb = np.zeros(n, dtype=float)
    ra[:-1] = (opa[1:] - opa[:-1]) / np.maximum(opa[:-1], 1e-12)
    rb[:-1] = (opb[1:] - opb[:-1]) / np.maximum(opb[:-1], 1e-12)

    dwa = np.abs(np.diff(wa, prepend=0.0))
    dwb = np.abs(np.diff(wb, prepend=0.0))
    cost = 0.5 * cost_mult * ((spa / np.maximum(opa, 1e-12)) * dwa + (spb / np.maximum(opb, 1e-12)) * dwb)
    net_ret = wa * ra + wb * rb - cost

    split = int(n * 0.65)
    bars_yr = TF_BARS_PER_YEAR[tf]

    def stats(r: np.ndarray, p_slice: np.ndarray) -> dict:
        r = r[np.isfinite(r)]
        if len(r) < 30:
            return {"sharpe": 0.0, "pf": 0.0, "dd": 0.0, "ann_ret": 0.0, "entries": 0}
        mean = float(np.mean(r))
        std = float(np.std(r, ddof=1))
        sharpe = (mean / std) * math.sqrt(bars_yr) if std > 1e-12 else 0.0
        pos_s = float(np.sum(r[r > 0]))
        neg_s = float(-np.sum(r[r < 0]))
        pf = pos_s / neg_s if neg_s > 1e-12 else 0.0
        eq = np.cumsum(r)
        dd = float(np.max(np.maximum.accumulate(eq) - eq)) * 100.0
        entries = int(np.sum((np.abs(np.diff(np.sign(p_slice), prepend=0.0)) > 0) & (np.abs(p_slice) > 1e-6)))
        return {"sharpe": round(sharpe, 3), "pf": round(pf, 3), "dd": round(dd, 2), "ann_ret": round(mean * bars_yr * 100.0, 2), "entries": entries}

    return {
        "bars": n,
        "half_life": round(hl, 1) if math.isfinite(hl) else 9999.0,
        "adf_t": round(adf_t, 2),
        "is": stats(net_ret[:split], pos[:split]),
        "oos": stats(net_ret[split:], pos[split:]),
        "full": stats(net_ret, pos),
        "oos_ret": net_ret[split:],
        "full_ret": net_ret,
    }


def main() -> None:
    with open(DATA_DIR / "exness_manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)

    # Load all H1, H4, D1 data once
    data: Dict[Tuple[str, str], pd.DataFrame] = {}
    for sym in ASSETS:
        for tf in ["H1", "H4", "D1"]:
            data[(sym, tf)] = load_asset(sym, tf, manifest)

    print("=== M0: EXNESS ASSET REGIME & COST MICROSTRUCTURE (H1 / H4 / D1) ===")
    print(f"{'ASSET':<7} | {'H1 Hurst':>8} {'H1 Sp/ATR':>9} | {'H4 Hurst':>8} {'H4 Sp/ATR':>9} | {'D1 Hurst':>8} {'D1 Sp/ATR':>9} {'D1 Lag1':>8}")
    diagnostics = {}
    for sym in ASSETS:
        row = {}
        for tf in ["H1", "H4", "D1"]:
            df = data[(sym, tf)]
            lp = np.log(df["close"].to_numpy(dtype=float))
            h = hurst_rs(lp)
            tr = np.maximum(
                df["high"] - df["low"],
                np.maximum((df["high"] - df["close"].shift(1)).abs(), (df["low"] - df["close"].shift(1)).abs()),
            )
            atr14 = tr.rolling(14).mean()
            sp_atr = float(np.nanmedian(df["spread_px"] / np.maximum(atr14, 1e-12))) * 100.0
            r1 = np.diff(lp)
            ac1 = float(np.corrcoef(r1[:-1], r1[1:])[0, 1])
            row[tf] = {"hurst": round(h, 3), "sp_atr_pct": round(sp_atr, 2), "ac1": round(ac1, 3)}
        diagnostics[sym] = row
        print(
            f"{sym:<7} | {row['H1']['hurst']:>8.3f} {row['H1']['sp_atr_pct']:>8.2f}% | "
            f"{row['H4']['hurst']:>8.3f} {row['H4']['sp_atr_pct']:>8.2f}% | "
            f"{row['D1']['hurst']:>8.3f} {row['D1']['sp_atr_pct']:>8.2f}% {row['D1']['ac1']:>+8.3f}"
        )

    trials: List[dict] = []

    # Q1: Time-Series Momentum (exact grid: 2 lookbacks per TF)
    q1_grid = {
        "H1": [24, 72],
        "H4": [12, 30],
        "D1": [20, 60],
    }
    for tf, lbs in q1_grid.items():
        for lb in lbs:
            for sym in ASSETS:
                df = data[(sym, tf)]
                w = strategy_q1_tsmom(df, lookback=lb)
                res1 = evaluate_weights(df, w, tf, cost_mult=1.0)
                res15 = evaluate_weights(df, w, tf, cost_mult=1.5)
                trials.append({
                    "family": "Q1_TSMOM",
                    "name": f"TSMOM_L{lb}",
                    "tf": tf,
                    "asset": sym,
                    "is": res1["is"],
                    "oos": res1["oos"],
                    "oos_15x_sharpe": res15["oos"]["sharpe"],
                    "oos_15x_pf": res15["oos"]["pf"],
                    "full": res1["full"],
                    "_oos_ret": res1["oos_ret"],
                })

    # Q2: Statistical Mean Reversion (OU / AR1)
    q2_grid = {
        "H1": [60],
        "H4": [40],
        "D1": [30],
    }
    for tf, wins in q2_grid.items():
        for win in wins:
            for sym in ASSETS:
                df = data[(sym, tf)]
                w = strategy_q2_ou_mr(df, win=win)
                res1 = evaluate_weights(df, w, tf, cost_mult=1.0)
                res15 = evaluate_weights(df, w, tf, cost_mult=1.5)
                trials.append({
                    "family": "Q2_OU_MR",
                    "name": f"OU_MR_W{win}",
                    "tf": tf,
                    "asset": sym,
                    "is": res1["is"],
                    "oos": res1["oos"],
                    "oos_15x_sharpe": res15["oos"]["sharpe"],
                    "oos_15x_pf": res15["oos"]["pf"],
                    "full": res1["full"],
                    "_oos_ret": res1["oos_ret"],
                })

    # Q4: Statistical Arbitrage Cointegration Pairs
    pairs = [("XAUUSD", "XAGUSD"), ("EURUSD", "GBPUSD"), ("USTEC", "US500")]
    for tf in ["H1", "H4", "D1"]:
        win = 120 if tf != "D1" else 60
        for a, b in pairs:
            res1 = strategy_q4_pair(data[(a, tf)], data[(b, tf)], tf, win=win, cost_mult=1.0)
            res15 = strategy_q4_pair(data[(a, tf)], data[(b, tf)], tf, win=win, cost_mult=1.5)
            trials.append({
                "family": "Q4_STATARB",
                "name": f"PAIR_W{win}",
                "tf": tf,
                "asset": f"{a}/{b}",
                "half_life": res1["half_life"],
                "adf_t": res1["adf_t"],
                "is": res1["is"],
                "oos": res1["oos"],
                "oos_15x_sharpe": res15["oos"]["sharpe"],
                "oos_15x_pf": res15["oos"]["pf"],
                "full": res1["full"],
                "_oos_ret": res1["oos_ret"],
            })

    n_total = len(trials)
    # Compute Deflated Sharpe Ratio (DSR) across ALL n_total trials on OOS
    for t in trials:
        t["oos_dsr"] = round(deflated_sharpe_ratio(t["_oos_ret"], n_trials=n_total), 3)
        del t["_oos_ret"]

    # Save full experiment log
    OUT_LOG.write_text(json.dumps({"n_trials": n_total, "diagnostics": diagnostics, "trials": trials}, indent=2), encoding="utf-8")

    print(f"\n=== TOTAL LOGGED TRIALS: {n_total} (ALL INCLUDED IN DSR MULTIPLE-TESTING CORRECTION) ===")
    for fam in ["Q1_TSMOM", "Q2_OU_MR", "Q4_STATARB"]:
        sub = [t for t in trials if t["family"] == fam]
        sub.sort(key=lambda x: (x["oos"]["sharpe"] if x["is"]["sharpe"] > 0 else -9.0, x["full"]["sharpe"]), reverse=True)
        print(f"\n--- {fam} (Top 8 of {len(sub)}) ---")
        for r in sub[:8]:
            extra = f" HL={r['half_life']} ADF={r['adf_t']}" if "half_life" in r else ""
            flag = "PASS" if (r["is"]["sharpe"] >= 0.4 and r["oos"]["sharpe"] >= 0.5 and r["oos_15x_sharpe"] >= 0.4 and r["oos_dsr"] >= 0.80) else "    "
            print(
                f"  {flag} {r['name']:<10} {r['tf']:<2} {r['asset']:<13} | "
                f"IS SR={r['is']['sharpe']:+5.2f} PF={r['is']['pf']:4.2f} | "
                f"OOS SR={r['oos']['sharpe']:+5.2f} PF={r['oos']['pf']:4.2f} 1.5xSR={r['oos_15x_sharpe']:+5.2f} DD={r['oos']['dd']:4.1f}% | "
                f"DSR={r['oos_dsr']:4.2f}{extra}"
            )


if __name__ == "__main__":
    main()
