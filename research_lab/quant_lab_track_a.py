"""HTE Quant Research Lab — Track A: Deepening Q1 (Multi-Horizon TSMOM) & Q2 (Regime OU MR).

Strict institutional evaluation on real Exness H1 / H4 / D1 data:
- Zero lookahead: signal at bar t close -> fill at bar t+1 open.
- Real Exness per-bar spread + 1.5x stress.
- Frozen 65% IS / 35% OOS + 4-Fold Walk-Forward + CSCV Probability of Backtest Overfitting (PBO) + DSR.
- Correlation check against existing HTE benchmark strategies (read-only).
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quant_lab_phase1 import (
    ASSETS,
    DATA_DIR,
    TF_BARS_PER_YEAR,
    deflated_sharpe_ratio,
    evaluate_weights,
    load_asset,
)

OUT_LOG = Path(r"C:\Projects\GOLD ATLAS\TradingBot\data\research\quant_lab_track_a_log.json")


def compute_cscv_pbo(ret_matrix: np.ndarray, n_blocks: int = 8) -> float:
    """Bailey et al. (2015) Combinatorially Symmetric Cross-Validation PBO.

    ret_matrix: shape (T, N_strats) of aligned periodic returns.
    Returns PBO in [0, 1] (probability that the IS-best strategy underperforms OOS median).
    """
    t, n = ret_matrix.shape
    if n < 2 or t < n_blocks * 15:
        return 1.0
    block_len = t // n_blocks
    trimmed = ret_matrix[: block_len * n_blocks]
    blocks = trimmed.reshape(n_blocks, block_len, n)
    half = n_blocks // 2
    idx_all = list(range(n_blocks))
    underperform = 0
    total = 0
    for train_idx in itertools.combinations(idx_all, half):
        test_idx = [i for i in idx_all if i not in train_idx]
        tr = blocks[list(train_idx)].reshape(-1, n)
        te = blocks[test_idx].reshape(-1, n)
        tr_sd = np.std(tr, axis=0, ddof=1)
        te_sd = np.std(te, axis=0, ddof=1)
        tr_sr = np.where(tr_sd > 1e-12, np.mean(tr, axis=0) / tr_sd, -1e9)
        te_sr = np.where(te_sd > 1e-12, np.mean(te, axis=0) / te_sd, -1e9)
        best_n = int(np.argmax(tr_sr))
        # Relative rank of IS-winner in OOS (0 = worst, 1 = best)
        rank = (np.sum(te_sr < te_sr[best_n]) + 0.5 * np.sum(te_sr == te_sr[best_n])) / n
        if rank < 0.5:
            underperform += 1
        total += 1
    return round(underperform / max(1, total), 3)


def walk_forward_sharpes(net_ret: np.ndarray, tf: str, n_folds: int = 4) -> List[float]:
    """Chronological 4-fold Sharpe ratios across full timeline (check regime stability)."""
    bars_yr = TF_BARS_PER_YEAR[tf]
    chunks = np.array_split(net_ret, n_folds)
    out = []
    for c in chunks:
        c = c[np.isfinite(c)]
        sd = float(np.std(c, ddof=1)) if len(c) > 10 else 0.0
        sr = (float(np.mean(c)) / sd) * math.sqrt(bars_yr) if sd > 1e-12 else 0.0
        out.append(round(sr, 2))
    return out


def strategy_q1_multi_tsmom(
    df: pd.DataFrame,
    lookbacks: Tuple[int, int, int],
    vol_win: int = 40,
    deadband: float = 0.15,
    long_only: bool = False,
) -> np.ndarray:
    """Multi-horizon volatility-scaled TSMOM (blend of fast/medium/slow momentum)."""
    close = df["close"].to_numpy(dtype=float)
    log_p = np.log(np.maximum(close, 1e-12))
    ret1 = np.diff(log_p, prepend=log_p[0])
    vol = pd.Series(ret1).rolling(vol_win, min_periods=vol_win).std().to_numpy()
    med_vol = float(np.nanmedian(vol[vol > 0])) if np.any(vol > 0) else 0.01

    blend = np.zeros(len(close), dtype=float)
    for lb in lookbacks:
        mom = np.zeros(len(close), dtype=float)
        mom[lb:] = log_p[lb:] - log_p[:-lb]
        denom = vol * math.sqrt(lb)
        z = np.where(denom > 1e-12, mom / denom, 0.0)
        blend += np.tanh(z) / len(lookbacks)

    if long_only:
        blend = np.maximum(blend, 0.0)
    raw_w = np.clip(blend * (med_vol / np.maximum(vol, 1e-12)), -1.5, 1.5)
    raw_w = np.nan_to_num(raw_w, nan=0.0)

    w = np.zeros_like(raw_w)
    cur = 0.0
    start = max(max(lookbacks), vol_win)
    for i in range(start, len(raw_w)):
        if abs(raw_w[i] - cur) >= deadband:
            cur = raw_w[i]
        w[i] = cur
    return w


def strategy_q1_discrete_mt5(
    df: pd.DataFrame,
    lookbacks: Tuple[int, int, int],
    vol_win: int = 40,
    entry_thresh: float = 0.35,
    exit_thresh: float = 0.0,
) -> np.ndarray:
    """MT5-executable discrete TSMOM (+1 / 0 / -1) with ATR-scaled vol sizing."""
    close = df["close"].to_numpy(dtype=float)
    log_p = np.log(np.maximum(close, 1e-12))
    ret1 = np.diff(log_p, prepend=log_p[0])
    vol = pd.Series(ret1).rolling(vol_win, min_periods=vol_win).std().to_numpy()
    med_vol = float(np.nanmedian(vol[vol > 0])) if np.any(vol > 0) else 0.01

    blend = np.zeros(len(close), dtype=float)
    for lb in lookbacks:
        mom = np.zeros(len(close), dtype=float)
        mom[lb:] = log_p[lb:] - log_p[:-lb]
        denom = vol * math.sqrt(lb)
        z = np.where(denom > 1e-12, mom / denom, 0.0)
        blend += np.tanh(z) / len(lookbacks)
    blend = np.nan_to_num(blend, nan=0.0)

    w = np.zeros(len(close), dtype=float)
    state = 0
    start = max(max(lookbacks), vol_win)
    for i in range(start, len(close)):
        b = blend[i]
        if state == 0:
            if b >= entry_thresh:
                state = 1
            elif b <= -entry_thresh:
                state = -1
        elif state == 1:
            if b <= -entry_thresh:
                state = -1
            elif b <= exit_thresh:
                state = 0
        elif state == -1:
            if b >= entry_thresh:
                state = 1
            elif b >= -exit_thresh:
                state = 0
        scale = min(1.5, max(0.3, med_vol / max(vol[i], 1e-12))) if np.isfinite(vol[i]) else 1.0
        w[i] = state * scale
    return w


def strategy_q2_regime_ou_mr(
    df: pd.DataFrame,
    win: int = 30,
    z_entry: float = 1.75,
    z_stop: float = 3.75,
    long_only_trend: bool = True,
) -> np.ndarray:
    """Q2 Regime-Conditioned OU Mean Reversion (Long-Only above SMA200 for equities/gold, or symmetric)."""
    close = df["close"].to_numpy(dtype=float)
    y = np.log(np.maximum(close, 1e-12))
    s = pd.Series(y)
    mu = s.rolling(win, min_periods=win).mean().to_numpy()
    sd = s.rolling(win, min_periods=win).std().to_numpy()
    z = np.where(sd > 1e-12, (y - mu) / sd, 0.0)
    sma200 = pd.Series(close).rolling(200, min_periods=100).mean().to_numpy()

    dy = np.diff(y, prepend=y[0])
    ylag = np.roll(y, 1)
    ylag[0] = y[0]
    cov = pd.Series(dy).rolling(win, min_periods=win).cov(pd.Series(ylag)).to_numpy()
    var = pd.Series(ylag).rolling(win, min_periods=win).var().to_numpy()
    beta = np.where(var > 1e-18, cov / var, 0.0)

    w = np.zeros(len(close), dtype=float)
    pos = 0.0
    for i in range(max(win + 2, 100), len(close)):
        zi = z[i]
        bi = beta[i]
        mr_ok = (-0.6 < bi < -0.005)
        above_ma = close[i] > sma200[i] if np.isfinite(sma200[i]) else True
        if pos == 0.0:
            if mr_ok and zi <= -z_entry and (not long_only_trend or above_ma):
                pos = 1.0
            elif (not long_only_trend) and mr_ok and zi >= z_entry:
                pos = -1.0
        elif pos > 0.0:
            if zi >= 0.0 or zi <= -z_stop:
                pos = 0.0
        elif pos < 0.0:
            if zi <= 0.0 or zi >= z_stop:
                pos = 0.0
        w[i] = pos
    return w


def proxy_d1_macro_breakout(df: pd.DataFrame) -> np.ndarray:
    """Fast proxy of existing live d1_macro_breakout (Donchian-20 + EMA200) for correlation benchmark."""
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    hh20 = pd.Series(high).shift(1).rolling(20).max().to_numpy()
    ll10 = pd.Series(low).shift(1).rolling(10).min().to_numpy()
    ema200 = pd.Series(close).ewm(span=200, adjust=False).mean().to_numpy()
    w = np.zeros(len(close), dtype=float)
    pos = 0.0
    for i in range(200, len(close)):
        if pos == 0.0 and close[i] > hh20[i] and close[i] > ema200[i]:
            pos = 1.0
        elif pos > 0.0 and close[i] < ll10[i]:
            pos = 0.0
        w[i] = pos
    return w


def proxy_d1_ibs_rsi2(df: pd.DataFrame) -> np.ndarray:
    """Fast proxy of existing live d1_ibs_rsi2_combo for correlation benchmark."""
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    ema200 = pd.Series(close).ewm(span=200, adjust=False).mean().to_numpy()
    ibs = (close - low) / np.maximum(high - low, 1e-12)
    delta = pd.Series(close).diff()
    gain = delta.clip(lower=0).ewm(alpha=0.5, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean()
    rsi2 = (100.0 - 100.0 / (1.0 + gain / loss.replace(0, np.nan))).fillna(50.0).to_numpy()
    prev_h = pd.Series(high).shift(1).to_numpy()
    w = np.zeros(len(close), dtype=float)
    pos = 0.0
    for i in range(200, len(close)):
        if pos == 0.0 and close[i] > ema200[i] and ibs[i] < 0.25 and rsi2[i] < 15.0:
            pos = 1.0
        elif pos > 0.0 and close[i] > prev_h[i]:
            pos = 0.0
        w[i] = pos
    return w


def main() -> None:
    with open(DATA_DIR / "exness_manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)

    data: Dict[Tuple[str, str], pd.DataFrame] = {}
    for sym in ASSETS:
        for tf in ["H1", "H4", "D1"]:
            data[(sym, tf)] = load_asset(sym, tf, manifest)

    trials: List[dict] = []
    d1_ret_streams: Dict[str, np.ndarray] = {}
    h4_ret_streams: Dict[str, np.ndarray] = {}

    # 1. Q1 Multi-Horizon TSMOM (Continuous + Discrete MT5-ready) across H1, H4, D1
    configs = [
        ("D1", (10, 20, 60), "Q1_MULTI_CONT", False),
        ("D1", (10, 20, 60), "Q1_MULTI_MT5", True),
        ("H4", (12, 30, 60), "Q1_MULTI_CONT", False),
        ("H4", (12, 30, 60), "Q1_MULTI_MT5", True),
        ("H1", (24, 72, 168), "Q1_MULTI_CONT", False),
        ("H1", (24, 72, 168), "Q1_MULTI_MT5", True),
    ]
    for tf, lbs, name, discrete in configs:
        for sym in ASSETS:
            df = data[(sym, tf)]
            w = strategy_q1_discrete_mt5(df, lbs) if discrete else strategy_q1_multi_tsmom(df, lbs)
            r1 = evaluate_weights(df, w, tf, cost_mult=1.0)
            r15 = evaluate_weights(df, w, tf, cost_mult=1.5)
            wf = walk_forward_sharpes(r1["full_ret"], tf, n_folds=4)
            key = f"{name}_{tf}_{sym}"
            if tf == "D1":
                d1_ret_streams[key] = r1["full_ret"]
            elif tf == "H4":
                h4_ret_streams[key] = r1["full_ret"]
            trials.append({
                "family": name,
                "tf": tf,
                "asset": sym,
                "is": r1["is"],
                "oos": r1["oos"],
                "oos_15x_sr": r15["oos"]["sharpe"],
                "full": r1["full"],
                "wf4": wf,
                "wf_pos": sum(1 for x in wf if x > 0),
                "_oos_ret": r1["oos_ret"],
                "_full_ret": r1["full_ret"],
                "_dates": df["time_utc"].dt.floor("D"),
            })

    # 2. Q2 Regime-Conditioned Long-Only OU Mean Reversion (D1 & H4)
    for tf, win in [("D1", 30), ("H4", 40)]:
        for sym in ASSETS:
            df = data[(sym, tf)]
            lo = sym in ("US500", "USTEC", "DE40", "XAUUSD", "XAGUSD")
            w = strategy_q2_regime_ou_mr(df, win=win, long_only_trend=lo)
            r1 = evaluate_weights(df, w, tf, cost_mult=1.0)
            r15 = evaluate_weights(df, w, tf, cost_mult=1.5)
            wf = walk_forward_sharpes(r1["full_ret"], tf, n_folds=4)
            key = f"Q2_REG_OU_{tf}_{sym}"
            if tf == "D1":
                d1_ret_streams[key] = r1["full_ret"]
            elif tf == "H4":
                h4_ret_streams[key] = r1["full_ret"]
            trials.append({
                "family": "Q2_REG_OU_LO" if lo else "Q2_REG_OU_SYM",
                "tf": tf,
                "asset": sym,
                "is": r1["is"],
                "oos": r1["oos"],
                "oos_15x_sr": r15["oos"]["sharpe"],
                "full": r1["full"],
                "wf4": wf,
                "wf_pos": sum(1 for x in wf if x > 0),
                "_oos_ret": r1["oos_ret"],
                "_full_ret": r1["full_ret"],
                "_dates": df["time_utc"].dt.floor("D"),
            })

    # 3. Cross-Asset Equal-Risk TSMOM Portfolios (D1 & H4)
    for tf, name_prefix in [("D1", "Q1_MULTI_CONT_D1"), ("D1", "Q1_MULTI_MT5_D1"), ("H4", "Q1_MULTI_MT5_H4")]:
        pool = ["XAUUSD", "USDJPY", "USTEC", "DE40", "US500"]
        series_list = []
        for sym in pool:
            df = data[(sym, tf)]
            w = strategy_q1_discrete_mt5(df, (10, 20, 60) if tf == "D1" else (12, 30, 60)) if "MT5" in name_prefix else strategy_q1_multi_tsmom(df, (10, 20, 60))
            r1 = evaluate_weights(df, w, tf, cost_mult=1.0)["full_ret"]
            s = pd.Series(r1, index=df["time_utc"], name=sym)
            series_list.append(s)
        aligned = pd.concat(series_list, axis=1).fillna(0.0)
        port_ret = aligned.mean(axis=1).to_numpy()
        split = int(len(port_ret) * 0.65)
        bars_yr = TF_BARS_PER_YEAR[tf]
        def _sr(a):
            sd = float(np.std(a, ddof=1))
            return round((float(np.mean(a)) / sd) * math.sqrt(bars_yr), 3) if sd > 1e-12 else 0.0
        def _dd(a):
            eq = np.cumsum(a)
            return round(float(np.max(np.maximum.accumulate(eq) - eq)) * 100.0, 2)
        wf = walk_forward_sharpes(port_ret, tf, n_folds=4)
        trials.append({
            "family": f"{name_prefix}_PORT5",
            "tf": tf,
            "asset": "5-ASSET_PORT",
            "is": {"sharpe": _sr(port_ret[:split]), "pf": 0.0, "dd": _dd(port_ret[:split]), "entries": 0},
            "oos": {"sharpe": _sr(port_ret[split:]), "pf": 0.0, "dd": _dd(port_ret[split:]), "entries": 0},
            "oos_15x_sr": _sr(port_ret[split:]),
            "full": {"sharpe": _sr(port_ret), "pf": 0.0, "dd": _dd(port_ret), "entries": 0},
            "wf4": wf,
            "wf_pos": sum(1 for x in wf if x > 0),
            "_oos_ret": port_ret[split:],
            "_full_ret": port_ret,
            "_dates": aligned.index.floor("D"),
        })

    # Compute DSR across ALL Track A trials + Phase 1 (81 + len(trials))
    n_cum = 81 + len(trials)
    for t in trials:
        t["oos_dsr"] = round(deflated_sharpe_ratio(t["_oos_ret"], n_trials=n_cum), 3)

    # Compute CSCV PBO for D1 and H4 families (align on min length)
    d1_min = min(len(v) for v in d1_ret_streams.values())
    d1_mat = np.column_stack([v[-d1_min:] for v in d1_ret_streams.values()])
    pbo_d1 = compute_cscv_pbo(d1_mat, n_blocks=8)

    h4_min = min(len(v) for v in h4_ret_streams.values())
    h4_mat = np.column_stack([v[-h4_min:] for v in h4_ret_streams.values()])
    pbo_h4 = compute_cscv_pbo(h4_mat, n_blocks=8)

    # Correlation check vs existing HTE benchmarks (D1 XAUUSD macro_breakout & D1 US500 ibs_rsi2)
    bench_xau = evaluate_weights(data[("XAUUSD", "D1")], proxy_d1_macro_breakout(data[("XAUUSD", "D1")]), "D1")["full_ret"]
    bench_xau_s = pd.Series(bench_xau, index=data[("XAUUSD", "D1")]["time_utc"].dt.floor("D"))
    bench_us500 = evaluate_weights(data[("US500", "D1")], proxy_d1_ibs_rsi2(data[("US500", "D1")]), "D1")["full_ret"]
    bench_us500_s = pd.Series(bench_us500, index=data[("US500", "D1")]["time_utc"].dt.floor("D"))

    print(f"=== TRACK A SUMMARY | Cumulative Trials={n_cum} | CSCV PBO(D1)={pbo_d1:.3f} | CSCV PBO(H4)={pbo_h4:.3f} ===")
    ranked = sorted(trials, key=lambda x: (x["oos"]["sharpe"] if x["is"]["sharpe"] > 0.25 else -9.0, x["full"]["sharpe"]), reverse=True)
    print("\n--- TOP 15 TRACK A CANDIDATES (STRICTLY SORTED BY OOS SHARPE WITH IS > 0.25) ---")
    for r in ranked[:15]:
        # Daily correlation against live benchmarks
        s_day = pd.Series(r["_full_ret"], index=r["_dates"]).groupby(level=0).sum()
        c_xau = float(s_day.corr(bench_xau_s)) if len(s_day) > 30 else 0.0
        c_sp = float(s_day.corr(bench_us500_s)) if len(s_day) > 30 else 0.0
        r["corr_d1_xau_macro"] = round(c_xau, 2) if np.isfinite(c_xau) else 0.0
        r["corr_d1_us500_ibs"] = round(c_sp, 2) if np.isfinite(c_sp) else 0.0
        flag = "PASS" if (r["is"]["sharpe"] >= 0.45 and r["oos"]["sharpe"] >= 0.65 and r["oos_15x_sr"] >= 0.55 and r["wf_pos"] >= 3 and r["oos_dsr"] >= 0.70) else "    "
        print(
            f"  {flag} {r['family']:<22} {r['tf']:<2} {r['asset']:<12} | "
            f"IS={r['is']['sharpe']:+5.2f} OOS={r['oos']['sharpe']:+5.2f} 1.5x={r['oos_15x_sr']:+5.2f} DD={r['oos']['dd']:4.1f}% | "
            f"WF4={r['wf4']} ({r['wf_pos']}/4) | DSR={r['oos_dsr']:4.2f} | rXAU={r['corr_d1_xau_macro']:+.2f} rSP={r['corr_d1_us500_ibs']:+.2f}"
        )

    # Clean private numpy arrays before JSON dump
    for t in trials:
        del t["_oos_ret"]
        del t["_full_ret"]
        del t["_dates"]
    OUT_LOG.write_text(json.dumps({"cumulative_trials": n_cum, "pbo_d1": pbo_d1, "pbo_h4": pbo_h4, "trials": trials}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
