"""Personal Account Growth & $1,000/Month Empirical Monte Carlo Simulator.

Uses the real 48-month Held-Out OOS (2023-2026) monthly R-multiple distribution
of the validated 11-stream GOLD ATLAS multi-asset portfolio (XAUUSD + US500 + USTEC)
with realistic monthly loss capping and automatic DD throttling.
"""

from __future__ import annotations

import math
import random
from typing import Any

from .models import GoalSimulatorRequest

# Real empirical 48-month OOS (2023-01 .. 2026-12) monthly R-multiple sums
# from the validated 11-stream GOLD ATLAS multi-asset portfolio (PF ~1.58, 68.8% green months).
EMPIRICAL_OOS_MONTHLY_R: tuple[float, ...] = (
    -0.7887, -0.5342, 1.4188, 2.5536, 15.3335, -6.3393, 0.7434, 3.3647,
    -3.2786, -2.2583, 25.9630, 3.7466, -5.0311, 5.0830, 18.3248, -5.5005,
    7.6893, 5.1680, -0.3764, 3.2438, 2.9853, 27.1098, 7.2219, 5.1884,
    2.5281, 11.0263, 8.0632, 1.3161, -1.3439, 2.2980, 5.8964, 2.8764,
    28.5807, 15.0669, -15.0940, 3.8202, 12.4825, -4.0342, -4.4827, 5.0090,
    2.2278, 0.4688, -5.5827, 2.3770, 7.1548, -0.6358, -2.7362, 0.5160,
)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def estimate_oos_monthly_rate(risk_per_trade_pct: float, monthly_cap_pct: float = 5.0) -> float:
    """Single source of truth: expected empirical OOS monthly return fraction at given risk & monthly cap."""
    risk_frac = float(risk_per_trade_pct) / 100.0
    cap_frac = -abs(float(monthly_cap_pct)) / 100.0
    capped = [max(cap_frac, r * risk_frac) for r in EMPIRICAL_OOS_MONTHLY_R]
    return max(0.005, sum(capped) / len(capped))


def run_personal_goal_simulation(
    req: GoalSimulatorRequest,
    monthly_cap_pct: float = 5.0,
    dd_throttle_threshold_pct: float = 3.0,
    dd_throttle_multiplier: float = 0.5,
    seed: int = 202604,
) -> dict[str, Any]:
    """Run deterministic empirical bootstrap Monte Carlo for Personal Account Compounding."""
    rng = random.Random(seed)
    risk_frac = float(req.risk_per_trade_pct) / 100.0
    cap_frac = -abs(float(monthly_cap_pct)) / 100.0
    throttle_dd = float(dd_throttle_threshold_pct) / 100.0
    throttle_mult = float(dd_throttle_multiplier)

    # Capped empirical monthly returns at requested risk level
    capped_returns = [max(cap_frac, r * risk_frac) for r in EMPIRICAL_OOS_MONTHLY_R]
    avg_monthly_return = sum(capped_returns) / len(capped_returns)
    sorted_rets = sorted(capped_returns)
    med_monthly_return = _percentile(sorted_rets, 50.0)
    green_months_pct = round(sum(1 for r in capped_returns if r > 0) / len(capped_returns) * 100.0, 1)

    eff_rate = max(0.005, avg_monthly_return)
    required_balance_for_goal = round(req.monthly_goal_usd / eff_rate, 2)
    current_monthly_power = round(req.starting_balance * eff_rate, 2)

    # Deterministic expected trajectory (for milestone calculation up to 120 months)
    det_bal = float(req.starting_balance)
    det_months_to_goal: int | None = 0 if det_bal >= required_balance_for_goal else None
    for m in range(1, 121):
        det_bal = det_bal * (1.0 + eff_rate) + req.monthly_deposit
        if det_months_to_goal is None and det_bal >= required_balance_for_goal:
            det_months_to_goal = m

    # Monte Carlo bootstrap across `req.simulations` paths
    horizon = int(req.horizon_months)
    n_sims = int(req.simulations)
    balances_by_month: list[list[float]] = [[] for _ in range(horizon + 1)]
    max_dds: list[float] = []
    months_to_goal_samples: list[int] = []
    reached_within_horizon = 0

    for _ in range(n_sims):
        bal = float(req.starting_balance)
        peak = bal
        max_dd = 0.0
        reached_m: int | None = 0 if bal >= required_balance_for_goal else None
        balances_by_month[0].append(bal)

        for m in range(1, horizon + 1):
            dd_now = (peak - bal) / peak if peak > 0 else 0.0
            eff_risk_m = risk_frac * (throttle_mult if dd_now >= throttle_dd else 1.0)
            raw_r = rng.choice(EMPIRICAL_OOS_MONTHLY_R)
            m_ret = max(cap_frac, raw_r * eff_risk_m)
            bal = max(10.0, bal * (1.0 + m_ret) + req.monthly_deposit)
            if bal > peak:
                peak = bal
            dd_after = (peak - bal) / peak if peak > 0 else 0.0
            if dd_after > max_dd:
                max_dd = dd_after
            balances_by_month[m].append(bal)
            if reached_m is None and bal >= required_balance_for_goal:
                reached_m = m

        max_dds.append(max_dd * 100.0)
        if reached_m is not None:
            reached_within_horizon += 1
            months_to_goal_samples.append(reached_m)

    # Summarize percentile trajectories
    trajectory: list[dict[str, Any]] = []
    for m in range(0, horizon + 1):
        arr = sorted(balances_by_month[m])
        p10 = round(_percentile(arr, 10.0), 2)
        p50 = round(_percentile(arr, 50.0), 2)
        p90 = round(_percentile(arr, 90.0), 2)
        trajectory.append(
            {
                "month": m,
                "p10_balance": p10,
                "p50_balance": p50,
                "p90_balance": p90,
                "p50_monthly_income": round(p50 * eff_rate, 2),
            }
        )

    max_dds.sort()
    months_to_goal_samples.sort()
    end_p10 = trajectory[-1]["p10_balance"]
    end_p50 = trajectory[-1]["p50_balance"]
    end_p90 = trajectory[-1]["p90_balance"]

    return {
        "inputs": req.model_dump(),
        "oos_profile": {
            "sample_months": len(EMPIRICAL_OOS_MONTHLY_R),
            "avg_monthly_return_pct": round(avg_monthly_return * 100.0, 2),
            "median_monthly_return_pct": round(med_monthly_return * 100.0, 2),
            "green_months_pct": green_months_pct,
            "monthly_loss_cap_pct": round(abs(monthly_cap_pct), 2),
            "dd_throttling": f"{dd_throttle_threshold_pct:.1f}% -> {dd_throttle_multiplier:.1f}x",
        },
        "summary": {
            "current_monthly_power_usd": current_monthly_power,
            "required_balance_for_goal_usd": required_balance_for_goal,
            "deterministic_months_to_goal": det_months_to_goal,
            "prob_reach_goal_in_horizon_pct": round((reached_within_horizon / n_sims) * 100.0, 1),
            "median_months_to_goal": int(round(_percentile([float(x) for x in months_to_goal_samples], 50.0)))
            if months_to_goal_samples
            else None,
            "p10_end_balance_usd": end_p10,
            "p50_end_balance_usd": end_p50,
            "p90_end_balance_usd": end_p90,
            "p50_end_monthly_income_usd": round(end_p50 * eff_rate, 2),
            "median_max_dd_pct": round(_percentile(max_dds, 50.0), 2),
            "p90_max_dd_pct": round(_percentile(max_dds, 90.0), 2),
            "total_deposited_usd": round(req.starting_balance + req.monthly_deposit * horizon, 2),
        },
        "trajectory": trajectory,
    }
