"""Abstract base class for unified Backtest + Paper + Live strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Optional

from ..models import BarData, LifecycleStage, PositionInfo, SignalDecision, StrategyConfigItem, TickData


def parse_utc(iso_str: str) -> datetime:
    return datetime.fromisoformat(iso_str.replace("Z", "+00:00"))


def price_digits_for(price: float) -> int:
    """Infer safe broker display/rounding digits across Forex (5), Silver/JPY (3), Gold/Indices (2-3)."""
    a = abs(float(price))
    if a < 20.0:
        return 5
    if a < 500.0:
        return 3
    return 3


def trail_step_for(price: float) -> float:
    """Minimum price improvement before sending a trailing SL modification to MT5."""
    a = abs(float(price))
    if a < 20.0:
        return 0.0001
    if a < 500.0:
        return 0.005
    return 0.10


def compute_ema_series(values: list[float], span: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (span + 1.0)
    out = [float(values[0])]
    for v in values[1:]:
        out.append(alpha * float(v) + (1.0 - alpha) * out[-1])
    return out


def compute_rsi_series(values: list[float], period: int = 14) -> list[float]:
    if not values:
        return []
    gains = [0.0]
    losses = [0.0]
    for i in range(1, len(values)):
        diff = values[i] - values[i - 1]
        gains.append(diff if diff > 0 else 0.0)
        losses.append(-diff if diff < 0 else 0.0)
    avg_g = compute_ema_series(gains, period)
    avg_l = compute_ema_series(losses, period)
    out = []
    for g, l in zip(avg_g, avg_l):
        if l <= 1e-12:
            out.append(100.0 if g > 0 else 50.0)
        else:
            rs = g / l
            out.append(100.0 - (100.0 / (1.0 + rs)))
    return out


def compute_atr(bars: list[BarData], period: int = 14) -> float:
    if len(bars) < 2:
        return 10.0
    trs = [bars[0].high - bars[0].low]
    for i in range(1, len(bars)):
        hi, lo, prev_c = bars[i].high, bars[i].low, bars[i - 1].close
        trs.append(max(hi - lo, abs(hi - prev_c), abs(lo - prev_c)))
    return compute_ema_series(trs, period)[-1]


def compute_adx(bars: list[BarData], period: int = 14) -> float:
    """EMA-smoothed ADX matching research_lab/strategy_discovery.py exactly."""
    if len(bars) < period + 2:
        return 0.0
    trs = [bars[0].high - bars[0].low]
    plus_dm = [0.0]
    minus_dm = [0.0]
    for i in range(1, len(bars)):
        hi, lo, prev_c = bars[i].high, bars[i].low, bars[i - 1].close
        up = hi - bars[i - 1].high
        dn = bars[i - 1].low - lo
        trs.append(max(hi - lo, abs(hi - prev_c), abs(lo - prev_c)))
        plus_dm.append(up if (up > dn and up > 0.0) else 0.0)
        minus_dm.append(dn if (dn > up and dn > 0.0) else 0.0)
    atr_s = compute_ema_series(trs, period)
    pdm_s = compute_ema_series(plus_dm, period)
    mdm_s = compute_ema_series(minus_dm, period)
    dxs: list[float] = []
    for a, p, m in zip(atr_s, pdm_s, mdm_s):
        a_safe = a if a > 1e-12 else 1e-12
        p_di = 100.0 * p / a_safe
        m_di = 100.0 * m / a_safe
        denom = p_di + m_di
        dxs.append(100.0 * abs(p_di - m_di) / (denom if denom > 1e-12 else 1e-12))
    return compute_ema_series(dxs, period)[-1]


def compute_supertrend_series(
    bars: list[BarData], period: int = 10, mult: float = 3.0
) -> tuple[list[int], list[float], list[float]]:
    """Strictly causal SuperTrend returning (directions [+1/-1], upper_band, lower_band)."""
    n = len(bars)
    if n == 0:
        return [], [], []
    trs = [bars[0].high - bars[0].low]
    for i in range(1, n):
        hi, lo, prev_c = bars[i].high, bars[i].low, bars[i - 1].close
        trs.append(max(hi - lo, abs(hi - prev_c), abs(lo - prev_c)))
    atr_s = compute_ema_series(trs, period)

    upper = [0.0] * n
    lower = [0.0] * n
    direction = [1] * n
    for i in range(n):
        hl2 = (bars[i].high + bars[i].low) / 2.0
        ub = hl2 + mult * atr_s[i]
        lb = hl2 - mult * atr_s[i]
        if i == 0:
            upper[0], lower[0], direction[0] = ub, lb, 1
            continue
        upper[i] = ub if (ub < upper[i - 1] or bars[i - 1].close > upper[i - 1]) else upper[i - 1]
        lower[i] = lb if (lb > lower[i - 1] or bars[i - 1].close < lower[i - 1]) else lower[i - 1]
        if direction[i - 1] == 1:
            direction[i] = -1 if bars[i].close < lower[i] else 1
        else:
            direction[i] = 1 if bars[i].close > upper[i] else -1
    return direction, upper, lower


class BaseStrategy(ABC):
    strategy_id: str
    name: str
    name_ar: str
    description_ar: str
    timeframe: str
    higher_timeframe: Optional[str] = None
    magic: int
    default_symbols: list[str] = ["XAUUSD"]
    default_params: dict[str, Any]

    def __init__(
        self,
        params: Optional[dict[str, Any]] = None,
        enabled: bool = False,
        lifecycle_stage: LifecycleStage = LifecycleStage.HYPOTHESIS,
        symbols: Optional[list[str]] = None,
    ):
        self.params: dict[str, Any] = dict(self.default_params)
        if params:
            self.params.update(params)
        self.enabled = enabled
        self.lifecycle_stage = lifecycle_stage
        self.symbols: list[str] = list(symbols) if symbols else list(self.default_symbols)

    def to_config_item(self) -> StrategyConfigItem:
        return StrategyConfigItem(
            strategy_id=self.strategy_id,
            name=self.name,
            name_ar=self.name_ar,
            description_ar=self.description_ar,
            timeframe=self.timeframe,
            lifecycle_stage=self.lifecycle_stage,
            enabled=self.enabled,
            magic=self.magic,
            symbols=self.symbols,
            params=self.params,
        )

    def update_params(self, new_params: dict[str, Any]) -> None:
        for k, v in new_params.items():
            if k in self.default_params:
                expected_type = type(self.default_params[k])
                if expected_type is bool:
                    self.params[k] = bool(v)
                elif expected_type is int:
                    self.params[k] = int(v)
                elif expected_type is float:
                    self.params[k] = float(v)
                else:
                    self.params[k] = v

    @abstractmethod
    def evaluate(
        self,
        bars: list[BarData],
        current_tick: TickData,
        open_position: Optional[PositionInfo] = None,
        higher_tf_bars: Optional[list[BarData]] = None,
    ) -> SignalDecision:
        """Evaluate on closed bars (strictly no lookahead) and return a SignalDecision."""

    def compute_strategy_sl(
        self, bars: list[BarData], open_position: PositionInfo
    ) -> Optional[float]:
        """Optional strategy-native trailing stop (e.g. Chandelier ATR Trail), evaluated on closed bars."""
        return None

    def get_chart_overlays(self, bars: list[BarData]) -> list[dict[str, Any]]:
        """Optional horizontal price lines to display on the Web UI chart."""
        return []
