"""Strategy registry with SQLite config persistence."""

from __future__ import annotations

from typing import Optional

from ..database import Database
from ..models import LifecycleStage, StrategyConfigItem, StrategyUpdateRequest
from .base import BaseStrategy
from .d1_ibs_rsi2_combo import D1IBSRSI2ComboStrategy
from .d1_macro_breakout import D1MacroBreakoutStrategy
from .d1_rsi2_dip_buy import D1RSI2DipBuyStrategy
from .d1_turn_of_month import D1TurnOfMonthStrategy
from .d1_turnaround_tuesday import D1TurnaroundTuesdayStrategy
from .donchian_h4 import DonchianH4Strategy
from .h1_donchian_adx_daytrade import H1DonchianADXDayTradeStrategy
from .h1_keltner_adx_daytrade import H1KeltnerADXDayTradeStrategy
from .h1_mtf_pullback import H1MTFPullbackStrategy
from .h1_supertrend_adx_daytrade import H1SuperTrendADXDayTradeStrategy
from .h4_donchian_bidir_adx import H4DonchianBiDirADXStrategy
from .h4_donchian_regime import H4DonchianRegimeStrategy
from .h4_rsi3_snapback import H4RSI3SnapbackStrategy
from .m30_keltner_adx_scalp import M30KeltnerADXScalpStrategy
from .orb_strategy import OpeningRangeBreakoutStrategy
from .vol_compression import VolatilityCompressionStrategy
from .vwap_ema_scalp_m15 import VWAPEMAScalpM15Strategy

STRATEGY_CLASSES: dict[str, type[BaseStrategy]] = {
    "h1_donchian_adx_daytrade": H1DonchianADXDayTradeStrategy,
    "h1_supertrend_adx_daytrade": H1SuperTrendADXDayTradeStrategy,
    "h1_keltner_adx_daytrade": H1KeltnerADXDayTradeStrategy,
    "m30_keltner_adx_scalp": M30KeltnerADXScalpStrategy,
    "h4_donchian_bidir_adx": H4DonchianBiDirADXStrategy,
    "vwap_ema_scalp_m15": VWAPEMAScalpM15Strategy,
    "h4_donchian_regime": H4DonchianRegimeStrategy,
    "d1_ibs_rsi2_combo": D1IBSRSI2ComboStrategy,
    "d1_turnaround_tuesday": D1TurnaroundTuesdayStrategy,
    "h4_rsi3_snapback": H4RSI3SnapbackStrategy,
    "d1_macro_breakout": D1MacroBreakoutStrategy,
    "h1_mtf_pullback": H1MTFPullbackStrategy,
    "d1_turn_of_month": D1TurnOfMonthStrategy,
    "d1_rsi2_dip_buy": D1RSI2DipBuyStrategy,
    "orb_ny": OpeningRangeBreakoutStrategy,
    "donchian_h4": DonchianH4Strategy,
    "vol_compression_m15": VolatilityCompressionStrategy,
}

VALIDATED_DEFAULT_IDS = {
    "h1_donchian_adx_daytrade",
    "h1_supertrend_adx_daytrade",
    "h4_donchian_bidir_adx",
    "h4_donchian_regime",
    "d1_ibs_rsi2_combo",
    "d1_turnaround_tuesday",
    "h4_rsi3_snapback",
    "d1_rsi2_dip_buy",
    "d1_macro_breakout",
    "h1_mtf_pullback",
    "d1_turn_of_month",
}


class StrategyRegistry:
    def __init__(self, db: Database):
        self.db = db
        self._strategies: dict[str, BaseStrategy] = {}
        self._load()

    def _load(self) -> None:
        saved = self.db.get_setting("strategies", {}) or {}
        for sid, cls in STRATEGY_CLASSES.items():
            cfg = saved.get(sid, {})
            default_stage = LifecycleStage.PAPER.value if sid in VALIDATED_DEFAULT_IDS else LifecycleStage.HYPOTHESIS.value
            stage_raw = cfg.get("lifecycle_stage", default_stage)
            try:
                stage = LifecycleStage(stage_raw)
            except ValueError:
                stage = LifecycleStage.HYPOTHESIS
            default_enabled = sid in {
                "h1_donchian_adx_daytrade",
                "h1_supertrend_adx_daytrade",
                "m30_keltner_adx_scalp",
                "h4_donchian_bidir_adx",
                "vwap_ema_scalp_m15",
                "d1_ibs_rsi2_combo",
                "d1_turnaround_tuesday",
                "h4_rsi3_snapback",
                "d1_macro_breakout",
                "h1_mtf_pullback",
                "d1_turn_of_month",
            }
            self._strategies[sid] = cls(
                params=cfg.get("params"),
                enabled=bool(cfg.get("enabled", default_enabled)),
                lifecycle_stage=stage,
                symbols=cfg.get("symbols"),
            )

    def _save(self) -> None:
        payload = {
            sid: {
                "enabled": s.enabled,
                "lifecycle_stage": s.lifecycle_stage.value,
                "symbols": s.symbols,
                "params": s.params,
            }
            for sid, s in self._strategies.items()
        }
        self.db.set_setting("strategies", payload)

    def list_items(self) -> list[StrategyConfigItem]:
        return [s.to_config_item() for s in self._strategies.values()]

    def get(self, strategy_id: str) -> Optional[BaseStrategy]:
        return self._strategies.get(strategy_id)

    def enabled_strategies(self) -> list[BaseStrategy]:
        return [s for s in self._strategies.values() if s.enabled]

    def active_symbols(self) -> list[str]:
        syms: list[str] = []
        for s in self.enabled_strategies():
            for sym in s.symbols:
                if sym not in syms:
                    syms.append(sym)
        return syms

    def update(self, strategy_id: str, req: StrategyUpdateRequest) -> StrategyConfigItem:
        strat = self._strategies.get(strategy_id)
        if strat is None:
            raise KeyError(f"Unknown strategy: {strategy_id}")
        if req.enabled is not None:
            strat.enabled = req.enabled
        if req.lifecycle_stage is not None:
            strat.lifecycle_stage = req.lifecycle_stage
        if req.symbols is not None:
            clean = [s.strip().upper() for s in req.symbols if s.strip()]
            if clean:
                strat.symbols = list(dict.fromkeys(clean))
        if req.params is not None:
            strat.update_params(req.params)
        self._save()
        return strat.to_config_item()

    def instantiate_for_backtest(self, strategy_id: str, params_override: Optional[dict] = None) -> BaseStrategy:
        cls = STRATEGY_CLASSES.get(strategy_id)
        if cls is None:
            raise KeyError(f"Unknown strategy: {strategy_id}")
        live_instance = self._strategies.get(strategy_id)
        merged = dict(live_instance.params) if live_instance else dict(cls.default_params)
        if params_override:
            merged.update(params_override)
        return cls(params=merged, enabled=True)
