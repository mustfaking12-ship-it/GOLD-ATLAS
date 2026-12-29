"""Pydantic schemas and domain models for GOLD ATLAS Trader."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class BotMode(str, Enum):
    STOPPED = "STOPPED"
    PAPER = "PAPER"
    LIVE = "LIVE"


class LifecycleStage(str, Enum):
    HYPOTHESIS = "hypothesis"
    PAPER = "paper"
    VERIFIED = "verified"
    PAUSED = "paused"


class DecisionAction(str, Enum):
    ENTER_LONG = "ENTER_LONG"
    ENTER_SHORT = "ENTER_SHORT"
    EXIT = "EXIT"
    ABSTAIN = "ABSTAIN"
    RISK_BLOCKED = "RISK_BLOCKED"


class TickData(BaseModel):
    symbol: str
    bid: float
    ask: float
    mid: float
    spread_price: float
    spread_points: float
    timestamp_utc: str


class BarData(BaseModel):
    time_utc: str
    open: float
    high: float
    low: float
    close: float
    tick_volume: int = 0
    spread_points: int = 0


class SymbolSpec(BaseModel):
    name: str
    canonical_name: Optional[str] = None
    digits: int = 2
    point: float = 0.01
    contract_size: float = 100.0
    trade_tick_size: float = 0.01
    trade_tick_value: float = 1.0
    volume_min: float = 0.01
    volume_max: float = 100.0
    volume_step: float = 0.01
    stops_level: int = 0
    trade_mode: int = 4
    tradeable: bool = True


class AccountSnapshot(BaseModel):
    connected: bool = False
    mock_mode: bool = False
    login: Optional[int] = None
    server: str = ""
    company: str = ""
    currency: str = "USD"
    trade_mode: str = "UNKNOWN"  # DEMO, CONTEST, REAL, MOCK
    balance: float = 0.0
    equity: float = 0.0
    margin: float = 0.0
    margin_free: float = 0.0
    profit: float = 0.0
    leverage: int = 0
    trade_allowed: bool = False
    terminal_connected: bool = False
    last_error: Optional[str] = None


class PositionInfo(BaseModel):
    ticket: int
    mode: str  # PAPER or LIVE
    symbol: str
    direction: Literal["BUY", "SELL"]
    volume: float
    entry_price: float
    current_price: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    profit: float = 0.0
    swap: float = 0.0
    magic: int = 0
    strategy_id: str = ""
    comment: str = ""
    opened_at: str = ""


class OrderResult(BaseModel):
    success: bool
    ticket: Optional[int] = None
    requested_price: float = 0.0
    fill_price: float = 0.0
    slippage: float = 0.0
    retcode: int = 0
    message: str = ""


class SignalDecision(BaseModel):
    strategy_id: str
    action: DecisionAction
    direction: Optional[Literal["BUY", "SELL"]] = None
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    reason: str = ""
    invalidation_rule: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class RiskConfig(BaseModel):
    risk_per_trade_pct: float = Field(default=0.75, ge=0.05, le=5.0)
    fixed_lot_override: Optional[float] = Field(default=None, ge=0.01, le=50.0)
    max_daily_loss_pct: float = Field(default=2.0, ge=0.2, le=20.0)
    max_monthly_loss_pct: float = Field(default=5.0, ge=0.5, le=30.0)
    max_total_drawdown_pct: float = Field(default=10.0, ge=1.0, le=50.0)
    max_spread_points: float = Field(default=400.0, ge=1.0, le=2000.0)
    max_spread_atr_pct: float = Field(default=20.0, ge=1.0, le=100.0)
    max_open_positions: int = Field(default=4, ge=1, le=15)
    max_positions_per_symbol: int = Field(default=1, ge=1, le=5)
    prevent_strategy_overlap: bool = False
    enable_session_filter: bool = False
    session_start_utc: int = Field(default=7, ge=0, le=23)
    session_end_utc: int = Field(default=20, ge=0, le=23)
    default_slippage_points: int = Field(default=30, ge=1, le=200)
    allow_live_on_real_account: bool = False
    # Production-hardening controls
    enable_free_margin_check: bool = True
    min_free_margin_buffer_pct: float = Field(default=15.0, ge=0.0, le=80.0)
    max_quote_age_seconds: int = Field(default=90, ge=5, le=3600)
    enable_news_filter: bool = True
    news_blackout_before_min: int = Field(default=30, ge=0, le=240)
    news_blackout_after_min: int = Field(default=30, ge=0, le=240)
    enable_breakeven: bool = False
    breakeven_trigger_rr: float = Field(default=1.0, ge=0.3, le=5.0)
    breakeven_offset_usd: float = Field(default=0.20, ge=0.0, le=10.0)
    enable_trailing_stop: bool = False
    trailing_start_usd: float = Field(default=8.0, ge=0.5, le=100.0)
    trailing_distance_usd: float = Field(default=5.0, ge=0.5, le=100.0)
    # v4.0 Personal Account Shield & Growth Controls
    enable_floating_equity_guard: bool = True
    floating_daily_flatten_pct: float = Field(default=3.5, ge=0.5, le=20.0)
    floating_total_dd_flatten_pct: float = Field(default=7.5, ge=1.0, le=40.0)
    enable_dd_throttling: bool = True
    dd_throttle_threshold_pct: float = Field(default=3.0, ge=0.5, le=25.0)
    dd_throttle_multiplier: float = Field(default=0.5, ge=0.1, le=1.0)
    enable_min_lot_risk_cap: bool = True
    max_actual_risk_multiplier: float = Field(default=2.5, ge=1.2, le=10.0)
    monthly_goal_usd: float = Field(default=1000.0, ge=50.0, le=1_000_000.0)
    auto_resume_demo_live: bool = False  # Strictly DEMO-only opt-in; NEVER auto-resumes on REAL


class NewsEventCreate(BaseModel):
    title: str = Field(min_length=2, max_length=120)
    currency: str = Field(default="USD", max_length=10)
    impact: Literal["HIGH", "MEDIUM"] = "HIGH"
    event_time_utc: str  # ISO-8601 UTC string


class ClosedDealInfo(BaseModel):
    found: bool = False
    position_ticket: int
    close_price: float = 0.0
    profit: float = 0.0
    commission: float = 0.0
    swap: float = 0.0
    close_time_utc: str = ""
    close_reason: str = "Closed in MT5"


class TelegramConfig(BaseModel):
    enabled: bool = False
    bot_token: str = ""
    chat_id: str = ""
    notify_trades: bool = True
    notify_kill_switch: bool = True
    notify_signals: bool = False


class StrategyConfigItem(BaseModel):
    strategy_id: str
    name: str
    name_ar: str
    description_ar: str
    timeframe: str
    lifecycle_stage: LifecycleStage = LifecycleStage.HYPOTHESIS
    enabled: bool = False
    magic: int
    symbols: list[str] = Field(default_factory=lambda: ["XAUUSD"])
    params: dict[str, Any] = Field(default_factory=dict)


class StrategyUpdateRequest(BaseModel):
    enabled: Optional[bool] = None
    lifecycle_stage: Optional[LifecycleStage] = None
    symbols: Optional[list[str]] = None
    params: Optional[dict[str, Any]] = None


class ModeChangeRequest(BaseModel):
    mode: BotMode
    confirm_live: bool = False


class KillSwitchRequest(BaseModel):
    close_positions: bool = True
    reason: str = "Manual Kill Switch triggered from Web UI"


class BacktestRequest(BaseModel):
    strategy_id: str
    symbol: str = "XAUUSD"
    timeframe: Optional[str] = None
    days_back: int = Field(default=365, ge=10, le=5500)
    initial_balance: float = Field(default=10000.0, ge=100.0, le=10_000_000.0)
    risk_per_trade_pct: float = Field(default=0.5, ge=0.05, le=5.0)
    commission_per_oz: float = Field(default=0.10, ge=0.0, le=5.0)
    slippage_per_oz: float = Field(default=0.05, ge=0.0, le=5.0)
    swap_per_oz_night: float = Field(default=0.25, ge=0.0, le=5.0)
    spread_override_usd: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    params: Optional[dict[str, Any]] = None
    oos_split_pct: float = Field(default=0.30, ge=0.0, le=0.5)


class PortfolioPairItem(BaseModel):
    strategy_id: str
    symbol: str = "XAUUSD"


class PortfolioBacktestRequest(BaseModel):
    strategy_ids: list[str] = Field(
        default_factory=lambda: ["d1_macro_breakout", "h1_mtf_pullback", "d1_turn_of_month"],
    )
    pairs: Optional[list[PortfolioPairItem]] = None
    symbol: str = "XAUUSD"
    days_back: int = Field(default=3000, ge=30, le=5500)
    initial_balance: float = Field(default=1000.0, ge=100.0, le=10_000_000.0)
    risk_per_trade_pct: float = Field(default=0.75, ge=0.05, le=5.0)
    commission_per_oz: float = Field(default=0.10, ge=0.0, le=5.0)
    slippage_per_oz: float = Field(default=0.05, ge=0.0, le=5.0)
    swap_per_oz_night: float = Field(default=0.25, ge=0.0, le=5.0)
    prevent_overlap: bool = False
    prevent_same_symbol_overlap: bool = True
    monthly_loss_cap_pct: float = Field(default=5.0, ge=0.5, le=30.0)


class DemoSelfTestRequest(BaseModel):
    confirm_demo_test: bool = False
    volume: float = Field(default=0.01, ge=0.01, le=0.05)


class GoalSimulatorRequest(BaseModel):
    starting_balance: float = Field(default=1000.0, ge=100.0, le=10_000_000.0)
    monthly_deposit: float = Field(default=200.0, ge=0.0, le=50_000.0)
    risk_per_trade_pct: float = Field(default=0.75, ge=0.25, le=2.0)
    monthly_goal_usd: float = Field(default=1000.0, ge=50.0, le=100_000.0)
    horizon_months: int = Field(default=36, ge=6, le=120)
    simulations: int = Field(default=500, ge=100, le=2000)
