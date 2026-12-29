"""SQLite persistence layer for settings, trades, Decision Journal, and backtests."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Optional

from .config import DB_PATH
from .models import utc_now_iso


class Database:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS kv_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mode TEXT NOT NULL,
                    ticket INTEGER NOT NULL,
                    strategy_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    volume REAL NOT NULL,
                    requested_price REAL NOT NULL,
                    fill_price REAL NOT NULL,
                    slippage REAL NOT NULL DEFAULT 0.0,
                    stop_loss REAL,
                    take_profit REAL,
                    close_price REAL,
                    commission REAL NOT NULL DEFAULT 0.0,
                    swap REAL NOT NULL DEFAULT 0.0,
                    pnl REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL,
                    opened_at TEXT NOT NULL,
                    closed_at TEXT,
                    close_reason TEXT DEFAULT '',
                    magic INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status);
                CREATE INDEX IF NOT EXISTS idx_trades_opened ON trades(opened_at DESC);

                CREATE TABLE IF NOT EXISTS decision_journal (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    action TEXT NOT NULL,
                    direction TEXT,
                    bid REAL,
                    ask REAL,
                    spread_points REAL,
                    stop_loss REAL,
                    take_profit REAL,
                    reason TEXT NOT NULL DEFAULT '',
                    invalidation_rule TEXT NOT NULL DEFAULT '',
                    risk_approved INTEGER NOT NULL DEFAULT 1,
                    risk_reason TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_journal_ts ON decision_journal(timestamp_utc DESC);

                CREATE TABLE IF NOT EXISTS backtest_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    config_sha256 TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    equity_curve_json TEXT NOT NULL,
                    trades_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS news_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    currency TEXT NOT NULL DEFAULT 'USD',
                    impact TEXT NOT NULL DEFAULT 'HIGH',
                    event_time_utc TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'manual',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_news_time ON news_events(event_time_utc);
                """
            )
            # Safe additive migration: account_login column on trades so multi-broker PnL stats stay cleanly separated
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(trades)").fetchall()}
            if "account_login" not in cols:
                conn.execute("ALTER TABLE trades ADD COLUMN account_login INTEGER NOT NULL DEFAULT 0")

    # --- Settings KV ---
    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value_json FROM kv_settings WHERE key = ?", (key,)).fetchone()
            if not row:
                return default
            return json.loads(row["value_json"])

    def set_setting(self, key: str, value: Any) -> None:
        now = utc_now_iso()
        payload = json.dumps(value, ensure_ascii=False)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO kv_settings(key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (key, payload, now),
            )

    # --- Trades ---
    def insert_trade(self, trade: dict[str, Any]) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO trades (
                    mode, ticket, strategy_id, symbol, direction, volume,
                    requested_price, fill_price, slippage, stop_loss, take_profit,
                    close_price, commission, swap, pnl, status, opened_at, closed_at,
                    close_reason, magic, account_login
                ) VALUES (
                    :mode, :ticket, :strategy_id, :symbol, :direction, :volume,
                    :requested_price, :fill_price, :slippage, :stop_loss, :take_profit,
                    :close_price, :commission, :swap, :pnl, :status, :opened_at, :closed_at,
                    :close_reason, :magic, :account_login
                )
                """,
                {
                    "mode": trade["mode"],
                    "ticket": int(trade["ticket"]),
                    "strategy_id": trade["strategy_id"],
                    "symbol": trade["symbol"],
                    "direction": trade["direction"],
                    "volume": float(trade["volume"]),
                    "requested_price": float(trade["requested_price"]),
                    "fill_price": float(trade["fill_price"]),
                    "slippage": float(trade.get("slippage", 0.0)),
                    "stop_loss": trade.get("stop_loss"),
                    "take_profit": trade.get("take_profit"),
                    "close_price": trade.get("close_price"),
                    "commission": float(trade.get("commission", 0.0)),
                    "swap": float(trade.get("swap", 0.0)),
                    "pnl": float(trade.get("pnl", 0.0)),
                    "status": trade.get("status", "OPEN"),
                    "opened_at": trade.get("opened_at", utc_now_iso()),
                    "closed_at": trade.get("closed_at"),
                    "close_reason": trade.get("close_reason", ""),
                    "magic": int(trade.get("magic", 0)),
                    "account_login": int(trade.get("account_login") or 0),
                },
            )
            return int(cur.lastrowid)

    def close_trade_by_ticket(
        self,
        ticket: int,
        mode: str,
        close_price: float,
        pnl: float,
        close_reason: str = "",
        commission: float = 0.0,
        swap: float = 0.0,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE trades
                SET status = 'CLOSED',
                    close_price = ?,
                    pnl = ?,
                    commission = ?,
                    swap = ?,
                    closed_at = ?,
                    close_reason = ?
                WHERE ticket = ? AND mode = ? AND status = 'OPEN'
                """,
                (close_price, pnl, commission, swap, utc_now_iso(), close_reason, ticket, mode),
            )

    def get_open_paper_trades(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trades WHERE mode = 'PAPER' AND status = 'OPEN' ORDER BY opened_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_open_live_trades(self, account_login: Optional[int] = None) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if account_login:
                rows = conn.execute(
                    "SELECT * FROM trades WHERE mode = 'LIVE' AND status = 'OPEN' AND (account_login = ? OR account_login = 0) ORDER BY opened_at DESC",
                    (int(account_login),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM trades WHERE mode = 'LIVE' AND status = 'OPEN' ORDER BY opened_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def update_trade_sl_tp(
        self, ticket: int, mode: str, stop_loss: Optional[float], take_profit: Optional[float]
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE trades
                SET stop_loss = ?, take_profit = ?
                WHERE ticket = ? AND mode = ? AND status = 'OPEN'
                """,
                (stop_loss, take_profit, ticket, mode),
            )

    def get_trades(self, limit: int = 100, mode: Optional[str] = None, status: Optional[str] = None) -> list[dict[str, Any]]:
        clauses, params = [], []
        if mode:
            clauses.append("mode = ?")
            params.append(mode)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._lock, self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM trades {where} ORDER BY opened_at DESC LIMIT ?", params).fetchall()
            return [dict(r) for r in rows]

    def get_daily_realized_pnl(self, mode: str, utc_date_prefix: str, account_login: Optional[int] = None) -> float:
        with self._lock, self._connect() as conn:
            if account_login:
                row = conn.execute(
                    """
                    SELECT COALESCE(SUM(pnl), 0.0) AS total
                    FROM trades
                    WHERE mode = ? AND status = 'CLOSED' AND closed_at LIKE ? AND account_login = ?
                    """,
                    (mode, f"{utc_date_prefix}%", int(account_login)),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT COALESCE(SUM(pnl), 0.0) AS total
                    FROM trades
                    WHERE mode = ? AND status = 'CLOSED' AND closed_at LIKE ?
                    """,
                    (mode, f"{utc_date_prefix}%"),
                ).fetchone()
            return float(row["total"]) if row else 0.0

    def get_monthly_realized_pnl(self, mode: str, utc_month_prefix: str, account_login: Optional[int] = None) -> float:
        with self._lock, self._connect() as conn:
            if account_login:
                row = conn.execute(
                    """
                    SELECT COALESCE(SUM(pnl), 0.0) AS total
                    FROM trades
                    WHERE mode = ? AND status = 'CLOSED' AND closed_at LIKE ? AND account_login = ?
                    """,
                    (mode, f"{utc_month_prefix}%", int(account_login)),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT COALESCE(SUM(pnl), 0.0) AS total
                    FROM trades
                    WHERE mode = ? AND status = 'CLOSED' AND closed_at LIKE ?
                    """,
                    (mode, f"{utc_month_prefix}%"),
                ).fetchone()
            return float(row["total"]) if row else 0.0

    def get_strategy_today_stats(
        self,
        mode: str,
        strategy_id: str,
        symbol: str,
        utc_date_prefix: str,
        account_login: Optional[int] = None,
    ) -> tuple[int, Optional[str]]:
        """Return (trades_opened_today, latest_losing_trade_closed_at_iso) for anti-chop & cooldown checks."""
        with self._lock, self._connect() as conn:
            if mode == "LIVE" and account_login:
                cnt_row = conn.execute(
                    """
                    SELECT COUNT(*) AS n
                    FROM trades
                    WHERE mode = ? AND strategy_id = ? AND UPPER(symbol) = UPPER(?) AND opened_at LIKE ? AND account_login = ?
                    """,
                    (mode, strategy_id, symbol, f"{utc_date_prefix}%", int(account_login)),
                ).fetchone()
                loss_row = conn.execute(
                    """
                    SELECT closed_at
                    FROM trades
                    WHERE mode = ? AND strategy_id = ? AND UPPER(symbol) = UPPER(?)
                      AND status = 'CLOSED' AND pnl < 0 AND closed_at IS NOT NULL AND account_login = ?
                    ORDER BY closed_at DESC LIMIT 1
                    """,
                    (mode, strategy_id, symbol, int(account_login)),
                ).fetchone()
            else:
                cnt_row = conn.execute(
                    """
                    SELECT COUNT(*) AS n
                    FROM trades
                    WHERE mode = ? AND strategy_id = ? AND UPPER(symbol) = UPPER(?) AND opened_at LIKE ?
                    """,
                    (mode, strategy_id, symbol, f"{utc_date_prefix}%"),
                ).fetchone()
                loss_row = conn.execute(
                    """
                    SELECT closed_at
                    FROM trades
                    WHERE mode = ? AND strategy_id = ? AND UPPER(symbol) = UPPER(?)
                      AND status = 'CLOSED' AND pnl < 0 AND closed_at IS NOT NULL
                    ORDER BY closed_at DESC LIMIT 1
                    """,
                    (mode, strategy_id, symbol),
                ).fetchone()
            return (int(cnt_row["n"]) if cnt_row else 0, str(loss_row["closed_at"]) if loss_row else None)

    # --- Decision Journal ---
    def log_decision(self, entry: dict[str, Any]) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO decision_journal (
                    timestamp_utc, mode, strategy_id, symbol, action, direction,
                    bid, ask, spread_points, stop_loss, take_profit,
                    reason, invalidation_rule, risk_approved, risk_reason, metadata_json
                ) VALUES (
                    :timestamp_utc, :mode, :strategy_id, :symbol, :action, :direction,
                    :bid, :ask, :spread_points, :stop_loss, :take_profit,
                    :reason, :invalidation_rule, :risk_approved, :risk_reason, :metadata_json
                )
                """,
                {
                    "timestamp_utc": entry.get("timestamp_utc", utc_now_iso()),
                    "mode": entry["mode"],
                    "strategy_id": entry["strategy_id"],
                    "symbol": entry["symbol"],
                    "action": entry["action"],
                    "direction": entry.get("direction"),
                    "bid": entry.get("bid"),
                    "ask": entry.get("ask"),
                    "spread_points": entry.get("spread_points"),
                    "stop_loss": entry.get("stop_loss"),
                    "take_profit": entry.get("take_profit"),
                    "reason": entry.get("reason", ""),
                    "invalidation_rule": entry.get("invalidation_rule", ""),
                    "risk_approved": 1 if entry.get("risk_approved", True) else 0,
                    "risk_reason": entry.get("risk_reason", ""),
                    "metadata_json": json.dumps(entry.get("metadata", {}), ensure_ascii=False),
                },
            )
            return int(cur.lastrowid)

    def get_journal(self, limit: int = 100, strategy_id: Optional[str] = None) -> list[dict[str, Any]]:
        clauses, params = [], []
        if strategy_id:
            clauses.append("strategy_id = ?")
            params.append(strategy_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM decision_journal {where} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["risk_approved"] = bool(d["risk_approved"])
                d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
                out.append(d)
            return out

    # --- Backtest Runs ---
    def save_backtest_run(self, run: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO backtest_runs (
                    run_id, created_at, strategy_id, symbol, timeframe,
                    start_date, end_date, params_json, config_sha256,
                    metrics_json, equity_curve_json, trades_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run["run_id"],
                    run.get("created_at", utc_now_iso()),
                    run["strategy_id"],
                    run["symbol"],
                    run["timeframe"],
                    run["start_date"],
                    run["end_date"],
                    json.dumps(run["params"], ensure_ascii=False),
                    run["config_sha256"],
                    json.dumps(run["metrics"], ensure_ascii=False),
                    json.dumps(run["equity_curve"], ensure_ascii=False),
                    json.dumps(run["trades"], ensure_ascii=False),
                ),
            )

    def list_backtest_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, created_at, strategy_id, symbol, timeframe,
                       start_date, end_date, params_json, config_sha256, metrics_json
                FROM backtest_runs
                ORDER BY created_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["params"] = json.loads(d.pop("params_json"))
                d["metrics"] = json.loads(d.pop("metrics_json"))
                out.append(d)
            return out

    def get_backtest_run(self, run_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            r = conn.execute("SELECT * FROM backtest_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not r:
                return None
            d = dict(r)
            d["params"] = json.loads(d.pop("params_json"))
            d["metrics"] = json.loads(d.pop("metrics_json"))
            d["equity_curve"] = json.loads(d.pop("equity_curve_json"))
            d["trades"] = json.loads(d.pop("trades_json"))
            return d

    # --- News Events Calendar ---
    def add_news_event(
        self, title: str, event_time_utc: str, currency: str = "USD", impact: str = "HIGH", source: str = "manual"
    ) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO news_events (title, currency, impact, event_time_utc, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (title, currency.upper(), impact.upper(), event_time_utc, source, utc_now_iso()),
            )
            return int(cur.lastrowid)

    def delete_news_event(self, event_id: int) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM news_events WHERE id = ?", (event_id,))
            return cur.rowcount > 0

    def list_news_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM news_events ORDER BY event_time_utc ASC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def replace_seeded_news_events(self, events: list[dict[str, Any]], source: str = "feed") -> int:
        with self._lock, self._connect() as conn:
            if source == "feed":
                conn.execute("DELETE FROM news_events WHERE source IN ('feed', 'template')")
            else:
                conn.execute("DELETE FROM news_events WHERE source = ?", (source,))
            now = utc_now_iso()
            for ev in events:
                conn.execute(
                    """
                    INSERT INTO news_events (title, currency, impact, event_time_utc, source, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev["title"],
                        ev.get("currency", "USD").upper(),
                        ev.get("impact", "HIGH").upper(),
                        ev["event_time_utc"],
                        source,
                        now,
                    ),
                )
            return len(events)
