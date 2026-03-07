"""
SQLite database layer for trade history, P&L tracking, and bot state.

Stores all trades, signals, and daily summaries for reporting and analysis.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB_PATH = Path.home() / ".lmsr_bot" / "bot.db"


@dataclass
class TradeRecord:
    """A single recorded trade."""

    id: int | None
    timestamp: float
    condition_id: str
    market_question: str
    outcome: int  # 0=YES, 1=NO
    side: str  # BUY or SELL
    market_price: float
    true_prob: float
    edge: float
    expected_value: float
    kelly_fraction: float
    size_usdc: float
    order_id: str
    status: str  # FILLED, SIMULATED, FAILED
    pnl: float | None  # Set when position closes
    resolved: bool  # True when market resolves
    resolved_outcome: int | None  # Which outcome won
    resolved_pnl: float | None  # Final P&L after resolution


@dataclass
class DailySummary:
    """Daily performance summary."""

    date: str
    total_trades: int
    winning_trades: int
    losing_trades: int
    total_volume_usdc: float
    realized_pnl: float
    unrealized_pnl: float
    best_trade_pnl: float
    worst_trade_pnl: float
    avg_edge: float
    markets_traded: int


@dataclass
class BotStateRecord:
    """Persisted bot state."""

    is_running: bool
    started_at: float | None
    stopped_at: float | None
    total_trades: int
    total_pnl: float
    active_markets: list[str]
    config_json: str


class Database:
    """SQLite database for the LMSR bot."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    condition_id TEXT NOT NULL,
                    market_question TEXT DEFAULT '',
                    outcome INTEGER NOT NULL,
                    side TEXT NOT NULL,
                    market_price REAL NOT NULL,
                    true_prob REAL NOT NULL,
                    edge REAL NOT NULL,
                    expected_value REAL NOT NULL,
                    kelly_fraction REAL NOT NULL,
                    size_usdc REAL NOT NULL,
                    order_id TEXT DEFAULT '',
                    status TEXT DEFAULT 'PENDING',
                    pnl REAL,
                    resolved INTEGER DEFAULT 0,
                    resolved_outcome INTEGER,
                    resolved_pnl REAL
                );

                CREATE TABLE IF NOT EXISTS bot_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    is_running INTEGER DEFAULT 0,
                    started_at REAL,
                    stopped_at REAL,
                    total_trades INTEGER DEFAULT 0,
                    total_pnl REAL DEFAULT 0.0,
                    active_markets TEXT DEFAULT '[]',
                    config_json TEXT DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    data TEXT DEFAULT '{}'
                );

                INSERT OR IGNORE INTO bot_state (id) VALUES (1);

                CREATE INDEX IF NOT EXISTS idx_trades_timestamp ON trades(timestamp);
                CREATE INDEX IF NOT EXISTS idx_trades_condition ON trades(condition_id);
                CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
            """)

    # ------------------------------------------------------------------
    # Trades
    # ------------------------------------------------------------------
    def insert_trade(self, trade: TradeRecord) -> int:
        with self._conn() as conn:
            cursor = conn.execute(
                """INSERT INTO trades
                   (timestamp, condition_id, market_question, outcome, side,
                    market_price, true_prob, edge, expected_value, kelly_fraction,
                    size_usdc, order_id, status, pnl, resolved, resolved_outcome, resolved_pnl)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    trade.timestamp, trade.condition_id, trade.market_question,
                    trade.outcome, trade.side, trade.market_price, trade.true_prob,
                    trade.edge, trade.expected_value, trade.kelly_fraction,
                    trade.size_usdc, trade.order_id, trade.status,
                    trade.pnl, int(trade.resolved),
                    trade.resolved_outcome, trade.resolved_pnl,
                ),
            )
            return cursor.lastrowid

    def get_trades(
        self,
        limit: int = 100,
        offset: int = 0,
        condition_id: str | None = None,
        status: str | None = None,
    ) -> list[TradeRecord]:
        query = "SELECT * FROM trades WHERE 1=1"
        params: list = []
        if condition_id:
            query += " AND condition_id = ?"
            params.append(condition_id)
        if status:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_trade(r) for r in rows]

    def get_trade_count(self) -> int:
        with self._conn() as conn:
            row = conn.execute("SELECT COUNT(*) FROM trades").fetchone()
            return row[0]

    def update_trade_resolution(
        self, trade_id: int, resolved_outcome: int, resolved_pnl: float
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE trades SET resolved=1, resolved_outcome=?, resolved_pnl=? WHERE id=?",
                (resolved_outcome, resolved_pnl, trade_id),
            )

    # ------------------------------------------------------------------
    # Daily summary
    # ------------------------------------------------------------------
    def get_daily_summary(self, date_str: str | None = None) -> DailySummary:
        if date_str is None:
            date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        with self._conn() as conn:
            rows = conn.execute(
                """SELECT * FROM trades
                   WHERE date(timestamp, 'unixepoch') = ?""",
                (date_str,),
            ).fetchall()

        trades = [self._row_to_trade(r) for r in rows]
        if not trades:
            return DailySummary(
                date=date_str, total_trades=0, winning_trades=0,
                losing_trades=0, total_volume_usdc=0.0, realized_pnl=0.0,
                unrealized_pnl=0.0, best_trade_pnl=0.0, worst_trade_pnl=0.0,
                avg_edge=0.0, markets_traded=0,
            )

        resolved = [t for t in trades if t.resolved and t.resolved_pnl is not None]
        winning = [t for t in resolved if t.resolved_pnl > 0]
        losing = [t for t in resolved if t.resolved_pnl < 0]
        pnls = [t.resolved_pnl for t in resolved] or [0.0]
        unresolved = [t for t in trades if not t.resolved]

        return DailySummary(
            date=date_str,
            total_trades=len(trades),
            winning_trades=len(winning),
            losing_trades=len(losing),
            total_volume_usdc=sum(t.size_usdc for t in trades),
            realized_pnl=sum(pnls),
            unrealized_pnl=sum(t.size_usdc * t.edge for t in unresolved),
            best_trade_pnl=max(pnls),
            worst_trade_pnl=min(pnls),
            avg_edge=sum(t.edge for t in trades) / len(trades),
            markets_traded=len(set(t.condition_id for t in trades)),
        )

    def get_all_daily_summaries(self, days: int = 30) -> list[DailySummary]:
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT DISTINCT date(timestamp, 'unixepoch') as d
                   FROM trades
                   ORDER BY d DESC LIMIT ?""",
                (days,),
            ).fetchall()
        return [self.get_daily_summary(row[0]) for row in rows]

    # ------------------------------------------------------------------
    # Overall stats
    # ------------------------------------------------------------------
    def get_overall_stats(self) -> dict:
        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
            volume = conn.execute(
                "SELECT COALESCE(SUM(size_usdc), 0) FROM trades"
            ).fetchone()[0]
            resolved_count = conn.execute(
                "SELECT COUNT(*) FROM trades WHERE resolved=1"
            ).fetchone()[0]
            total_pnl = conn.execute(
                "SELECT COALESCE(SUM(resolved_pnl), 0) FROM trades WHERE resolved=1"
            ).fetchone()[0]
            winning = conn.execute(
                "SELECT COUNT(*) FROM trades WHERE resolved=1 AND resolved_pnl > 0"
            ).fetchone()[0]
            avg_edge = conn.execute(
                "SELECT COALESCE(AVG(edge), 0) FROM trades"
            ).fetchone()[0]
            markets = conn.execute(
                "SELECT COUNT(DISTINCT condition_id) FROM trades"
            ).fetchone()[0]

        win_rate = (winning / resolved_count * 100) if resolved_count > 0 else 0.0

        return {
            "total_trades": total,
            "resolved_trades": resolved_count,
            "total_volume_usdc": round(volume, 2),
            "total_pnl": round(total_pnl, 2),
            "winning_trades": winning,
            "losing_trades": resolved_count - winning,
            "win_rate": round(win_rate, 1),
            "avg_edge": round(avg_edge, 4),
            "markets_traded": markets,
        }

    # ------------------------------------------------------------------
    # Bot state
    # ------------------------------------------------------------------
    def get_bot_state(self) -> BotStateRecord:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM bot_state WHERE id=1").fetchone()
            return BotStateRecord(
                is_running=bool(row["is_running"]),
                started_at=row["started_at"],
                stopped_at=row["stopped_at"],
                total_trades=row["total_trades"],
                total_pnl=row["total_pnl"],
                active_markets=json.loads(row["active_markets"]),
                config_json=row["config_json"],
            )

    def set_bot_running(self, running: bool, markets: list[str] | None = None) -> None:
        now = time.time()
        with self._conn() as conn:
            if running:
                conn.execute(
                    "UPDATE bot_state SET is_running=1, started_at=?, active_markets=? WHERE id=1",
                    (now, json.dumps(markets or [])),
                )
            else:
                conn.execute(
                    "UPDATE bot_state SET is_running=0, stopped_at=? WHERE id=1",
                    (now,),
                )

    def update_bot_stats(self, total_trades: int, total_pnl: float) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE bot_state SET total_trades=?, total_pnl=? WHERE id=1",
                (total_trades, round(total_pnl, 2)),
            )

    def save_config(self, config_json: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE bot_state SET config_json=? WHERE id=1",
                (config_json,),
            )

    # ------------------------------------------------------------------
    # Events / audit log
    # ------------------------------------------------------------------
    def log_event(self, event_type: str, message: str, data: dict | None = None) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO events (timestamp, event_type, message, data) VALUES (?, ?, ?, ?)",
                (time.time(), event_type, message, json.dumps(data or {})),
            )

    def get_events(self, limit: int = 50) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM events ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "timestamp": r["timestamp"],
                    "datetime": datetime.fromtimestamp(r["timestamp"], tz=timezone.utc).isoformat(),
                    "event_type": r["event_type"],
                    "message": r["message"],
                    "data": json.loads(r["data"]),
                }
                for r in rows
            ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_trade(row: sqlite3.Row) -> TradeRecord:
        return TradeRecord(
            id=row["id"],
            timestamp=row["timestamp"],
            condition_id=row["condition_id"],
            market_question=row["market_question"],
            outcome=row["outcome"],
            side=row["side"],
            market_price=row["market_price"],
            true_prob=row["true_prob"],
            edge=row["edge"],
            expected_value=row["expected_value"],
            kelly_fraction=row["kelly_fraction"],
            size_usdc=row["size_usdc"],
            order_id=row["order_id"],
            status=row["status"],
            pnl=row["pnl"],
            resolved=bool(row["resolved"]),
            resolved_outcome=row["resolved_outcome"],
            resolved_pnl=row["resolved_pnl"],
        )
