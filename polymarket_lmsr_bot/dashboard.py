"""
Web Dashboard — Flask application for managing the LMSR trading bot.

Provides:
- Start/Stop bot controls
- Live status overview
- Trade history with filtering
- Daily P&L reports
- Overall performance stats
- Configuration management
- Event/audit log
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone

from flask import Flask, jsonify, render_template, request

from .bot import LMSRBot
from .config import BotConfig
from .database import Database, TradeRecord

app = Flask(__name__)

# Global state — initialized by create_app()
_db: Database | None = None
_bot: LMSRBot | None = None
_bot_thread: threading.Thread | None = None
_config: BotConfig | None = None


def create_app(config: BotConfig | None = None, db_path: str | None = None) -> Flask:
    """Create and configure the Flask dashboard application."""
    global _db, _config

    _config = config or BotConfig()
    _db = Database(db_path)

    return app


# ======================================================================
# Pages
# ======================================================================


@app.route("/")
def index():
    """Main dashboard page."""
    db = _get_db()
    state = db.get_bot_state()
    stats = db.get_overall_stats()
    recent_trades = db.get_trades(limit=10)
    events = db.get_events(limit=10)

    return render_template(
        "dashboard.html",
        bot_state=state,
        stats=stats,
        recent_trades=recent_trades,
        events=events,
        config=_config,
        now=datetime.now(timezone.utc),
    )


@app.route("/trades")
def trades_page():
    """Trade history page with filtering and pagination."""
    db = _get_db()
    page = request.args.get("page", 1, type=int)
    per_page = request.args.get("per_page", 25, type=int)
    market_filter = request.args.get("market", None)
    status_filter = request.args.get("status", None)

    offset = (page - 1) * per_page
    trades = db.get_trades(
        limit=per_page, offset=offset,
        condition_id=market_filter, status=status_filter,
    )
    total = db.get_trade_count()
    total_pages = max(1, (total + per_page - 1) // per_page)

    return render_template(
        "trades.html",
        trades=trades,
        page=page,
        total_pages=total_pages,
        total_trades=total,
        market_filter=market_filter or "",
        status_filter=status_filter or "",
    )


@app.route("/reports")
def reports_page():
    """Daily and overall performance reports."""
    db = _get_db()
    days = request.args.get("days", 30, type=int)
    daily_summaries = db.get_all_daily_summaries(days=days)
    stats = db.get_overall_stats()

    return render_template(
        "reports.html",
        daily_summaries=daily_summaries,
        stats=stats,
        days=days,
    )


@app.route("/settings")
def settings_page():
    """Bot settings management."""
    return render_template("settings.html", config=_config)


# ======================================================================
# API Endpoints
# ======================================================================


@app.route("/api/status")
def api_status():
    """Get current bot status."""
    db = _get_db()
    state = db.get_bot_state()
    stats = db.get_overall_stats()
    return jsonify({
        "is_running": state.is_running,
        "started_at": state.started_at,
        "stopped_at": state.stopped_at,
        "active_markets": state.active_markets,
        "stats": stats,
        "uptime_seconds": (time.time() - state.started_at) if state.is_running and state.started_at else 0,
    })


@app.route("/api/start", methods=["POST"])
def api_start():
    """Start the trading bot."""
    global _bot, _bot_thread

    db = _get_db()
    config = _get_config()
    state = db.get_bot_state()

    if state.is_running:
        return jsonify({"error": "Bot is already running"}), 400

    data = request.get_json(silent=True) or {}
    markets = data.get("markets", config.markets)

    if not markets:
        return jsonify({"error": "No markets specified"}), 400

    # Apply any config overrides from the request
    if "kelly" in data:
        config.kelly_fraction = float(data["kelly"])
    if "bankroll" in data:
        config.bankroll_usdc = float(data["bankroll"])
    if "dry_run" in data:
        config.dry_run = bool(data["dry_run"])

    # Create and start the bot
    _bot = LMSRBot(config)
    for cid in markets:
        _bot.add_market(cid)

    # Attach database recording to the bot
    _attach_db_recording(_bot, db)

    db.set_bot_running(True, markets=markets)
    db.save_config(json.dumps({
        "kelly_fraction": config.kelly_fraction,
        "bankroll_usdc": config.bankroll_usdc,
        "dry_run": config.dry_run,
        "max_position_usdc": config.max_position_usdc,
        "max_daily_loss_usdc": config.max_daily_loss_usdc,
        "min_edge": config.min_edge,
    }))
    db.log_event("BOT_START", f"Bot started with {len(markets)} market(s)", {
        "markets": markets, "dry_run": config.dry_run,
    })

    _bot_thread = threading.Thread(target=_bot.run, daemon=True)
    _bot_thread.start()

    return jsonify({"status": "started", "markets": markets, "dry_run": config.dry_run})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    """Stop the trading bot."""
    global _bot, _bot_thread

    db = _get_db()

    if _bot is None:
        return jsonify({"error": "Bot is not running"}), 400

    _bot.stop()
    db.set_bot_running(False)
    db.log_event("BOT_STOP", "Bot stopped by user")

    _bot = None
    _bot_thread = None

    return jsonify({"status": "stopped"})


@app.route("/api/trades")
def api_trades():
    """Get trade history as JSON."""
    db = _get_db()
    limit = request.args.get("limit", 50, type=int)
    offset = request.args.get("offset", 0, type=int)
    market = request.args.get("market", None)

    trades = db.get_trades(limit=limit, offset=offset, condition_id=market)
    return jsonify({
        "trades": [_trade_to_dict(t) for t in trades],
        "total": db.get_trade_count(),
    })


@app.route("/api/reports/daily")
def api_daily_reports():
    """Get daily performance summaries."""
    db = _get_db()
    days = request.args.get("days", 30, type=int)
    summaries = db.get_all_daily_summaries(days=days)
    return jsonify({
        "summaries": [
            {
                "date": s.date,
                "total_trades": s.total_trades,
                "winning_trades": s.winning_trades,
                "losing_trades": s.losing_trades,
                "total_volume_usdc": round(s.total_volume_usdc, 2),
                "realized_pnl": round(s.realized_pnl, 2),
                "unrealized_pnl": round(s.unrealized_pnl, 2),
                "best_trade_pnl": round(s.best_trade_pnl, 2),
                "worst_trade_pnl": round(s.worst_trade_pnl, 2),
                "avg_edge": round(s.avg_edge, 4),
                "markets_traded": s.markets_traded,
            }
            for s in summaries
        ]
    })


@app.route("/api/stats")
def api_stats():
    """Get overall performance statistics."""
    db = _get_db()
    return jsonify(db.get_overall_stats())


@app.route("/api/events")
def api_events():
    """Get recent events/audit log."""
    db = _get_db()
    limit = request.args.get("limit", 50, type=int)
    return jsonify({"events": db.get_events(limit=limit)})


@app.route("/api/config", methods=["GET", "POST"])
def api_config():
    """Get or update bot configuration."""
    config = _get_config()

    if request.method == "GET":
        return jsonify({
            "dry_run": config.dry_run,
            "kelly_fraction": config.kelly_fraction,
            "bankroll_usdc": config.bankroll_usdc,
            "max_position_usdc": config.max_position_usdc,
            "max_daily_loss_usdc": config.max_daily_loss_usdc,
            "min_edge": config.min_edge,
            "poll_interval_seconds": config.poll_interval_seconds,
            "lmsr_liquidity_b": config.lmsr_liquidity_b,
            "markets": config.markets,
        })

    data = request.get_json(silent=True) or {}
    if "kelly_fraction" in data:
        config.kelly_fraction = float(data["kelly_fraction"])
    if "bankroll_usdc" in data:
        config.bankroll_usdc = float(data["bankroll_usdc"])
    if "max_position_usdc" in data:
        config.max_position_usdc = float(data["max_position_usdc"])
    if "max_daily_loss_usdc" in data:
        config.max_daily_loss_usdc = float(data["max_daily_loss_usdc"])
    if "min_edge" in data:
        config.min_edge = float(data["min_edge"])
    if "dry_run" in data:
        config.dry_run = bool(data["dry_run"])
    if "markets" in data:
        config.markets = list(data["markets"])

    db = _get_db()
    db.log_event("CONFIG_UPDATE", "Configuration updated", data)

    return jsonify({"status": "updated"})


# ======================================================================
# Helpers
# ======================================================================


def _get_db() -> Database:
    if _db is None:
        raise RuntimeError("Database not initialized. Call create_app() first.")
    return _db


def _get_config() -> BotConfig:
    if _config is None:
        raise RuntimeError("Config not initialized. Call create_app() first.")
    return _config


def _attach_db_recording(bot: LMSRBot, db: Database) -> None:
    """Monkey-patch the bot to record trades to the database."""
    original_execute = bot._execute_signal

    def recording_execute(signal):
        original_execute(signal)
        trade = TradeRecord(
            id=None,
            timestamp=signal.timestamp,
            condition_id=signal.condition_id,
            market_question="",
            outcome=signal.outcome,
            side=signal.side.value,
            market_price=signal.market_price,
            true_prob=signal.true_prob,
            edge=signal.sizing.edge,
            expected_value=signal.sizing.expected_value,
            kelly_fraction=signal.sizing.kelly_fraction,
            size_usdc=signal.sizing.recommended_usdc,
            order_id="",
            status="SIMULATED" if bot.config.dry_run else "FILLED",
            pnl=None,
            resolved=False,
            resolved_outcome=None,
            resolved_pnl=None,
        )
        db.insert_trade(trade)
        total = db.get_trade_count()
        stats = db.get_overall_stats()
        db.update_bot_stats(total, stats["total_pnl"])

    bot._execute_signal = recording_execute


def _trade_to_dict(t: TradeRecord) -> dict:
    return {
        "id": t.id,
        "timestamp": t.timestamp,
        "datetime": datetime.fromtimestamp(t.timestamp, tz=timezone.utc).isoformat(),
        "condition_id": t.condition_id,
        "market_question": t.market_question,
        "outcome": "YES" if t.outcome == 0 else "NO",
        "side": t.side,
        "market_price": round(t.market_price, 4),
        "true_prob": round(t.true_prob, 4),
        "edge": round(t.edge, 4),
        "expected_value": round(t.expected_value, 4),
        "kelly_fraction": round(t.kelly_fraction, 4),
        "size_usdc": round(t.size_usdc, 2),
        "order_id": t.order_id,
        "status": t.status,
        "pnl": round(t.pnl, 2) if t.pnl is not None else None,
        "resolved": t.resolved,
        "resolved_outcome": "YES" if t.resolved_outcome == 0 else ("NO" if t.resolved_outcome == 1 else None),
        "resolved_pnl": round(t.resolved_pnl, 2) if t.resolved_pnl is not None else None,
    }
