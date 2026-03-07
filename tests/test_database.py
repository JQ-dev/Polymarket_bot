"""Tests for the database layer."""

import tempfile
import time

import pytest

from polymarket_lmsr_bot.database import Database, TradeRecord


@pytest.fixture
def db(tmp_path):
    return Database(db_path=tmp_path / "test.db")


class TestTradeRecording:
    def test_insert_and_retrieve(self, db):
        trade = TradeRecord(
            id=None, timestamp=time.time(), condition_id="0xtest",
            market_question="Will it rain?", outcome=0, side="BUY",
            market_price=0.4, true_prob=0.6, edge=0.2, expected_value=0.2,
            kelly_fraction=0.1, size_usdc=25.0, order_id="ORD123",
            status="FILLED", pnl=None, resolved=False,
            resolved_outcome=None, resolved_pnl=None,
        )
        trade_id = db.insert_trade(trade)
        assert trade_id > 0

        trades = db.get_trades(limit=10)
        assert len(trades) == 1
        assert trades[0].condition_id == "0xtest"
        assert trades[0].market_price == 0.4

    def test_trade_count(self, db):
        for i in range(5):
            trade = TradeRecord(
                id=None, timestamp=time.time() + i, condition_id=f"0x{i}",
                market_question="", outcome=0, side="BUY",
                market_price=0.5, true_prob=0.6, edge=0.1, expected_value=0.1,
                kelly_fraction=0.05, size_usdc=10.0, order_id="",
                status="SIMULATED", pnl=None, resolved=False,
                resolved_outcome=None, resolved_pnl=None,
            )
            db.insert_trade(trade)
        assert db.get_trade_count() == 5

    def test_filter_by_condition(self, db):
        for cid in ["0xAAA", "0xAAA", "0xBBB"]:
            trade = TradeRecord(
                id=None, timestamp=time.time(), condition_id=cid,
                market_question="", outcome=0, side="BUY",
                market_price=0.5, true_prob=0.6, edge=0.1, expected_value=0.1,
                kelly_fraction=0.05, size_usdc=10.0, order_id="",
                status="FILLED", pnl=None, resolved=False,
                resolved_outcome=None, resolved_pnl=None,
            )
            db.insert_trade(trade)

        aaa = db.get_trades(condition_id="0xAAA")
        assert len(aaa) == 2

    def test_trade_resolution(self, db):
        trade = TradeRecord(
            id=None, timestamp=time.time(), condition_id="0xtest",
            market_question="", outcome=0, side="BUY",
            market_price=0.4, true_prob=0.6, edge=0.2, expected_value=0.2,
            kelly_fraction=0.1, size_usdc=25.0, order_id="",
            status="FILLED", pnl=None, resolved=False,
            resolved_outcome=None, resolved_pnl=None,
        )
        tid = db.insert_trade(trade)
        db.update_trade_resolution(tid, resolved_outcome=0, resolved_pnl=15.0)

        trades = db.get_trades()
        assert trades[0].resolved is True
        assert trades[0].resolved_pnl == 15.0


class TestBotState:
    def test_default_state(self, db):
        state = db.get_bot_state()
        assert state.is_running is False
        assert state.total_trades == 0

    def test_set_running(self, db):
        db.set_bot_running(True, markets=["0xA", "0xB"])
        state = db.get_bot_state()
        assert state.is_running is True
        assert state.active_markets == ["0xA", "0xB"]

    def test_stop(self, db):
        db.set_bot_running(True, markets=["0xA"])
        db.set_bot_running(False)
        state = db.get_bot_state()
        assert state.is_running is False


class TestOverallStats:
    def test_empty_stats(self, db):
        stats = db.get_overall_stats()
        assert stats["total_trades"] == 0
        assert stats["win_rate"] == 0.0

    def test_stats_with_trades(self, db):
        for i, pnl in enumerate([10.0, -5.0, 20.0]):
            trade = TradeRecord(
                id=None, timestamp=time.time() + i, condition_id="0xtest",
                market_question="", outcome=0, side="BUY",
                market_price=0.5, true_prob=0.6, edge=0.1, expected_value=0.1,
                kelly_fraction=0.05, size_usdc=25.0, order_id="",
                status="FILLED", pnl=None, resolved=True,
                resolved_outcome=0, resolved_pnl=pnl,
            )
            db.insert_trade(trade)

        stats = db.get_overall_stats()
        assert stats["total_trades"] == 3
        assert stats["winning_trades"] == 2
        assert stats["total_pnl"] == 25.0
        assert stats["win_rate"] == pytest.approx(66.7, abs=0.1)


class TestEvents:
    def test_log_and_retrieve(self, db):
        db.log_event("TEST", "hello world", {"key": "val"})
        events = db.get_events(limit=5)
        assert len(events) == 1
        assert events[0]["event_type"] == "TEST"
        assert events[0]["data"]["key"] == "val"
