"""Tests for position sizing."""

import pytest

from polymarket_lmsr_bot.sizing import PositionSizer


class TestExpectedValue:
    """Tests for Eq (4): EV = p_hat - p."""

    def test_positive_ev(self):
        assert PositionSizer.expected_value(0.7, 0.5) == pytest.approx(0.2)

    def test_negative_ev(self):
        assert PositionSizer.expected_value(0.3, 0.5) == pytest.approx(-0.2)

    def test_zero_ev(self):
        assert PositionSizer.expected_value(0.5, 0.5) == pytest.approx(0.0)


class TestKellyOptimal:
    def test_positive_edge(self):
        f = PositionSizer.kelly_optimal(true_prob=0.6, market_price=0.5)
        # f* = (0.6 - 0.5) / (1 - 0.5) = 0.2
        assert f == pytest.approx(0.2)

    def test_no_edge(self):
        f = PositionSizer.kelly_optimal(true_prob=0.5, market_price=0.5)
        assert f == 0.0

    def test_negative_edge(self):
        f = PositionSizer.kelly_optimal(true_prob=0.4, market_price=0.5)
        assert f == 0.0

    def test_extreme_edge(self):
        f = PositionSizer.kelly_optimal(true_prob=0.95, market_price=0.5)
        # f* = 0.45 / 0.5 = 0.9
        assert f == pytest.approx(0.9)


class TestPositionSizing:
    def test_basic_sizing(self):
        sizer = PositionSizer(kelly_fraction=0.25, max_position_usdc=100.0)
        result = sizer.size(
            outcome=0, market_price=0.5, true_prob=0.7, bankroll=1000.0
        )
        assert result.recommended_usdc > 0
        assert result.recommended_usdc <= 100.0
        assert result.reason == "OK"

    def test_no_edge_no_trade(self):
        sizer = PositionSizer(min_edge=0.03)
        result = sizer.size(
            outcome=0, market_price=0.5, true_prob=0.51, bankroll=1000.0
        )
        assert result.recommended_usdc == 0
        assert "edge" in result.reason

    def test_negative_ev_no_trade(self):
        sizer = PositionSizer()
        result = sizer.size(
            outcome=0, market_price=0.6, true_prob=0.4, bankroll=1000.0
        )
        assert result.recommended_usdc == 0

    def test_max_position_cap(self):
        sizer = PositionSizer(kelly_fraction=1.0, max_position_usdc=50.0)
        result = sizer.size(
            outcome=0, market_price=0.3, true_prob=0.9, bankroll=10000.0
        )
        assert result.recommended_usdc <= 50.0

    def test_daily_loss_limit(self):
        sizer = PositionSizer(max_daily_loss_usdc=20.0)
        sizer.record_pnl(-20.0)
        result = sizer.size(
            outcome=0, market_price=0.5, true_prob=0.8, bankroll=1000.0
        )
        assert result.recommended_usdc == 0
        assert "daily loss" in result.reason

    def test_quarter_kelly_smaller_than_full(self):
        sizer_full = PositionSizer(
            kelly_fraction=1.0, max_position_usdc=10000.0, max_daily_loss_usdc=10000.0
        )
        sizer_quarter = PositionSizer(
            kelly_fraction=0.25, max_position_usdc=10000.0, max_daily_loss_usdc=10000.0
        )
        full = sizer_full.size(outcome=0, market_price=0.5, true_prob=0.7, bankroll=1000.0)
        quarter = sizer_quarter.size(outcome=0, market_price=0.5, true_prob=0.7, bankroll=1000.0)
        assert quarter.recommended_usdc < full.recommended_usdc

    def test_extreme_prob_filtered(self):
        sizer = PositionSizer(min_prob=0.05, max_prob=0.95)
        result = sizer.size(
            outcome=0, market_price=0.5, true_prob=0.99, bankroll=1000.0
        )
        assert result.recommended_usdc == 0
        assert "outside" in result.reason

    def test_reset_daily(self):
        sizer = PositionSizer(max_daily_loss_usdc=20.0)
        sizer.record_pnl(-20.0)
        sizer.reset_daily()
        assert sizer.daily_pnl == 0.0
