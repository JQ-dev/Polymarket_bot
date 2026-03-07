"""Tests for the LMSR pricing engine."""

import numpy as np
import pytest

from polymarket_lmsr_bot.lmsr import LMSR


class TestLMSRCostFunction:
    """Tests for Eq (1): C(q) = b * ln(sum exp(q_i / b))."""

    def test_cost_at_zero(self):
        """C(0, 0) = b * ln(2) for binary market."""
        lmsr = LMSR(b=100_000, n_outcomes=2)
        q = np.array([0.0, 0.0])
        expected = 100_000 * np.log(2)
        assert abs(lmsr.cost(q) - expected) < 1e-6

    def test_cost_symmetry(self):
        """C(a, b) == C(b, a) for binary markets."""
        lmsr = LMSR(b=1000)
        assert abs(lmsr.cost(np.array([100.0, 200.0])) - lmsr.cost(np.array([200.0, 100.0]))) < 1e-6

    def test_cost_increases_with_quantity(self):
        """Cost should increase when quantities increase."""
        lmsr = LMSR(b=1000)
        c1 = lmsr.cost(np.array([0.0, 0.0]))
        c2 = lmsr.cost(np.array([100.0, 0.0]))
        assert c2 > c1

    def test_cost_numerical_stability_large_q(self):
        """Should not overflow with very large quantities."""
        lmsr = LMSR(b=100)
        q = np.array([1e6, 0.0])
        cost = lmsr.cost(q)
        assert np.isfinite(cost)


class TestLMSRMaxLoss:
    """Tests for Eq (2): L_max = b * ln(n)."""

    def test_binary_max_loss(self):
        lmsr = LMSR(b=100_000, n_outcomes=2)
        expected = 100_000 * np.log(2)  # ~69,315
        assert abs(lmsr.max_loss - expected) < 1.0

    def test_ternary_max_loss(self):
        lmsr = LMSR(b=100_000, n_outcomes=3)
        expected = 100_000 * np.log(3)
        assert abs(lmsr.max_loss - expected) < 1.0


class TestLMSRPrices:
    """Tests for Eq (3): softmax pricing."""

    def test_prices_sum_to_one(self):
        lmsr = LMSR(b=1000)
        q = np.array([300.0, 100.0])
        prices = lmsr.prices(q)
        assert abs(prices.sum() - 1.0) < 1e-10

    def test_prices_uniform_at_zero(self):
        """Equal quantities => equal prices."""
        lmsr = LMSR(b=1000)
        q = np.array([0.0, 0.0])
        prices = lmsr.prices(q)
        np.testing.assert_allclose(prices, [0.5, 0.5], atol=1e-10)

    def test_prices_in_open_interval(self):
        """All prices must be in (0, 1)."""
        lmsr = LMSR(b=100)
        q = np.array([1000.0, -1000.0])
        prices = lmsr.prices(q)
        assert all(0 < p < 1 for p in prices)

    def test_higher_quantity_higher_price(self):
        lmsr = LMSR(b=1000)
        q = np.array([500.0, 100.0])
        prices = lmsr.prices(q)
        assert prices[0] > prices[1]

    def test_n_outcomes_prices_sum_to_one(self):
        lmsr = LMSR(b=500, n_outcomes=5)
        q = np.array([100.0, 200.0, 50.0, 300.0, 150.0])
        prices = lmsr.prices(q)
        assert abs(prices.sum() - 1.0) < 1e-10


class TestLMSRTradeCost:
    """Tests for Eq (4): cost of a trade."""

    def test_trade_cost_positive_for_buy(self):
        lmsr = LMSR(b=1000)
        q = np.array([0.0, 0.0])
        cost = lmsr.trade_cost(q, outcome=0, delta=100)
        assert cost > 0

    def test_trade_cost_negative_for_sell(self):
        lmsr = LMSR(b=1000)
        q = np.array([100.0, 0.0])
        cost = lmsr.trade_cost(q, outcome=0, delta=-50)
        assert cost < 0

    def test_trade_cost_approximates_price_for_small_delta(self):
        """For infinitesimal trades, cost ≈ price * delta."""
        lmsr = LMSR(b=10_000)
        q = np.array([0.0, 0.0])
        delta = 0.001
        cost = lmsr.trade_cost(q, outcome=0, delta=delta)
        price = lmsr.price(q, 0)
        assert abs(cost - price * delta) < 1e-6

    def test_round_trip_cost_zero(self):
        """LMSR is a zero-spread market maker: buy+sell same amount costs 0."""
        lmsr = LMSR(b=1000)
        q = np.array([0.0, 0.0])
        buy_cost = lmsr.trade_cost(q, outcome=0, delta=100)
        q_after = np.array([100.0, 0.0])
        sell_cost = lmsr.trade_cost(q_after, outcome=0, delta=-100)
        round_trip = buy_cost + sell_cost
        assert abs(round_trip) < 1e-10


class TestLMSRPriceImpact:
    def test_price_impact_buy(self):
        lmsr = LMSR(b=1000)
        q = np.array([0.0, 0.0])
        before, after = lmsr.price_impact(q, outcome=0, delta=100)
        assert after > before


class TestLMSRMispricing:
    def test_mispricing_detection(self):
        lmsr = LMSR(b=1000)
        q = np.array([0.0, 0.0])  # prices = [0.5, 0.5]
        true_probs = np.array([0.7, 0.3])
        misp = lmsr.mispricing(q, true_probs)
        assert misp[0] > 0  # Outcome 0 is underpriced
        assert misp[1] < 0  # Outcome 1 is overpriced


class TestLMSRValidation:
    def test_invalid_b(self):
        with pytest.raises(ValueError):
            LMSR(b=-1)

    def test_invalid_n_outcomes(self):
        with pytest.raises(ValueError):
            LMSR(b=100, n_outcomes=1)

    def test_invalid_q_shape(self):
        lmsr = LMSR(b=100, n_outcomes=2)
        with pytest.raises(ValueError):
            lmsr.cost(np.array([1.0, 2.0, 3.0]))
