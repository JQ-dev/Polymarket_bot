"""Tests for the bot orchestration."""

import numpy as np

from polymarket_lmsr_bot.bot import LMSRBot, MarketState
from polymarket_lmsr_bot.config import BotConfig


class TestBotInit:
    def test_bot_creation(self):
        config = BotConfig(dry_run=True, markets=["0xtest"])
        bot = LMSRBot(config)
        assert bot.config.dry_run is True

    def test_add_market(self):
        config = BotConfig(dry_run=True)
        bot = LMSRBot(config)
        bot.add_market("0xtest123")
        assert "0xtest123" in bot._markets

    def test_trade_log_empty_initially(self):
        config = BotConfig(dry_run=True)
        bot = LMSRBot(config)
        assert bot.trade_log == []


class TestBotIntegration:
    def test_lmsr_bayesian_sizing_pipeline(self):
        """Test the core pipeline without network calls."""
        config = BotConfig(
            dry_run=True,
            kelly_fraction=0.25,
            bankroll_usdc=1000.0,
            max_position_usdc=100.0,
            min_edge=0.03,
        )
        bot = LMSRBot(config)

        # Simulate: market prices YES at 0.4, our model says 0.6
        q = np.array([0.0, 0.0])
        market_prices = bot.lmsr.prices(q)
        assert abs(market_prices[0] - 0.5) < 1e-10

        # Bayesian update with strong signal
        bot_bayesian = bot._markets.get("test")
        # Direct test of pipeline components
        from polymarket_lmsr_bot.bayesian import BayesianSignalProcessor
        bp = BayesianSignalProcessor(n_outcomes=2)
        bp.update_from_probability(0.7, outcome=0, confidence=0.8)
        posterior = bp.posterior
        assert posterior[0] > 0.5

        # Sizing
        sizing = bot.sizer.size(
            outcome=0,
            market_price=0.4,
            true_prob=float(posterior[0]),
            bankroll=1000.0,
        )
        assert sizing.expected_value > 0
        assert sizing.recommended_usdc > 0
