"""
Position Sizing — Expected Value & Kelly Criterion.

Implements EV calculation (Eq 4, page 2) and fractional Kelly sizing
with safety guardrails for fast-moving prediction markets.

Key rule from the annotations: "NEVER full Kelly on 5min markets!"
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SizingResult:
    """Output of the position sizer."""

    outcome: int
    market_price: float
    true_prob: float
    expected_value: float
    edge: float
    kelly_fraction: float
    raw_kelly_size: float
    adjusted_size: float
    recommended_usdc: float
    reason: str


class PositionSizer:
    """Kelly-criterion position sizer with safety guardrails.

    Parameters
    ----------
    kelly_fraction : float
        Fraction of full Kelly to use (e.g. 0.25 = quarter Kelly).
        "NEVER full Kelly on 5min markets!"
    max_position_usdc : float
        Maximum position size in USDC.
    max_daily_loss_usdc : float
        Maximum daily loss allowed.
    min_edge : float
        Minimum edge (EV) required to enter a position.
    min_prob : float
        Minimum true probability to consider (filters noise).
    max_prob : float
        Maximum true probability to consider (avoids overpaying for certainty).
    """

    def __init__(
        self,
        kelly_fraction: float = 0.25,
        max_position_usdc: float = 100.0,
        max_daily_loss_usdc: float = 50.0,
        min_edge: float = 0.03,
        min_prob: float = 0.05,
        max_prob: float = 0.95,
    ) -> None:
        self.kelly_fraction = kelly_fraction
        self.max_position_usdc = max_position_usdc
        self.max_daily_loss_usdc = max_daily_loss_usdc
        self.min_edge = min_edge
        self.min_prob = min_prob
        self.max_prob = max_prob
        self._daily_pnl: float = 0.0

    # ------------------------------------------------------------------
    # Eq (4): EV = p_hat - p
    # ------------------------------------------------------------------
    @staticmethod
    def expected_value(true_prob: float, market_price: float) -> float:
        """Expected value of a binary position.

        EV = p_hat * (1 - p) - (1 - p_hat) * p = p_hat - p
        """
        return true_prob - market_price

    # ------------------------------------------------------------------
    # Kelly criterion for binary bets
    # ------------------------------------------------------------------
    @staticmethod
    def kelly_optimal(true_prob: float, market_price: float) -> float:
        """Full Kelly fraction for a binary bet.

        For a bet that pays (1-p)/p on a wager:
            f* = (p_hat * odds - (1 - p_hat)) / odds
               = (p_hat - p) / (1 - p)

        where odds = (1 - p) / p.
        """
        if market_price <= 0 or market_price >= 1:
            return 0.0
        edge = true_prob - market_price
        if edge <= 0:
            return 0.0
        return edge / (1.0 - market_price)

    # ------------------------------------------------------------------
    # Full sizing pipeline
    # ------------------------------------------------------------------
    def size(
        self,
        outcome: int,
        market_price: float,
        true_prob: float,
        bankroll: float,
    ) -> SizingResult:
        """Compute recommended position size.

        Parameters
        ----------
        outcome : int
            Outcome index to trade.
        market_price : float
            Current market price for this outcome.
        true_prob : float
            Our estimated true probability.
        bankroll : float
            Available bankroll in USDC.
        """
        ev = self.expected_value(true_prob, market_price)
        edge = true_prob - market_price
        raw_kelly = self.kelly_optimal(true_prob, market_price)
        adjusted_kelly = raw_kelly * self.kelly_fraction

        # --- Safety checks ---
        reason = "OK"
        recommended = 0.0

        if true_prob < self.min_prob or true_prob > self.max_prob:
            reason = f"true_prob {true_prob:.3f} outside [{self.min_prob}, {self.max_prob}]"
        elif abs(edge) < self.min_edge:
            reason = f"edge {edge:.4f} below min_edge {self.min_edge}"
        elif ev <= 0:
            reason = f"negative EV ({ev:.4f})"
        elif self._daily_pnl <= -self.max_daily_loss_usdc:
            reason = f"daily loss limit reached ({self._daily_pnl:.2f})"
        else:
            # Compute position size
            kelly_usdc = adjusted_kelly * bankroll
            recommended = min(kelly_usdc, self.max_position_usdc)
            # Ensure we don't exceed remaining daily loss budget
            remaining_budget = self.max_daily_loss_usdc + self._daily_pnl
            recommended = min(recommended, remaining_budget)
            recommended = max(recommended, 0.0)

        return SizingResult(
            outcome=outcome,
            market_price=market_price,
            true_prob=true_prob,
            expected_value=ev,
            edge=edge,
            kelly_fraction=adjusted_kelly,
            raw_kelly_size=raw_kelly * bankroll,
            adjusted_size=recommended,
            recommended_usdc=round(recommended, 2),
            reason=reason,
        )

    def record_pnl(self, pnl: float) -> None:
        """Record realized P&L for daily loss tracking."""
        self._daily_pnl += pnl

    def reset_daily(self) -> None:
        """Reset daily P&L counter (call at start of each trading day)."""
        self._daily_pnl = 0.0

    @property
    def daily_pnl(self) -> float:
        return self._daily_pnl
