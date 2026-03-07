"""
Logarithmic Market Scoring Rule (LMSR) pricing engine.

Implements Hanson's LMSR cost function, softmax price function,
and trade cost computation for n-outcome prediction markets.

References:
    Hanson, R. (2003). "Combinatorial Information Market Design."
    Equations (1)-(4) from QR-PM-2026-0041.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class LMSR:
    """LMSR market maker for n mutually-exclusive outcomes.

    Parameters
    ----------
    b : float
        Liquidity parameter. Larger b => more liquidity, higher max loss.
    n_outcomes : int
        Number of mutually-exclusive outcomes (default 2 for binary markets).
    """

    def __init__(self, b: float, n_outcomes: int = 2) -> None:
        if b <= 0:
            raise ValueError(f"Liquidity parameter b must be positive, got {b}")
        if n_outcomes < 2:
            raise ValueError(f"Need at least 2 outcomes, got {n_outcomes}")
        self.b = b
        self.n_outcomes = n_outcomes

    # ------------------------------------------------------------------
    # Eq (1): Cost function  C(q) = b * ln( sum_i exp(q_i / b) )
    # ------------------------------------------------------------------
    def cost(self, q: NDArray[np.float64]) -> float:
        """Compute the LMSR cost function C(q).

        Uses log-sum-exp trick for numerical stability.

        Parameters
        ----------
        q : array of shape (n_outcomes,)
            Outstanding quantity vector.
        """
        q = np.asarray(q, dtype=np.float64)
        self._validate_q(q)
        # log-sum-exp trick: max + ln(sum(exp(x - max)))
        scaled = q / self.b
        max_val = np.max(scaled)
        return float(self.b * (max_val + np.log(np.sum(np.exp(scaled - max_val)))))

    # ------------------------------------------------------------------
    # Eq (2): Maximum market-maker loss  L_max = b * ln(n)
    # ------------------------------------------------------------------
    @property
    def max_loss(self) -> float:
        """Maximum possible market maker loss."""
        return self.b * np.log(self.n_outcomes)

    # ------------------------------------------------------------------
    # Eq (3): Price function (softmax)  p_i = exp(q_i/b) / sum_j exp(q_j/b)
    # ------------------------------------------------------------------
    def prices(self, q: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute instantaneous prices for all outcomes (softmax).

        Properties guaranteed:
            - sum(prices) == 1
            - all prices in (0, 1)

        Parameters
        ----------
        q : array of shape (n_outcomes,)
            Outstanding quantity vector.

        Returns
        -------
        NDArray of shape (n_outcomes,) with prices.
        """
        q = np.asarray(q, dtype=np.float64)
        self._validate_q(q)
        scaled = q / self.b
        # numerically stable softmax
        shifted = scaled - np.max(scaled)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals)

    def price(self, q: NDArray[np.float64], outcome: int) -> float:
        """Price of a single outcome."""
        return float(self.prices(q)[outcome])

    # ------------------------------------------------------------------
    # Eq (4): Cost of a trade — buying delta shares of outcome i
    # ------------------------------------------------------------------
    def trade_cost(
        self,
        q: NDArray[np.float64],
        outcome: int,
        delta: float,
    ) -> float:
        """Cost to buy `delta` shares of `outcome` at current state q.

        Cost = C(q') - C(q), where q' has q_i replaced by q_i + delta.

        Parameters
        ----------
        q : array of shape (n_outcomes,)
        outcome : index of the outcome to trade
        delta : number of shares (positive = buy, negative = sell)

        Returns
        -------
        float — cost in market currency (positive = you pay).
        """
        q = np.asarray(q, dtype=np.float64)
        self._validate_q(q)
        if not 0 <= outcome < self.n_outcomes:
            raise ValueError(f"outcome {outcome} out of range [0, {self.n_outcomes})")
        q_new = q.copy()
        q_new[outcome] += delta
        return self.cost(q_new) - self.cost(q)

    def price_impact(
        self,
        q: NDArray[np.float64],
        outcome: int,
        delta: float,
    ) -> tuple[float, float]:
        """Return (price_before, price_after) for a trade.

        Useful for measuring slippage / price impact.
        """
        q = np.asarray(q, dtype=np.float64)
        price_before = self.price(q, outcome)
        q_new = q.copy()
        q_new[outcome] += delta
        price_after = self.price(q_new, outcome)
        return price_before, price_after

    # ------------------------------------------------------------------
    # Inefficiency detection helpers
    # ------------------------------------------------------------------
    def mispricing(
        self,
        q: NDArray[np.float64],
        true_probs: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute mispricing: true_prob - market_price for each outcome.

        Positive mispricing => market underprices the outcome => BUY signal.
        """
        market_prices = self.prices(q)
        true_probs = np.asarray(true_probs, dtype=np.float64)
        return true_probs - market_prices

    def expected_value(
        self,
        market_price: float,
        true_prob: float,
    ) -> float:
        """EV of a binary position.  EV = p_hat - p  (Eq 4 from page 2)."""
        return true_prob - market_price

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _validate_q(self, q: NDArray[np.float64]) -> None:
        if q.shape != (self.n_outcomes,):
            raise ValueError(
                f"q must have shape ({self.n_outcomes},), got {q.shape}"
            )
