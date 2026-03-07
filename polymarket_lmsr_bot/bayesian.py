"""
Real-Time Bayesian Signal Processor.

Implements sequential Bayesian updating in log-space for numerical
stability, supporting both binary and multi-outcome markets.

References:
    Equations (1)-(3) from QR-PM-2026-0041 page 2.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass
class BayesianUpdate:
    """Record of a single Bayesian update."""

    timestamp: float
    data_label: str
    log_likelihoods: NDArray[np.float64]
    posterior: NDArray[np.float64]


class BayesianSignalProcessor:
    """Sequential Bayesian updater for prediction market beliefs.

    Maintains beliefs in log-space for numerical stability:
        log P(H | D) = log P(H) + sum_k log P(D_k | H) - log Z   (Eq 3)

    Parameters
    ----------
    n_outcomes : int
        Number of mutually-exclusive hypotheses / outcomes.
    prior : NDArray or None
        Prior probabilities. Defaults to uniform 1/n.
    decay_half_life : float or None
        If set, older evidence decays exponentially (seconds).
        Useful for fast-moving markets where old data loses relevance.
    """

    def __init__(
        self,
        n_outcomes: int = 2,
        prior: NDArray[np.float64] | None = None,
        decay_half_life: float | None = None,
    ) -> None:
        self.n_outcomes = n_outcomes
        self.decay_half_life = decay_half_life

        if prior is not None:
            prior = np.asarray(prior, dtype=np.float64)
            if prior.shape != (n_outcomes,):
                raise ValueError(f"prior must have shape ({n_outcomes},)")
            if not np.isclose(prior.sum(), 1.0):
                raise ValueError("prior must sum to 1")
            self._log_prior = np.log(prior)
        else:
            self._log_prior = np.full(n_outcomes, -np.log(n_outcomes))

        # Accumulated log-likelihoods (Eq 2 product => sum in log space)
        self._log_likelihood_sum = np.zeros(n_outcomes, dtype=np.float64)
        self._history: list[BayesianUpdate] = []
        self._update_timestamps: list[float] = []
        self._log_likelihoods_history: list[NDArray[np.float64]] = []

    # ------------------------------------------------------------------
    # Core: Sequential Bayesian update  (Eq 2, in log-space Eq 3)
    # ------------------------------------------------------------------
    def update(
        self,
        log_likelihoods: NDArray[np.float64],
        label: str = "",
    ) -> NDArray[np.float64]:
        """Incorporate new evidence via log-likelihood vector.

        Parameters
        ----------
        log_likelihoods : array of shape (n_outcomes,)
            log P(D_k | H_i) for each hypothesis i.
        label : str
            Human-readable description of the data point.

        Returns
        -------
        posterior : array of shape (n_outcomes,) — updated probabilities.
        """
        log_lk = np.asarray(log_likelihoods, dtype=np.float64)
        if log_lk.shape != (self.n_outcomes,):
            raise ValueError(
                f"log_likelihoods must have shape ({self.n_outcomes},)"
            )

        now = time.time()
        self._update_timestamps.append(now)
        self._log_likelihoods_history.append(log_lk.copy())

        # Apply decay to old evidence if configured
        if self.decay_half_life is not None:
            self._recompute_with_decay(now)
        else:
            self._log_likelihood_sum += log_lk

        posterior = self.posterior
        self._history.append(
            BayesianUpdate(
                timestamp=now,
                data_label=label,
                log_likelihoods=log_lk.copy(),
                posterior=posterior.copy(),
            )
        )
        return posterior

    def update_from_probability(
        self,
        signal_prob: float,
        outcome: int = 0,
        confidence: float = 1.0,
        label: str = "",
    ) -> NDArray[np.float64]:
        """Convenience: update from a probability signal for a binary market.

        Converts a probability signal into log-likelihoods and updates.

        Parameters
        ----------
        signal_prob : float
            Probability signal for the given outcome (0-1).
        outcome : int
            Which outcome the signal refers to.
        confidence : float
            Signal confidence (0-1). Lower confidence => weaker update.
        label : str
            Description of the signal source.
        """
        if self.n_outcomes != 2:
            raise ValueError("update_from_probability only supports binary markets")

        # Blend signal with uniform prior based on confidence
        blended = confidence * signal_prob + (1 - confidence) * 0.5
        blended = np.clip(blended, 1e-10, 1 - 1e-10)

        log_lk = np.zeros(2, dtype=np.float64)
        log_lk[outcome] = np.log(blended)
        log_lk[1 - outcome] = np.log(1.0 - blended)

        return self.update(log_lk, label=label)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def log_unnormalized(self) -> NDArray[np.float64]:
        """Log-unnormalized posterior (before subtracting log Z)."""
        return self._log_prior + self._log_likelihood_sum

    @property
    def posterior(self) -> NDArray[np.float64]:
        """Current posterior probabilities P(H | D_1, ..., D_t)."""
        log_post = self.log_unnormalized
        # log-sum-exp normalization (= log Z)
        max_val = np.max(log_post)
        log_z = max_val + np.log(np.sum(np.exp(log_post - max_val)))
        return np.exp(log_post - log_z)

    @property
    def entropy(self) -> float:
        """Shannon entropy of current posterior (bits)."""
        p = self.posterior
        p = p[p > 0]
        return float(-np.sum(p * np.log2(p)))

    @property
    def history(self) -> list[BayesianUpdate]:
        return list(self._history)

    @property
    def n_updates(self) -> int:
        return len(self._history)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self, prior: NDArray[np.float64] | None = None) -> None:
        """Reset processor, optionally with a new prior."""
        if prior is not None:
            prior = np.asarray(prior, dtype=np.float64)
            self._log_prior = np.log(prior)
        self._log_likelihood_sum = np.zeros(self.n_outcomes, dtype=np.float64)
        self._history.clear()
        self._update_timestamps.clear()
        self._log_likelihoods_history.clear()

    # ------------------------------------------------------------------
    # Decay
    # ------------------------------------------------------------------
    def _recompute_with_decay(self, now: float) -> None:
        """Recompute log-likelihood sum with exponential decay."""
        assert self.decay_half_life is not None
        decay_rate = np.log(2) / self.decay_half_life

        self._log_likelihood_sum = np.zeros(self.n_outcomes, dtype=np.float64)
        for ts, log_lk in zip(self._update_timestamps, self._log_likelihoods_history):
            age = now - ts
            weight = np.exp(-decay_rate * age)
            self._log_likelihood_sum += weight * log_lk
