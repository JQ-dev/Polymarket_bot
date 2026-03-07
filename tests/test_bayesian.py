"""Tests for the Bayesian signal processor."""

import numpy as np
import pytest

from polymarket_lmsr_bot.bayesian import BayesianSignalProcessor


class TestBayesianPrior:
    def test_uniform_prior(self):
        bp = BayesianSignalProcessor(n_outcomes=2)
        np.testing.assert_allclose(bp.posterior, [0.5, 0.5], atol=1e-10)

    def test_custom_prior(self):
        bp = BayesianSignalProcessor(n_outcomes=2, prior=np.array([0.7, 0.3]))
        np.testing.assert_allclose(bp.posterior, [0.7, 0.3], atol=1e-10)

    def test_invalid_prior_sum(self):
        with pytest.raises(ValueError):
            BayesianSignalProcessor(n_outcomes=2, prior=np.array([0.5, 0.3]))

    def test_invalid_prior_shape(self):
        with pytest.raises(ValueError):
            BayesianSignalProcessor(n_outcomes=2, prior=np.array([0.5, 0.3, 0.2]))


class TestBayesianUpdate:
    """Tests for Eq (1)-(3) from page 2."""

    def test_single_update_shifts_posterior(self):
        bp = BayesianSignalProcessor(n_outcomes=2)
        # Evidence favoring outcome 0
        log_lk = np.array([np.log(0.9), np.log(0.1)])
        posterior = bp.update(log_lk, label="test_signal")
        assert posterior[0] > 0.5
        assert posterior[1] < 0.5

    def test_posterior_sums_to_one(self):
        bp = BayesianSignalProcessor(n_outcomes=3)
        log_lk = np.array([np.log(0.7), np.log(0.2), np.log(0.1)])
        posterior = bp.update(log_lk)
        assert abs(posterior.sum() - 1.0) < 1e-10

    def test_sequential_updates_accumulate(self):
        """Eq (2): P(H|D1,...,Dt) ∝ P(H) * prod P(Dk|H)."""
        bp = BayesianSignalProcessor(n_outcomes=2)
        log_lk = np.array([np.log(0.8), np.log(0.2)])

        p1 = bp.update(log_lk.copy(), label="signal_1")
        p2 = bp.update(log_lk.copy(), label="signal_2")
        p3 = bp.update(log_lk.copy(), label="signal_3")

        # Each update should push posterior further toward outcome 0
        assert p1[0] < p2[0] < p3[0]

    def test_opposing_evidence_cancels(self):
        bp = BayesianSignalProcessor(n_outcomes=2)
        bp.update(np.array([np.log(0.9), np.log(0.1)]))
        bp.update(np.array([np.log(0.1), np.log(0.9)]))
        # Should return close to prior
        np.testing.assert_allclose(bp.posterior, [0.5, 0.5], atol=1e-10)

    def test_update_count(self):
        bp = BayesianSignalProcessor(n_outcomes=2)
        assert bp.n_updates == 0
        bp.update(np.array([0.0, 0.0]))
        assert bp.n_updates == 1


class TestBayesianProbabilityUpdate:
    def test_probability_update_binary(self):
        bp = BayesianSignalProcessor(n_outcomes=2)
        posterior = bp.update_from_probability(
            signal_prob=0.8, outcome=0, confidence=1.0
        )
        assert posterior[0] > 0.5

    def test_low_confidence_weak_update(self):
        bp1 = BayesianSignalProcessor(n_outcomes=2)
        bp2 = BayesianSignalProcessor(n_outcomes=2)

        p_high = bp1.update_from_probability(0.9, outcome=0, confidence=1.0)
        p_low = bp2.update_from_probability(0.9, outcome=0, confidence=0.1)

        # High confidence should shift more
        assert abs(p_high[0] - 0.5) > abs(p_low[0] - 0.5)


class TestBayesianEntropy:
    def test_uniform_entropy(self):
        bp = BayesianSignalProcessor(n_outcomes=2)
        assert abs(bp.entropy - 1.0) < 1e-10  # 1 bit for binary

    def test_entropy_decreases_with_evidence(self):
        bp = BayesianSignalProcessor(n_outcomes=2)
        h0 = bp.entropy
        bp.update(np.array([np.log(0.9), np.log(0.1)]))
        h1 = bp.entropy
        assert h1 < h0


class TestBayesianReset:
    def test_reset_clears_history(self):
        bp = BayesianSignalProcessor(n_outcomes=2)
        bp.update(np.array([np.log(0.9), np.log(0.1)]))
        bp.reset()
        assert bp.n_updates == 0
        np.testing.assert_allclose(bp.posterior, [0.5, 0.5], atol=1e-10)

    def test_reset_with_new_prior(self):
        bp = BayesianSignalProcessor(n_outcomes=2)
        bp.reset(prior=np.array([0.8, 0.2]))
        np.testing.assert_allclose(bp.posterior, [0.8, 0.2], atol=1e-10)


class TestBayesianDecay:
    def test_decay_reduces_old_evidence(self):
        bp = BayesianSignalProcessor(n_outcomes=2, decay_half_life=0.001)
        bp.update(np.array([np.log(0.9), np.log(0.1)]))
        import time
        time.sleep(0.01)  # Wait for decay
        # Force recompute by adding neutral evidence
        posterior = bp.update(np.array([0.0, 0.0]))
        # Old evidence should have decayed, posterior closer to uniform
        assert posterior[0] < 0.85
