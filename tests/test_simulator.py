"""Tests for ero2.simulator — MMKSimulator."""

import math

import numpy as np
import pytest
from ero2.simulator import MMKSimulator
from ero2.stats import check_littles_law


class TestMMKSimulatorValidation:
    def test_invalid_lambda_raises(self):
        with pytest.raises(ValueError):
            MMKSimulator(lambda_=0, mu=1.0)

    def test_invalid_mu_raises(self):
        with pytest.raises(ValueError):
            MMKSimulator(lambda_=1.0, mu=0)

    def test_invalid_num_servers_raises(self):
        with pytest.raises(ValueError):
            MMKSimulator(lambda_=1.0, mu=1.0, num_servers=0)

    def test_invalid_capacity_raises(self):
        with pytest.raises(ValueError):
            MMKSimulator(lambda_=1.0, mu=1.0, capacity=0)

    def test_unstable_warns(self, capsys):
        MMKSimulator(lambda_=2.0, mu=1.0, num_servers=1)
        out = capsys.readouterr().out
        assert "unstable" in out.lower()


class TestMMKSimulatorBasic:
    def test_seeded_reproducibility(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        r1 = sim.run(duration=1000, seed=0)
        r2 = sim.run(duration=1000, seed=0)
        assert r1.sojourn_times == r2.sojourn_times

    def test_different_seeds_differ(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        r1 = sim.run(duration=1000, seed=0)
        r2 = sim.run(duration=1000, seed=1)
        assert r1.sojourn_times != r2.sojourn_times

    def test_stable_system_has_arrivals(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        r = sim.run(duration=500, seed=42)
        assert r.total_arrivals > 0

    def test_stable_system_no_rejection_infinite_capacity(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        r = sim.run(duration=1000, seed=42)
        assert r.rejected_count == 0

    def test_utilization_bounded(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        r = sim.run(duration=1000, seed=42)
        assert 0.0 <= r.server_utilization <= 1.0

    def test_finite_capacity_causes_rejections(self):
        # Very high load with tiny buffer → many rejections
        sim = MMKSimulator(lambda_=10.0, mu=1.0, num_servers=1, capacity=2)
        r = sim.run(duration=500, seed=42)
        assert r.rejected_count > 0

    def test_rejection_rate_in_statistics(self):
        sim = MMKSimulator(lambda_=10.0, mu=1.0, num_servers=1, capacity=2)
        r = sim.run(duration=500, seed=42)
        stats = r.to_statistics()
        assert stats.rejection_rate > 0.0

    def test_sojourn_times_positive(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        r = sim.run(duration=1000, seed=42)
        assert all(t >= 0 for t in r.sojourn_times)


class TestMM1Theory:
    """Validate M/M/1 against theoretical values (long run, tight bounds)."""

    # M/M/1: λ=0.5, µ=1 → ρ=0.5, E[T]=1/(µ-λ)=2.0, E[N]=ρ/(1-ρ)=1.0
    LAMBDA = 0.5
    MU = 1.0
    DURATION = 50_000
    SEED = 0
    TOL = 0.05  # 5% relative tolerance

    @pytest.fixture(scope="class")
    @classmethod
    def result(cls):
        sim = MMKSimulator(lambda_=cls.LAMBDA, mu=cls.MU)
        return sim.run(duration=cls.DURATION, seed=cls.SEED)

    def test_theoretical_mean_sojourn(self, result):
        expected = 1.0 / (self.MU - self.LAMBDA)  # = 2.0
        observed = float(np.mean(result.sojourn_times))
        assert abs(observed - expected) / expected <= self.TOL, (
            f"E[T] = {observed:.4f}, expected ≈ {expected:.4f}"
        )

    def test_littles_law(self, result):
        observed_mean_t = float(np.mean(result.sojourn_times))
        ok = check_littles_law(
            mean_n=result.mean_n,
            lambda_eff=self.LAMBDA,
            mean_t=observed_mean_t,
            tol=self.TOL,
        )
        assert ok, (
            f"Little's Law violated: E[N]={result.mean_n:.4f}, "
            f"λ·E[T]={self.LAMBDA * observed_mean_t:.4f}"
        )

    def test_server_utilization_approx_rho(self, result):
        rho = self.LAMBDA / self.MU
        assert abs(result.server_utilization - rho) / rho <= self.TOL, (
            f"Utilization = {result.server_utilization:.4f}, expected ρ = {rho:.4f}"
        )


class TestMMKMultiServer:
    """M/M/2 stability and basic sanity."""

    def test_mmk_stable_high_lambda(self):
        # λ=1.8, µ=1.0, K=2 → ρ_per_server = 0.9 < 1 → stable
        sim = MMKSimulator(lambda_=1.8, mu=1.0, num_servers=2)
        r = sim.run(duration=5000, seed=0)
        assert r.total_arrivals > 0
        assert r.rejected_count == 0

    def test_mmk_lower_sojourn_than_mm1(self):
        # Same λ and µ, but K=2 should give shorter sojourn than K=1
        lambda_ = 0.8
        mu = 1.0
        r1 = MMKSimulator(lambda_=lambda_, mu=mu, num_servers=1).run(5000, seed=0)
        r2 = MMKSimulator(lambda_=lambda_, mu=mu, num_servers=2).run(5000, seed=0)
        mean1 = float(np.mean(r1.sojourn_times))
        mean2 = float(np.mean(r2.sojourn_times))
        assert mean2 < mean1
