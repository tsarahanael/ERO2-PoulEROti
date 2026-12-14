"""Tests for ero2.montecarlo - run_monte_carlo and run_crn."""

import numpy as np
import pytest
from ero2.montecarlo import run_monte_carlo, run_crn
from ero2.simulator import MMKSimulator
from ero2.waterfall import WaterfallSimulator


DURATION = 2_000
B = 30
BASE_SEED = 0


class TestRunMonteCarlo:
    def test_produces_B_replications(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        summary = run_monte_carlo(sim, DURATION, B=B)
        assert len(summary.replications) == B

    def test_mean_sojourn_positive(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        summary = run_monte_carlo(sim, DURATION, B=B)
        assert summary.mean_sojourn > 0.0

    def test_ci_contains_true_mean(self):
        # M/M/1: λ=0.5, µ=1 → E[T] = 2.0
        # With B=30 replications over 2000 time units, CI should contain 2.0
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        summary = run_monte_carlo(sim, DURATION, B=B, base_seed=0)
        assert summary.ci_low < 2.0 < summary.ci_high, (
            f"95% CI [{summary.ci_low:.3f}, {summary.ci_high:.3f}] "
            f"does not contain true E[T]=2.0"
        )

    def test_ci_low_less_than_ci_high(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        summary = run_monte_carlo(sim, DURATION, B=B)
        assert summary.ci_low < summary.ci_high

    def test_raises_on_B_less_than_2(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        with pytest.raises(ValueError):
            run_monte_carlo(sim, DURATION, B=1)

    def test_distinct_seeds_per_replication(self):
        # Different seeds → different sojourn means across replications
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        summary = run_monte_carlo(sim, DURATION, B=5)
        means = [s.mean_sojourn for s in summary.replications]
        # All 5 must not be identical (would only happen if all seeds were the same)
        assert len(set(round(m, 4) for m in means)) > 1

    def test_mean_utilization_in_range(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        summary = run_monte_carlo(sim, DURATION, B=B)
        assert 0.0 <= summary.mean_utilization <= 1.0

    def test_works_with_waterfall_simulator(self):
        sim = WaterfallSimulator(lambda_=1.0, mu_exec=2.0, num_servers=2,
                                 mu_dispatch=3.0)
        summary = run_monte_carlo(sim, DURATION, B=10)
        assert len(summary.replications) == 10
        assert summary.mean_sojourn > 0


class TestRunCRN:
    def test_identical_configs_difference_near_zero(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        result = run_crn(sim, sim, DURATION, B=B)
        assert abs(result.mean_diff) < 0.5  # should be very close to 0

    def test_identical_configs_ci_contains_zero(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        result = run_crn(sim, sim, DURATION, B=B)
        assert result.ci_low <= 0.0 <= result.ci_high

    def test_identical_configs_not_significant(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        result = run_crn(sim, sim, DURATION, B=B)
        assert not result.significant

    def test_different_configs_significant(self):
        # λ=0.5 vs λ=0.9 with same µ=1 → very different sojourn times
        sim_a = MMKSimulator(lambda_=0.5, mu=1.0)
        sim_b = MMKSimulator(lambda_=0.9, mu=1.0)
        result = run_crn(sim_a, sim_b, DURATION, B=B)
        assert result.significant

    def test_differences_length_equals_B(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        result = run_crn(sim, sim, DURATION, B=B)
        assert len(result.differences) == B

    def test_cohen_d_zero_for_identical(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        result = run_crn(sim, sim, DURATION, B=B)
        assert abs(result.cohen_d) < 0.5  # near zero; not exactly 0 due to randomness

    def test_cohen_d_large_for_different_configs(self):
        sim_a = MMKSimulator(lambda_=0.3, mu=1.0)
        sim_b = MMKSimulator(lambda_=0.9, mu=1.0)
        result = run_crn(sim_a, sim_b, DURATION, B=B)
        assert abs(result.cohen_d) > 0.8  # large effect expected

    def test_raises_on_B_less_than_2(self):
        sim = MMKSimulator(lambda_=0.5, mu=1.0)
        with pytest.raises(ValueError):
            run_crn(sim, sim, DURATION, B=1)


class TestMonteCarloQueueLength:
    def test_mean_queue_length_aggregated(self):
        from ero2.waterfall import WaterfallSimulator

        sim = WaterfallSimulator(lambda_=1.5, mu_exec=1.0, num_servers=2,
                                 mu_dispatch=50.0)
        mc = run_monte_carlo(sim, duration=2_000, B=5, base_seed=0)
        per_rep = [s.mean_queue_length for s in mc.replications]
        assert mc.mean_queue_length > 0.0
        assert mc.mean_queue_length == pytest.approx(sum(per_rep) / len(per_rep))
        assert mc.to_statistics().mean_queue_length == pytest.approx(mc.mean_queue_length)
