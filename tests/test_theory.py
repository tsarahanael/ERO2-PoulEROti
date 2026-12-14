"""Tests for ero2.theory - closed-form queuing formulas and sim-vs-theory checks."""

import pytest

from ero2.montecarlo import run_monte_carlo
from ero2.theory import (
    erlang_c,
    mm1_sojourn,
    mmc_mean_queue_length,
    mmc_mean_sojourn,
    mmc_mean_wait,
    mmck_blocking,
    tandem_mean_sojourn,
)
from ero2.waterfall import WaterfallSimulator


class TestMM1:
    def test_sojourn_formula(self):
        assert mm1_sojourn(0.5, 1.0) == pytest.approx(2.0)

    def test_unstable_raises(self):
        with pytest.raises(ValueError):
            mm1_sojourn(1.0, 1.0)


class TestErlangC:
    def test_single_server_equals_rho(self):
        assert erlang_c(1, 0.5) == pytest.approx(0.5)

    def test_two_servers_unit_load(self):
        assert erlang_c(2, 1.0) == pytest.approx(1.0 / 3.0)

    def test_unstable_raises(self):
        with pytest.raises(ValueError):
            erlang_c(2, 2.0)


class TestMMC:
    def test_mean_wait(self):
        assert mmc_mean_wait(c=2, lambda_=1.0, mu=1.0) == pytest.approx(1.0 / 3.0)

    def test_mean_sojourn_adds_service_time(self):
        w = mmc_mean_wait(c=2, lambda_=1.0, mu=1.0)
        assert mmc_mean_sojourn(c=2, lambda_=1.0, mu=1.0) == pytest.approx(w + 1.0)

    def test_mean_queue_length_is_lambda_times_wait(self):
        assert mmc_mean_queue_length(c=2, lambda_=1.0, mu=1.0) == pytest.approx(1.0 / 3.0)


class TestMMCK:
    def test_single_slot_is_erlang_b(self):
        assert mmck_blocking(c=1, K=1, a=1.0) == pytest.approx(0.5)

    def test_erlang_b_two_servers(self):
        assert mmck_blocking(c=2, K=2, a=1.0) == pytest.approx(0.2)

    def test_mm1k_unit_load(self):
        assert mmck_blocking(c=1, K=3, a=1.0) == pytest.approx(0.25)

    def test_capacity_below_servers_raises(self):
        with pytest.raises(ValueError):
            mmck_blocking(c=3, K=2, a=1.0)

    def test_overload_is_allowed(self):
        # a >= c is stable for a finite system
        assert 0.0 < mmck_blocking(c=2, K=4, a=5.0) < 1.0


class TestTandem:
    def test_sum_of_both_stages(self):
        expected = mmc_mean_sojourn(3, 1.5, 2.0) + mm1_sojourn(1.5, 3.0)
        assert tandem_mean_sojourn(1.5, 2.0, 3, 3.0) == pytest.approx(expected)

    def test_unstable_stage_two_raises(self):
        with pytest.raises(ValueError):
            tandem_mean_sojourn(2.0, 5.0, 2, 1.0)


class TestSimulationVsTheory:
    def test_infinite_waterfall_mean_sojourn(self):
        sim = WaterfallSimulator(lambda_=1.5, mu_exec=2.0, num_servers=3,
                                 mu_dispatch=3.0)
        mc = run_monte_carlo(sim, duration=10_000, B=30, base_seed=0)
        theory = tandem_mean_sojourn(1.5, 2.0, 3, 3.0)
        assert mc.mean_sojourn == pytest.approx(theory, rel=0.03)

    def test_finite_stage_one_rejection_rate(self):
        sim = WaterfallSimulator(lambda_=2.5, mu_exec=2.0, num_servers=2,
                                 mu_dispatch=50.0, ks=5)
        mc = run_monte_carlo(sim, duration=10_000, B=30, base_seed=0)
        theory = mmck_blocking(c=2, K=5, a=2.5 / 2.0)
        assert mc.mean_rejection_rate == pytest.approx(theory, abs=0.01)
