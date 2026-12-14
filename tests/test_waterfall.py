"""Tests for ero2.waterfall - WaterfallSimulator."""

import numpy as np
import pytest
from ero2.waterfall import WaterfallSimulator


DURATION = 10_000
SEED = 42


class TestWaterfallInfiniteQueues:
    def test_stable_run_produces_sojourn_times(self):
        sim = WaterfallSimulator(lambda_=1.0, mu_exec=2.0, num_servers=2,
                                 mu_dispatch=3.0)
        r = sim.run(DURATION, SEED)
        assert len(r.sojourn_times) > 0

    def test_no_blanks_infinite_capacity(self):
        sim = WaterfallSimulator(lambda_=1.0, mu_exec=2.0, num_servers=2,
                                 mu_dispatch=3.0)
        r = sim.run(DURATION, SEED)
        assert r.blank_count == 0

    def test_no_rejections_infinite_capacity(self):
        sim = WaterfallSimulator(lambda_=1.0, mu_exec=2.0, num_servers=2,
                                 mu_dispatch=3.0)
        r = sim.run(DURATION, SEED)
        assert r.rejected_count == 0

    def test_sojourn_includes_both_stages(self):
        # With two stages, mean sojourn must exceed mean stage-1 service time alone
        sim = WaterfallSimulator(lambda_=0.5, mu_exec=2.0, num_servers=1,
                                 mu_dispatch=2.0)
        r = sim.run(DURATION, SEED)
        mean_s = float(np.mean(r.sojourn_times))
        # E[service stage1] = 1/mu_exec = 0.5; sojourn should be > 0.5
        assert mean_s > 0.5

    def test_variance_positive(self):
        sim = WaterfallSimulator(lambda_=0.5, mu_exec=2.0, num_servers=1,
                                 mu_dispatch=2.0)
        r = sim.run(DURATION, SEED)
        stats = r.to_statistics()
        assert stats.variance_sojourn > 0.0


class TestWaterfallFiniteQueues:
    def test_stage1_finite_causes_rejections(self):
        # Very high load, tiny stage-1 buffer
        sim = WaterfallSimulator(lambda_=5.0, mu_exec=1.0, num_servers=1,
                                 mu_dispatch=2.0, ks=2)
        r = sim.run(DURATION, SEED)
        assert r.rejected_count > 0

    def test_stage2_finite_causes_blanks_no_backup(self):
        # High throughput from stage 1, tiny stage-2 buffer, no backup
        sim = WaterfallSimulator(lambda_=2.0, mu_exec=5.0, num_servers=2,
                                 mu_dispatch=1.0, kf=1, backup_prob=0.0)
        r = sim.run(DURATION, SEED)
        assert r.blank_count > 0

    def test_rejection_rate_in_range(self):
        sim = WaterfallSimulator(lambda_=5.0, mu_exec=1.0, num_servers=1,
                                 mu_dispatch=2.0, ks=2)
        r = sim.run(DURATION, SEED)
        stats = r.to_statistics()
        assert 0.0 < stats.rejection_rate < 1.0

    def test_blank_rate_in_range(self):
        sim = WaterfallSimulator(lambda_=2.0, mu_exec=5.0, num_servers=2,
                                 mu_dispatch=1.0, kf=1, backup_prob=0.0)
        r = sim.run(DURATION, SEED)
        stats = r.to_statistics()
        assert 0.0 < stats.blank_rate < 1.0


class TestWaterfallBackup:
    def test_systematic_backup_eliminates_blanks(self):
        sim = WaterfallSimulator(lambda_=2.0, mu_exec=5.0, num_servers=2,
                                 mu_dispatch=1.0, kf=2, backup_prob=1.0)
        r = sim.run(DURATION, SEED)
        assert r.blank_count == 0

    def test_no_backup_has_blanks(self):
        sim = WaterfallSimulator(lambda_=2.0, mu_exec=5.0, num_servers=2,
                                 mu_dispatch=1.0, kf=2, backup_prob=0.0)
        r = sim.run(DURATION, SEED)
        assert r.blank_count > 0

    def test_random_backup_reduces_blanks(self):
        base = dict(lambda_=2.0, mu_exec=5.0, num_servers=2,
                    mu_dispatch=1.0, kf=2)
        r_none = WaterfallSimulator(**base, backup_prob=0.0).run(DURATION, SEED)
        r_half = WaterfallSimulator(**base, backup_prob=0.5).run(DURATION, SEED)
        r_full = WaterfallSimulator(**base, backup_prob=1.0).run(DURATION, SEED)
        assert r_none.blank_count >= r_half.blank_count >= r_full.blank_count

    def test_systematic_backup_blank_rate_zero(self):
        sim = WaterfallSimulator(lambda_=2.0, mu_exec=5.0, num_servers=2,
                                 mu_dispatch=1.0, kf=2, backup_prob=1.0)
        r = sim.run(DURATION, SEED)
        stats = r.to_statistics()
        assert stats.blank_rate == pytest.approx(0.0)


class TestWaterfallReproducibility:
    def test_seeded_reproducibility(self):
        sim = WaterfallSimulator(lambda_=1.0, mu_exec=2.0, num_servers=2,
                                 mu_dispatch=3.0, ks=10, kf=5)
        r1 = sim.run(DURATION, SEED)
        r2 = sim.run(DURATION, SEED)
        assert r1.sojourn_times == r2.sojourn_times
        assert r1.rejected_count == r2.rejected_count
        assert r1.blank_count == r2.blank_count


class TestWaterfallQueueLength:
    def test_zero_load_has_no_waiting_tags(self):
        sim = WaterfallSimulator(lambda_=0.01, mu_exec=10.0, num_servers=2,
                                 mu_dispatch=10.0)
        r = sim.run(DURATION, SEED)
        assert 0.0 <= r.mean_queue_length < 0.01

    def test_statistics_carry_queue_length(self):
        sim = WaterfallSimulator(lambda_=1.5, mu_exec=1.0, num_servers=2,
                                 mu_dispatch=50.0)
        r = sim.run(DURATION, SEED)
        assert r.to_statistics().mean_queue_length == pytest.approx(r.mean_queue_length)

    def test_queue_length_matches_mmc_theory(self):
        from ero2.montecarlo import run_monte_carlo
        from ero2.theory import mmc_mean_queue_length

        sim = WaterfallSimulator(lambda_=1.5, mu_exec=1.0, num_servers=2,
                                 mu_dispatch=500.0)
        mc = run_monte_carlo(sim, duration=20_000, B=30, base_seed=0)
        theory = mmc_mean_queue_length(2, 1.5, 1.0)
        assert mc.mean_queue_length == pytest.approx(theory, rel=0.07)

    def test_littles_law_holds_with_backup(self):
        # Backed-up results must count in mean_n, otherwise Little's law fails.
        sim = WaterfallSimulator(lambda_=2.0, mu_exec=1.5, num_servers=2,
                                 mu_dispatch=2.2, kf=1, backup_prob=1.0)
        r = sim.run(50_000, SEED)
        done = [c for c in r.clients if c.departure_time is not None]
        mean_t = float(np.mean([c.sojourn_time for c in done]))
        assert r.mean_n == pytest.approx(2.0 * mean_t, rel=0.03)


class TestWaterfallPeakServers:
    def test_no_threshold_matches_default(self):
        base = WaterfallSimulator(lambda_=1.0, mu_exec=1.0, num_servers=2,
                                  mu_dispatch=5.0)
        same = WaterfallSimulator(lambda_=1.0, mu_exec=1.0, num_servers=2,
                                  mu_dispatch=5.0, peak_servers=3,
                                  peak_threshold=None)
        a = base.run(DURATION, SEED).to_statistics()
        b = same.run(DURATION, SEED).to_statistics()
        assert a == b

    def test_peak_servers_cut_sojourn_under_overload(self):
        kwargs = dict(lambda_=2.5, mu_exec=1.0, num_servers=2, mu_dispatch=10.0)
        without = WaterfallSimulator(**kwargs).run(2_000, SEED).to_statistics()
        with_peak = WaterfallSimulator(
            **kwargs, peak_servers=3, peak_threshold=5
        ).run(2_000, SEED).to_statistics()
        assert with_peak.mean_sojourn < without.mean_sojourn

    def test_peak_servers_idle_under_light_load(self):
        # Light load never reaches the threshold: same utilisation as base.
        kwargs = dict(lambda_=0.2, mu_exec=1.0, num_servers=2, mu_dispatch=10.0)
        a = WaterfallSimulator(**kwargs).run(DURATION, SEED).to_statistics()
        b = WaterfallSimulator(
            **kwargs, peak_servers=3, peak_threshold=50
        ).run(DURATION, SEED).to_statistics()
        assert a == b

    @pytest.mark.parametrize("kwargs", [
        dict(peak_servers=-1),
        dict(peak_servers=0, peak_threshold=5),
        dict(peak_servers=3, peak_threshold=0),
    ])
    def test_invalid_peak_parameters_raise(self, kwargs):
        with pytest.raises(ValueError):
            WaterfallSimulator(lambda_=1.0, mu_exec=1.0, num_servers=2, **kwargs)


class TestWaterfallBoundedBackup:
    KW = dict(lambda_=2.5, mu_exec=2.0, num_servers=2, mu_dispatch=2.6,
              ks=10, kf=3, backup_prob=1.0)

    def test_unbounded_store_has_no_blanks(self):
        r = WaterfallSimulator(**self.KW).run(DURATION, SEED)
        assert r.blank_count == 0

    def test_zero_capacity_store_behaves_like_no_backup(self):
        r = WaterfallSimulator(**self.KW, backup_capacity=0).run(DURATION, SEED)
        assert r.blank_count > 0

    def test_blanks_decrease_with_store_capacity(self):
        blanks = [
            WaterfallSimulator(**self.KW, backup_capacity=k).run(DURATION, SEED).blank_count
            for k in (0, 2, 10)
        ]
        assert blanks[0] > blanks[1] > blanks[2] >= 0

    def test_bounded_store_limits_waiting_tags(self):
        bounded = WaterfallSimulator(**self.KW, backup_capacity=2).run(DURATION, SEED)
        unbounded = WaterfallSimulator(**self.KW).run(DURATION, SEED)
        assert bounded.mean_queue_length <= unbounded.mean_queue_length

    def test_negative_capacity_raises(self):
        with pytest.raises(ValueError):
            WaterfallSimulator(**self.KW, backup_capacity=-1)


class TestWaterfallReplayedArrivals:
    def test_arrival_times_replace_poisson_arrivals(self):
        sim = WaterfallSimulator(lambda_=1000.0, mu_exec=10.0, num_servers=2,
                                 mu_dispatch=10.0, arrival_times=[1.0, 2.0, 3.0])
        r = sim.run(10.0, SEED)
        assert r.total_arrivals == 3

    def test_arrivals_after_duration_are_ignored(self):
        sim = WaterfallSimulator(lambda_=1.0, mu_exec=10.0, num_servers=2,
                                 mu_dispatch=10.0, arrival_times=[1.0, 2.0, 50.0])
        assert sim.run(10.0, SEED).total_arrivals == 2

    @pytest.mark.parametrize("times", [[2.0, 1.0], [-1.0, 2.0]])
    def test_invalid_arrival_times_raise(self, times):
        with pytest.raises(ValueError):
            WaterfallSimulator(lambda_=1.0, mu_exec=1.0, arrival_times=times)

    def test_replay_is_deterministic_for_arrivals(self):
        kw = dict(lambda_=1.0, mu_exec=2.0, num_servers=1, mu_dispatch=5.0,
                  arrival_times=[0.5 * k for k in range(1, 40)])
        a = WaterfallSimulator(**kw).run(30.0, 1)
        b = WaterfallSimulator(**kw).run(30.0, 2)
        assert a.total_arrivals == b.total_arrivals == 39


class TestWaterfallQueueSeries:
    def test_series_has_one_value_per_interval(self):
        sim = WaterfallSimulator(lambda_=1.0, mu_exec=2.0, num_servers=1,
                                 mu_dispatch=5.0, sample_interval=10.0)
        assert len(sim.run(100.0, SEED).s1_waiting_series) == 10

    def test_series_values_for_a_known_scenario(self):
        # A server that never finishes: job 1 runs, job 2 waits from t=2 onwards.
        sim = WaterfallSimulator(lambda_=1.0, mu_exec=1e-9, num_servers=1,
                                 mu_dispatch=5.0, arrival_times=[1.0, 2.0],
                                 sample_interval=5.0)
        series = sim.run(10.0, SEED).s1_waiting_series
        assert series == pytest.approx([0.6, 1.0])

    def test_no_series_without_interval(self):
        sim = WaterfallSimulator(lambda_=1.0, mu_exec=2.0, num_servers=1,
                                 mu_dispatch=5.0)
        assert sim.run(100.0, SEED).s1_waiting_series == []

    def test_non_positive_interval_raises(self):
        with pytest.raises(ValueError):
            WaterfallSimulator(lambda_=1.0, mu_exec=1.0, sample_interval=0.0)
