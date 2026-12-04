"""Tests for ero2.waterfall — WaterfallSimulator."""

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
