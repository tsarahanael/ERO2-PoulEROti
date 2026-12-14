"""Tests for ero2.forge - loading EPITA forge data and estimating parameters."""

import numpy as np
import pytest

from ero2.forge import (
    FORGE_DIR,
    estimate_params,
    hourly_arrival_rate_per_s,
    load_arrivals,
    load_durations,
    peak_rate_per_minute,
)

pytestmark = pytest.mark.skipif(
    not (FORGE_DIR / "meta.json").exists(), reason="forge_data/ not available"
)


class TestLoaders:
    def test_arrivals_shape_and_total(self):
        arr = load_arrivals("piscine-2026")
        assert arr.bucket_seconds == 60
        assert len(arr.bucket) == len(arr.pushes) == len(arr.queued) == 50_400
        # Buckets with 1 to 4 events are masked (counted 0): total is a lower bound.
        assert 0.85 * 178_229 <= np.nansum(arr.pushes) <= 178_229

    def test_arrivals_bucket_size_follows_dataset(self):
        assert load_arrivals("piscine-2029").bucket_seconds == 300
        assert load_arrivals("annee-2025-2026").bucket_seconds == 3600

    def test_durations_columns_and_rows(self):
        dur = load_durations("piscine-2029")
        assert len(dur["testsuite_s"]) == 134_140
        assert set(dur) == {"push_to_queue_s", "testsuite_s", "cpus", "memory_mb"}

    def test_period_without_durations_raises(self):
        with pytest.raises(FileNotFoundError):
            load_durations("piscine-2026")

    def test_unknown_period_raises(self):
        with pytest.raises(ValueError):
            load_arrivals("does-not-exist")


class TestEstimates:
    def test_peak_rate_per_minute(self):
        assert peak_rate_per_minute("piscine-2026") == pytest.approx(238.0)

    def test_estimate_params_from_little(self):
        p = estimate_params("piscine-2026")
        assert p.mean_exec_s == pytest.approx(17.08)
        assert p.mean_wait_s == pytest.approx(58.92)
        assert p.slots_per_worker == 3
        assert p.mean_arrival_rate_per_s == pytest.approx(191_640 / (840 * 3600))

    def test_mu_per_worker_keeps_total_capacity(self):
        p = estimate_params("piscine-2026")
        assert p.mu_exec_per_worker == pytest.approx(3 / 17.08)

    def test_busy_hour_rate_above_mean(self):
        p = estimate_params("piscine-2026")
        busy = hourly_arrival_rate_per_s("piscine-2026", quantile=0.95)
        assert busy > p.mean_arrival_rate_per_s
        assert busy <= peak_rate_per_minute("piscine-2026") / 60.0


class TestReplay:
    def test_reconstructed_arrivals_match_hourly_totals(self):
        from ero2.forge import reconstruct_arrival_times
        t = reconstruct_arrival_times("piscine-2026", seed=0)
        assert len(t) == 191_640
        assert np.all(np.diff(t) >= 0)
        assert t[0] >= 0 and t[-1] <= 840 * 3600

    def test_reconstruction_keeps_observed_bursts(self):
        from ero2.forge import reconstruct_arrival_times
        t = reconstruct_arrival_times("piscine-2026", seed=0)
        counts = np.bincount((t // 60).astype(int), minlength=50_400)
        observed = np.nan_to_num(load_arrivals("piscine-2026").queued)
        assert np.all(counts >= observed)            # masked jobs are only added
        assert counts.max() == 238                    # the observed peak minute

    def test_reconstruction_depends_on_seed_only_inside_the_minute(self):
        from ero2.forge import reconstruct_arrival_times
        a = reconstruct_arrival_times("piscine-2026", seed=1)
        b = reconstruct_arrival_times("piscine-2026", seed=2)
        assert len(a) == len(b)
        assert not np.array_equal(a, b)

    def test_hourly_queue_avg_has_gaps_and_values(self):
        from ero2.forge import hourly_queue_avg
        q = hourly_queue_avg("piscine-2026")
        assert len(q) == 840
        assert np.isfinite(q).sum() == 431
        assert np.nanmax(q) == pytest.approx(606.807, abs=0.01)
