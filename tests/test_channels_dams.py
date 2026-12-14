"""Tests for ero2.channels_dams - ChannelsDamsSimulator."""

import numpy as np
import pytest
from ero2.channels_dams import ChannelsDamsSimulator


DURATION = 10_000
SEED = 7

BASE = dict(
    lambda_ing=3.0, mu_ing=2.0,
    lambda_prepa=0.5, mu_prepa=0.5,
    num_servers=5, mu_dispatch=6.0,
)


class TestChannelsDamsBaseline:
    """Case 2.1 - no gate, two populations."""

    def test_both_populations_present(self):
        sim = ChannelsDamsSimulator(**BASE)
        r = sim.run(DURATION, SEED)
        pops = set(r.per_population_sojourn.keys())
        assert "ING" in pops
        assert "PREPA" in pops

    def test_no_blanks_infinite_capacity(self):
        sim = ChannelsDamsSimulator(**BASE)
        r = sim.run(DURATION, SEED)
        assert r.blank_count == 0

    def test_no_rejections_infinite_capacity(self):
        sim = ChannelsDamsSimulator(**BASE)
        r = sim.run(DURATION, SEED)
        assert r.rejected_count == 0

    def test_populations_have_different_sojourn(self):
        sim = ChannelsDamsSimulator(**BASE)
        r = sim.run(DURATION, SEED)
        means = r.per_population_mean_sojourn
        # PREPA has long service (1/0.5=2s) vs ING (1/2=0.5s) → different means
        assert means["ING"] != pytest.approx(means["PREPA"], rel=0.05)

    def test_fairness_indices_bounded(self):
        sim = ChannelsDamsSimulator(**BASE)
        r = sim.run(DURATION, SEED)
        f = r.fairness()
        assert 0.0 <= f["gini"] <= 1.0
        assert 0.0 < f["jain"] <= 1.0

    def test_seeded_reproducibility(self):
        sim = ChannelsDamsSimulator(**BASE)
        r1 = sim.run(DURATION, SEED)
        r2 = sim.run(DURATION, SEED)
        assert r1.sojourn_times == r2.sojourn_times


class TestChannelsDamsGate:
    """Case 2.2 - periodic blocking gate."""

    def test_gate_causes_rejections(self):
        sim = ChannelsDamsSimulator(**BASE, gate_tb=5.0)
        r = sim.run(DURATION, SEED)
        assert r.rejected_count > 0

    def test_no_gate_no_rejections(self):
        sim = ChannelsDamsSimulator(**BASE, gate_tb=None)
        r = sim.run(DURATION, SEED)
        assert r.rejected_count == 0

    def test_gate_reduces_total_completions(self):
        r_no_gate = ChannelsDamsSimulator(**BASE, gate_tb=None).run(DURATION, SEED)
        r_gate = ChannelsDamsSimulator(**BASE, gate_tb=5.0).run(DURATION, SEED)
        # Gate rejects arrivals, so fewer jobs complete
        assert len(r_gate.sojourn_times) < len(r_no_gate.sojourn_times)

    def test_gate_reduces_mean_sojourn(self):
        # Gate throttles ING, so congestion drops, mean sojourn for accepted jobs falls
        r_no_gate = ChannelsDamsSimulator(**BASE, gate_tb=None).run(DURATION, SEED)
        r_gate = ChannelsDamsSimulator(**BASE, gate_tb=5.0).run(DURATION, SEED)
        no_gate_mean = float(np.mean(r_no_gate.sojourn_times))
        gate_mean = float(np.mean(r_gate.sojourn_times))
        assert gate_mean < no_gate_mean

    def test_gate_invalid_tb_raises(self):
        with pytest.raises(ValueError):
            ChannelsDamsSimulator(**BASE, gate_tb=0.0)


class TestChannelsDamsPerPopulationStats:
    def test_per_population_statistics_accessible(self):
        sim = ChannelsDamsSimulator(**BASE)
        r = sim.run(DURATION, SEED)
        stats_ing = r.to_statistics(population="ING")
        stats_prepa = r.to_statistics(population="PREPA")
        assert stats_ing.mean_sojourn > 0
        assert stats_prepa.mean_sojourn > 0

    def test_overall_statistics_accessible(self):
        sim = ChannelsDamsSimulator(**BASE)
        r = sim.run(DURATION, SEED)
        stats = r.to_statistics()
        assert stats.mean_sojourn > 0
        assert stats.rejection_rate == pytest.approx(0.0)
