"""Tests for ero2.stats — CI, Cohen's d, Gini, Jain, Little's Law."""

import math

import numpy as np
import pytest
from ero2.stats import check_littles_law, cohen_d, confidence_interval, gini, jain


class TestConfidenceInterval:
    def test_constant_series(self):
        data = [5.0] * 30
        lo, hi = confidence_interval(data)
        assert lo == pytest.approx(5.0, abs=1e-9)
        assert hi == pytest.approx(5.0, abs=1e-9)

    def test_width_decreases_with_more_samples(self):
        rng = np.random.default_rng(0)
        small = rng.normal(0, 1, 10).tolist()
        large = rng.normal(0, 1, 100).tolist()
        lo_s, hi_s = confidence_interval(small)
        lo_l, hi_l = confidence_interval(large)
        assert (hi_s - lo_s) > (hi_l - lo_l)

    def test_raises_on_single_observation(self):
        with pytest.raises(ValueError):
            confidence_interval([3.0])

    def test_symmetric_around_mean(self):
        data = [1.0, 2.0, 3.0, 4.0, 5.0]
        lo, hi = confidence_interval(data)
        mean = sum(data) / len(data)
        assert (lo + hi) / 2 == pytest.approx(mean, rel=1e-9)

    def test_alpha_affects_width(self):
        data = list(range(1, 31))
        lo_95, hi_95 = confidence_interval(data, alpha=0.05)
        lo_99, hi_99 = confidence_interval(data, alpha=0.01)
        assert (hi_99 - lo_99) > (hi_95 - lo_95)


class TestCohenD:
    def test_identical_samples_zero(self):
        s = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert cohen_d(s, s) == pytest.approx(0.0)

    def test_large_effect(self):
        rng = np.random.default_rng(42)
        s1 = rng.normal(0, 1, 1000).tolist()
        s2 = rng.normal(2, 1, 1000).tolist()
        d = cohen_d(s1, s2)
        # pooled std ≈ 1, mean diff = 2 → d ≈ 2
        assert abs(d) == pytest.approx(2.0, abs=0.15)

    def test_sign_direction(self):
        s1 = [1.0] * 50
        s2 = [3.0] * 50
        # s2 > s1 → d > 0
        assert cohen_d(s1, s2) > 0

    def test_zero_variance_equal_means_returns_zero(self):
        s1 = [5.0] * 10
        s2 = [5.0] * 10
        assert cohen_d(s1, s2) == pytest.approx(0.0)

    def test_zero_variance_unequal_means_preserves_sign(self):
        import math
        s1 = [1.0] * 10
        s2 = [3.0] * 10
        d = cohen_d(s1, s2)
        assert d > 0 and math.isinf(d)


class TestGini:
    def test_perfect_equality(self):
        values = [3.0] * 20
        assert gini(values) == pytest.approx(0.0, abs=1e-9)

    def test_maximum_inequality(self):
        # one person has everything, rest have nothing
        values = [1.0] + [0.0] * 9
        # G approaches (n-1)/n for this case
        g = gini(values)
        assert g == pytest.approx(0.9, abs=1e-9)

    def test_bounded_zero_one(self):
        rng = np.random.default_rng(7)
        values = rng.exponential(2, 50).tolist()
        g = gini(values)
        assert 0.0 <= g <= 1.0

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            gini([])

    def test_all_zero_returns_zero(self):
        assert gini([0.0, 0.0, 0.0]) == pytest.approx(0.0)


class TestJain:
    def test_perfect_equality(self):
        values = [4.0] * 10
        assert jain(values) == pytest.approx(1.0, abs=1e-9)

    def test_minimum_fairness(self):
        # one non-zero, rest zero → J approaches 1/n
        n = 10
        values = [1.0] + [0.0] * (n - 1)
        # J = 1^2 / (n * 1^2) = 1/n
        assert jain(values) == pytest.approx(1.0 / n, abs=1e-9)

    def test_bounded(self):
        rng = np.random.default_rng(9)
        values = rng.exponential(1, 20).tolist()
        j = jain(values)
        assert 0.0 < j <= 1.0

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            jain([])

    def test_all_zero_returns_one(self):
        assert jain([0.0, 0.0, 0.0]) == pytest.approx(1.0)


class TestLittlesLaw:
    def test_exact_match(self):
        # E[N] = λ·E[T] exactly
        assert check_littles_law(mean_n=2.0, lambda_eff=1.0, mean_t=2.0)

    def test_within_tolerance(self):
        # 3% relative error, default tol=5%
        assert check_littles_law(mean_n=2.06, lambda_eff=1.0, mean_t=2.0, tol=0.05)

    def test_outside_tolerance(self):
        # 20% relative error
        assert not check_littles_law(mean_n=2.4, lambda_eff=1.0, mean_t=2.0, tol=0.05)

    def test_zero_lambda(self):
        assert check_littles_law(mean_n=0.0, lambda_eff=0.0, mean_t=5.0)

    def test_mm1_theoretical(self):
        # M/M/1: λ=0.5, µ=1 → E[T]=2, E[N]=ρ/(1-ρ)=1
        assert check_littles_law(mean_n=1.0, lambda_eff=0.5, mean_t=2.0)
