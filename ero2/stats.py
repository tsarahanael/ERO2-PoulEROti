"""Statistical utilities for ERO2 queuing analysis."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats as sp_stats


def confidence_interval(
    data: Sequence[float], alpha: float = 0.05
) -> tuple[float, float]:
    """Return the (1-alpha) Student-t confidence interval for the mean.

    Parameters
    ----------
    data:
        Sample values (one per Monte Carlo replication).
    alpha:
        Significance level. Default 0.05 gives a 95 % CI.

    Returns
    -------
    (ci_low, ci_high)
    """
    arr = np.asarray(data, dtype=float)
    n = len(arr)
    if n < 2:
        raise ValueError("Need at least 2 observations to compute a CI.")
    mean = arr.mean()
    se = arr.std(ddof=1) / math.sqrt(n)
    t_crit = sp_stats.t.ppf(1 - alpha / 2, df=n - 1)
    margin = t_crit * se
    return float(mean - margin), float(mean + margin)


def cohen_d(sample1: Sequence[float], sample2: Sequence[float]) -> float:
    """Cohen's d effect size between two independent samples.

    d = (mean2 - mean1) / pooled_std
    where pooled_std = sqrt((std1² + std2²) / 2).

    Interpretation: |d| < 0.2 negligible, 0.2–0.5 small,
    0.5–0.8 medium, ≥ 0.8 large.
    """
    a1 = np.asarray(sample1, dtype=float)
    a2 = np.asarray(sample2, dtype=float)
    pooled_std = math.sqrt((a1.std(ddof=1) ** 2 + a2.std(ddof=1) ** 2) / 2)
    diff = float(a2.mean() - a1.mean())
    if pooled_std == 0.0:
        # d is undefined for constant samples; preserve the sign of the difference.
        if diff == 0.0:
            return 0.0
        return math.copysign(float("inf"), diff)
    return diff / pooled_std


def gini(values: Sequence[float]) -> float:
    """Gini inequality index.

    G = Σᵢ Σⱼ |wᵢ − wⱼ| / (2 · n² · w̄)

    Returns 0 for perfect equality, approaches 1 for maximum inequality.
    Returns 0.0 if the mean is zero (degenerate case).
    """
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        raise ValueError("Empty sequence.")
    mean = arr.mean()
    if mean == 0.0:
        return 0.0
    diff_sum = float(np.abs(arr[:, None] - arr[None, :]).sum())
    return diff_sum / (2.0 * n ** 2 * mean)


def jain(values: Sequence[float]) -> float:
    """Jain fairness index.

    J = (Σᵢ wᵢ)² / (n · Σᵢ wᵢ²)

    Returns 1 for perfect equality, 1/n for maximum inequality.
    Returns 1.0 if all values are zero (degenerate case).
    """
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        raise ValueError("Empty sequence.")
    sum_sq = float(np.sum(arr ** 2))
    if sum_sq == 0.0:
        return 1.0
    return float(arr.sum() ** 2 / (n * sum_sq))


def check_littles_law(
    mean_n: float,
    lambda_eff: float,
    mean_t: float,
    tol: float = 0.05,
) -> bool:
    """Check whether E[N] ≈ λ_eff · E[T] within a relative tolerance.

    Parameters
    ----------
    mean_n:
        Observed mean number of clients in the system.
    lambda_eff:
        Effective arrival rate (arrivals that actually enter the system).
    mean_t:
        Observed mean sojourn time.
    tol:
        Relative tolerance. Default 0.05 means within 5 %.

    Returns
    -------
    True if the law holds within tolerance.
    """
    theoretical = lambda_eff * mean_t
    if theoretical == 0.0:
        return mean_n == 0.0
    relative_error = abs(mean_n - theoretical) / theoretical
    return relative_error <= tol
