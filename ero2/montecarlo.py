"""Monte Carlo runner for ERO2 queuing simulations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Protocol, runtime_checkable

import numpy as np

from ero2.models import Statistics
from ero2.stats import cohen_d, confidence_interval


@runtime_checkable
class Simulator(Protocol):
    """Any object with a .run(duration, seed) method."""

    def run(self, duration: float, seed: int = 0):
        ...


@dataclass
class MonteCarloSummary:
    """Aggregated result of B Monte Carlo replications."""

    replications: List[Statistics] = field(default_factory=list)
    mean_sojourn: float = 0.0
    std_sojourn: float = 0.0
    ci_low: float = 0.0
    ci_high: float = 0.0
    mean_rejection_rate: float = 0.0
    mean_blank_rate: float = 0.0
    mean_utilization: float = 0.0
    mean_queue_length: float = 0.0

    def to_statistics(self) -> Statistics:
        return Statistics(
            mean_sojourn=self.mean_sojourn,
            variance_sojourn=self.std_sojourn ** 2,
            rejection_rate=self.mean_rejection_rate,
            blank_rate=self.mean_blank_rate,
            server_utilization=self.mean_utilization,
            mean_queue_length=self.mean_queue_length,
            ci_low=self.ci_low,
            ci_high=self.ci_high,
        )


@dataclass
class CRNResult:
    """Result of a CRN-paired comparison between two simulator configurations."""

    differences: List[float] = field(default_factory=list)  # D_b = sojourn_B − sojourn_A
    ci_low: float = 0.0
    ci_high: float = 0.0
    cohen_d: float = 0.0
    mean_diff: float = 0.0
    summaries_a: List[Statistics] = field(default_factory=list)
    summaries_b: List[Statistics] = field(default_factory=list)

    @property
    def significant(self) -> bool:
        """True when 0 ∉ CI₉₅%(Δ) - difference is statistically significant."""
        return not (self.ci_low <= 0.0 <= self.ci_high)


def run_monte_carlo(
    simulator: Simulator,
    duration: float,
    B: int = 30,
    base_seed: int = 0,
) -> MonteCarloSummary:
    """Run B independent replications and return aggregated statistics.

    Parameters
    ----------
    simulator:
        Any simulator with a .run(duration, seed) method.
    duration:
        Simulated time per replication.
    B:
        Number of replications (minimum recommended: 30).
    base_seed:
        Replication b uses seed = base_seed + b, ensuring independence.

    Returns
    -------
    MonteCarloSummary
    """
    if B < 2:
        raise ValueError("B must be at least 2 to compute statistics.")

    replications: List[Statistics] = []

    for b in range(B):
        stats = simulator.run(duration=duration, seed=base_seed + b).to_statistics()
        replications.append(stats)

    sojourns = [s.mean_sojourn for s in replications]
    ci_lo, ci_hi = confidence_interval(sojourns)

    return MonteCarloSummary(
        replications=replications,
        mean_sojourn=float(np.mean(sojourns)),
        std_sojourn=float(np.std(sojourns, ddof=1)),
        ci_low=ci_lo,
        ci_high=ci_hi,
        mean_rejection_rate=float(np.mean([s.rejection_rate for s in replications])),
        mean_blank_rate=float(np.mean([s.blank_rate for s in replications])),
        mean_utilization=float(np.mean([s.server_utilization for s in replications])),
        mean_queue_length=float(np.mean([s.mean_queue_length for s in replications])),
    )


def run_crn(
    sim_a: Simulator,
    sim_b: Simulator,
    duration: float,
    B: int = 30,
    base_seed: int = 0,
) -> CRNResult:
    """Compare two configurations using Common Random Numbers.

    Both simulators receive the same seed per replication, coupling their
    random paths and reducing the variance of D_b = sojourn_B − sojourn_A.

    Parameters
    ----------
    sim_a, sim_b:
        The two configurations to compare.
    duration:
        Simulated time per replication.
    B:
        Number of paired replications.
    base_seed:
        Replication b uses seed = base_seed + b.

    Returns
    -------
    CRNResult with differences, CI, Cohen's d, and significance flag.
    """
    if B < 2:
        raise ValueError("B must be at least 2 to compute statistics.")

    summaries_a: List[Statistics] = []
    summaries_b: List[Statistics] = []
    differences: List[float] = []

    for b in range(B):
        seed = base_seed + b
        ra = sim_a.run(duration=duration, seed=seed).to_statistics()
        rb = sim_b.run(duration=duration, seed=seed).to_statistics()
        summaries_a.append(ra)
        summaries_b.append(rb)
        differences.append(rb.mean_sojourn - ra.mean_sojourn)

    ci_lo, ci_hi = confidence_interval(differences)
    d = cohen_d(
        [s.mean_sojourn for s in summaries_a],
        [s.mean_sojourn for s in summaries_b],
    )

    return CRNResult(
        differences=differences,
        ci_low=ci_lo,
        ci_high=ci_hi,
        cohen_d=d,
        mean_diff=float(np.mean(differences)),
        summaries_a=summaries_a,
        summaries_b=summaries_b,
    )
