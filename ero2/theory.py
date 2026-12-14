"""Closed-form queuing formulas used to validate the simulators.

Notation: lambda_ = arrival rate, mu = service rate per server,
c = number of servers, a = lambda_ / mu = offered load (in Erlangs),
K = total system capacity (servers plus waiting room).
"""

from __future__ import annotations

import math


def mm1_sojourn(lambda_: float, mu: float) -> float:
    """Mean sojourn time of a stable M/M/1 queue: 1 / (mu - lambda)."""
    if lambda_ >= mu:
        raise ValueError("M/M/1 is unstable: need lambda_ < mu.")
    return 1.0 / (mu - lambda_)


def erlang_c(c: int, a: float) -> float:
    """Probability that an arrival must wait in a stable M/M/c queue."""
    if c < 1:
        raise ValueError("c must be at least 1.")
    if a >= c:
        raise ValueError("M/M/c is unstable: need a < c.")
    tail = (a ** c / math.factorial(c)) * (c / (c - a))
    head = sum(a ** k / math.factorial(k) for k in range(c))
    return tail / (head + tail)


def mmc_mean_wait(c: int, lambda_: float, mu: float) -> float:
    """Mean waiting time in queue of a stable M/M/c queue."""
    return erlang_c(c, lambda_ / mu) / (c * mu - lambda_)


def mmc_mean_sojourn(c: int, lambda_: float, mu: float) -> float:
    """Mean sojourn time (wait plus service) of a stable M/M/c queue."""
    return mmc_mean_wait(c, lambda_, mu) + 1.0 / mu


def mmc_mean_queue_length(c: int, lambda_: float, mu: float) -> float:
    """Mean number of waiting jobs (Little's law applied to the queue)."""
    return lambda_ * mmc_mean_wait(c, lambda_, mu)


def mmck_blocking(c: int, K: int, a: float) -> float:
    """Blocking probability of an M/M/c/K queue (valid for any load)."""
    if c < 1:
        raise ValueError("c must be at least 1.")
    if K < c:
        raise ValueError("K must be at least c.")
    weights = []
    for n in range(K + 1):
        if n <= c:
            weights.append(a ** n / math.factorial(n))
        else:
            weights.append(a ** c / math.factorial(c) * (a / c) ** (n - c))
    return weights[K] / sum(weights)


def tandem_mean_sojourn(
    lambda_: float, mu_exec: float, c: int, mu_dispatch: float
) -> float:
    """Mean sojourn time of M/M/c followed by M/M/1 with infinite queues.

    By Burke's theorem the output of a stable M/M/c queue is Poisson(lambda_),
    so the second stage is an independent M/M/1 queue.
    """
    return mmc_mean_sojourn(c, lambda_, mu_exec) + mm1_sojourn(lambda_, mu_dispatch)
