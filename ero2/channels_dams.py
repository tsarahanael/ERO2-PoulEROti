"""
Channels-and-Dams queue simulator (Case Study 2).

Extends the Waterfall model with two student populations sharing the same
two-stage infrastructure:

  ING   — high arrival rate (λ_ing), shorter service time
  PREPA — lower arrival rate (λ_prepa), longer service time

Blocking gate
-------------
When gate_tb is set, the gate cycles: open for tb, closed for tb/2, repeat.
During the closed period all arrivals are rejected regardless of population.
The gate is modelled as toggle events scheduled in the heap rather than a
time-stepped poll, so it fires at exact cycle boundaries.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ero2.models import Client, Event, Statistics
from ero2.stats import gini, jain

_GATE_OPEN = "gate_open"
_GATE_CLOSE = "gate_close"


@dataclass
class ChannelsDamsResult:
    """Raw output of one ChannelsDamsSimulator run."""

    clients: List[Client] = field(default_factory=list)
    total_arrivals: int = 0
    rejected_count: int = 0
    blank_count: int = 0
    mean_n: float = 0.0
    server_utilization: float = 0.0

    @property
    def sojourn_times(self) -> List[float]:
        return [
            c.sojourn_time
            for c in self.clients
            if not c.rejected and c.departure_time is not None
        ]

    @property
    def per_population_sojourn(self) -> Dict[str, List[float]]:
        result: Dict[str, List[float]] = {}
        for c in self.clients:
            if not c.rejected and c.departure_time is not None:
                result.setdefault(c.population, []).append(c.sojourn_time)
        return result

    @property
    def per_population_mean_sojourn(self) -> Dict[str, float]:
        return {
            pop: float(np.mean(times))
            for pop, times in self.per_population_sojourn.items()
            if times
        }

    def to_statistics(self, population: Optional[str] = None) -> Statistics:
        """Aggregate statistics, optionally filtered to one population."""
        if population is not None:
            st = self.per_population_sojourn.get(population, [])
        else:
            st = self.sojourn_times

        mean_s = float(np.mean(st)) if st else 0.0
        var_s = float(np.var(st, ddof=1)) if len(st) > 1 else 0.0
        total_non_rej = self.total_arrivals - self.rejected_count
        blank_rate = self.blank_count / total_non_rej if total_non_rej > 0 else 0.0
        rej_rate = self.rejected_count / self.total_arrivals if self.total_arrivals else 0.0

        return Statistics(
            mean_sojourn=mean_s,
            variance_sojourn=var_s,
            rejection_rate=rej_rate,
            blank_rate=blank_rate,
            server_utilization=self.server_utilization,
        )

    def fairness(self) -> Dict[str, float]:
        """Gini and Jain indices over per-population mean sojourn times."""
        means = list(self.per_population_mean_sojourn.values())
        if len(means) < 2:
            return {"gini": 0.0, "jain": 1.0}
        return {"gini": gini(means), "jain": jain(means)}


class ChannelsDamsSimulator:
    """Event-driven two-population, two-stage queue simulator.

    Parameters
    ----------
    lambda_ing:
        Arrival rate for ING population.
    mu_ing:
        Service rate per server for ING jobs (stage 1).
    lambda_prepa:
        Arrival rate for PREPA population.
    mu_prepa:
        Service rate per server for PREPA jobs (stage 1).
    num_servers:
        Number of shared stage-1 execution servers.
    mu_dispatch:
        Stage-2 dispatch service rate (single server).
    ks:
        Stage-1 capacity (None = infinite).
    kf:
        Stage-2 capacity (None = infinite).
    gate_tb:
        Gate open duration. Cycles open(tb)/closed(tb/2).
        None means no gate (gate always open).
    backup_prob:
        Backup probability for stage-2 overflow (same semantics as Waterfall).
    """

    def __init__(
        self,
        lambda_ing: float,
        mu_ing: float,
        lambda_prepa: float,
        mu_prepa: float,
        num_servers: int = 1,
        mu_dispatch: float = 1.0,
        ks: Optional[int] = None,
        kf: Optional[int] = None,
        gate_tb: Optional[float] = None,
        backup_prob: float = 0.0,
    ) -> None:
        for name, val in [
            ("lambda_ing", lambda_ing), ("mu_ing", mu_ing),
            ("lambda_prepa", lambda_prepa), ("mu_prepa", mu_prepa),
            ("mu_dispatch", mu_dispatch),
        ]:
            if val <= 0:
                raise ValueError(f"{name} must be positive.")
        if num_servers < 1:
            raise ValueError("num_servers must be at least 1.")
        if gate_tb is not None and gate_tb <= 0:
            raise ValueError("gate_tb must be positive when specified.")

        self.lambda_ing = lambda_ing
        self.mu_ing = mu_ing
        self.lambda_prepa = lambda_prepa
        self.mu_prepa = mu_prepa
        self.num_servers = num_servers
        self.mu_dispatch = mu_dispatch
        self.ks = ks
        self.kf = kf
        self.gate_tb = gate_tb
        self.backup_prob = backup_prob
        self._mu: Dict[str, float] = {"ING": mu_ing, "PREPA": mu_prepa}

    def run(self, duration: float, seed: int = 0) -> ChannelsDamsResult:
        rng = np.random.default_rng(seed)
        result = ChannelsDamsResult()

        heap: list[Event] = []
        ev_ctr = 0

        s1_waiting: list[int] = []
        s1_busy: set[int] = set()
        s2_waiting: list[int] = []
        s2_busy: Optional[int] = None
        backup_store: list[int] = []
        clients: dict[int, Client] = {}

        gate_open: bool = True
        last_t = 0.0
        area_n = 0.0
        area_s1_busy = 0.0

        def n_total() -> int:
            s2_in = len(s2_waiting) + (1 if s2_busy is not None else 0)
            return len(s1_waiting) + len(s1_busy) + s2_in

        def s2_occupancy() -> int:
            return len(s2_waiting) + (1 if s2_busy is not None else 0)

        def schedule(t: float, etype: str, cid: int, stage: int = 1) -> None:
            nonlocal ev_ctr
            heapq.heappush(heap, Event(time=t, event_id=ev_ctr,
                                       type=etype, client_id=cid, queue_stage=stage))
            ev_ctr += 1

        def accumulate(now: float) -> None:
            nonlocal last_t, area_n, area_s1_busy
            dt = now - last_t
            area_n += n_total() * dt
            area_s1_busy += len(s1_busy) * dt
            last_t = now

        def admit_to_s2(now: float, cid: int) -> None:
            nonlocal s2_busy, ev_ctr
            if s2_busy is None:
                s2_busy = cid
                svc = rng.exponential(1.0 / self.mu_dispatch)
                heapq.heappush(heap, Event(time=now + svc, event_id=ev_ctr,
                                           type="s2_departure", client_id=cid,
                                           queue_stage=2))
                ev_ctr += 1
            else:
                s2_waiting.append(cid)

        def flush_backup(now: float) -> None:
            while backup_store and (self.kf is None or s2_occupancy() < self.kf):
                admit_to_s2(now, backup_store.pop(0))

        schedule(rng.exponential(1.0 / self.lambda_ing), "arrival_ing", 0)
        schedule(rng.exponential(1.0 / self.lambda_prepa), "arrival_prepa", 1)
        next_cid = 2

        if self.gate_tb is not None:
            schedule(self.gate_tb, _GATE_CLOSE, -1)

        while heap:
            event = heapq.heappop(heap)
            now = event.time
            if now > duration:
                break
            accumulate(now)

            if event.type == _GATE_CLOSE:
                gate_open = False
                schedule(now + self.gate_tb / 2.0, _GATE_OPEN, -1)
                continue

            if event.type == _GATE_OPEN:
                gate_open = True
                schedule(now + self.gate_tb, _GATE_CLOSE, -1)
                continue

            if event.type in ("arrival_ing", "arrival_prepa"):
                population = "ING" if event.type == "arrival_ing" else "PREPA"
                lam = self.lambda_ing if population == "ING" else self.lambda_prepa
                result.total_arrivals += 1
                cid = event.client_id

                schedule(now + rng.exponential(1.0 / lam), event.type, next_cid)
                next_cid += 1

                if not gate_open:
                    clients[cid] = Client(id=cid, arrival_time=now, rejected=True,
                                          population=population)
                    result.rejected_count += 1
                    continue

                s1_occ = len(s1_waiting) + len(s1_busy)
                if self.ks is not None and s1_occ >= self.ks:
                    clients[cid] = Client(id=cid, arrival_time=now, rejected=True,
                                          population=population)
                    result.rejected_count += 1
                    continue

                c = Client(id=cid, arrival_time=now, population=population)
                clients[cid] = c

                if len(s1_busy) < self.num_servers:
                    c.service_start_time = now
                    s1_busy.add(cid)
                    mu = self._mu[population]
                    schedule(now + rng.exponential(1.0 / mu), "s1_departure", cid)
                else:
                    s1_waiting.append(cid)

            elif event.type == "s1_departure":
                cid = event.client_id
                if cid not in s1_busy:
                    continue
                s1_busy.discard(cid)

                if s1_waiting:
                    ncid = s1_waiting.pop(0)
                    nc = clients[ncid]
                    nc.service_start_time = now
                    s1_busy.add(ncid)
                    mu = self._mu[nc.population]
                    schedule(now + rng.exponential(1.0 / mu), "s1_departure", ncid)

                do_backup = self.backup_prob > 0.0 and rng.random() < self.backup_prob

                if do_backup:
                    if self.kf is None or s2_occupancy() < self.kf:
                        admit_to_s2(now, cid)
                    else:
                        backup_store.append(cid)
                else:
                    if self.kf is None or s2_occupancy() < self.kf:
                        admit_to_s2(now, cid)
                    else:
                        result.blank_count += 1
                        clients[cid].departure_time = now
                        result.clients.append(clients[cid])

            elif event.type == "s2_departure":
                cid = event.client_id
                if s2_busy != cid:
                    continue
                s2_busy = None
                clients[cid].departure_time = now
                result.clients.append(clients[cid])

                if s2_waiting:
                    ncid = s2_waiting.pop(0)
                    s2_busy = ncid
                    schedule(now + rng.exponential(1.0 / self.mu_dispatch),
                             "s2_departure", ncid, stage=2)
                elif backup_store:
                    flush_backup(now)

        accumulate(duration)
        result.mean_n = area_n / duration
        result.server_utilization = (area_s1_busy / duration) / self.num_servers

        for c in clients.values():
            if c.departure_time is None and not c.rejected:
                result.clients.append(c)

        return result
