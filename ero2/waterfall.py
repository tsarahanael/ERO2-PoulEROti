"""
Two-stage Waterfall queue simulator (Case Study 1).

Stage 1 — M/M/K(/ks): K execution servers, optional finite capacity ks.
           Arrivals that find the queue full are rejected (error to student).
Stage 2 — M/M/1(/kf): 1 dispatch server, optional finite capacity kf.
           Results that find the queue full are blank returns (page blanche),
           unless a backup mechanism is active.

Backup mechanism
----------------
When backup_prob > 0, a result completing stage 1 is saved to a persistent
backup store before attempting stage-2 insertion. If stage 2 is full, the
result stays in the store and is retried whenever a stage-2 slot opens.
backup_prob=1.0 eliminates blank returns entirely; 0 < p < 1 reduces them
proportionally.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ero2.models import Client, Event, Statistics


@dataclass
class WaterfallResult:
    """Raw output of one WaterfallSimulator run."""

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

    def to_statistics(self) -> Statistics:
        st = self.sojourn_times
        mean_s = float(np.mean(st)) if st else 0.0
        var_s = float(np.var(st, ddof=1)) if len(st) > 1 else 0.0
        total_non_rejected = self.total_arrivals - self.rejected_count
        blank_rate = (
            self.blank_count / total_non_rejected if total_non_rejected > 0 else 0.0
        )
        rej_rate = (
            self.rejected_count / self.total_arrivals if self.total_arrivals > 0 else 0.0
        )
        return Statistics(
            mean_sojourn=mean_s,
            variance_sojourn=var_s,
            rejection_rate=rej_rate,
            blank_rate=blank_rate,
            server_utilization=self.server_utilization,
        )


class WaterfallSimulator:
    """Event-driven two-stage Waterfall queue simulator.

    Parameters
    ----------
    lambda_:
        Arrival rate (push-tags per unit time).
    mu_exec:
        Execution service rate per server (stage 1).
    num_servers:
        Number of execution servers K (stage 1).
    mu_dispatch:
        Dispatch service rate (stage 2, single server).
    ks:
        Stage-1 queue capacity (None = infinite).
    kf:
        Stage-2 queue capacity (None = infinite).
    backup_prob:
        Probability that a completed stage-1 result is backed up before
        attempting stage-2 insertion.
        0.0  → no backup
        1.0  → systematic backup (blank returns eliminated)
        0<p<1 → random backup
    """

    def __init__(
        self,
        lambda_: float,
        mu_exec: float,
        num_servers: int = 1,
        mu_dispatch: float = 1.0,
        ks: Optional[int] = None,
        kf: Optional[int] = None,
        backup_prob: float = 0.0,
    ) -> None:
        if lambda_ <= 0:
            raise ValueError("lambda_ must be positive.")
        if mu_exec <= 0 or mu_dispatch <= 0:
            raise ValueError("Service rates must be positive.")
        if num_servers < 1:
            raise ValueError("num_servers must be at least 1.")
        if not 0.0 <= backup_prob <= 1.0:
            raise ValueError("backup_prob must be in [0, 1].")

        self.lambda_ = lambda_
        self.mu_exec = mu_exec
        self.num_servers = num_servers
        self.mu_dispatch = mu_dispatch
        self.ks = ks
        self.kf = kf
        self.backup_prob = backup_prob

    def run(self, duration: float, seed: int = 0) -> WaterfallResult:
        """Run the two-stage waterfall simulation."""
        rng = np.random.default_rng(seed)
        result = WaterfallResult()

        heap: list[Event] = []
        ev_ctr = 0

        s1_waiting: list[int] = []
        s1_busy: set[int] = set()
        s2_waiting: list[int] = []
        s2_busy: Optional[int] = None
        backup_store: list[int] = []

        clients: dict[int, Client] = {}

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

        def flush_backup(now: float) -> None:
            while backup_store and (self.kf is None or s2_occupancy() < self.kf):
                _admit_to_s2(now, backup_store.pop(0))

        def _admit_to_s2(now: float, cid: int) -> None:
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

        schedule(rng.exponential(1.0 / self.lambda_), "arrival", 0)
        next_cid = 1

        while heap:
            event = heapq.heappop(heap)
            now = event.time
            if now > duration:
                break
            accumulate(now)

            if event.type == "arrival":
                result.total_arrivals += 1
                cid = event.client_id

                schedule(now + rng.exponential(1.0 / self.lambda_), "arrival", next_cid)
                next_cid += 1

                s1_occupancy = len(s1_waiting) + len(s1_busy)
                if self.ks is not None and s1_occupancy >= self.ks:
                    clients[cid] = Client(id=cid, arrival_time=now, rejected=True)
                    result.rejected_count += 1
                    continue

                c = Client(id=cid, arrival_time=now)
                clients[cid] = c

                if len(s1_busy) < self.num_servers:
                    c.service_start_time = now
                    s1_busy.add(cid)
                    schedule(now + rng.exponential(1.0 / self.mu_exec), "s1_departure", cid, stage=1)
                else:
                    s1_waiting.append(cid)

            elif event.type == "s1_departure":
                cid = event.client_id
                if cid not in s1_busy:
                    continue
                s1_busy.discard(cid)

                if s1_waiting:
                    ncid = s1_waiting.pop(0)
                    clients[ncid].service_start_time = now
                    s1_busy.add(ncid)
                    schedule(now + rng.exponential(1.0 / self.mu_exec), "s1_departure", ncid, stage=1)

                do_backup = self.backup_prob > 0.0 and rng.random() < self.backup_prob

                if do_backup:
                    if self.kf is None or s2_occupancy() < self.kf:
                        _admit_to_s2(now, cid)
                    else:
                        backup_store.append(cid)
                else:
                    if self.kf is None or s2_occupancy() < self.kf:
                        _admit_to_s2(now, cid)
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
                    schedule(now + rng.exponential(1.0 / self.mu_dispatch), "s2_departure", ncid, stage=2)
                elif backup_store:
                    flush_backup(now)

        accumulate(duration)
        result.mean_n = area_n / duration
        result.server_utilization = (area_s1_busy / duration) / self.num_servers

        for c in clients.values():
            if c.departure_time is None and not c.rejected:
                result.clients.append(c)

        return result
