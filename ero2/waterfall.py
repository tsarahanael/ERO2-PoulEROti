"""
Two-stage Waterfall queue simulator (Case Study 1).

Stage 1 - M/M/K(/ks): K execution servers, optional finite capacity ks.
           Arrivals that find the queue full are rejected (error to student).
Stage 2 - M/M/1(/kf): 1 dispatch server, optional finite capacity kf.
           Results that find the queue full are blank returns (page blanche),
           unless a backup mechanism is active.

Backup mechanism
----------------
When backup_prob > 0, a result completing stage 1 is saved to a persistent
backup store before attempting stage-2 insertion. If stage 2 is full, the
result stays in the store and is retried whenever a stage-2 slot opens.
backup_prob=1.0 eliminates blank returns entirely when the store is unbounded;
0 < p < 1 reduces them proportionally. A bounded store (backup_capacity) turns
a result into a blank return when the store is full, which caps the number of
waiting tags.

Peak servers
------------
When peak_threshold is set, peak_servers extra stage-1 servers switch on as
soon as the stage-1 waiting line reaches the threshold, and switch off when
that line is empty (busy extra servers finish their job first).

Replay and sampling
-------------------
arrival_times replaces the Poisson arrivals by a fixed list of arrival
instants (used to replay observed traffic). sample_interval records the mean
stage-1 waiting line over consecutive intervals (s1_waiting_series).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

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
    mean_queue_length: float = 0.0
    server_utilization: float = 0.0
    s1_waiting_series: List[float] = field(default_factory=list)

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
            mean_queue_length=self.mean_queue_length,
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
    peak_servers:
        Extra stage-1 servers available during a load peak (default 0).
    peak_threshold:
        Stage-1 waiting-line length that switches the peak servers on
        (None = never). They switch off when the waiting line is empty.
    backup_capacity:
        Maximum number of results held in the backup store
        (None = unbounded). A full store yields a blank return.
    arrival_times:
        Sorted, non-negative arrival instants. When given, they replace the
        Poisson arrivals and lambda_ is not used to draw arrivals.
    sample_interval:
        When given, the mean stage-1 waiting line is recorded per interval
        of this length in result.s1_waiting_series.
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
        peak_servers: int = 0,
        peak_threshold: Optional[int] = None,
        backup_capacity: Optional[int] = None,
        arrival_times: Optional[Sequence[float]] = None,
        sample_interval: Optional[float] = None,
    ) -> None:
        if lambda_ <= 0:
            raise ValueError("lambda_ must be positive.")
        if mu_exec <= 0 or mu_dispatch <= 0:
            raise ValueError("Service rates must be positive.")
        if num_servers < 1:
            raise ValueError("num_servers must be at least 1.")
        if not 0.0 <= backup_prob <= 1.0:
            raise ValueError("backup_prob must be in [0, 1].")
        if peak_servers < 0:
            raise ValueError("peak_servers must be non-negative.")
        if peak_threshold is not None and (peak_servers < 1 or peak_threshold < 1):
            raise ValueError(
                "peak_threshold needs peak_servers >= 1 and a threshold >= 1."
            )
        if backup_capacity is not None and backup_capacity < 0:
            raise ValueError("backup_capacity must be non-negative.")
        if arrival_times is not None:
            times = np.asarray(arrival_times, dtype=float)
            if len(times) and (times[0] < 0 or np.any(np.diff(times) < 0)):
                raise ValueError("arrival_times must be sorted and non-negative.")
        if sample_interval is not None and sample_interval <= 0:
            raise ValueError("sample_interval must be positive.")

        self.lambda_ = lambda_
        self.mu_exec = mu_exec
        self.num_servers = num_servers
        self.mu_dispatch = mu_dispatch
        self.ks = ks
        self.kf = kf
        self.backup_prob = backup_prob
        self.peak_servers = peak_servers
        self.peak_threshold = peak_threshold
        self.backup_capacity = backup_capacity
        self.arrival_times = None if arrival_times is None else np.asarray(arrival_times, dtype=float)
        self.sample_interval = sample_interval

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
        area_s1_capacity = 0.0
        area_queue = 0.0
        boosted = False
        n_bins = (
            int(np.ceil(duration / self.sample_interval)) if self.sample_interval else 0
        )
        s1_area_bins = np.zeros(n_bins)

        def n_total() -> int:
            s2_in = len(s2_waiting) + (1 if s2_busy is not None else 0)
            return len(s1_waiting) + len(s1_busy) + s2_in + len(backup_store)

        def n_waiting() -> int:
            return len(s1_waiting) + len(s2_waiting) + len(backup_store)

        def s1_capacity() -> int:
            return self.num_servers + (self.peak_servers if boosted else 0)

        def s2_occupancy() -> int:
            return len(s2_waiting) + (1 if s2_busy is not None else 0)

        def schedule(t: float, etype: str, cid: int, stage: int = 1) -> None:
            nonlocal ev_ctr
            heapq.heappush(heap, Event(time=t, event_id=ev_ctr,
                                       type=etype, client_id=cid, queue_stage=stage))
            ev_ctr += 1

        def accumulate(now: float) -> None:
            nonlocal last_t, area_n, area_s1_busy, area_s1_capacity, area_queue
            dt = now - last_t
            area_n += n_total() * dt
            area_queue += n_waiting() * dt
            area_s1_busy += len(s1_busy) * dt
            area_s1_capacity += s1_capacity() * dt
            if n_bins and s1_waiting:
                t = last_t
                while t < now:
                    b = min(int(t // self.sample_interval), n_bins - 1)
                    end = min(now, (b + 1) * self.sample_interval)
                    if end <= t:
                        break
                    s1_area_bins[b] += len(s1_waiting) * (end - t)
                    t = end
            last_t = now

        def start_s1_jobs(now: float) -> None:
            while s1_waiting and len(s1_busy) < s1_capacity():
                ncid = s1_waiting.pop(0)
                clients[ncid].service_start_time = now
                s1_busy.add(ncid)
                schedule(now + rng.exponential(1.0 / self.mu_exec), "s1_departure", ncid, stage=1)

        def rebalance_s1(now: float) -> None:
            nonlocal boosted
            start_s1_jobs(now)
            if self.peak_threshold is None:
                return
            if not boosted and len(s1_waiting) >= self.peak_threshold:
                boosted = True
                start_s1_jobs(now)
            elif boosted and not s1_waiting:
                boosted = False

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

        if self.arrival_times is None:
            schedule(rng.exponential(1.0 / self.lambda_), "arrival", 0)
        else:
            for k, t in enumerate(self.arrival_times):
                if t <= duration:
                    schedule(float(t), "arrival", k)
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

                if self.arrival_times is None:
                    schedule(now + rng.exponential(1.0 / self.lambda_), "arrival", next_cid)
                    next_cid += 1

                s1_occupancy = len(s1_waiting) + len(s1_busy)
                if self.ks is not None and s1_occupancy >= self.ks:
                    clients[cid] = Client(id=cid, arrival_time=now, rejected=True)
                    result.rejected_count += 1
                    continue

                c = Client(id=cid, arrival_time=now)
                clients[cid] = c

                s1_waiting.append(cid)
                rebalance_s1(now)

            elif event.type == "s1_departure":
                cid = event.client_id
                if cid not in s1_busy:
                    continue
                s1_busy.discard(cid)
                rebalance_s1(now)

                do_backup = self.backup_prob > 0.0 and rng.random() < self.backup_prob
                store_has_room = (
                    self.backup_capacity is None
                    or len(backup_store) < self.backup_capacity
                )

                if self.kf is None or s2_occupancy() < self.kf:
                    _admit_to_s2(now, cid)
                elif do_backup and store_has_room:
                    backup_store.append(cid)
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
        result.mean_queue_length = area_queue / duration
        if n_bins:
            widths = np.minimum(self.sample_interval,
                                duration - np.arange(n_bins) * self.sample_interval)
            result.s1_waiting_series = (s1_area_bins / widths).tolist()
        result.server_utilization = area_s1_busy / area_s1_capacity

        for c in clients.values():
            if c.departure_time is None and not c.rejected:
                result.clients.append(c)

        return result
