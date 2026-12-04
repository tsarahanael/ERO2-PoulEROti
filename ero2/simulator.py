"""Event-driven M/M/K queue simulator."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ero2.models import Client, Event, Statistics


@dataclass
class SimulationResult:
    """Raw output of a single MMKSimulator run, before aggregation."""

    clients: List[Client] = field(default_factory=list)
    total_arrivals: int = 0
    rejected_count: int = 0
    mean_n: float = 0.0            # ∫N(t)dt / duration
    server_utilization: float = 0.0  # ∫busy(t)dt / (K · duration)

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
        rej_rate = self.rejected_count / self.total_arrivals if self.total_arrivals else 0.0
        return Statistics(
            mean_sojourn=mean_s,
            variance_sojourn=var_s,
            rejection_rate=rej_rate,
            blank_rate=0.0,
            server_utilization=self.server_utilization,
        )


class MMKSimulator:
    """Event-driven simulator for a single M/M/K(/capacity) queue.

    Parameters
    ----------
    lambda_:
        Arrival rate (clients per unit time).
    mu:
        Service rate per server (clients per unit time).
    num_servers:
        Number of parallel servers (K).
    capacity:
        Maximum number of clients in the system (queue + in service).
        None means infinite capacity.
    """

    def __init__(
        self,
        lambda_: float,
        mu: float,
        num_servers: int = 1,
        capacity: Optional[int] = None,
    ) -> None:
        if lambda_ <= 0:
            raise ValueError("lambda_ must be positive.")
        if mu <= 0:
            raise ValueError("mu must be positive.")
        if num_servers < 1:
            raise ValueError("num_servers must be at least 1.")
        if capacity is not None and capacity < 1:
            raise ValueError("capacity must be at least 1 when specified.")

        self.lambda_ = lambda_
        self.mu = mu
        self.num_servers = num_servers
        self.capacity = capacity

        rho = lambda_ / (num_servers * mu)
        if rho >= 1.0 and capacity is None:
            print(
                f"[WARNING] System is unstable: ρ = {rho:.3f} ≥ 1. "
                "The queue will grow without bound."
            )

    def run(self, duration: float, seed: int = 0) -> SimulationResult:
        """Run the simulation for the given duration.

        Parameters
        ----------
        duration:
            Simulated time to run.
        seed:
            RNG seed for reproducibility.

        Returns
        -------
        SimulationResult with all completed clients.
        """
        rng = np.random.default_rng(seed)
        result = SimulationResult()

        heap: list[Event] = []
        event_counter = 0
        waiting_queue: list[int] = []
        busy_servers: set[int] = set()
        clients: dict[int, Client] = {}

        last_event_time = 0.0
        area_n = 0.0
        area_busy = 0.0

        def current_n() -> int:
            return len(waiting_queue) + len(busy_servers)

        def schedule(time: float, etype: str, cid: int, stage: int = 1) -> None:
            nonlocal event_counter
            heapq.heappush(heap, Event(time=time, event_id=event_counter,
                                       type=etype, client_id=cid, queue_stage=stage))
            event_counter += 1

        def accumulate(now: float) -> None:
            nonlocal last_event_time, area_n, area_busy
            dt = now - last_event_time
            area_n += current_n() * dt
            area_busy += len(busy_servers) * dt
            last_event_time = now

        schedule(rng.exponential(1.0 / self.lambda_), "arrival", 0)
        next_client_id = 1

        while heap:
            event = heapq.heappop(heap)
            now = event.time

            if now > duration:
                break

            accumulate(now)

            if event.type == "arrival":
                result.total_arrivals += 1
                cid = event.client_id

                schedule(now + rng.exponential(1.0 / self.lambda_), "arrival", next_client_id)
                next_client_id += 1

                if self.capacity is not None and current_n() >= self.capacity:
                    clients[cid] = Client(id=cid, arrival_time=now, rejected=True)
                    result.rejected_count += 1
                    continue

                c = Client(id=cid, arrival_time=now)
                clients[cid] = c

                if len(busy_servers) < self.num_servers:
                    c.service_start_time = now
                    busy_servers.add(cid)
                    schedule(now + rng.exponential(1.0 / self.mu), "departure", cid)
                else:
                    waiting_queue.append(cid)

            elif event.type == "departure":
                cid = event.client_id
                if cid not in busy_servers:
                    # Stale event from a subclass that cancelled service — skip.
                    continue

                busy_servers.discard(cid)
                c = clients[cid]
                c.departure_time = now
                result.clients.append(c)

                if waiting_queue:
                    next_cid = waiting_queue.pop(0)
                    nc = clients[next_cid]
                    nc.service_start_time = now
                    busy_servers.add(next_cid)
                    schedule(now + rng.exponential(1.0 / self.mu), "departure", next_cid)

        accumulate(duration)

        result.mean_n = area_n / duration
        result.server_utilization = (area_busy / duration) / self.num_servers

        for cid, c in clients.items():
            if c.departure_time is None and not c.rejected:
                result.clients.append(c)

        return result
