"""Data models shared by all ERO2 simulators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(order=True)
class Event:
    """A discrete simulation event.

    Ordered by (time, event_id) so the heap breaks ties deterministically
    without comparing the non-comparable fields.
    """

    time: float
    event_id: int
    type: str = field(compare=False)
    client_id: int = field(compare=False)
    queue_stage: int = field(compare=False, default=1)


@dataclass
class Client:
    """A job (push-tag submission) moving through the queuing network."""

    id: int
    arrival_time: float
    service_start_time: Optional[float] = None
    departure_time: Optional[float] = None
    rejected: bool = False
    population: str = "default"

    @property
    def sojourn_time(self) -> float:
        """Total time in system (waiting + service).

        Raises ValueError if the client has not yet departed.
        """
        if self.departure_time is None:
            raise ValueError(
                f"Client {self.id} has not departed; sojourn time is undefined."
            )
        return self.departure_time - self.arrival_time


@dataclass
class Statistics:
    """Aggregated output of a single simulation run."""

    mean_sojourn: float
    variance_sojourn: float
    rejection_rate: float
    blank_rate: float
    server_utilization: float
    ci_low: float = 0.0   # filled by Monte Carlo runner
    ci_high: float = 0.0  # filled by Monte Carlo runner
    cohen_d: Optional[float] = None
    mean_queue_length: float = 0.0  # mean number of waiting tags (not in service)
