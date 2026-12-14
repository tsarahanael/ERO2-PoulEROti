"""Loading and parameter estimation from the EPITA forge (MaaS) data.

Data lives in ``forge_data/<period>/`` (see ``forge_data/meta.json``).
All rates returned here are per second.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FORGE_DIR = Path(__file__).resolve().parent.parent / "forge_data"

_DURATION_COLUMNS = ("push_to_queue_s", "testsuite_s", "cpus", "memory_mb")


@dataclass
class Arrivals:
    """Arrival counts per time bucket (buckets with 1 to 4 events are masked as 0)."""

    bucket: np.ndarray
    pushes: np.ndarray
    queued: np.ndarray
    bucket_seconds: int


@dataclass
class ForgeParams:
    """Queuing parameters estimated for one period."""

    mean_exec_s: float
    mean_wait_s: float
    mean_arrival_rate_per_s: float
    slots_per_worker: int

    @property
    def mu_exec_per_worker(self) -> float:
        """Service rate of one worker seen as a single server (keeps total capacity)."""
        return self.slots_per_worker / self.mean_exec_s


def _period_dir(period: str) -> Path:
    path = FORGE_DIR / period
    if not path.is_dir():
        raise ValueError(f"Unknown forge period: {period!r}")
    return path


def _float(cell: str) -> float:
    return float(cell) if cell != "" else float("nan")


def load_summary(period: str) -> dict:
    """Return the parsed ``summary.json`` of a period."""
    with open(_period_dir(period) / "summary.json", encoding="utf-8") as f:
        return json.load(f)


def load_arrivals(period: str) -> Arrivals:
    """Load ``arrivals.csv`` (pushes and queued jobs per bucket)."""
    with open(_period_dir(period) / "arrivals.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bucket = np.array([r["bucket"].rstrip("Z") for r in rows], dtype="datetime64[s]")
    pushes = np.array([_float(r["pushes"]) for r in rows])
    queued = np.array([_float(r["queued"]) for r in rows])
    step = int((bucket[1] - bucket[0]).astype(int))
    return Arrivals(bucket=bucket, pushes=pushes, queued=queued, bucket_seconds=step)


def load_durations(period: str) -> dict[str, np.ndarray]:
    """Load per-submission durations (``durations.csv``), numeric columns only."""
    path = _period_dir(period) / "durations.csv"
    if not path.exists():
        raise FileNotFoundError(f"No durations.csv for period {period!r}")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {c: np.array([_float(r[c]) for r in rows]) for c in _DURATION_COLUMNS}


def peak_rate_per_minute(period: str) -> float:
    """Highest number of queued jobs in one bucket, scaled to jobs per minute."""
    arr = load_arrivals(period)
    return float(np.nanmax(arr.queued)) / arr.bucket_seconds * 60.0


def hourly_arrival_rate_per_s(period: str, quantile: float = 0.95) -> float:
    """Arrival rate of a busy hour: quantile of ``arrivals_per_hour``, in jobs/s."""
    with open(_period_dir(period) / "queue_hourly.csv", newline="", encoding="utf-8") as f:
        values = np.array([_float(r["arrivals_per_hour"]) for r in csv.DictReader(f)])
    return float(np.nanquantile(values, quantile)) / 3600.0


def estimate_params(period: str) -> ForgeParams:
    """Estimate service and arrival parameters from the period summary.

    Mean execution and wait times come from Little's law (the forge does not
    store start and end times). Slots per worker follow the most common job size.
    """
    s = load_summary(period)
    little = s["little"]
    common = max(s["job_sizes"], key=lambda j: j["pipelines"])
    return ForgeParams(
        mean_exec_s=little["mean_run_s"],
        mean_wait_s=little["mean_wait_s"],
        mean_arrival_rate_per_s=s["outcomes"]["pipelines"] / (s["window_hours"] * 3600.0),
        slots_per_worker=common["jobs_per_worker"],
    )


def hourly_queue_avg(period: str) -> np.ndarray:
    """Mean number of waiting jobs per hour (NaN where monitoring has no data)."""
    with open(_period_dir(period) / "queue_hourly.csv", newline="", encoding="utf-8") as f:
        return np.array([_float(r["queue_avg"]) for r in csv.DictReader(f)])


def reconstruct_arrival_times(period: str, seed: int = 0) -> np.ndarray:
    """Arrival instants (seconds from period start) rebuilt from the forge data.

    Per-minute counts give the burst shape, but counts of 1 to 4 are masked as 0.
    Each hour is completed to its exact total (``arrivals_per_hour``) by adding
    the missing jobs to randomly chosen empty minutes of that hour. Instants are
    then drawn uniformly inside each minute. Only the minute resolution is
    observed, so the position inside a minute is an assumption.
    """
    rng = np.random.default_rng(seed)
    arr = load_arrivals(period)
    if arr.bucket_seconds != 60:
        raise ValueError("Replay needs the per-minute arrivals file.")
    counts = np.nan_to_num(arr.queued).astype(int).reshape(-1, 60)
    with open(_period_dir(period) / "queue_hourly.csv", newline="", encoding="utf-8") as f:
        hourly = np.array([_float(r["arrivals_per_hour"]) for r in csv.DictReader(f)])
    for h in range(counts.shape[0]):
        missing = int(hourly[h] - counts[h].sum())
        if missing > 0:
            empty = np.flatnonzero(counts[h] == 0)
            np.add.at(counts[h], rng.choice(empty, size=missing), 1)
    flat = counts.ravel()
    minute_of = np.repeat(np.arange(len(flat)), flat)
    return np.sort(minute_of * 60.0 + rng.uniform(0.0, 60.0, size=len(minute_of)))
