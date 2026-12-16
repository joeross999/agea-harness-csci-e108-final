"""One timing protocol for the flat baseline and every approximate index.

Two numbers are measured, because they answer different questions:
    batch time    all queries in one call (throughput; what the course reports
                  as "time for 1,000 queries")
    latency       one query per call (what an interactive AGEA-style tool feels like)

Latency is summarised over the single-query calls by its median, 95th
percentile, mean and standard deviation.

Timings are only comparable when taken in the same session with the same
thread count. Nothing here re-times the flat baseline automatically: Flat is
timed when its own specification is run, so run it in the same session as
the indexes it is compared with.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class TimingResult:
    n_queries: int
    batch_seconds: float        # median over repeats, for the whole batch
    latency_ms_median: float
    latency_ms_p95: float
    latency_ms_mean: float
    latency_ms_std: float       # spread across the single-query calls
    threads: int
    repeats: int

    @property
    def seconds_per_1000_queries(self) -> float:
        return self.batch_seconds * 1000.0 / self.n_queries

    def as_dict(self) -> dict:
        return {**asdict(self), "seconds_per_1000_queries": self.seconds_per_1000_queries}

    @classmethod
    def from_samples(cls, n_queries: int, batch_times, latencies, threads: int) -> "TimingResult":
        """Reduce raw timings, in seconds, to the stored summary.

        `batch_times` holds one time per repeat of the whole batch and
        `latencies` one time per single-query call. The latency spread mixes
        two things that one pass cannot separate: some queries take longer
        than others, and the machine adds noise.
        """
        batch_times = np.asarray(batch_times, dtype=float)
        latency_ms = np.asarray(latencies, dtype=float) * 1000.0
        return cls(
            n_queries=n_queries,
            batch_seconds=float(np.median(batch_times)),
            latency_ms_median=float(np.median(latency_ms)),
            latency_ms_p95=float(np.percentile(latency_ms, 95)),
            latency_ms_mean=float(latency_ms.mean()),
            # Sample standard deviation; a single call has no spread to report.
            latency_ms_std=float(latency_ms.std(ddof=1)) if len(latency_ms) > 1 else 0.0,
            threads=threads,
            repeats=len(batch_times),
        )


class QueryTimer:
    """Times a search function under a fixed thread count."""

    def __init__(self, threads: int, repeats: int = 5, latency_sample: int | None = None):
        self.threads = threads
        self.repeats = repeats
        self.latency_sample = latency_sample  # limit single-query timing on large data

    def measure(self, search: Callable[[np.ndarray, int], tuple], queries: np.ndarray, k: int) -> TimingResult:
        """Time `search(queries, k)` as one batch and one query at a time."""
        import faiss

        faiss.omp_set_num_threads(self.threads)
        search(queries, k)  # warm-up: first call pays one-off allocation costs

        batch_times = []
        for _ in range(self.repeats):
            start = time.perf_counter()
            search(queries, k)
            batch_times.append(time.perf_counter() - start)

        n_single = len(queries) if self.latency_sample is None else min(self.latency_sample, len(queries))
        latencies = np.empty(n_single)
        for i in range(n_single):
            start = time.perf_counter()
            search(queries[i:i + 1], k)
            latencies[i] = time.perf_counter() - start

        return TimingResult.from_samples(len(queries), batch_times, latencies, self.threads)
