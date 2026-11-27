"""
Latency measurement and percentile statistics utilities.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Iterable, TypeVar

import numpy as np

T = TypeVar("T")


@dataclass
class LatencyStats:
    """Summary latency statistics in milliseconds."""

    count: int
    median_ms: float
    mean_ms: float
    std_ms: float
    p50_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float


def compute_latency_stats(latencies_ms: list[float]) -> LatencyStats:
    """Compute percentile and summary statistics from millisecond samples."""
    if not latencies_ms:
        return LatencyStats(
            count=0,
            median_ms=0.0,
            mean_ms=0.0,
            std_ms=0.0,
            p50_ms=0.0,
            p95_ms=0.0,
            min_ms=0.0,
            max_ms=0.0,
        )
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return LatencyStats(
        count=len(latencies_ms),
        median_ms=float(np.median(arr)),
        mean_ms=float(np.mean(arr)),
        std_ms=float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
    )


def benchmark_function(
    fn: Callable[[T], object],
    items: Iterable[T],
    warmup_runs: int = 1,
    num_runs: int = 3,
) -> LatencyStats:
    """
    Measure per-item execution latency with warm-up and repeated runs.

    For each item, runs ``fn(item)`` *num_runs* times and records the
    median latency across repetitions.
    """
    item_list = list(items)
    if not item_list:
        return compute_latency_stats([])

    for w in range(warmup_runs):
        fn(item_list[w % len(item_list)])

    per_item_medians_ms: list[float] = []
    for item in item_list:
        run_times: list[float] = []
        for _ in range(max(1, num_runs)):
            t0 = time.perf_counter()
            fn(item)
            run_times.append((time.perf_counter() - t0) * 1000.0)
        per_item_medians_ms.append(float(np.median(run_times)))

    return compute_latency_stats(per_item_medians_ms)
