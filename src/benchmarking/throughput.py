"""
Throughput (queries per second) and CPU utilisation measurement.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Iterable, TypeVar

import psutil

T = TypeVar("T")


@dataclass
class ThroughputStats:
    """Throughput and resource utilisation summary."""

    num_queries: int
    total_time_s: float
    qps: float
    cpu_utilization_pct: float


def measure_throughput(
    fn: Callable[[T], object],
    items: Iterable[T],
) -> ThroughputStats:
    """
    Execute *fn* sequentially over *items* and compute QPS and CPU utilisation.
    """
    item_list = list(items)
    if not item_list:
        return ThroughputStats(num_queries=0, total_time_s=0.0, qps=0.0, cpu_utilization_pct=0.0)

    # Prime psutil cpu_percent interval
    psutil.cpu_percent(interval=None)
    t0 = time.perf_counter()
    for item in item_list:
        fn(item)
    elapsed = time.perf_counter() - t0
    cpu_pct = psutil.cpu_percent(interval=None)

    qps = len(item_list) / elapsed if elapsed > 0 else 0.0
    return ThroughputStats(
        num_queries=len(item_list),
        total_time_s=elapsed,
        qps=qps,
        cpu_utilization_pct=cpu_pct,
    )
