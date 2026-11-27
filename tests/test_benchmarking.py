"""Tests for latency, memory, and throughput benchmarking utilities."""

from __future__ import annotations

import time

from src.benchmarking.latency import benchmark_function, compute_latency_stats
from src.benchmarking.memory import MemoryTracker
from src.benchmarking.throughput import measure_throughput


class TestLatencyBenchmarking:
    def test_compute_latency_stats(self):
        stats = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 50.0])
        assert stats.count == 5
        assert stats.median_ms == 30.0
        assert stats.mean_ms == 30.0
        assert stats.min_ms == 10.0
        assert stats.max_ms == 50.0
        assert stats.p95_ms >= 40.0

    def test_compute_latency_stats_empty(self):
        stats = compute_latency_stats([])
        assert stats.count == 0
        assert stats.median_ms == 0.0

    def test_benchmark_function_warmup_and_runs(self):
        calls = []

        def work(x: int) -> int:
            calls.append(x)
            return x * 2

        stats = benchmark_function(work, [1, 2, 3], warmup_runs=2, num_runs=2)
        # 2 warmup + 3 items * 2 runs = 8 calls
        assert len(calls) == 8
        assert stats.count == 3


class TestMemoryTracker:
    def test_memory_tracker_records_snapshot(self):
        with MemoryTracker(track_gpu=False) as mt:
            _ = [i for i in range(10000)]
        assert mt.snapshot is not None
        assert mt.snapshot.tracemalloc_peak_mb > 0.0
        assert mt.snapshot.rss_after_mb > 0.0


class TestThroughput:
    def test_measure_throughput(self):
        stats = measure_throughput(lambda x: time.sleep(0.005), [1, 2, 3])
        assert stats.num_queries == 3
        assert stats.total_time_s > 0.0
        assert stats.qps > 0.0
