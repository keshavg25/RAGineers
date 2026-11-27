"""
Memory profiling utilities (Python tracemalloc, process RSS, and CUDA VRAM).
"""

from __future__ import annotations

import tracemalloc
from dataclasses import dataclass
from typing import Optional

import psutil


@dataclass
class MemorySnapshot:
    """Captured memory statistics in megabytes."""

    rss_before_mb: float
    rss_after_mb: float
    rss_delta_mb: float
    tracemalloc_peak_mb: float
    gpu_peak_mb: Optional[float] = None


class MemoryTracker:
    """
    Context manager that tracks CPU RSS, Python heap peak, and GPU VRAM peak.

    Usage::

        with MemoryTracker() as mt:
            run_work()
        print(mt.snapshot.tracemalloc_peak_mb)
    """

    def __init__(self, track_gpu: bool = True, gpu_device: int = 0) -> None:
        self.track_gpu = track_gpu
        self.gpu_device = gpu_device
        self._process = psutil.Process()
        self._rss_before = 0.0
        self._started_tracemalloc = False
        self.snapshot: Optional[MemorySnapshot] = None

    def __enter__(self) -> "MemoryTracker":
        self._rss_before = self._process.memory_info().rss / (1024 * 1024)
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            self._started_tracemalloc = True
        else:
            tracemalloc.reset_peak()

        if self.track_gpu:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(self.gpu_device)
            except Exception:
                pass
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        _, peak_bytes = tracemalloc.get_traced_memory()
        if self._started_tracemalloc:
            tracemalloc.stop()

        rss_after = self._process.memory_info().rss / (1024 * 1024)
        gpu_peak: Optional[float] = None
        if self.track_gpu:
            try:
                import torch

                if torch.cuda.is_available():
                    gpu_peak = torch.cuda.max_memory_allocated(self.gpu_device) / (1024 * 1024)
            except Exception:
                pass

        self.snapshot = MemorySnapshot(
            rss_before_mb=self._rss_before,
            rss_after_mb=rss_after,
            rss_delta_mb=max(0.0, rss_after - self._rss_before),
            tracemalloc_peak_mb=peak_bytes / (1024 * 1024),
            gpu_peak_mb=gpu_peak,
        )
