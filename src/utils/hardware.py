"""
Hardware detection and environment documentation.

Collects CPU, GPU, RAM, and software version information for
experiment reproducibility.  Every experiment should record
:func:`get_hardware_info` output alongside its results.

Usage::

    from src.utils.hardware import get_hardware_info, log_hardware_summary
    info = get_hardware_info()
    log_hardware_summary()
"""

from __future__ import annotations

import platform
import sys
from typing import Any

import psutil

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def get_hardware_info() -> dict[str, Any]:
    """
    Collect comprehensive hardware and software environment information.

    Returns
    -------
    dict
        Nested dict with keys: cpu, memory, gpu, disk, python, packages.
    """
    info: dict[str, Any] = {}

    # ── CPU ───────────────────────────────────────────────────────────
    info["cpu"] = {
        "processor": platform.processor(),
        "architecture": platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "max_freq_mhz": None,
    }
    try:
        freq = psutil.cpu_freq()
        if freq:
            info["cpu"]["max_freq_mhz"] = freq.max or freq.current
    except Exception:
        pass

    # ── Memory ────────────────────────────────────────────────────────
    mem = psutil.virtual_memory()
    info["memory"] = {
        "total_gb": round(mem.total / (1024 ** 3), 1),
        "available_gb": round(mem.available / (1024 ** 3), 1),
        "used_percent": mem.percent,
    }

    # ── GPU ───────────────────────────────────────────────────────────
    info["gpu"] = _detect_gpu()

    # ── Disk ──────────────────────────────────────────────────────────
    try:
        disk = psutil.disk_usage(".")
        info["disk"] = {
            "total_gb": round(disk.total / (1024 ** 3), 1),
            "free_gb": round(disk.free / (1024 ** 3), 1),
        }
    except Exception:
        info["disk"] = {"total_gb": None, "free_gb": None}

    # ── Python & OS ───────────────────────────────────────────────────
    info["python"] = {
        "version": sys.version,
        "platform": platform.platform(),
    }

    # ── Key packages ──────────────────────────────────────────────────
    info["packages"] = _get_package_versions()

    return info


def _detect_gpu() -> dict[str, Any]:
    """Detect NVIDIA GPU via PyTorch CUDA."""
    gpu: dict[str, Any] = {
        "cuda_available": False,
        "device_count": 0,
        "devices": [],
    }
    try:
        import torch

        gpu["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            gpu["device_count"] = torch.cuda.device_count()
            gpu["cuda_version"] = torch.version.cuda
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                gpu["devices"].append({
                    "index": i,
                    "name": props.name,
                    "total_memory_gb": round(
                        props.total_memory / (1024 ** 3), 1
                    ),
                    "compute_capability": f"{props.major}.{props.minor}",
                })
    except ImportError:
        gpu["note"] = "PyTorch not installed"

    return gpu


def _get_package_versions() -> dict[str, str | None]:
    """Return versions of key project dependencies without importing them."""
    from importlib.metadata import PackageNotFoundError, version

    packages = [
        "torch", "sentence-transformers", "transformers", "faiss-cpu",
        "numpy", "pandas", "fastapi", "streamlit", "pydantic",
        "tiktoken", "httpx", "openai",
    ]
    versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    return versions


def log_hardware_summary() -> None:
    """Log a concise hardware summary to the project logger."""
    info = get_hardware_info()

    cpu = info["cpu"]
    mem = info["memory"]
    gpu = info["gpu"]

    logger.info(
        "Hardware  │  CPU: %s (%d cores)  │  RAM: %.1f GB  │  GPU: %s",
        cpu["processor"] or "unknown",
        cpu["logical_cores"] or 0,
        mem["total_gb"],
        (
            gpu["devices"][0]["name"]
            if gpu["devices"]
            else "none"
        ),
    )


def get_current_memory_mb() -> float:
    """Return current process RSS memory in megabytes."""
    process = psutil.Process()
    return process.memory_info().rss / (1024 * 1024)


def get_gpu_memory_mb(device: int = 0) -> dict[str, float] | None:
    """
    Return GPU memory stats for a given device.

    Returns
    -------
    dict or None
        Keys: allocated_mb, reserved_mb, total_mb.
        None if CUDA is not available.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return {
            "allocated_mb": torch.cuda.memory_allocated(device) / (1024 * 1024),
            "reserved_mb": torch.cuda.memory_reserved(device) / (1024 * 1024),
            "total_mb": (
                torch.cuda.get_device_properties(device).total_memory / (1024 * 1024)
            ),
        }
    except (ImportError, RuntimeError):
        return None
