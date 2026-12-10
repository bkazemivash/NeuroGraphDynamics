"""
System Information Module:
Collects and displays host system metrics (CPU, memory, disk, GPU).

Design patterns
---------------
Strategy  : pluggable GPU detection backends (pynvml → nvidia-smi fallback)
Facade    : SystemInfoPrinter as the single public entry point
DI        : all collaborators are injectable for easy testing / extension

Author : Behnam Kazemivash
"""

from __future__ import annotations

import os
import platform
import shutil
import socket
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from typing import Any, Dict, List, Optional, Tuple

__version__ = "0.1.0"
__all__ = [
    "GPUInfo", "SystemMetrics",
    "SystemInfoCollector", "GPUDetector",
    "SystemInfoFormatter", "SystemInfoPrinter",
]
_GPUResult = Tuple[List["GPUInfo"], Optional[str], Optional[str]]


@dataclass(slots=True)
class GPUInfo:
    """Metadata for a single GPU device."""
    index: int
    name: str
    mem_MB: int
    bus: Optional[str] = None


@dataclass(slots=True)
class SystemMetrics:
    """Snapshot of host system metrics."""
    timestamp: str
    hostname: str
    os: str
    python: str
    executable: str
    user: Optional[str]
    cpu: Dict[str, Any]
    memory: Dict[str, str]
    disk: Dict[str, float]
    cuda_visible: Optional[str] = None


class _GPUStrategy(ABC):
    @abstractmethod
    def detect(self) -> _GPUResult: ...


class _PynvmlStrategy(_GPUStrategy):
    """Primary GPU backend — uses pynvml for rich per-device detail."""

    def detect(self) -> _GPUResult:
        try:
            import pynvml
            pynvml.nvmlInit()
            driver = pynvml.nvmlSystemGetDriverVersion()
            try:
                v = pynvml.nvmlSystemGetCudaDriverVersion_v2()
                cuda: Optional[str] = f"{v // 1000}.{(v % 1000) // 10}"
            except Exception:
                cuda = None

            gpus = []
            for i in range(pynvml.nvmlDeviceGetCount()):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                try:
                    bus: Optional[str] = pynvml.nvmlDeviceGetPciInfo(h).busId
                except Exception:
                    bus = None
                gpus.append(GPUInfo(
                    index=i,
                    name=pynvml.nvmlDeviceGetName(h),
                    mem_MB=(
                        pynvml.nvmlDeviceGetMemoryInfo(h).total // (1024 ** 2)
                    ),
                    bus=bus,
                ))
            pynvml.nvmlShutdown()
            return gpus, driver, cuda
        except Exception:
            return [], None, None


class _NvidiaSmiStrategy(_GPUStrategy):
    """Fallback GPU backend — parses nvidia-smi CSV output (single call)."""

    _QUERY = "--query-gpu=index,name,memory.total,driver_version"
    _FMT   = "--format=csv,noheader,nounits"

    def detect(self) -> _GPUResult:
        try:
            out = subprocess.run(
                ["nvidia-smi", self._QUERY, self._FMT],
                capture_output=True, text=True, timeout=5,
            )
            if out.returncode != 0:
                return [], None, None

            gpus, driver = [], None
            for line in out.stdout.strip().splitlines():
                idx, name, mem, drv = (p.strip() for p in line.split(","))
                gpus.append(
                    GPUInfo(index=int(idx), name=name, mem_MB=int(mem))
                )
                driver = drv  # identical across all GPUs on the host

            return gpus, driver, None  # CUDA not available via csv query
        except Exception:
            return [], None, None


class GPUDetector:
    """Tries detection strategies in priority order; returns first success."""

    _STRATEGIES: Tuple[_GPUStrategy, ...] = (
        _PynvmlStrategy(), _NvidiaSmiStrategy()
    )

    def detect(self) -> _GPUResult:
        for strategy in self._STRATEGIES:
            gpus, driver, cuda = strategy.detect()
            if gpus:
                return gpus, driver, cuda
        return [], None, None


class SystemInfoCollector:
    """Gathers CPU, memory, disk, and OS metrics from the host."""

    @cached_property
    def _psutil(self):
        try:
            import psutil
            return psutil
        except ImportError:
            return None

    def collect(self) -> SystemMetrics:
        uname = platform.uname()
        return SystemMetrics(
            timestamp  = datetime.now().astimezone().strftime(
                             "%Y-%m-%d %H:%M:%S %Z"),
            hostname   = socket.gethostname(),
            os         = f"{uname.system} {uname.release} ({uname.machine})",
            python     = (
                f"{platform.python_version()}"
                f" ({platform.python_implementation()})"
            ),
            executable = sys.executable,
            user       = os.environ.get("USER") or os.environ.get("USERNAME"),
            cpu        = self._cpu(),
            memory     = self._memory(),
            disk       = self._disk(),
            cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES"),
        )

    def _cpu(self) -> Dict[str, Any]:
        logical = os.cpu_count() or 0
        try:    avail = len(os.sched_getaffinity(0))
        except AttributeError: avail = logical
        try:
            load: Optional[tuple] = tuple(
                round(x, 2) for x in os.getloadavg()
            )
        except (AttributeError, OSError): load = None

        ps = self._psutil
        return {
            "logical":   logical,
            "available": avail,
            "physical":  ps.cpu_count(logical=False) if ps else None,
            "freq_mhz":  (
                round(ps.cpu_freq().current, 1)
                if ps and ps.cpu_freq() else None
            ),
            "load_avg":  load,
        }

    def _memory(self) -> Dict[str, str]:
        ps = self._psutil
        if not ps:
            return {"ram": "(install psutil)", "swap": "(install psutil)"}
        vm, sw = ps.virtual_memory(), ps.swap_memory()
        gb = 2 ** 30
        return {
            "ram":  (
                f"{vm.total/gb:.2f} GB total, "
                f"{vm.available/gb:.2f} GB available"
            ),
            "swap": f"{sw.total/gb:.2f} GB total, {sw.used/gb:.2f} GB used",
        }

    def _disk(self) -> Dict[str, float]:
        t, u, f = shutil.disk_usage("/")
        gb = 2 ** 30
        return {"total_gb": t/gb, "used_gb": u/gb, "free_gb": f/gb}


class SystemInfoFormatter:
    """Renders a SystemMetrics snapshot as a human-readable string."""

    _WIDTH = 70
    _PAD   = 22

    def format(
        self,
        metrics: SystemMetrics,
        gpus: List[GPUInfo],
        driver: Optional[str],
        cuda: Optional[str],
    ) -> str:
        row  = self._row
        sep  = "=" * self._WIDTH
        cpu, mem, disk = metrics.cpu, metrics.memory, metrics.disk

        rows = [
            sep,
            "👤 Author: Behnam Kazemivash",
            "📦 System Information",
            sep,
            row("Timestamp",  metrics.timestamp),
            row("Hostname",   metrics.hostname),
            *([ row("User", metrics.user) ] if metrics.user else []),
            row("OS",         metrics.os),
            row("Python",     metrics.python),
            row("Executable", metrics.executable),
            row("CPU Logical",    cpu["logical"]),
            row("CPU Available",  cpu["available"]),
            *([ row("CPU Physical", cpu["physical"]) ]
              if cpu.get("physical") else []),
            *([ row("CPU Freq (MHz)", cpu["freq_mhz"]) ]
              if cpu.get("freq_mhz") else []),
            *([ row("Load Avg 1/5/15m", cpu["load_avg"]) ]
              if cpu.get("load_avg") else []),
            row("Memory", mem["ram"]),
            row("Swap",   mem["swap"]),
            row("Disk Total/Used/Free",
                f"{disk['total_gb']:.2f} / {disk['used_gb']:.2f}"
                f" / {disk['free_gb']:.2f} GB"),
            *([ row("CUDA_VISIBLE_DEVS", metrics.cuda_visible) ]
              if metrics.cuda_visible is not None else []),
        ]

        if gpus:
            rows.append(row("GPUs Detected", len(gpus)))
            rows.extend(
                f"  GPU {g.index}: {g.name} | {g.mem_MB} MB"
                + (f" | BUS {g.bus}" if g.bus else "")
                for g in gpus
            )
            if driver or cuda:
                rows.append(row("NVIDIA Driver/CUDA",
                                f"{driver or 'n/a'} / {cuda or 'n/a'}"))
        else:
            rows.append(row("GPUs Detected", "None (or not visible)"))

        rows.append(sep)
        return "\n".join(str(r) for r in rows)

    def _row(self, key: str, value: Any) -> str:
        return f"{(key + ':'):<{self._PAD}}{value}"


class SystemInfoPrinter:
    """Facade: orchestrates collection, GPU detection, and formatted output."""

    def __init__(
        self,
        collector:    Optional[SystemInfoCollector] = None,
        gpu_detector: Optional[GPUDetector]         = None,
        formatter:    Optional[SystemInfoFormatter] = None,
    ) -> None:
        self.collector = (
            collector if collector is not None else SystemInfoCollector()
        )
        self.gpu_detector = (
            gpu_detector if gpu_detector is not None else GPUDetector()
        )
        self.formatter = (
            formatter if formatter is not None else SystemInfoFormatter()
        )

    def print_info(self) -> None:
        """Collect metrics and print to stdout."""
        metrics = self.collector.collect()
        gpus, driver, cuda = self.gpu_detector.detect()
        print(self.formatter.format(metrics, gpus, driver, cuda))


def main() -> int:
    try:
        SystemInfoPrinter().print_info()
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())