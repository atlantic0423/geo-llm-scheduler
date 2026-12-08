"""Offline resource checks and physical-core assignment for the I05 campaigns."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def physical_cpus() -> list[int]:
    """Select one allowed logical CPU from each Linux physical-core sibling set."""
    if sys.platform != "linux":
        return list(range(os.cpu_count() or 1))
    allowed = sorted(os.sched_getaffinity(0))
    cores: dict[str, int] = {}
    for cpu in allowed:
        sibling = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        key = sibling.read_text().strip()
        cores.setdefault(key, cpu)
    return list(cores.values())


def memory_available() -> int:
    """Return host-available RAM capped by every applicable Linux cgroup limit."""
    if sys.platform != "linux":
        return 1 << 62
    meminfo = Path("/proc/meminfo").read_text()
    match = re.search(r"^MemAvailable:\s+(\d+)", meminfo, re.M)
    if match is None:
        raise RuntimeError("No host memory accounting")
    headroom = int(match.group(1)) * 1024
    mount = Path("/sys/fs/cgroup")
    memberships = Path("/proc/self/cgroup").read_text().splitlines()
    for row in memberships:
        _, controllers, relative = row.split(":", 2)
        if controllers and "memory" not in controllers.split(","):
            continue
        base = mount / "memory" if controllers else mount
        for directory in (base / relative.lstrip("/"), *(base / relative.lstrip("/")).parents):
            if directory != base and base not in directory.parents:
                break
            limit = directory / ("memory.limit_in_bytes" if controllers else "memory.max")
            current = directory / ("memory.usage_in_bytes" if controllers else "memory.current")
            if limit.is_file() and current.is_file():
                value = limit.read_text().strip()
                if value != "max":
                    headroom = min(headroom, max(0, int(value) - int(current.read_text())))
    return headroom


def check_workers(workers: int, pins: list[int] | None = None) -> list[int]:
    """Validate membership, exclusive physical cores, and current memory headroom."""
    available = physical_cpus()
    pins = available[:workers] if pins is None else pins
    if (
        not 1 <= workers <= len(pins)
        or len(pins) != len(set(pins))
        or not set(pins) <= set(available)
    ):
        raise ValueError("Worker count/affinity exceeds permitted distinct physical cores")
    required = (2 + workers) * 1024**3
    if memory_available() < required:
        raise ValueError(f"Insufficient available memory; need {required} bytes now")
    return pins[:workers]


def bind_worker(cpu: int | None) -> None:
    """Pin this Linux process to a previously checked physical CPU representative."""
    if sys.platform == "linux" and cpu is not None:
        os.sched_setaffinity(0, {cpu})


@contextmanager
def output_lock(path: Path) -> Iterator[None]:
    """Reject concurrent writers, with OS release on normal exit or process death."""
    with path.open("a+b") as handle:
        handle.seek(0)
        if not handle.read(1):
            handle.write(b"\\0")
            handle.flush()
        handle.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
