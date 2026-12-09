"""Dispatch or inspect the 40 physical-core P0a Dev30 campaign on Linux."""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, sleep, time
from typing import Any

from run_p0a_5seed_baseline import (
    ARMS,
    BUDGETS,
    CASES,
    GS4,
    PREFIX,
    SEEDS,
    THREADS,
    case_dir,
    digest,
    read,
    save,
    size,
    verify,
)

from geo_llm_scheduler.neural_timing.data import derive

GIB = 1 << 30
WORKERS = 40
MIN_AVAILABLE = 24 * GIB
MAX_RSS = 200 * GIB
MIN_DISK = 12 * GIB
SCRIPT = Path(__file__).resolve().with_name("run_p0a_5seed_baseline.py")


@dataclass(frozen=True)
class Job:
    """One real worker, including the single prefix for a paired Pure-MS comparison."""

    case: str
    seed: int
    kind: str
    budget: float
    nominal: float
    priority: float

    @property
    def key(self) -> tuple[str, int, str]:
        """Identity shared by the matrix, scheduler and audit."""
        return self.case, self.seed, self.kind


@dataclass
class Active:
    """One owned child on a unique reserved logical CPU."""

    job: Job
    child: subprocess.Popen[bytes]
    cpu: int
    since: float


def plan(cases: tuple[str, ...] = CASES, smoke: float | None = None) -> list[Job]:
    """Shuffled blocks and within-block tail launch order under descending LPT."""
    jobs = []
    for case in cases:
        budget = float(BUDGETS[size(case)] if smoke is None else smoke)
        for seed in SEEDS if smoke is None else SEEDS[:1]:
            rng = random.Random(derive(seed, f"P0a/dispatch/{case}"))
            first_two = [GS4, PREFIX]
            tails = list(ARMS[1:])
            rng.shuffle(first_two)
            rng.shuffle(tails)
            priority = rng.random()
            for idx, kind in enumerate((*first_two, *tails)):
                nominal = budget if kind == GS4 else budget * (0.95 if kind == PREFIX else 0.05)
                jobs.append(Job(case, seed, kind, budget, nominal, priority + idx * 1e-10))
    return jobs


def choose(pending: list[Job], finished: set[tuple[str, int, str]]) -> Job | None:
    """Take the longest runnable job and respect the selected paired-tail order."""
    available = [
        j for j in pending if j.kind in (GS4, PREFIX) or ((*j.key[:2], PREFIX) in finished)
    ]
    if not available:
        return None
    if len(available) == len(pending):
        available = pending
    # The two root jobs of a block have equal nominal size for priority comparisons.
    return min(
        available,
        key=lambda j: (-(j.budget if j.kind in (GS4, PREFIX) else j.nominal), j.priority),
    )


def simulate(jobs: list[Job], workers: int, scale: float = 1.0, overhead: float = 0.0) -> float:
    """Replay the same dependency-aware LPT on nominal or padded run durations."""
    pending = list(jobs)
    active: list[tuple[float, Job]] = []
    finished: set[tuple[str, int, str]] = set()
    now = 0.0
    while pending or active:
        while pending and len(active) < workers:
            job = choose(pending, finished)
            if job is None:
                break
            pending.remove(job)
            active.append((now + job.nominal * scale + overhead, job))
        if not active:
            raise ValueError("Unmet task dependencies in the LPT matrix")
        now = min(end for end, _ in active)
        finished.update(j.key for end, j in active if end == now)
        active = [(end, j) for end, j in active if end != now]
    return now


def cpus() -> dict[int, tuple[int, int]]:
    """Map eligible logical CPUs to physical package/core identities."""
    allowed = os.sched_getaffinity(0)
    result = {}
    for cpu in allowed:
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        package = root / "physical_package_id"
        core = root / "core_id"
        if package.exists() and core.exists():
            result[cpu] = (int(package.read_text()), int(core.read_text()))
    if len(set(result.values())) != 48:
        raise ValueError("The worker cpuset does not expose exactly 48 physical cores")
    return result


def ticks() -> dict[int, tuple[int, int]]:
    """Sample per-logical-CPU used/total Linux accounting jiffies."""
    result = {}
    with Path("/proc/stat").open() as stream:
        for line in stream:
            tag, *values = line.split()
            if tag.startswith("cpu") and tag[3:].isdigit():
                user, nice, system, idle, wait, irq, softirq, steal, *_ = map(int, values)
                busy = user + nice + system + irq + softirq + steal
                result[int(tag[3:])] = (busy, busy + idle + wait)
    return result


def measure_cores(interval: float = 2.0) -> dict[int, float]:
    """Measure current per-CPU occupancy across a short sample."""
    first = ticks()
    sleep(interval)
    second = ticks()
    return {
        cpu: (busy - first[cpu][0]) / max(1, total - first[cpu][1])
        for cpu, (busy, total) in second.items()
        if cpu in first
    }


def resources(out: Path) -> dict[str, int]:
    """Read available host memory and bytes available on the campaign filesystem."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
            break
    else:
        raise ValueError("Missing MemAvailable")
    disk = os.statvfs(out)
    return {"mem_available_bytes": available, "disk_available_bytes": disk.f_bavail * disk.f_frsize}


def idle_gate(out: Path) -> list[int]:
    """Verify a quiet node and reserve both SMT siblings of eight physical cores."""
    topology = cpus()
    used = measure_cores()
    physical: dict[tuple[int, int], list[int]] = {}
    for cpu, key in sorted(topology.items()):
        physical.setdefault(key, []).append(cpu)
    occupancy = {k: sum(used.get(cpu, 0.0) for cpu in siblings) for k, siblings in physical.items()}
    busy = [k for k, fraction in occupancy.items() if fraction >= 0.30]
    load = os.getloadavg()[0]
    available = resources(out)
    evidence = available | {
        "load1": load,
        "occupied_physical_cores": [list(k) for k in busy],
        "effective_cpu_cores": sum(used.values()),
        "physical_occupancy": {str(k): v for k, v in occupancy.items()},
    }
    if load >= 2.0 or len(busy) > 2 or sum(used.values()) > 2.0:
        raise RuntimeError(f"Node not idle: load={load}, busy={busy}, cpu={sum(used.values()):.2f}")
    if (
        available["mem_available_bytes"] < MIN_AVAILABLE
        or available["disk_available_bytes"] < MIN_DISK
    ):
        raise RuntimeError("Insufficient resource reserve")
    ranked = sorted(physical, key=lambda k: (k not in busy, -occupancy[k], k))
    reserved = set(ranked[:8])
    slots = [min(v) for k, v in physical.items() if k not in reserved]
    save(out / "IDLE_GATE.json", evidence | {"slots": slots, "reserved_physical": sorted(reserved)})
    return slots


def probe(pid: int) -> dict[str, Any]:
    """Read effective affinity, RSS, CPU time and context switches for a live child."""
    root = Path(f"/proc/{pid}")
    try:
        content = dict(line.split(":", 1) for line in (root / "status").read_text().splitlines())
        stat = (root / "stat").read_text().rsplit(")", 1)[1].split()
        cpu_seconds = (int(stat[11]) + int(stat[12])) / os.sysconf("SC_CLK_TCK")
        last_cpu = int(stat[36])
        frequency = Path(f"/sys/devices/system/cpu/cpu{last_cpu}/cpufreq/scaling_cur_freq")
        return {
            "affinity": sorted(os.sched_getaffinity(pid)),
            "cpu_s": cpu_seconds,
            "cpu_last": last_cpu,
            "cpu_frequency_khz": int(frequency.read_text()) if frequency.exists() else None,
            "rss_bytes": int(content.get("VmRSS", "0").split()[0]) * 1024,
            "peak_rss_bytes": int(content.get("VmHWM", "0").split()[0]) * 1024,
            "voluntary_context_switches": int(content["voluntary_ctxt_switches"]),
            "involuntary_context_switches": int(content["nonvoluntary_ctxt_switches"]),
        }
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return {}


def sealed(folder: Path, job: Job) -> bool:
    """Confirm a completed worker's identity and immutable artifact checksums."""
    index = folder / "complete.json"
    if not index.is_file():
        return False
    record = read(index)
    if (record["case"], record["seed"], record["kind"], record["budget_s"]) != (
        job.case,
        job.seed,
        job.kind,
        job.budget,
    ):
        raise ValueError(f"Worker identity differs: {folder}")
    for name, expected in record["totals"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"Worker output has changed: {folder / name}")
    return True


def spawn(data: Path, out: Path, job: Job, cpu: int) -> Active:
    """Start a worker bound before Python imports numerical libraries."""
    logs = out / "logs"
    log = logs / f"{job.case}-{job.seed}-{job.kind}-{time():.3f}.log"
    env = os.environ | {key: "1" for key in THREADS} | {"CUDA_VISIBLE_DEVICES": ""}
    command = [
        "taskset",
        "-c",
        str(cpu),
        sys.executable,
        "-B",
        str(SCRIPT),
        "worker",
        "--data",
        str(data),
        "--out",
        str(out),
        "--case",
        job.case,
        "--seed",
        str(job.seed),
        "--kind",
        job.kind,
        "--budget",
        str(job.budget),
    ]
    with log.open("wb") as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
    return Active(job, child, cpu, perf_counter())


def live(
    out: Path, running: list[Active], topology: dict[int, tuple[int, int]]
) -> list[dict[str, Any]]:
    """Capture current runtime and worker heartbeat data."""
    rows = []
    for active in running:
        folder = case_dir(out, *active.job.key)
        path = folder / "status.json"
        status = read(path) if path.is_file() else {}
        rows.append(
            {
                "pid": active.child.pid,
                "assigned_cpu": active.cpu,
                "physical_core": topology[active.cpu],
                "job": asdict(active.job),
                "running_s": perf_counter() - active.since,
                "status": status,
                **probe(active.child.pid),
            }
        )
    return rows


def dispatch(
    data: Path,
    out: Path,
    cases: tuple[str, ...],
    smoke: float | None,
    smoke_cpu: int | None,
    resume: bool,
) -> None:
    """Own the queue, internal lock, process statistics, resumable outputs and status."""
    import fcntl

    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    jobs = plan(cases, smoke)
    verify(data)
    with (out / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "MATRIX.json").exists() and not resume:
            raise RuntimeError("Pass --resume to resume an existing campaign")
        if resume:
            old = read(out / "MATRIX.json")
            if old["jobs"] != [asdict(job) for job in jobs]:
                raise RuntimeError("Cannot reuse an output directory with a changed matrix")
        slots = idle_gate(out) if smoke is None else [int(smoke_cpu or 0)]
        topology = cpus()
        reserve = set(topology.values()) - {topology[cpu] for cpu in slots}
        reserved = {cpu for cpu, key in topology.items() if key in reserve}
        os.sched_setaffinity(0, reserved)
        # The worker affinity is set by taskset before it execs its interpreter.
        replay = time()
        finished: set[tuple[str, int, str]] = set()
        pending = []
        for job in jobs:
            folder = case_dir(out, *job.key)
            if sealed(folder, job):
                finished.add(job.key)
            else:
                if folder.exists():
                    folder.rename(folder.with_name(f"{folder.name}.incomplete.{time_ns_text()}"))
                pending.append(job)
        save(
            out / "MATRIX.json",
            {
                "jobs": [asdict(job) for job in jobs],
                "logical_runs": sum(j.kind != PREFIX for j in jobs),
                "counts": dict(Counter((j.kind for j in jobs))),
                "slots": slots,
                "nominal_lpt_s": simulate(jobs, len(slots)),
                "typical_lpt_s": simulate(jobs, len(slots), overhead=5),
                "conservative_lpt_s": simulate(jobs, len(slots), scale=1.12, overhead=20),
            },
        )
        monitor(out, data, pending, finished, slots, topology, replay)


def time_ns_text() -> str:
    """Unique, ordered suffix for retaining interrupted worker outputs."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")


def monitor(
    out: Path,
    data: Path,
    pending: list[Job],
    done: set[tuple[str, int, str]],
    slots: list[int],
    topology: dict[int, tuple[int, int]],
    start: float,
) -> None:
    """Reap exact OS process stats and stop dispatching on a failed worker."""
    running: list[Active] = []
    failed: list[dict[str, Any]] = []
    rng = random.Random(20261205)
    rng.shuffle(slots)
    save(
        out / "LAUNCH.json",
        {
            "pid": os.getpid(),
            "start_epoch": start,
            "started": datetime.fromtimestamp(start).astimezone().isoformat(timespec="seconds"),
            "initial_tasks": len(pending),
            "worker_slots": slots,
        },
    )
    while running or pending:
        for active in running[:]:
            pid, status, usage = os.wait4(active.child.pid, os.WNOHANG)
            if pid == 0:
                continue
            active.child.returncode = os.waitstatus_to_exitcode(status)
            job = active.job
            folder = case_dir(out, *job.key)
            folder.mkdir(parents=True, exist_ok=True)
            record = {
                "pid": pid,
                "cpu": active.cpu,
                "physical_core": topology[active.cpu],
                "exit_code": active.child.returncode,
                "cpu_s": usage.ru_utime + usage.ru_stime,
                "peak_rss_bytes": usage.ru_maxrss * 1024,
                "voluntary_context_switches": usage.ru_nvcsw,
                "involuntary_context_switches": usage.ru_nivcsw,
                "elapsed_s": perf_counter() - active.since,
            }
            save(folder / "resources.json", record)
            if active.child.returncode == 0 and sealed(folder, job):
                done.add(job.key)
            else:
                failed.append({"job": asdict(job), **record})
            slots.append(active.cpu)
            running.remove(active)
        available = resources(out)
        snapshot = live(out, running, topology)
        rss = sum(row.get("rss_bytes", 0) for row in snapshot)
        if (
            rss > MAX_RSS
            or min(
                available["mem_available_bytes"] - MIN_AVAILABLE,
                available["disk_available_bytes"] - MIN_DISK,
            )
            < 0
        ):
            failed.append({"resource_limit": available, "rss_bytes": rss})
        while slots and not failed:
            selected = choose(pending, done)
            if selected is None:
                break
            active = spawn(data, out, selected, slots.pop(0))
            running.append(active)
            pending.remove(selected)
        save(
            out / "STATUS.json",
            {
                "time": datetime.now(timezone.utc).isoformat(),
                "epoch": time(),
                "pid": os.getpid(),
                "queued": len(pending),
                "finished_workers": len(done),
                "finished_scored": sum(k[2] != PREFIX for k in done),
                "failed": failed,
                "active": live(out, running, topology),
                "rss_bytes": rss,
                **available,
            },
        )
        if failed and not running:
            break
        if running:
            sleep(2)
    save(
        out / "EXIT.json",
        {
            "state": "failed" if failed else "complete",
            "failed": failed,
            "queued": len(pending),
            "finished_workers": len(done),
            "finished_scored": sum(k[2] != PREFIX for k in done),
        },
    )
    if failed:
        raise SystemExit(1)


def main() -> None:
    """Run a short smoke, start/resume the campaign, or print current status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "smoke", "status"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--budget", type=float)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.action == "status":
        import json

        print(json.dumps(read(args.out / "STATUS.json"), indent=2))
        return
    if args.data is None:
        parser.error("run and smoke require --data")
    if args.action == "smoke" and None in (args.case, args.budget, args.cpu):
        parser.error("smoke requires --case, --budget and --cpu")
    cases = (args.case,) if args.case else CASES
    dispatch(args.data, args.out, cases, args.budget, args.cpu, args.resume)


if __name__ == "__main__":
    main()
