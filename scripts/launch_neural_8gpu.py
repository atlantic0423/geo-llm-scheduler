"""Build and enforce the verified NUMA, GPU and memory placement for eight lanes."""

from __future__ import annotations

import argparse
import csv
import errno
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

GIB = 1024**3


def output(*args: str) -> str:
    """Read a host command without invoking a shell."""
    return subprocess.check_output(args, text=True).strip()


def placement(
    topology: str, allowed: set[int], lanes: Sequence[dict[str, Any]]
) -> dict[int, list[int]]:
    """Bind one allowed logical thread per physical core within the specified NUMA node."""
    nodes: dict[int, dict[tuple[int, int], list[int]]] = defaultdict(lambda: defaultdict(list))
    for cpu, core, socket, node in csv.reader(
        line for line in topology.splitlines() if not line.startswith("#")
    ):
        logical = int(cpu)
        if logical in allowed and node not in ("", "-"):
            nodes[int(node)][int(socket), int(core)].append(logical)
    if len(nodes) != 2 or any(len(v) != 24 for v in nodes.values()):
        raise ValueError("Expected 24 allowed physical cores on each of two NUMA nodes")
    pools = {
        node: [min(siblings) for _, siblings in sorted(cores.items())]
        for node, cores in nodes.items()
    }
    assignments = {}
    for lane in lanes:
        lane_node, count, gpu = lane["node"], lane["cores"], lane["gpu"]
        assignments[gpu] = pools[lane_node][:count]
        if len(assignments[gpu]) != count:
            raise ValueError("Insufficient NUMA cores")
        del pools[lane_node][:count]
    if any(len(cores) != 4 for cores in pools.values()):
        raise ValueError("Expected to retain exactly four physical cores on each node")
    return assignments


def read_settings(path: Path) -> dict[str, Any]:
    """Validate the NVIDIA lane matrix and the aggregate hard memory budget."""
    config = json.loads(path.read_bytes())
    lanes = config["lanes"]
    if [v["gpu"] for v in lanes] != list(range(8)) or len({v["name"] for v in lanes}) != 8:
        raise ValueError("Expected eight exclusive GPU lanes")
    for i, lane in enumerate(lanes):
        expected = ("ms", 6, 18) if i < 4 else ("t1", 4, 10)
        if (lane["family"], lane["cores"], lane["memory_gib"]) != expected or lane["node"] != (
            i // 2
        ) % 2:
            raise ValueError("Unexpected lane resource mapping")
        if not re.fullmatch(r"gpu[0-7]_[a-z0-9_]+", lane["name"]):
            raise ValueError("Invalid lane directory")
    if sum(v["memory_gib"] for v in lanes) != 112 or sum(v["cores"] for v in lanes) != 40:
        raise ValueError("Incorrect collective CPU or RAM request")
    if config["min_mem_available_gib"] < 112 + 68:
        raise ValueError("At least 68 GiB must remain outside lane memory limits")
    if not 0 < config["emergency_mem_available_gib"] < 68:
        raise ValueError("Invalid global emergency memory threshold")
    return config


def memory_available(proc: Path = Path("/proc")) -> dict[str, int]:
    """Read Linux available memory and swap capacity, in bytes."""
    return {
        line.split(":")[0]: int(line.split()[1]) * 1024
        for line in (proc / "meminfo").read_text().splitlines()
        if line.split(":")[0] in ("MemAvailable", "SwapTotal")
    }


def preflight_host(config: dict[str, Any], campaign: Path) -> dict[str, Any]:
    """Check host identity, allowed physical cores, memory, disk and eight idle GPUs."""
    if platform.node() != config["hostname"]:
        raise ValueError("Wrong server hostname")
    raw = output("lscpu", "-p=CPU,CORE,SOCKET,NODE")
    if (
        len([line for line in raw.splitlines() if line and not line.startswith("#")])
        != config["threads"]
    ):
        raise ValueError("Unexpected logical CPU topology")
    cores = placement(raw, os.sched_getaffinity(0), config["lanes"])
    memory = memory_available()
    if memory["MemAvailable"] < config["min_mem_available_gib"] * GIB or memory["SwapTotal"] != 0:
        raise ValueError("RAM reserve or swap differs from the frozen launch setup")
    if (
        shutil.disk_usage("/tmp").free < config["tmp_min_gib"] * GIB
        or shutil.disk_usage(campaign.parent).free < config["persistent_min_gib"] * GIB
    ):
        raise ValueError("Insufficient scratch or persistent space")
    seen = {}
    gpu_rows = output(
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,uuid",
        "--format=csv,noheader,nounits",
    )
    for idx, name, total, used, uuid in csv.reader(gpu_rows.splitlines(), skipinitialspace=True):
        if config["gpu_model"] not in name or int(total) < 24_000 or int(used) > 512:
            raise ValueError(f"GPU {idx} differs from the idle RTX3090 profile")
        seen[int(idx)] = uuid
    running = output("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits")
    if set(seen) != set(cores) or any(x.strip().isdigit() for x in running.splitlines()):
        raise ValueError("All eight target GPUs must be idle")
    return dict(cores=cores, uuids=seen, memory=memory)


class MemoryUnavailable(RuntimeError):
    """The container has no delegated, writable memory controller."""


class MemoryGroup:
    """One Linux cgroup v2 or v1 memory limit inherited by every rollout child."""

    def __init__(self, name: str, size_gib: int) -> None:
        groups = Path("/proc/self/cgroup").read_text().splitlines()
        v2 = next((row.split(":", 2)[2] for row in groups if row.startswith("0::")), None)
        self.v2 = v2 is not None
        if v2 is not None:
            parent = Path("/sys/fs/cgroup") / v2.lstrip("/")
            available = (parent / "cgroup.controllers").read_text().split()
            if "memory" not in available:
                raise MemoryUnavailable("No delegated cgroup v2 memory controller")
            controls = parent / "cgroup.subtree_control"
            if "memory" not in controls.read_text().split():
                controls.write_text("+memory")
        else:
            memory = next(
                (
                    row.split(":", 2)[2]
                    for row in groups
                    if "memory" in row.split(":", 2)[1].split(",")
                ),
                None,
            )
            if memory is None:
                raise MemoryUnavailable("No accessible hard Linux memory controller")
            parent = Path("/sys/fs/cgroup/memory") / memory.lstrip("/")
        self.path = parent / name
        self.path.mkdir()
        try:
            limit = self.path / ("memory.max" if self.v2 else "memory.limit_in_bytes")
            limit.write_text(str(size_gib * GIB))
            if int(limit.read_text()) != size_gib * GIB:
                raise MemoryUnavailable("The controller did not retain the lane memory limit")
            swap = self.path / "memory.swap.max"
            if self.v2 and swap.exists():
                swap.write_text("0")
            kill = self.path / "memory.oom.group"
            if self.v2 and kill.exists():
                kill.write_text("1")
        except BaseException:
            self.path.rmdir()
            raise

    def attach(self) -> None:
        """Move this process to the lane before executing the training parent."""
        (self.path / "cgroup.procs").write_text(str(os.getpid()))

    def close(self) -> None:
        """Remove an empty lane group after all workers exited."""
        try:
            self.path.rmdir()
        except OSError:
            if self.v2 and (self.path / "cgroup.kill").exists():
                (self.path / "cgroup.kill").write_text("1")
                for _ in range(10):
                    try:
                        self.path.rmdir()
                        return
                    except OSError:
                        time.sleep(0.1)
            if self.path.exists():
                raise


def memory_guard(lanes: Sequence[dict[str, Any]]) -> tuple[dict[int, MemoryGroup], dict[str, Any]]:
    """Select kernel limits when delegated, otherwise use group RSS polling."""
    groups: dict[int, MemoryGroup] = {}
    try:
        for lane in lanes:
            gpu = lane["gpu"]
            groups[gpu] = MemoryGroup(f"msrl-{os.getpid()}-gpu{gpu}", lane["memory_gib"])
    except (OSError, MemoryUnavailable) as error:
        for group in groups.values():
            group.close()
        if isinstance(error, OSError) and error.errno not in {
            errno.EROFS,
            errno.EACCES,
            errno.EPERM,
            errno.ENOENT,
            errno.EBUSY,
        }:
            raise
        # A read-only or namespaced controller is common under Kubernetes.
        return {}, {
            "type": "process_group_rss",
            "interval_s": 1.0,
            "fallback_reason": str(error),
            "hard_lane_limit": False,
        }
    return groups, {
        "type": "cgroup_v2" if next(iter(groups.values())).v2 else "cgroup_v1",
        "interval_s": 1.0,
        "hard_lane_limit": True,
    }


def group_rss(groups: set[int], proc: Path = Path("/proc")) -> dict[int, int]:
    """Sum VmRSS within owned sessions, including multiprocessing descendants."""
    totals = dict.fromkeys(groups, 0)
    for pid in proc.iterdir():
        if not pid.name.isdecimal():
            continue
        try:
            # comm is parenthesized and can contain spaces or parentheses.
            fields = (pid / "stat").read_text().rsplit(")", 1)[1].split()
            group, session = map(int, fields[2:4])
            if group in groups and group == session:
                status = (pid / "status").read_text().splitlines()
                totals[group] += sum(
                    int(row.split()[1]) * 1024 for row in status if row.startswith("VmRSS:")
                )
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            # A task can exit between listing /proc and reading its status.
            continue
    return totals


def stop_group(pid: int, sig: signal.Signals) -> None:
    """Signal only the private process group created for this lane."""
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def supervise(
    children: dict[int, subprocess.Popen[bytes]],
    states: dict[int, dict[str, Any]],
    limits: dict[int, int],
    emergency: int,
    use_rss: bool,
    publish: Callable[[dict[str, Any]], None],
    interval: float,
) -> str:
    """Reap each lane independently and stop the batch only on emergency memory pressure."""
    active = dict(children)
    stopping: dict[int, float] = {}
    global_stop = False
    while active:
        for gpu, child in tuple(active.items()):
            code = child.poll()
            if code is not None:
                state = states[gpu]
                state.update(
                    exit_code=code, state=("failed" if code or gpu in stopping else "completed")
                )
                if code and "reason" not in state:
                    state["reason"] = "worker_exit"
                # Reap any children left behind by a failed training parent.
                if state["state"] == "failed":
                    stop_group(child.pid, signal.SIGKILL)
                del active[gpu]
        if not active:
            break
        now = time.monotonic()
        available = memory_available()["MemAvailable"]
        global_stop |= available < emergency
        rss = group_rss({child.pid for child in active.values()}) if use_rss else {}
        for gpu, child in active.items():
            state = states[gpu]
            used = rss.get(child.pid, 0)
            if use_rss:
                state.update(
                    rss_bytes=used, peak_rss_bytes=max(used, state.get("peak_rss_bytes", 0))
                )
            if gpu in stopping:
                if now - stopping[gpu] >= 5:
                    stop_group(child.pid, signal.SIGKILL)
            elif global_stop or (use_rss and used > limits[gpu]):
                stopping[gpu] = now
                state.update(
                    state="stopping",
                    reason="system_memory_emergency" if global_stop else "lane_rss_limit",
                )
                stop_group(child.pid, signal.SIGTERM)
        publish(
            dict(
                state="stopping_memory_emergency" if global_stop else "running",
                mem_available_bytes=available,
                lanes=states,
            )
        )
        time.sleep(interval)
    return (
        "memory_emergency"
        if global_stop
        else (
            "completed_with_lane_failures"
            if any(s["state"] == "failed" for s in states.values())
            else "training_complete"
        )
    )


def command(
    lane: dict[str, Any],
    scratch: Path,
    target: Path,
    resume: bool,
    training: dict[str, int] | None = None,
) -> list[str]:
    """Create a training command from the immutable lane type and size."""
    args = [sys.executable, "-B"]
    if lane["family"] == "ms":
        args.extend(
            [
                str(scratch / "code/scripts/train_ms_ppo.py"),
                "--work-calibration",
                str(scratch / "config/work_calibration.json"),
                "--arm",
                lane["arm"],
                "--seed",
                str(lane["seed"]),
                "--workers",
                str(lane["cores"] - 1),
            ]
        )
    else:
        jobs = lane["jobs"]
        args.extend(
            [
                str(scratch / "code/scripts/train_neural_run3.py"),
                "--jobs",
                str(jobs),
                "--cpp-workers",
                str(lane["cores"] - 1),
                "--warm-start",
                str(scratch / f"weights/best_{jobs}.pt"),
                "--calibration",
                str(scratch / "config/run2_calibration.json"),
            ]
        )
        if lane["expanded"]:
            args.append("--expanded")
    args.extend(["--data", str(scratch / "data"), "--out", str(target), "--device", "cuda:0"])
    if training is not None:
        for flag, value in training.items():
            args.extend(["--" + flag.replace("_", "-"), str(value)])
    if resume:
        args.append("--resume")
    return args


def write(path: Path, payload: Any) -> None:
    """Atomically write a launcher snapshot to the campaign."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def summarize_files(root: Path) -> None:
    """Write a checksum ledger after all training writers are closed."""
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name in {"RESULTS_MANIFEST.json", "campaign.lock"}:
            continue
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024**2), b""):
                sha.update(block)
        rows.append(
            dict(
                path=path.relative_to(root).as_posix(),
                bytes=path.stat().st_size,
                sha256=sha.hexdigest(),
            )
        )
    write(root / "RESULTS_MANIFEST.json", rows)


def training_plan(scratch: Path, completed: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Translate real short-run measurements into paired formal training limits."""
    calibration = scratch / "calibration"
    measured: dict[str, Any] = {}
    upper = {}
    lower: list[tuple[float, float]] = []
    for gpu in sorted(completed):
        lane = completed[gpu]
        path = calibration / lane["name"]
        if lane["family"] == "ms":
            rows = [
                json.loads(line)
                for line in (path / "train_progress.jsonl").read_text().splitlines()
            ]
            assert len(rows) == 2 and all(row["phase"] == "ppo" for row in rows)
            # The first iteration includes CPU worker startup; the final one includes validation.
            steady = rows[-1]["iteration_seconds"] - rows[-1]["validation_seconds"]
            cost = steady + rows[-1]["validation_seconds"] / 5
            draws = 384 if gpu == 2 else 768
            upper[draws] = cost
            measured[str(gpu)] = {
                "draws": draws,
                "iterations": rows,
                "estimated_seconds_per_update": cost,
            }
        else:
            row = json.loads((path / "validation_1.json").read_bytes())
            lower.append(
                (
                    (row["epoch_seconds"] - row["validation_seconds"]) / row["steps"],
                    row["validation_seconds"],
                )
            )
            measured[str(gpu)] = row
    old_seconds = 120 * upper[384]
    draws = 768 if old_seconds < 3600 else 384
    updates = max(120, round((3 * 3600 - 8 * upper[draws]) / upper[draws] / 5) * 5)
    # Keep the same limits for both sizes and cap arms; validation may stop each arm earlier.
    epochs, steps, warmup = 12, 256, 2
    if max(epochs * (steps * step + val) for step, val in lower) > 4 * 3600:
        epochs, steps = 10, 200
    return {
        "source_commit": json.loads((scratch / "PAYLOAD_MANIFEST.json").read_bytes())[
            "source_commit"
        ],
        "measurements": measured,
        "ms": {"pvol": draws, "updates": updates},
        "t1": {"epochs": epochs, "steps": steps, "warmup_epochs": warmup},
        "estimate": {
            "old_ms_seconds": old_seconds,
            "ms_cold_seconds": upper[draws] * updates,
            "ms_bc_seconds": upper[draws] * (updates + 8),
            "t1_seconds_at_epoch_cap": [epochs * (steps * step + val) for step, val in lower],
        },
    }


def worker_environment(scratch: Path, uuid: str) -> dict[str, str]:
    """Constrain CPU library threads and expose only the assigned GPU."""
    return dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=uuid,
        TMPDIR=str(scratch / "buffers"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )


def main() -> None:
    """Inspect, measure isolated temporary lanes, or launch the approved matrix."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("preflight", "calibrate", "launch"))
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--campaign", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    scratch = args.scratch.resolve()
    campaign = args.campaign.resolve()
    if scratch.parent != Path("/tmp") or campaign.parent != Path("/gly/zhouhanyu"):
        p.error("Use one /tmp scratch directory and one /gly/zhouhanyu campaign directory")
    if args.resume and args.mode != "launch":
        p.error("Only the formal campaign can be resumed")
    config = read_settings(scratch / "code/configs/neural_timing_gpu_8x3090.json")
    host = preflight_host(config, campaign)
    calibration = args.mode == "calibrate"
    lanes = [lane for lane in config["lanes"] if not calibration or lane["gpu"] >= 2]
    for lane in lanes:
        mask = ",".join(map(str, host["cores"][lane["gpu"]]))
        output("numactl", f"--physcpubind={mask}", f"--membind={lane['node']}", "true")
    groups, guard = memory_guard(lanes)
    if not groups:
        group_rss({os.getpgrp()})
    state = {
        "host": config["hostname"],
        "configuration": config,
        "placement": host,
        "memory_guard": guard,
    }
    try:
        if args.mode == "preflight":
            print(json.dumps(state, indent=2), flush=True)
            return
        source = json.loads((scratch / "PAYLOAD_MANIFEST.json").read_bytes())
        plan: dict[str, Any] = {}
        if not calibration:
            plan = json.loads((scratch / "training_plan.json").read_bytes())
            if plan["source_commit"] != source["source_commit"]:
                raise ValueError("The training calibration belongs to a different source commit")
        target_root = scratch / "calibration" if calibration else campaign
        target_root.mkdir(exist_ok=args.resume)
        lock = target_root / "campaign.lock"
        with lock.open("x", encoding="utf-8") as fd:
            fd.write(str(os.getpid()))
        children: dict[int, subprocess.Popen[bytes]] = {}
        states: dict[int, dict[str, Any]] = {}
        lane_plans = []
        try:
            if args.resume:
                original = json.loads((campaign / "launch_manifest.json").read_bytes())
                if any(
                    original[key] != value
                    for key, value in (
                        ("source_manifest", source),
                        ("configuration", config),
                        ("training_plan", plan),
                    )
                ):
                    raise ValueError(
                        "Resume requires the original source, configuration and training plan"
                    )
            for lane in lanes:
                gpu = lane["gpu"]
                target = target_root / lane["name"]
                target.mkdir(exist_ok=args.resume)
                if args.resume and (target / "status.json").exists():
                    if (
                        json.loads((target / "status.json").read_bytes()).get("state")
                        == "training_complete"
                    ):
                        states[gpu] = {"state": "completed", "exit_code": 0, "resumed": False}
                        continue
                training = (
                    (
                        {"pvol": 384 if gpu == 2 else 768, "updates": 2}
                        if lane["family"] == "ms"
                        else {"epochs": 1, "steps": 96, "warmup_epochs": 0}
                    )
                    if calibration
                    else plan[lane["family"]]
                )
                cmd = command(
                    lane, scratch, target, args.resume and (target / "latest.pt").exists(), training
                )
                lane_plans.append((lane, target, cmd))
            snapshot = dict(
                state,
                cmds={lane["gpu"]: cmd for lane, _, cmd in lane_plans},
                source_manifest=source,
                training_plan=plan,
            )
            write(target_root / "launch_manifest.json", snapshot)
            if not calibration:
                shutil.copy2(
                    scratch / "code/configs/neural_timing_gpu_8x3090.json",
                    campaign / "gpu_config.json",
                )
            for lane, target, cmd in lane_plans:
                gpu, node = lane["gpu"], lane["node"]
                mask = ",".join(map(str, host["cores"][gpu]))
                try:
                    with (target / "worker.log").open("ab") as logs:
                        child = subprocess.Popen(
                            ["numactl", f"--physcpubind={mask}", f"--membind={node}", *cmd],
                            env=worker_environment(scratch, host["uuids"][gpu]),
                            stdout=logs,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                            preexec_fn=groups[gpu].attach if gpu in groups else None,
                        )
                except (OSError, subprocess.SubprocessError) as error:
                    states[gpu] = {"state": "failed", "reason": "launch_error", "error": str(error)}
                    continue
                states[gpu] = {"state": "running", "pid": child.pid}
                children[gpu] = child

            def publish(snapshot: dict[str, Any]) -> None:
                write(target_root / "launcher_status.json", snapshot)

            result = supervise(
                children,
                states,
                {lane["gpu"]: lane["memory_gib"] * GIB for lane in lanes},
                config["emergency_mem_available_gib"] * GIB,
                not groups,
                publish,
                guard["interval_s"],
            )
            publish(dict(state=result, lanes=states, memory_guard=guard))
            summarize_files(target_root)
            if result != "training_complete":
                raise SystemExit(1)
            if calibration:
                measured = training_plan(scratch, {lane["gpu"]: lane for lane in lanes})
                write(scratch / "training_plan.json", measured)
                print(json.dumps(measured["estimate"], indent=2), flush=True)
        except (Exception, KeyboardInterrupt) as error:
            # An orchestration error must not abandon children; per-lane errors are handled above.
            for child in children.values():
                if child.poll() is None:
                    stop_group(child.pid, signal.SIGTERM)
            for child in children.values():
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    stop_group(child.pid, signal.SIGKILL)
                    child.wait()
            write(
                target_root / "launcher_status.json",
                dict(state="failed", error=repr(error), lanes=states),
            )
            raise
        finally:
            lock.unlink()
    finally:
        for group in groups.values():
            group.close()


if __name__ == "__main__":
    main()
