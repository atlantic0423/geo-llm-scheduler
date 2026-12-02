"""Build and enforce the verified NUMA, GPU and memory placement for eight lanes."""

from __future__ import annotations

import argparse
import csv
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
from collections.abc import Sequence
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
    if config["min_mem_available_gib"] < 112 + 88:
        raise ValueError("At least 88 GiB must remain outside lane memory limits")
    return config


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
    memory = {
        line.split(":")[0]: int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.split(":")[0] in ("MemAvailable", "SwapTotal")
    }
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
                raise ValueError("No delegated cgroup v2 memory controller")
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
                raise ValueError("No accessible hard Linux memory controller")
            parent = Path("/sys/fs/cgroup/memory") / memory.lstrip("/")
        self.path = parent / name
        self.path.mkdir()
        try:
            limit = self.path / ("memory.max" if self.v2 else "memory.limit_in_bytes")
            limit.write_text(str(size_gib * GIB))
            if int(limit.read_text()) != size_gib * GIB:
                raise ValueError("Hard memory limit differs from lane configuration")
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


def command(lane: dict[str, Any], scratch: Path, target: Path, resume: bool) -> list[str]:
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


def main() -> None:
    """Inspect the host or start the approved eight-lane matrix."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("preflight", "launch"))
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--campaign", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    scratch = args.scratch.resolve()
    campaign = args.campaign.resolve()
    if scratch.parent != Path("/tmp") or campaign.parent != Path("/gly/zhouhanyu"):
        p.error("Use one /tmp scratch directory and one /gly/zhouhanyu campaign directory")
    config = read_settings(scratch / "code/configs/neural_timing_gpu_8x3090.json")
    host = preflight_host(config, campaign)
    for lane in config["lanes"]:
        mask = ",".join(map(str, host["cores"][lane["gpu"]]))
        output("numactl", f"--physcpubind={mask}", f"--membind={lane['node']}", "true")
    state = {"host": config["hostname"], "configuration": config, "placement": host}
    groups = {}
    try:
        for lane in config["lanes"]:
            groups[lane["gpu"]] = MemoryGroup(
                f"msrl-{os.getpid()}-gpu{lane['gpu']}", lane["memory_gib"]
            )
        if args.mode == "preflight":
            print(json.dumps(state, indent=2), flush=True)
            return
        campaign.mkdir(exist_ok=args.resume)
        lock = campaign / "campaign.lock"
        with lock.open("x", encoding="utf-8") as fd:
            fd.write(str(os.getpid()))
        children: dict[int, subprocess.Popen[bytes]] = {}
        lane_plans = []
        try:
            for lane in config["lanes"]:
                gpu = lane["gpu"]
                target = campaign / lane["name"]
                target.mkdir(exist_ok=args.resume)
                lane_plans.append(
                    (
                        lane,
                        target,
                        command(
                            lane, scratch, target, args.resume and (target / "latest.pt").exists()
                        ),
                    )
                )
            source_manifest = json.loads((scratch / "PAYLOAD_MANIFEST.json").read_bytes())
            if args.resume:
                original = json.loads((campaign / "launch_manifest.json").read_bytes())
                if (
                    original["source_manifest"] != source_manifest
                    or original["configuration"] != config
                ):
                    raise ValueError("Resume requires the original source and launch configuration")
            snapshot = dict(
                state,
                cmds={lane["gpu"]: cmd for lane, _, cmd in lane_plans},
                source_manifest=source_manifest,
            )
            write(campaign / "launch_manifest.json", snapshot)
            shutil.copy2(
                scratch / "code/configs/neural_timing_gpu_8x3090.json", campaign / "gpu_config.json"
            )
            for lane, target, cmd in lane_plans:
                gpu, node = lane["gpu"], lane["node"]
                mask = ",".join(map(str, host["cores"][gpu]))
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=host["uuids"][gpu],
                    TMPDIR=str(scratch / "buffers"),
                    OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    NUMEXPR_NUM_THREADS="1",
                    CUBLAS_WORKSPACE_CONFIG=":4096:8",
                )
                with (target / "worker.log").open("ab") as logs:
                    children[gpu] = subprocess.Popen(
                        ["numactl", f"--physcpubind={mask}", f"--membind={node}", *cmd],
                        env=env,
                        stdout=logs,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        preexec_fn=groups[gpu].attach,
                    )
            write(
                campaign / "launcher_status.json",
                dict(state="running", pids={k: v.pid for k, v in children.items()}),
            )
            while any(p.poll() is None for p in children.values()):
                if any(p.returncode not in (None, 0) for p in children.values()):
                    raise RuntimeError("A training lane failed")
                time.sleep(2)
            codes = {k: p.wait() for k, p in children.items()}
            if any(codes.values()):
                raise RuntimeError(f"A training lane failed: {codes}")
            write(
                campaign / "launcher_status.json", dict(state="training_complete", exit_codes=codes)
            )
            summarize_files(campaign)
        except BaseException as error:
            for child in children.values():
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
            for child in children.values():
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            write(campaign / "launcher_status.json", dict(state="failed", error=repr(error)))
            raise
        finally:
            lock.unlink()
    finally:
        for group in groups.values():
            group.close()


if __name__ == "__main__":
    main()
