"""Frozen Dev30 workers for P0a. Use dispatch_p0a_5seed_baseline for campaigns."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib
import json
import math
import os
import pickle
import platform
import random
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import perf_counter, process_time
from typing import Any
from unittest.mock import patch

from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.curve_union import Frame, Point, local_front
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial
from geo_llm_scheduler.neural_timing.terminal_neural import neural_terminal, physical_row
from geo_llm_scheduler.neural_timing.upper_v2_snapshot import SearchSnapshot

BUDGETS = {50: 600, 100: 1200, 200: 2400}
CASES = tuple(f"F{n:02}_{size}" for size in BUDGETS for n in range(1, 11))
SEEDS = (52001, 52002, 52003, 52004, 52005)
GS4 = "GS4_default"
HALF = "v2_fast_locked_half"
BREADTH = "v2_fast_v3_breadth"
PREFIX = "shared_prefix"
ARMS = (GS4, HALF, BREADTH)
KINDS = (*ARMS, PREFIX)
RATIOS = (1.02, 1.05, 1.10, 1.25, 1.50, 2.00)
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
WEIGHTS = {
    50: "da1c65c6cfb9e30378b71dbb17f265cd947f9f2e5c70c4fe8e57c6861802b3f7",
    100: "681db2d9c94fc50470e5c141ba8f55eff5e18dd79821217373dc884597bfc385",
    200: "db604d6e2b6038c177200378abe582d2b9ccbd6ee7554538ef32131c9db5685c",
}
TAIL_OPTIONS: dict[str, dict[str, Any]] = {
    HALF: dict(
        dedup_terminal_sources=False,
        t1_budget_share=0.5,
        pass1_budget_share=1.0,
        chained_a7=False,
        chained_scan=False,
        prune_empty_a7_roots=False,
    ),
    BREADTH: dict(
        dedup_terminal_sources=True,
        t1_budget_share=1 / 3,
        pass1_budget_share=0.55,
        chained_a7=True,
        chained_a7_budget_share=1.0,
        chained_scan=True,
        prune_empty_a7_roots=False,
    ),
}

Row = dict[str, Any]


def digest(path: Path) -> str:
    """Return the SHA256 of a file using bounded memory."""
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def read(path: Path) -> Any:
    """Read a plain or gzip-compressed JSON document."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value: Any) -> None:
    """Atomically publish one JSON document in the campaign tree."""
    temporary = path.with_name(path.name + ".part")
    if path.suffix == ".gz":
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as stream:
            json.dump(value, stream, separators=(",", ":"), allow_nan=False)
    else:
        temporary.write_text(
            json.dumps(value, separators=(",", ":"), allow_nan=False), encoding="utf-8"
        )
    temporary.replace(path)


def size(case: str) -> int:
    """Return the job count encoded in a canonical case label."""
    return int(case.rsplit("_", 1)[1])


def case_dir(out: Path, case: str, seed: int, kind: str) -> Path:
    """Locate one materialized worker or shared checkpoint."""
    return out / "runs" / case / str(seed) / kind


def reference_caps(path: Path) -> dict[str, dict[float, float]]:
    """Read the common Flow caps, requiring agreement across historical arms."""
    caps: dict[str, dict[float, float]] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            cap = float(row["cap_s"])
            ratio = float(row["ratio"])
            case = caps.setdefault(row["case"], {})
            if case.setdefault(ratio, cap) != cap:
                raise ValueError("Historical arm rows disagree on the Flow cap")
    if set(caps) != set(CASES) or any(set(case) != set(RATIOS) for case in caps.values()):
        raise ValueError("Flow caps do not cover the frozen 30 × 6 matrix")
    return caps


def verify(data: Path) -> Row:
    """Verify the public files, three locked models, calibration and fixed references."""
    seal = read(data / "INPUT_SHA256.json")
    manifest = read(data / "manifest.json")["inputs"]
    history = read(data / "DEV30_RESULTS.json")
    expected = (
        {f"dev_30/{case}.json" for case in CASES}
        | {
            "manifest.json",
            "DEV30_RESULTS.json",
            "DEV30_FLOW_CAPS.csv",
        }
        | {
            f"assets/{name}_{n}.{ext}"
            for n in BUDGETS
            for name, ext in (("best", "pt"), ("calibration", "json"))
        }
    )
    if set(seal) != expected or set(history["cases"]) != set(CASES):
        raise ValueError("Unexpected data inventory")
    for name, expected_hash in seal.items():
        if digest(data / name) != expected_hash:
            raise ValueError(f"SHA256 mismatch: {name}")
        if name.startswith("dev_30/") and manifest[name] != expected_hash:
            raise ValueError(f"Manifest mismatch: {name}")
    for n, model_hash in WEIGHTS.items():
        if seal[f"assets/best_{n}.pt"] != model_hash:
            raise ValueError("Unexpected locked T1 checkpoint")
        name = f"assets/calibration_{n}.json"
        if history["protocol"]["assets"][name] != seal[name]:
            raise ValueError(f"Historical calibration mismatch: {name}")
        calibration = read(data / name)
        for case in CASES:
            if size(case) == n and history["cases"][case]["calibration"] not in calibration:
                raise ValueError(f"Missing historical calibration key: {case}")
    for row in history["cases"].values():
        frame = row["physical_reference"]
        Frame(tuple(frame["ideal"]), tuple(frame["span"]), tuple(frame["reference"]))
    reference_caps(data / "DEV30_FLOW_CAPS.csv")
    return {
        "public_cases": len(CASES),
        "files": len(seal),
        "seal_sha256": digest(data / "INPUT_SHA256.json"),
        "python": platform.python_version(),
        "weights": WEIGHTS,
    }


def physical(candidate: Candidate) -> Row:
    """Retain a complete schedule and exactly recomputable physical fields."""
    return physical_row(candidate) | {"os": candidate.genotype.os}


def certify(problem: ProblemInstance, rows: Iterable[Row]) -> int:
    """Independently replay a physical archive and require exact equality."""
    count = 0
    for row in rows:
        ms = tuple(row["ms"])
        os_order = tuple(row.get("os", (job for job in range(len(ms) // 2) for _ in range(2))))
        result = evaluate(problem, Genotype(ms, os_order), Schedule(tuple(row["starts"])))
        if not result.feasible or (row["flow"], row["bill"], row["tou"], tuple(row["demand"])) != (
            result.flow,
            result.bill,
            result.tou,
            result.demand,
        ):
            raise ValueError(f"Independent exact replay mismatch at archive row {count}")
        count += 1
    return count


def clocked_front(history: Sequence[Row], cutoff: float, lower: float = 0.0) -> list[Row]:
    """Encode every on-time Pareto-front change as reversible additions and removals."""
    previous: set[Point] = set()
    packed = []
    last = lower
    for row in history:
        elapsed = float(row["elapsed_s"])
        if not lower <= elapsed < cutoff or elapsed < last:
            raise ValueError(f"Unordered or late frontier commit: {elapsed}, {lower}, {cutoff}")
        front = {tuple(p) for p in row["front"]}
        if front != previous:
            packed.append(
                dict(
                    wall_s=elapsed,
                    exact=row["exact"],
                    add=sorted(front - previous),
                    drop=sorted(previous - front),
                )
            )
            previous = front
        last = elapsed
    return packed


def expander(data: Path, n: int) -> Callable[..., Row]:
    """Load locked T1 on CPU and dispatch cap-eight inference inside the tail clock."""
    import torch

    from geo_llm_scheduler.neural_timing.model import TimingPolicy
    from geo_llm_scheduler.neural_timing.run2 import infer

    device = torch.device("cpu")
    blob = torch.load(data / "assets" / f"best_{n}.pt", map_location=device, weights_only=True)
    policy = TimingPolicy()
    policy.load_state_dict(blob["model"])
    policy.eval()
    return lambda engine, group: infer(policy, engine, group, device, 8)


def configure() -> None:
    """Enforce single-threaded numerical kernels and the Python 3.10 RNG convention."""
    import torch

    if any(os.environ.get(key) != "1" for key in THREADS):
        raise RuntimeError("One thread per numerical library is mandatory")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.version_info < (3, 11):
        from geo_llm_scheduler.utils import rng

        class LegacyInt(int):
            @classmethod
            def from_bytes(cls, data: Any, byteorder: Any = "big", *, signed: bool = False) -> int:
                return int.from_bytes(data, byteorder, signed=signed)

        vars(rng)["int"] = LegacyInt
        for name in ("initialization", "variation", "polish"):
            key = hashlib.sha256(f"{SEEDS[0]}:{name}".encode()).digest()
            expected = random.Random(int.from_bytes(key, "big")).getstate()
            if rng.RNGManager(SEEDS[0]).stream(name).getstate() != expected:
                raise ValueError("Python 3.10 stream mismatch")


def progress(folder: Path, phase: str, **extra: Any) -> None:
    """Expose the latest heartbeat for the dispatcher and launch checks."""
    save(folder / "status.json", {"pid": os.getpid(), "phase": phase, **extra})


def run_gs4(data: Path, folder: Path, case: str, seed: int, budget: float, start: float) -> float:
    """Call the historic public entry and seal the last strictly timely scoring archive."""
    import yaml

    from geo_llm_scheduler.default_algorithm import run_default_config
    from geo_llm_scheduler.experiments import rl23, s4_moead, trans_runner

    path = data / "dev_30" / f"{case}.json"
    profile_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    source = read(data / "DEV30_RESULTS.json")
    profile_lf = profile_path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(profile_lf).hexdigest() != source["protocol"]["default_yaml_sha256"]:
        raise ValueError("GS4 default profile differs from historical Dev30")
    profile = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    calibration_key = source["cases"][case]["calibration"]
    native_entry = trans_runner.run_case
    native_arm = s4_moead.run_arm
    native_engine = rl23.run
    native_exact = trans_runner.evaluate
    engine_module = importlib.import_module("geo_llm_scheduler.engine.run")
    native_validate = engine_module.validate_problem
    raw: Sequence[Candidate] = ()
    scoring: Sequence[Candidate] = ()
    history: list[Row] = []
    timings: Row = {}
    exact_end = 0
    phase = "initialization"
    phase_exact: dict[str, int] = {}
    last_insertion = 0
    last_pulse = -10.0
    native_audit = 0.0

    def observe(event: str, record: Row) -> None:
        nonlocal scoring, last_insertion, last_pulse, exact_end, phase
        if event == "initialization":
            timings["initialization_end_s"] = record["elapsed"]
            phase = "main"
        if event != "candidate":
            return
        wall = record["elapsed"]
        gateway = record["gateway"]
        if wall < budget:
            exact_end = gateway.counts["exact"]
            phase_exact["tail" if wall >= budget * 0.95 else phase] = exact_end
            if gateway.archive.insertions != last_insertion:
                last_insertion = gateway.archive.insertions
                scoring = tuple(gateway.archive.members)
                front = local_front([c.evaluation.objectives for c in scoring])
                if not history or front != history[-1]["front"]:
                    history.append(dict(elapsed_s=wall, exact=exact_end, front=front))
        if wall >= last_pulse + 5:
            last_pulse = wall
            progress(
                folder,
                "tail" if wall >= budget * 0.95 else phase,
                elapsed_s=wall,
                exact=exact_end,
                archive=len(scoring),
            )

    def validate(problem: ProblemInstance) -> None:
        native_validate(problem)
        timings["gs4_pre_internal_clock_s"] = perf_counter() - start

    def engine(*args: Any, **kwargs: Any) -> Any:
        return native_engine(*args, **(kwargs | {"started_at": start}))

    def arm(*args: Any, **kwargs: Any) -> Any:
        nonlocal raw
        result = native_arm(*args, **(kwargs | {"observer": observe}))
        timings["compute_elapsed_s"] = result.elapsed
        raw = tuple(result.archive.members)
        return result

    def entry(*args: Any, **kwargs: Any) -> Any:
        return native_entry(*args, **(kwargs | {"campaign_output": True}))

    def independent(*args: Any, **kwargs: Any) -> Any:
        nonlocal native_audit
        began = perf_counter()
        result = native_exact(*args, **kwargs)
        native_audit += perf_counter() - began
        return result

    with (
        patch.object(s4_moead, "run_arm", arm),
        patch.object(rl23, "run", engine),
        patch.object(engine_module, "validate_problem", validate),
        patch.object(trans_runner, "run_case", entry),
        patch.object(trans_runner, "evaluate", independent),
    ):
        baseline = run_default_config(
            profile,
            instance=path,
            output=folder / "gs4_raw",
            seconds=budget,
            seed=seed,
            calibration=data / "assets" / f"calibration_{size(case)}.json",
            calibration_key=calibration_key,
        )
    io_so_far = max(0.0, perf_counter() - start - timings["compute_elapsed_s"] - native_audit)
    problem = load_instance(path)
    rows = [physical(c) for c in scoring]
    audit_start = perf_counter()
    checked = certify(problem, rows)
    progress(folder, "dump", exact=exact_end)
    post_audit = native_audit + perf_counter() - audit_start
    dump = perf_counter()
    save(
        folder / "result.json.gz",
        {
            "kind": GS4,
            "case": case,
            "seed": seed,
            "budget_s": budget,
            "archive": rows,
            "history": clocked_front(history, budget),
            "scoring_exact": exact_end,
            "phase_cumulative_exact": phase_exact,
            "raw_archive_size": len(raw),
            "raw_archive_path": "gs4_raw/archive.json.gz",
            "raw_stage_counts": baseline["counts"],
            "raw_stage_seconds": baseline["component_seconds"],
            "scoring_status": "ok" if rows else "physical_no_solution",
        },
    )
    save(
        folder / "timing.json",
        timings
        | {
            "post_audit_s": post_audit,
            "io_dump_s": io_so_far + perf_counter() - dump,
            "independent_exact_rows": checked,
        },
    )
    return timings["compute_elapsed_s"]


def pure_args() -> Row:
    """Use the same locked upper-search switches for the prefix and both tails."""
    from geo_llm_scheduler.neural_timing.space_policy import StateTrigger

    return dict(
        est_only=True,
        terminal_polish=True,
        optimize_est=True,
        native_prescreen=False,
        selective_os=False,
        macro_selector=StateTrigger(),
        protect_macro_parent_slots=True,
        reclaim_tail=True,
        retain_proposal_trace=False,
        compact_seen=True,
        committed_terminal_prefix=True,
    )


def short_tail(ledger: Row) -> Row:
    """Keep timings and outcome counts while discarding redundant candidate tables."""
    polish = ledger["polish"]
    phases: Row = {}
    for call in polish["calls"]:
        phase = call.get("phase", "pass1")
        item = phases.setdefault(phase, {"calls": 0, "exact": 0, "accepted": 0})
        item["calls"] += 1
        item["exact"] += len(call["candidates"])
        item["accepted"] += sum(row.get("outcome") == "inserted" for row in call["candidates"])
    return {
        "timing": {
            key: value for key, value in ledger.items() if isinstance(value, (float, int, str))
        },
        "polish": {
            key: value for key, value in polish.items() if isinstance(value, (float, int, str))
        },
        "phases": phases,
    }


def run_pure(
    data: Path,
    folder: Path,
    prefix: Path,
    case: str,
    seed: int,
    kind: str,
    budget: float,
    start: float,
) -> float:
    """Create or independently resume the same typed, committed 95% search state."""
    cutoff = budget * 0.95
    path = data / "dev_30" / f"{case}.json"
    checkpoint = prefix / "committed.pkl.gz"
    decode_s = 0.0
    snapshot = None
    recorded = None
    if kind != PREFIX:
        io_started = perf_counter()
        recorded = read(prefix / "timing.json")
        if digest(checkpoint) != recorded["snapshot_sha256"]:
            raise ValueError("Shared snapshot digest differs")
        with gzip.open(checkpoint, "rb") as stream:
            snapshot = pickle.load(stream)  # Only the locally sealed checkpoint of this scenario.
        if not isinstance(snapshot, SearchSnapshot) or snapshot.pending is not None:
            raise ValueError("Shared snapshot is not a clean committed boundary")
        decode_s = perf_counter() - io_started
        start = perf_counter()
    problem = load_instance(path)
    if snapshot is not None:
        snapshot = replace(snapshot, elapsed=cutoff + perf_counter() - start)
    args = pure_args()
    terminal = partial(
        neural_terminal,
        prepare=partial(expander, data, size(case)),
        **TAIL_OPTIONS.get(kind, TAIL_OPTIONS[HALF]),
    )

    def sample(row: Row) -> None:
        progress(folder, row["stage"], elapsed_s=row["elapsed_s"], counts=row["counts"])

    result = search_spatial(
        problem,
        seed,
        budget,
        started_at=start,
        terminal_pass=terminal,
        on_progress=sample,
        capture_pre_terminal=kind == PREFIX,
        resume=snapshot,
        **args,
    )
    raw_compute = perf_counter() - start
    audit_start = perf_counter()
    rows = result["archive"]
    exact_rows = certify(problem, rows)
    post_audit = perf_counter() - audit_start
    dump = perf_counter()
    if kind == PREFIX:
        captured = result["upper_v2_snapshot"]
        if captured.pending is not None or captured.stage != "pre-terminal" or not rows:
            raise ValueError(
                "Prefix failed to reach the committed boundary with a feasible archive"
            )
        history = clocked_front(result["history"], cutoff)
        state = replace(captured, elapsed=cutoff, history=[])
        temporary = checkpoint.with_suffix(".part")
        with gzip.open(temporary, "wb", compresslevel=3) as stream:
            pickle.dump(state, stream, protocol=5)
        temporary.replace(checkpoint)
        save(
            folder / "prefix.json.gz",
            {
                "kind": PREFIX,
                "case": case,
                "seed": seed,
                "budget_s": budget,
                "history": history,
                "archive": rows,
                "counts": result["counts"],
                "initialization_end_s": result["initialization_s"],
                "initialization_frame": result["initial_frame"],
                "prefix_exact": captured.exact,
                "pending": None,
            },
        )
        timing = {"snapshot_sha256": digest(checkpoint), "compute_elapsed_s": raw_compute}
    else:
        assert recorded is not None
        terminal_data = result["terminal"]
        if terminal_data is None or terminal_data["native_max_abs_error"] != 0.0:
            raise ValueError("Terminal path did not validate its native evaluations")
        history = clocked_front(result["history"], budget, cutoff)
        save(
            folder / "result.json.gz",
            {
                "kind": kind,
                "case": case,
                "seed": seed,
                "budget_s": budget,
                "archive": rows,
                "snapshot_sha256": recorded["snapshot_sha256"],
                "history": history,
                "counts": result["counts"],
                "scoring_exact": result["exact_scoring_count"],
                "tail": short_tail(terminal_data),
                "tail_options": TAIL_OPTIONS[kind],
                "scoring_status": "ok" if rows else "physical_no_solution",
            },
        )
        timing = {
            "compute_elapsed_s": recorded["compute_elapsed_s"] + raw_compute,
            "tail_compute_s": raw_compute,
            "tail_engine_s": result["elapsed_s"] - cutoff,
            "snapshot_read_s": decode_s,
            "prefix_compute_s": recorded["compute_elapsed_s"],
        }
    save(
        folder / "timing.json",
        timing
        | {
            "post_audit_s": post_audit,
            "io_dump_s": decode_s + perf_counter() - dump,
            "independent_exact_rows": exact_rows,
        },
    )
    return raw_compute


def worker(data: Path, out: Path, case: str, seed: int, kind: str, budget: float) -> None:
    """Run one dispatch entry and atomically mark its checked result complete."""
    if case not in CASES or seed not in SEEDS or kind not in KINDS or not math.isfinite(budget):
        raise ValueError("Invalid P0a worker identity")
    folder = case_dir(out, case, seed, kind)
    folder.mkdir(parents=True)
    progress(folder, "worker_setup")
    configure()
    start = perf_counter()
    cpu_start = process_time()
    if kind == GS4:
        compute = run_gs4(data, folder, case, seed, budget, start)
    else:
        prefix = case_dir(out, case, seed, PREFIX)
        compute = run_pure(data, folder, prefix, case, seed, kind, budget, start)
    outputs = ["timing.json", "prefix.json.gz" if kind == PREFIX else "result.json.gz"]
    if kind == PREFIX:
        outputs += ["committed.pkl.gz"]
    if kind == GS4:
        outputs += ["gs4_raw/manifest.json", "gs4_raw/archive.json.gz"]
    save(
        folder / "complete.json",
        {
            "case": case,
            "seed": seed,
            "kind": kind,
            "budget_s": budget,
            "worker_compute_s": compute,
            "process_cpu_s": process_time() - cpu_start,
            "totals": {name: digest(folder / name) for name in outputs},
        },
    )
    progress(folder, "complete", compute_s=compute)


def main() -> None:
    """Verify data or run the specified worker under its pinned process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("worker", "verify"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--kind", choices=KINDS)
    parser.add_argument("--budget", type=float)
    args = parser.parse_args()
    if args.action == "verify":
        print(json.dumps(verify(args.data)))
        return
    if None in (args.out, args.case, args.seed, args.kind, args.budget):
        parser.error("worker requires out, case, seed, kind and budget")
    worker(args.data, args.out, args.case, args.seed, args.kind, args.budget)


if __name__ == "__main__":
    main()
