"""Run the preregistered public Dev30 C1-S study on independent CPU cores."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import pickle
import random
import statistics
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from struct import Struct
from time import perf_counter, sleep
from typing import Any, TextIO

import torch

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, ProblemInstance
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.metrics import hypervolume
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.curve_union import (
    Frame,
    Point,
    SkeletonCurve,
    local_front,
    update_library,
)
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.model import TimingPolicy
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.neural_timing.run2 import infer
from geo_llm_scheduler.neural_timing.space_policy import (
    RegionTransfer,
    SpatialFeedback,
    StateTrigger,
)
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial
from geo_llm_scheduler.neural_timing.terminal_neural import neural_terminal, physical_row
from geo_llm_scheduler.neural_timing.terminal_sources import pass1_sources
from geo_llm_scheduler.neural_timing.upper_v2_snapshot import SearchSnapshot, SpatialHooks
from geo_llm_scheduler.utils.numeric import TOL

SEEDS = (51001, 51002)
SIZES = (50, 100, 200)
TIMES = (20, 50, 80, 95)
BUDGETS = dict(zip(SIZES, (600.0, 1200.0, 2400.0), strict=True))
WEIGHTS = {
    50: "da1c65c6cfb9e30378b71dbb17f265cd947f9f2e5c70c4fe8e57c6861802b3f7",
    100: "681db2d9c94fc50470e5c141ba8f55eff5e18dd79821217373dc884597bfc385",
    200: "db604d6e2b6038c177200378abe582d2b9ccbd6ee7554538ef32131c9db5685c",
}
LIMIT = 16
CASES = tuple(f"F{family:02}_{n}" for n in SIZES for family in range(1, 11))
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


@dataclass(frozen=True)
class Sample:
    """A certified, different new skeleton from the frozen proposal distribution."""

    drawing: int
    family: str
    priority: float
    witness: Candidate


@dataclass(frozen=True)
class Readout:
    """Frozen objective frame and independent physical flow caps."""

    frame: Frame
    caps: dict[float, float]


def digest(path: Path) -> str:
    """Return the SHA256 of a file, using bounded memory."""
    with path.open("rb") as fp:
        sha = hashlib.sha256()
        for block in iter(lambda: fp.read(1 << 20), b""):
            sha.update(block)
        return sha.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def save(path: Path, record: Any) -> None:
    data = json.dumps(record, separators=(",", ":"), allow_nan=False).encode()
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_bytes(data)
    temp.replace(path)


def emit(stream: TextIO, value: Any) -> None:
    stream.write(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")


def clock_text() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rss() -> int:
    if sys.platform == "win32":
        import ctypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("size", ctypes.c_uint32),
                ("faults", ctypes.c_uint32),
                ("peak", ctypes.c_size_t),
                ("other", ctypes.c_size_t * 7),
            ]

        value = Counters()
        value.size = ctypes.sizeof(value)
        handle = ctypes.c_void_p(-1)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(value), value.size):
            return 0
        return int(value.peak)
    if sys.platform == "linux":
        from resource import RUSAGE_SELF, getrusage

        return int(getrusage(RUSAGE_SELF).ru_maxrss) * 1024
    raise RuntimeError("RSS collection requires Linux or Windows")


def manifest(root: Path) -> dict[str, str]:
    """Validate the exact public Dev30 membership and content identities."""
    rows = read(root / "manifest.json")["dev"]
    items = {row["key"]: row["sha256"] for row in rows}
    if len(rows) != 30 or set(items) != set(CASES):
        raise ValueError("Public manifest does not identify the required Dev30 matrix")
    for row in rows:
        case = row["key"]
        if row["path"].replace("\\", "/") != f"dev_30/{case}.json":
            raise ValueError(f"Unexpected input path for {case}")
        if digest(root / "dev_30" / f"{case}.json") != items[case]:
            raise ValueError(f"Input identity mismatch for {case}")
    for n, sha in WEIGHTS.items():
        if digest(root / f"best_{n}.pt") != sha:
            raise ValueError(f"Frozen T1 weight mismatch for {n}")
    return items


def checkpoints(case: str) -> tuple[int, int]:
    """Draw two distinct equally likely fractions independently of outcomes."""
    a, b = random.Random(derive(51001, f"c1s-checkpoints/{case}/51002")).sample(TIMES, 2)
    return a, b


def use_future(state: SearchSnapshot, key: int) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Derive common future streams independent of prefix and both teacher runs."""
    if state.pending is not None:
        raise ValueError("A comparison requires a committed snapshot")
    return (
        random.Random(derive(key, "future-proposal")).getstate(),
        random.Random(derive(key, "future-macro")).getstate(),
    )


def packer(state: SearchSnapshot) -> Callable[[MS], MS | bytes]:
    schema = state.layout.seen_format
    if schema is None:
        return lambda ms: ms
    pack = Struct(schema).pack
    return lambda ms: pack(*ms)


def physical(c: Candidate) -> dict[str, Any]:
    return physical_row(c) | {"os": c.genotype.os}


def certify(problem: ProblemInstance, rows: Iterable[Candidate]) -> int:
    count = 0
    for row in rows:
        exact = evaluate(problem, row.genotype, row.schedule)
        if exact != row.evaluation or not exact.feasible:
            raise AssertionError("Independent exact replay disagrees with committed point")
        count += 1
    return count


def est(engine: BatchEngine, ms: MS) -> Candidate | None:
    group = engine.build_witnesses(ms)
    point = group.fastest
    if point is None:
        return None
    row = {
        "starts": [point["starts"]],
        "commit_orders": [point["order"]],
        "feasible": [True],
        "fell_back": [False],
    }
    witness = engine.certify_row(group, row, 0, diagnostics=False)
    if not (
        math.isclose(witness.evaluation.flow, point["flow"], rel_tol=TOL.relative, abs_tol=TOL.time)
        and math.isclose(
            witness.evaluation.bill, point["bill"], rel_tol=TOL.relative, abs_tol=TOL.cost
        )
    ):
        raise AssertionError("Native EST and independent objectives differ")
    return replace(witness, origin="est")


def space(
    problem: ProblemInstance,
    seed: int,
    seconds: float,
    stream: TextIO,
    heartbeat: Callable[[dict[str, Any]], None],
    resume: SearchSnapshot | None = None,
) -> SearchSnapshot:
    """Capture committed Pure-MS state and stream the proposals on the measured clock."""
    buffered: list[Candidate] = []
    initialized = resume is not None

    def boundary(_: Any) -> None:
        nonlocal initialized
        if not initialized:
            emit(stream, {"initialization": [physical(c) for c in buffered]})
            buffered.clear()
            initialized = True

    def trace(row: dict[str, Any], _front: list[Point]) -> None:
        emit(stream, {"draw": row, "exact_witnesses": [physical(c) for c in buffered]})
        buffered.clear()

    def collect(points: Sequence[Candidate]) -> None:
        buffered.extend(points)

    started = perf_counter()
    result = search_spatial(
        problem,
        seed,
        seconds,
        started_at=started,
        est_only=True,
        optimize_est=True,
        compact_seen=True,
        retain_proposal_trace=False,
        protect_macro_parent_slots=True,
        defer_archive_diagnostics=True,
        macro_selector=StateTrigger(),
        on_proposal=trace,
        on_progress=heartbeat,
        on_front_change=lambda row: emit(stream, {"front": row}),
        upper_hooks=SpatialHooks(
            capture=True,
            committed_state=True,
            on_certified=collect,
            on_boundary=boundary,
            source="c1s-v1",
        ),
        resume=resume,
    )
    snap = result["upper_v2_snapshot"]
    if not isinstance(snap, SearchSnapshot) or snap.pending is not None:
        raise AssertionError("Missing committed-state capture")
    boundary(None)
    emit(stream, {"phase_end": seconds, "snapshot_clock": snap.elapsed, "counts": snap.counts})
    return snap


def shadow(
    problem: ProblemInstance, snapshot: SearchSnapshot, key: int, seconds: float
) -> tuple[list[Sample], dict[str, Any]]:
    """Issue frozen-state proposals and sample independently of EST and admit decisions."""
    began = perf_counter()
    domain = SpatialDomain(problem)
    engine = BatchEngine(problem)
    proposal_rng = random.Random()
    macro_rng = random.Random()
    proposal_state, macro_state = use_future(snapshot, key)
    proposal_rng.setstate(proposal_state)
    macro_rng.setstate(macro_state)
    sample_rng = random.Random(derive(key, "uniform-priority"))
    compute_key = packer(snapshot)
    offered: set[MS] = set()
    records: list[dict[str, Any]] = []
    eligible: list[Sample] = []
    transfer = RegionTransfer()
    feedback = snapshot.feedback
    assert feedback is not None
    context = feedback.state(snapshot.completed_draws, snapshot.exact)
    action = StateTrigger().choose(context)
    for i in range(1, 65):
        if perf_counter() - began >= seconds:
            break
        proposal = (
            None if action is None else transfer.macro(domain, snapshot.members, action, macro_rng)
        )
        if proposal is None:
            parent = snapshot.members[proposal_rng.randrange(len(snapshot.members))].ms
            mutation, empty = domain.propose(parent, proposal_rng)
            family = "micro"
        else:
            parent, mutation, empty = proposal.parent.ms, proposal.mutation, proposal.empty
            family = proposal.family
        record: dict[str, Any] = {
            "draw": i,
            "parent": parent,
            "family": family,
            "empty": empty,
            "priority": sample_rng.random(),
        }
        records.append(record)
        if mutation is None:
            record["outcome"] = "empty"
            continue
        ms = mutation.ms
        assert domain.valid(ms)
        record.update(ms=ms, operator=mutation.operator)
        if compute_key(ms) in snapshot.seen:
            record["outcome"] = "prefix_duplicate"
        elif ms in offered:
            record["outcome"] = "probe_duplicate"
        else:
            offered.add(ms)
            witness = est(engine, ms)
            record["elapsed_s"] = perf_counter() - began
            if record["elapsed_s"] >= seconds:
                record["outcome"] = "late"
                break
            if witness is None:
                record["outcome"] = "no_witness"
                continue
            record.update(outcome="eligible", witness=physical(witness))
            eligible.append(Sample(i, family, record["priority"], witness))
    selected = sorted(sorted(eligible, key=lambda p: p.priority)[:LIMIT], key=lambda p: p.drawing)
    return selected, {
        "context": asdict(context),
        "eligible": len(eligible),
        "selection_probability": min(1.0, LIMIT / len(eligible)) if eligible else 0.0,
        "selected_draws": [r.drawing for r in selected],
        "seconds": perf_counter() - began,
        "offers": records,
    }


def compete(
    snapshot: SearchSnapshot, samples: Sequence[Sample]
) -> tuple[Archive, tuple[SkeletonCurve, ...], list[dict[str, Any]]]:
    """Build A0 once and replay normal pure-EST library admission."""
    seed_archive = snapshot.archive
    common = Archive()
    common.members = list(seed_archive.members)
    common.attempts, common.insertions, common.peak_size = (
        seed_archive.attempts,
        seed_archive.insertions,
        seed_archive.peak_size,
    )
    library, frame = snapshot.members, snapshot.frame
    log = []
    for row in samples:
        c = row.witness
        admitted = common.consider(c)
        child = SkeletonCurve(c.genotype.ms, (c.evaluation.objectives,))
        decision = update_library(library, child, frame, LIMIT, vectorized_distance=True)
        guard = (
            row.family == "macro"
            and len(library) == LIMIT
            and decision.removed != child.ms
            and decision.contributions[-1] <= 1e-12
            and len(library) not in decision.protected
        )
        if not guard:
            library = decision.members
        frame = decision.frame
        log.append(
            {
                "draw": row.drawing,
                "ms": child.ms,
                "archive_admitted": admitted,
                "library_retained": not guard and decision.removed != child.ms,
                "evicted": None if guard else decision.removed,
                "macro_guard": guard,
            }
        )
    return common, library, log


def frame_score(rows: Iterable[Point], frame: Frame) -> float:
    projected = (frame.project(point) for point in set(rows))
    in_frame = [
        p for p in projected if all(a <= b for a, b in zip(p, frame.reference, strict=True))
    ]
    return hypervolume(in_frame, frame.reference)


def bill_at(rows: Iterable[Point], cap: float) -> float | None:
    return min((b for f, b in rows if f <= cap + TOL.time), default=None)


def objectives(rows: Iterable[Candidate]) -> tuple[Point, ...]:
    return tuple(c.evaluation.objectives for c in rows)


def metrics(rows: Sequence[Point], reference: Readout) -> dict[str, Any]:
    return {
        "hv": frame_score(rows, reference.frame),
        "bill": {str(cap): bill_at(rows, flow) for cap, flow in reference.caps.items()},
        "fastest": min((f for f, _ in rows), default=None),
        "cheapest": min((b for _, b in rows), default=None),
        "outside": sum(
            any(
                a > b
                for a, b in zip(reference.frame.project(p), reference.frame.reference, strict=True)
            )
            for p in rows
        ),
    }


def choose(
    roots: Sequence[Candidate],
    labels: Sequence[Sequence[Point]],
    common: Sequence[Point],
    frame: Frame,
    tight: float,
) -> list[int]:
    """Select by the current flow cap and marginal covered area on one label stream."""
    base = objectives(roots)
    keep = list(
        dict.fromkeys(min(range(len(base)), key=lambda i: (base[i][axis], i)) for axis in (0, 1))
    )
    bills = [bill_at(rows, tight) for rows in labels]
    feasible = [i for i, b in enumerate(bills) if b is not None]
    if feasible:
        cheapest = min(feasible, key=lambda i: (float(bills[i] or 0.0), i))
        if cheapest not in keep:
            keep.append(cheapest)
    union = list(dict.fromkeys([*common, *(p for i in keep for p in labels[i])]))
    while len(keep) < min(LIMIT, len(roots)):
        next_i = min(
            (i for i in range(len(roots)) if i not in keep),
            key=lambda i: (
                -frame_score((*union, *labels[i]), frame),
                math.inf if bills[i] is None else bills[i],
                i,
            ),
        )
        keep.append(next_i)
        union.extend(labels[next_i])
    return keep


def proxy(problem: ProblemInstance, root: Candidate) -> float:
    """Price spread times movable Prefill power, plus contribution to regional peak."""
    value = 0.0
    for j, job in enumerate(problem.jobs):
        p, d = 2 * j, 2 * j + 1
        mp, md = root.genotype.ms[p], root.genotype.ms[d]
        srv = problem.instances[mp]
        region = problem.regions[srv.region]
        start = root.schedule.starts[p]
        slack = max(
            0.0,
            root.schedule.starts[d]
            - start
            - job.prefill.duration
            - (job.kv_delay if mp != md else 0.0),
        )
        relief = min(slack, job.prefill.duration)
        spread = max(t.price for t in region.tariffs) - min(t.price for t in region.tariffs)
        load = srv.active_kw - srv.idle_kw
        windows = root.evaluation.windows[srv.region]
        bucket = int(start // 900)
        peak = bool(windows) and bucket < len(windows) and windows[bucket] == max(windows)
        value += load * relief * (spread / 3600 + (region.demand_rate / 900 if peak else 0))
    return value


def canonical(problem: ProblemInstance, ms: MS) -> MS:
    by_signature: dict[tuple[Any, ...], list[int]] = {}
    colors = []
    for i, machine in enumerate(problem.instances):
        sig = (machine.region, machine.vram, machine.idle_kw, machine.active_kw, machine.phases)
        by_signature.setdefault(sig, []).append(i)
        colors.append(sig)
    names: dict[int, int] = {}
    offsets = dict.fromkeys(by_signature, 0)
    for machine_index in ms:
        if machine_index not in names:
            sig = colors[machine_index]
            names[machine_index] = by_signature[sig][offsets[sig]]
            offsets[sig] += 1
    return tuple(names[index] for index in ms)


def baselines(
    problem: ProblemInstance,
    snapshot: SearchSnapshot,
    roots: Sequence[Candidate],
    retained: Sequence[SkeletonCurve],
    key: int,
) -> dict[str, list[int]]:
    indices = {r.genotype.ms: i for i, r in enumerate(roots)}
    quota = min(LIMIT, len(roots))

    def fill(prefix: Iterable[int], fallback: Iterable[int] = range(len(roots))) -> list[int]:
        return list(dict.fromkeys((*prefix, *fallback)))[:quota]

    # Rare short libraries retain their original cardinality as an explicit baseline.
    est_i = [indices[r.ms] for r in retained]
    original = [indices[r.ms] for r in snapshot.members]
    uniform = random.Random(derive(key, "random-baseline")).sample(range(len(roots)), quota)
    proxies = sorted(range(len(roots)), key=lambda i: (-proxy(problem, roots[i]), i))
    canon = [
        replace(r, genotype=replace(r.genotype, ms=canonical(problem, r.genotype.ms)))
        for r in roots
    ]
    buckets = [i for _, i, _ in pass1_sources(canon, 3, tight=True)]
    bridge = [
        indices[snapshot.archive.members[i].genotype.ms]
        for _, i, _ in pass1_sources(snapshot.archive.members, 3, tight=True)
        if snapshot.archive.members[i].genotype.ms in indices
    ]
    return {
        "est": est_i,
        "original": original,
        "random": uniform,
        "orbit_diverse": fill(buckets),
        "physics": fill(proxies),
        "v3_in_pool": fill(bridge),
    }


def teacher(
    problem: ProblemInstance,
    archive: Archive,
    model: TimingPolicy,
    seed: int,
    start: float,
    budget: float,
) -> tuple[Archive, dict[str, Any], list[dict[str, Any]]]:
    return neural_terminal(
        problem,
        archive,
        random.Random(seed),
        lambda: perf_counter() - start,
        budget,
        prepare=lambda: (
            lambda engine, group: infer(model, engine, group, device=torch.device("cpu"), cap=8)
        ),
        dedup_terminal_sources=True,
        chained_scan=True,
        t1_budget_share=1 / 3,
        pass1_budget_share=0.55,
        chained_a7=True,
        chained_a7_budget_share=1.0,
        prune_empty_a7_roots=False,
    )


def inspect_tail(
    problem: ProblemInstance,
    result: Archive,
    ledger: dict[str, Any],
    events: list[dict[str, Any]],
    cutoff: float,
) -> dict[str, Any]:
    if any(row["elapsed_s"] >= cutoff for row in events):
        raise AssertionError("Terminal committed beyond its cutoff")
    if ledger["native_max_abs_error"] != 0:
        raise AssertionError("Terminal native audit found nonzero error")
    return {
        "points": [physical(row) for row in result.members],
        "audit": ledger,
        "events": events,
        "independent_exact": certify(problem, result.members),
    }


def fork_base(
    snap: SearchSnapshot,
    common: Archive,
    seen: set[MS | bytes],
    library: tuple[SkeletonCurve, ...],
    key: int,
) -> SearchSnapshot:
    """Replace only the parent library in a shared pure-EST comparison."""
    prng, mrng = use_future(snap, key)
    feedback = SpatialFeedback()
    assert snap.feedback is not None
    feedback.regions = snap.feedback.regions
    feedback.last_progress = snap.exact
    feedback.last_macro = snap.completed_draws - 1
    return replace(
        snap,
        archive=common,
        archive_front=list(local_front(objectives(common.members))),
        seen=seen,
        members=library,
        frame=snap.initial_frame.cover([p for c in library for p in c.points]),
        feedback=feedback,
        proposal_rng=prng,
        macro_rng=mrng,
        stopped="budget",
        max_proposals=None,
    )


def read_reference(root: Path, case: str) -> Readout:
    raw = read(root / "DEV30_RESULTS.json")["cases"][case]["physical_reference"]
    frame = Frame(tuple(raw["ideal"]), tuple(raw["span"]), tuple(raw["reference"]))
    with (root / "DEV30_FLOW_CAPS.csv").open(encoding="utf-8-sig", newline="") as fp:
        allowed = [r for r in csv.DictReader(fp) if r["case"] == case and r["arm"] == "v2"]
    caps = {float(r["ratio"]): float(r["cap_s"]) for r in allowed}
    if 1.05 not in caps:
        raise ValueError("Missing frozen 1.05 Flow cap")
    return Readout(frame, caps)


def run_case(
    root: Path,
    folder: Path,
    case: str,
    seed: int,
    fraction: int,
    *,
    quick: bool,
    omit_late_fork: bool,
) -> dict[str, Any]:
    started = perf_counter()
    size = int(case.split("_")[1])
    problem = load_instance(root / "dev_30" / f"{case}.json")
    if len(problem.jobs) != size:
        raise AssertionError("Manifest name and instance size disagree")
    cutoff = 1.2 if quick else BUDGETS[size] * fraction / 100
    label_time = 0.20 if quick else BUDGETS[size] * 0.05 / LIMIT
    fork_time = 0.8 if quick else min(60, BUDGETS[size] * (100 - fraction) / 100)
    if fraction == 95 and omit_late_fork:
        fork_time = 0
    folder.mkdir(parents=True, exist_ok=True)
    key = derive(seed, f"c1s/{case}/{fraction}")
    scenario_path = folder / "status.json"

    def pulse(phase: str, **extra: Any) -> None:
        affinity = sorted(os.sched_getaffinity(0)) if sys.platform == "linux" else None
        save(
            scenario_path,
            {
                "case": case,
                "seed": seed,
                "fraction": fraction,
                "pid": os.getpid(),
                "phase": phase,
                "utc": clock_text(),
                "elapsed_s": perf_counter() - started,
                "rss_peak_bytes": rss(),
                "affinity": affinity,
                **extra,
            },
        )

    pulse("prefix")
    with gzip.open(folder / "prefix.jsonl.gz", "wt", compresslevel=1, encoding="utf8") as fp:
        snapshot = space(
            problem, seed, cutoff, fp, lambda row: pulse("prefix", counts=row["counts"])
        )
    prefix_wall = perf_counter() - started
    pulse("serialize")
    with gzip.open(folder / "committed.pkl.gz.part", "wb", compresslevel=1) as snapshot_file:
        pickle.dump(snapshot, snapshot_file, protocol=5)
    (folder / "committed.pkl.gz.part").replace(folder / "committed.pkl.gz")
    snapshot_hash = digest(folder / "committed.pkl.gz")
    with gzip.open(folder / "committed.pkl.gz", "rb") as snapshot_file:
        snapshot = pickle.load(snapshot_file)  # only self-produced checkpoint inside this run
    assert isinstance(snapshot, SearchSnapshot)
    probe_begin = perf_counter()
    samples, probe_log = shadow(problem, snapshot, derive(key, "shadow"), 1 if quick else 10)
    common_archive, est_library, admission = compete(snapshot, samples)
    common = objectives(common_archive.members)
    compute_key = packer(snapshot)
    seen = snapshot.seen | {compute_key(r.witness.genotype.ms) for r in samples}
    engine = BatchEngine(problem)
    all_ms = dict.fromkeys(
        [*(m.ms for m in snapshot.members), *(s.witness.genotype.ms for s in samples)]
    )
    roots = []
    expected = {item.ms: item.points for item in (*snapshot.members, *est_library)}
    for ms in all_ms:
        witness = est(engine, ms)
        if witness is None or (ms in expected and expected[ms] != (witness.evaluation.objectives,)):
            raise AssertionError("Pool EST witness differs from replayed spatial score")
        roots.append(witness)
    audit_exact = certify(problem, common_archive.members) + certify(problem, roots)
    save(
        folder / "pool.json",
        {
            "probe": probe_log,
            "admission": admission,
            "roots": [physical(c) for c in roots],
            "a0": [physical(c) for c in common_archive.members],
            "snapshot_sha256": snapshot_hash,
            "label_budget_s": label_time,
            "fork_budget_s": fork_time,
        },
    )
    pulse("labels", roots=len(roots))
    model = TimingPolicy()
    checkpoint = torch.load(root / f"best_{size}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    groups: dict[str, list[tuple[Point, ...]]]
    label_begin = perf_counter()
    phase_runtime: list[float] = []
    order = list(range(len(roots)))
    random.Random(derive(key, "label-order")).shuffle(order)
    with gzip.open(folder / "labels.jsonl.gz", "wt", compresslevel=1, encoding="utf8") as fp:
        by_flow: dict[str, dict[int, tuple[Point, ...]]] = {"A": {}, "B": {}}
        for order_i, i in enumerate(order):
            c = roots[i]
            for flow in ("A", "B") if order_i % 2 == 0 else ("B", "A"):
                phase_start = perf_counter()
                single = Archive()
                single.consider(c)
                # Independently rebuild the starting witness inside the root budget.
                start_point = est(engine, c.genotype.ms)
                assert start_point == c
                final, audit, events = teacher(
                    problem,
                    single,
                    model,
                    derive(key, f"label/{flow}/{i}"),
                    phase_start,
                    label_time,
                )
                phase_runtime.append(perf_counter() - phase_start)
                outcome = inspect_tail(problem, final, audit, events, label_time)
                audit_exact += outcome["independent_exact"]
                emit(fp, {"flow": flow, "root": i, **outcome})
                by_flow[flow][i] = tuple(
                    dict.fromkeys((*objectives(final.members), c.evaluation.objectives))
                )
            pulse("labels", roots=len(roots), completed=order_i + 1)
        groups = {name: [rows[i] for i in range(len(roots))] for name, rows in by_flow.items()}
    after_labels = perf_counter()
    cheap = baselines(problem, snapshot, roots, est_library, key)
    _, reverse_library, reverse_admission = compete(snapshot, tuple(reversed(samples)))
    root_index = {root.genotype.ms: i for i, root in enumerate(roots)}
    reverse_indices = [root_index[curve.ms] for curve in reverse_library]
    save(folder / "reverse_order.json", reverse_admission)
    # The selector never receives the evaluation reference or the other label stream.
    initial = snapshot.initial_frame
    online_cap = 1.05 * initial.low[0]
    selected = {
        label: choose(roots, rows, common, initial, online_cap) for label, rows in groups.items()
    }
    fork_outputs: dict[str, tuple[tuple[Point, ...], tuple[Point, ...]]] = {}
    fork_detail: dict[str, Any] = {}
    if fork_time:
        future = derive(key, "fork-unseen-future")
        members = {
            "est": est_library,
            "oracle": tuple(
                SkeletonCurve(roots[i].genotype.ms, (roots[i].evaluation.objectives,))
                for i in selected["A"]
            ),
        }
        names = list(members)
        random.Random(derive(key, "fork-order")).shuffle(names)
        for name in names:
            pulse("fork_" + name)
            base = fork_base(snapshot, common_archive, seen, members[name], future)
            fork_started = perf_counter()
            space_cutoff = base.elapsed + 0.75 * fork_time
            with gzip.open(
                folder / f"fork_{name}.jsonl.gz", "wt", compresslevel=1, encoding="utf8"
            ) as fp:
                after = space(
                    problem,
                    seed,
                    space_cutoff,
                    fp,
                    lambda row: pulse("fork_" + name, counts=row["counts"]),
                    resume=base,
                )
            # Use a separate physical clock for the 3:1 allocation, with late
            # spatial logging/capture still charged to the total fork deadline.
            final, audit, events = teacher(
                problem, after.archive, model, derive(future, "terminal"), fork_started, fork_time
            )
            outcome = inspect_tail(problem, final, audit, events, fork_time)
            audit_exact += outcome["independent_exact"]
            audit_exact += certify(problem, after.archive.members)
            save(folder / f"fork_{name}_tail.json", outcome)
            offspring = set(after.seen) - seen
            fork_outputs[name] = objectives(after.archive.members), objectives(final.members)
            fork_detail[name] = {
                "exact": after.exact - snapshot.exact,
                "descendants": len(offspring),
                "archive_offspring": len(
                    {
                        r.genotype.ms
                        for r in after.archive.members
                        if compute_key(r.genotype.ms) in offspring
                    }
                ),
                "elapsed": perf_counter() - fork_started,
                "member_ms": [c.ms for c in base.members],
            }
    # External history is fetched only after all selections and counterfactuals are frozen.
    reference = read_reference(root, case)
    eval_groups: dict[str, Any] = {}
    for selection_stream, evaluation_stream in (("A", "B"), ("B", "A")):
        compare = dict(cheap)
        compare["est_reverse_order"] = reverse_indices
        compare["oracle"] = selected[selection_stream]
        compare["same_stream_oracle"] = selected[evaluation_stream]
        retained_set = set(cheap["est"])
        compare["oracle_est_only"] = [i for i in selected[selection_stream] if i in retained_set]
        labels = groups[evaluation_stream]
        eval_groups[selection_stream + evaluation_stream] = {
            name: {
                "roots": indices,
                "with_a0": metrics((*common, *(p for i in indices for p in labels[i])), reference),
                "alone": metrics(tuple(p for i in indices for p in labels[i]), reference),
            }
            for name, indices in compare.items()
        }
    summary = {
        "protocol": "c1s-v1",
        "case": case,
        "seed": seed,
        "fraction": fraction,
        "quick": quick,
        "snapshot_sha256": snapshot_hash,
        "prefix_draws": snapshot.completed_draws,
        "prefix_exact": snapshot.exact,
        "prefix_initialization_s": snapshot.initial_elapsed,
        "initialization_sha256": hashlib.sha256(
            json.dumps(snapshot.seed_rows, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest(),
        "roots": len(roots),
        "sample_count": len(samples),
        "probe_eligible": probe_log["eligible"],
        "root_budget_s": label_time,
        "fork_budget_s": fork_time,
        "label_durations": phase_runtime,
        "prefix_s": prefix_wall,
        "serialize_s": probe_begin - started - prefix_wall,
        "prepare_pool_s": label_begin - probe_begin,
        "labels_s": after_labels - label_begin,
        "post_labels_s": perf_counter() - after_labels,
        "rss_peak_bytes": rss(),
        "a0": metrics(common, reference),
        "cross": eval_groups,
        "independent_exact": audit_exact,
        "fork": {
            name: fork_detail[name]
            | {
                "after_space": metrics(points[0], reference),
                "end": metrics(points[1], reference),
            }
            for name, points in fork_outputs.items()
        },
        "total_s": perf_counter() - started,
    }
    save(folder / "result.json", summary)
    pulse("complete", total_s=summary["total_s"])
    return summary


def reduce_campaign(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate independent case/seed pairs without treating roots as replicates."""

    def identity(row: dict[str, Any]) -> str:
        return str(row["case"]).split("_")[0]

    proxies = ("original", "random", "orbit_diverse", "physics", "v3_in_pool")
    folds = sorted({identity(row) for row in rows})
    # Select one comparator using only the other physical families.
    fold_proxies = {}
    for fold in folds:
        training = [r for r in rows if identity(r) != fold]
        if not training:
            fold_proxies[fold] = "physics"
            continue
        fold_proxies[fold] = max(
            proxies,
            key=lambda arm: (
                statistics.mean(
                    r["cross"][split][arm]["with_a0"]["hv"]
                    for r in training
                    for split in ("AB", "BA")
                ),
                arm,
            ),
        )
    results: dict[str, Any] = {}
    for test in ("est", "lofo_proxy"):
        comparisons = []
        for row in rows:
            family = identity(row)
            baseline = "est" if test == "est" else fold_proxies[family]
            checks = [row["cross"][s] for s in ("AB", "BA")]
            gap = statistics.mean(
                b["oracle"]["with_a0"]["hv"] - b[baseline]["with_a0"]["hv"] for b in checks
            )
            bills = [
                (b["oracle"]["with_a0"]["bill"]["1.05"], b[baseline]["with_a0"]["bill"]["1.05"])
                for b in checks
            ]
            comparisons.append(
                {
                    "case": row["case"],
                    "seed": row["seed"],
                    "family": family,
                    "baseline": baseline,
                    "difference": gap,
                    "new_missing": sum(a is None and b is not None for a, b in bills),
                    "bill_relative": [
                        (a - b) / b for a, b in bills if a is not None and b is not None and b > 0
                    ],
                }
            )
        by_family = {
            fold: statistics.mean(v["difference"] for v in comparisons if v["family"] == fold)
            for fold in folds
        }
        no_f04 = {k: v for k, v in by_family.items() if k != "F04"}
        if not no_f04:
            continue
        values = list(no_f04.values())
        rng = random.Random(derive(51001, f"family-bootstrap/{test}"))
        draws = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(10000))
        means = {}
        for family in folds:
            diffs = [b for r in comparisons if r["family"] == family for b in r["bill_relative"]]
            means[family] = statistics.mean(diffs) if diffs else 0.0
        results[test] = {
            "rows": comparisons,
            "family_mean": by_family,
            "largest_excluded": max(no_f04, key=no_f04.__getitem__),
            "leave_one_out": {
                k: statistics.mean(v for family, v in no_f04.items() if family != k)
                for k in no_f04
                if len(no_f04) > 1
            },
            "mean_without_f04": statistics.mean(values),
            "positive_families_without_f04": sum(x > 0 for x in values),
            "cluster_interval": [draws[249], draws[9749]],
            "worst_relative_bill": max(means.values()),
            "new_missing": sum(r["new_missing"] for r in comparisons),
        }
    verdict = "SCREEN_ONLY"
    if len(rows) == 60 and results:
        if all(
            v["mean_without_f04"] >= 0.01
            and v["positive_families_without_f04"] >= 5
            and min(v["leave_one_out"].values()) > 0
            and v["worst_relative_bill"] <= 0.002
            and v["new_missing"] == 0
            for v in results.values()
        ):
            verdict = "GO_SCREEN"
        elif any(v["cluster_interval"][1] < 0.01 for v in results.values()):
            verdict = "NO_GO_BROAD"
        else:
            verdict = "INCONCLUSIVE"
    fork_rows = [
        {
            "case": r["case"],
            "seed": r["seed"],
            "offspring_hv": r["fork"]["oracle"]["after_space"]["hv"]
            - r["fork"]["est"]["after_space"]["hv"],
            "terminal_hv": r["fork"]["oracle"]["end"]["hv"] - r["fork"]["est"]["end"]["hv"],
            "oracle_bill": r["fork"]["oracle"]["end"]["bill"]["1.05"],
            "est_bill": r["fork"]["est"]["end"]["bill"]["1.05"],
        }
        for r in rows
        if set(r["fork"]) == {"est", "oracle"}
    ]
    fold_fork = {
        family: statistics.mean(
            r["terminal_hv"] for r in fork_rows if r["case"].startswith(family + "_")
        )
        for family in {r["case"].split("_")[0] for r in fork_rows}
        if family != "F04"
    }
    fork_gate = (
        len(fold_fork) > 1
        and statistics.mean(fold_fork.values()) >= 0.003
        and min(statistics.mean(v for a, v in fold_fork.items() if a != k) for k in fold_fork) > 0
    )
    return {
        "outcome": verdict,
        "comparisons": results,
        "fold_proxy": fold_proxies,
        "fork_pair_rows": fork_rows,
        "fork_within_family_without_f04": fold_fork,
        "fork_screen_positive": fork_gate,
    }


def physical_slots(excluded_cores: set[str]) -> list[int]:
    """Return one allowed online CPU per physical socket/core pair."""
    if sys.platform != "linux":
        raise RuntimeError("Physical slots require Linux CPU topology")
    known: dict[str, int] = {}
    allowed = os.sched_getaffinity(0)
    inventory = subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET"], text=True)
    for line in inventory.splitlines():
        if line.startswith("#"):
            continue
        cpu, core, socket = map(int, line.split(","))
        key = f"{socket}:{core}"
        if cpu in allowed and key not in excluded_cores:
            known.setdefault(key, cpu)
    return list(known.values())


def dispatch(root: Path, folder: Path, exclude: set[str], omit_late_fork: bool) -> None:
    """Own the 30 matched worker slots and fail closed on a failed worker."""
    if sys.platform != "linux":
        raise RuntimeError("Formal dispatch requires Linux physical core inventory")
    import fcntl

    verify = read(folder / "PREFLIGHT.json")
    if verify["label_policy"] != "short-only" or not verify["approved_for_dispatch"]:
        raise RuntimeError("Missing frozen clock pilot authorization")
    if omit_late_fork != bool(verify["omit_late_fork"]):
        raise RuntimeError("Fork allocation differs from sealed pilot decision")
    slots = physical_slots(exclude)[:30]
    if len(slots) != 30:
        raise RuntimeError("Need exactly 30 independent physical slots")
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / ".campaign.lock").open("a+", encoding="utf8")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    bound = list(zip(reversed(CASES), slots, strict=True))
    plan = [
        {
            "case": case,
            "cpu": cpu,
            "draws": [
                {"seed": seed, "fraction": k}
                for seed, k in zip(SEEDS, checkpoints(case), strict=True)
            ],
        }
        for case, cpu in bound
    ]
    save(folder / "PLAN.json", plan)
    workers: list[tuple[str, int, subprocess.Popen[bytes]]] = []
    clause = ["--omit-late-fork"] if omit_late_fork else []
    env = os.environ | dict.fromkeys(THREADS, "1") | {"PYTHONDONTWRITEBYTECODE": "1"}
    now = clock_text()
    try:
        for case, cpu in bound:
            with (folder / f"{case}.log").open("ab") as out:
                proc = subprocess.Popen(
                    [
                        "taskset",
                        "-c",
                        str(cpu),
                        sys.executable,
                        "-B",
                        str(Path(__file__).resolve()),
                        "worker",
                        "--data",
                        str(root),
                        "--out",
                        str(folder),
                        "--case",
                        case,
                        *clause,
                    ],
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
            workers.append((case, cpu, proc))
        save(
            folder / "LAUNCH.json",
            {
                "utc": now,
                "pid": os.getpid(),
                "workers": [
                    {"case": case, "cpu": cpu, "pid": child.pid} for case, cpu, child in workers
                ],
            },
        )
        while True:
            codes = {case: child.poll() for case, _, child in workers}
            live_mem = read_memavailable()
            active_rss = sum(
                linux_rss(child.pid) for _, _, child in workers if child.poll() is None
            )
            save(
                folder / "HEARTBEAT.json",
                {
                    "utc": clock_text(),
                    "pid": os.getpid(),
                    "codes": codes,
                    "available_bytes": live_mem,
                    "workers_rss_bytes": active_rss,
                },
            )
            if any(code not in (None, 0) for code in codes.values()):
                raise RuntimeError(f"Worker failure: {codes}")
            if live_mem < (24 << 30):
                raise RuntimeError("Available memory dropped below the 24 GiB reserve")
            if all(code == 0 for code in codes.values()):
                break
            sleep(10)
        rows = [
            read(folder / case / f"{seed}-{fraction}" / "result.json")
            for case, _ in bound
            for seed, fraction in zip(SEEDS, checkpoints(case), strict=True)
        ]
        if len(rows) != 60 or any(row["quick"] for row in rows):
            raise AssertionError("Production completion matrix is incorrect")
        save(folder / "SUMMARY.json", reduce_campaign(rows))
        samples = [
            folder / case / f"{seed}-{fraction}" / "committed.pkl.gz"
            for case, _ in bound
            if case.endswith("_200")
            for seed, fraction in zip(SEEDS, checkpoints(case), strict=True)
        ]
        save(
            folder / "TWO_STEP_INDEX.json",
            [{"path": str(p.relative_to(folder)), "sha256": digest(p)} for p in samples],
        )
        files = sorted(
            f
            for f in folder.rglob("*")
            if f.is_file()
            and f.name
            not in (
                "SHA256SUMS",
                "exit.json",
                ".campaign.lock",
                "supervisor.log",
            )
        )
        (folder / "SHA256SUMS").write_text(
            "".join(f"{digest(p)}  {p.relative_to(folder)}\n" for p in files), encoding="utf8"
        )
        save(folder / "exit.json", {"state": "complete", "utc": clock_text(), "results": 60})
    except BaseException as error:
        for _, _, child in workers:
            if child.poll() is None:
                child.terminate()
        for _, _, child in workers:
            child.wait(timeout=30)
        save(folder / "exit.json", {"state": "failed", "utc": clock_text(), "detail": str(error)})
        raise
    finally:
        lock.close()


def read_memavailable() -> int:
    return (
        int(
            next(
                line.split()[1]
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
        )
        * 1024
    )


def linux_rss(pid: int) -> int:
    status = Path(f"/proc/{pid}/status")
    try:
        return next(
            (
                int(line.split()[1]) * 1024
                for line in status.read_text().splitlines()
                if line.startswith("VmRSS:")
            ),
            0,
        )
    except FileNotFoundError:
        return 0


def main() -> None:
    """Validate frozen inputs and dispatch the requested phase."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "pilot", "worker", "dispatch", "verify"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--exclude", default="")
    parser.add_argument("--omit-late-fork", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = args.data.resolve()
    folder = args.out.resolve()
    if args.mode != "worker":
        inputs = manifest(root)
    if args.mode == "verify":
        print(json.dumps(inputs))
        return
    if args.mode == "dispatch":
        dispatch(root, folder, set(args.exclude.split(",")) - {""}, args.omit_late_fork)
        return
    if args.mode in ("smoke", "pilot"):
        case = args.case or ("F01_50" if args.mode == "smoke" else "F03_200")
        fraction = 95 if args.mode == "pilot" else 20
        seed = SEEDS[0] if args.mode == "smoke" else 51199
        result = run_case(
            root, folder, case, seed, fraction, quick=args.mode == "smoke", omit_late_fork=False
        )
        # Keep quality scores in result.json. Expose only engineering fields during pilot gating.
        allowed = (
            "case",
            "seed",
            "fraction",
            "prefix_s",
            "serialize_s",
            "prepare_pool_s",
            "labels_s",
            "post_labels_s",
            "roots",
            "sample_count",
            "root_budget_s",
            "fork_budget_s",
            "independent_exact",
            "total_s",
            "rss_peak_bytes",
        )
        timing = {key: result[key] for key in allowed}
        save(folder / "TIMING.json", timing)
        print(json.dumps(timing), flush=True)
        return
    if args.case is None:
        parser.error("worker requires --case")
    for seed, fraction in zip(SEEDS, checkpoints(args.case), strict=True):
        dest = folder / args.case / f"{seed}-{fraction}"
        if (dest / "result.json").exists():
            existing = read(dest / "result.json")
            if (existing["case"], existing["seed"], existing["fraction"], existing["quick"]) != (
                args.case,
                seed,
                fraction,
                False,
            ):
                raise RuntimeError("Existing result has a different identity")
            continue
        run_case(
            root, dest, args.case, seed, fraction, quick=False, omit_late_fork=args.omit_late_fork
        )
        print(f"complete {args.case} {seed} {fraction} {clock_text()}", flush=True)


if __name__ == "__main__":
    main()
