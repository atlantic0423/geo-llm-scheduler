"""PDCS campaign and standalone deployment preflight."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import partial
from hashlib import file_digest, sha256
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Any

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "HIGHS_THREADS", "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT")
for variable in THREADS:
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.modules["_neural_timing"] = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import scipy
import torch

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import PowerModel
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.curve_union import local_front
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.model import TimingPolicy
from geo_llm_scheduler.neural_timing.run2 import infer
from geo_llm_scheduler.neural_timing.space_policy import StateTrigger
from research.pdcs.oneb import cap_anchor, cert, independent, oneb, row
from research.pdcs.protocol import (
    CAMPAIGN_VERSION,
    canonical,
    checked_plan,
    hv,
    lane_for,
    physical_id,
    run_key,
    shard_plan,
)
from research.pdcs.v2py.pulse import ARMS, LONG_OPPORTUNITIES, DualPulse
from research.pdcs.v2py.shadow_pulse import ShadowPulse, witness_id
from research.pdcs.v2py.spatial_search_iso import search_spatial
from research.pdcs.v2py.tail import neural_terminal, stage_deadlines

DEFAULT_BUDGETS = {50: 600, 100: 1200, 200: 2400}
RATIOS = (1., 1.02, 1.05, 1.10, 1.25, 1.50, 2.)
WEIGHTS = {
    50: "da1c65c6cfb9e30378b71dbb17f265cd947f9f2e5c70c4fe8e57c6861802b3f7",
    100: "681db2d9c94fc50470e5c141ba8f55eff5e18dd79821217373dc884597bfc385",
    200: "db604d6e2b6038c177200378abe582d2b9ccbd6ee7554538ef32131c9db5685c",
}
DEFAULT_REGIMES = ("legacy:1:1:1", "varfreq:0.35:1:0.35")
VERSION = CAMPAIGN_VERSION
SHADOW_VERSIONS = (4, VERSION)


def sha(path: Path) -> str:
    """Hash a file without materializing it in memory."""
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def save(path: Path, value: Any) -> None:
    """Publish only complete JSON files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(canonical(value))
    tmp.replace(path)


def read(path: Path) -> Any:
    """Read a saved, finite JSON document."""
    return json.loads(path.read_bytes())


def source_hashes() -> dict[str, str]:
    """Identify all Python code shipped and actually importable in this package."""
    roots = (ROOT / "src/geo_llm_scheduler", ROOT / "research/pdcs")
    return {
        path.relative_to(ROOT).as_posix(): sha(path)
        for folder in roots for path in sorted(folder.rglob("*.py"))
    }


def physical_frame(problem: Any) -> dict[str, tuple[float, float]]:
    """Compute a candidate-independent reference that bounds feasible objectives."""
    lo = sum(j.prefill.duration + j.decode.duration for j in problem.jobs)
    horizon = min(r.tariffs[-1].end for r in problem.regions)
    hi_flow = sum(horizon - j.release for j in problem.jobs)
    hi_bill = sum(
        m.active_kw * (sum((t.end-t.start)*t.price for t in problem.regions[m.region].tariffs)
                       / 3600. + problem.regions[m.region].demand_rate)
        for m in problem.instances
    )
    return {"ideal": (lo, 0.), "reference": (hi_flow*1.01+1., hi_bill*1.01+1.)}


def prepare(weights: Path, loaded: list[str]) -> Any:
    """Restore the frozen neural policy and track whether it ran in the tail."""
    dev = torch.device("cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = TimingPolicy()
    model.load_state_dict(torch.load(weights, map_location=dev, weights_only=True)["model"])
    model.eval()
    loaded.append(weights.name)
    return lambda engine, group: infer(model, engine, group, dev, 8)


def configure(core: int | None) -> None:
    """Apply one thread per numerical runtime and optional process affinity."""
    if core is not None:
        if not hasattr(os, "sched_setaffinity"):
            raise ValueError("--pin-cores requires Linux CPU affinity")
        os.sched_setaffinity(0, {core})
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


_WARMED = False


def warm_kernel() -> None:
    """Pay one-time CPU library initialization during worker bringup."""
    global _WARMED
    if _WARMED:
        return
    import warnings

    from scipy.optimize import OptimizeWarning, linprog

    from geo_llm_scheduler.domain.models import (
        Job,
        ProblemInstance,
        Profile,
        Region,
        ServingInstance,
        Tariff,
    )
    from research.pdcs.v2py.engine import PythonBatchEngine
    toy = ProblemInstance((Job("toy", 0., Profile(10., .2, 1.), Profile(20., .2, 1.)),),
                           (Region("toy", (Tariff(0., 3600., 1.),), 1.),),
                           (ServingInstance("toy", 0, 20., .5, 1.),))
    engine = PythonBatchEngine(toy)
    group = engine.extract_est_features((0, 0))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = TimingPolicy()
    model.eval()
    infer(model, engine, group, torch.device("cpu"), 8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        linprog([1.], bounds=[(0.,1.)], method="highs-ds", options=dict(threads=1))
    _WARMED = True


def pareto(rows: list[dict]) -> list[dict]:
    """Merge certified schedules without losing distinct equal-objective witnesses."""
    out: list[dict] = []
    best = float("inf")
    seen = set()
    for item in sorted(rows, key=lambda v: (v["flow"], v["bill"], v["ms"], v["starts"])):
        fid = (tuple(item["ms"]), tuple(item["os"]), tuple(item["starts"]))
        if item["bill"] > best or fid in seen:
            continue
        if item["bill"] == best and item["flow"] > out[-1]["flow"]:
            continue
        out.append(item)
        seen.add(fid)
        best = item["bill"]
    return out


def objective_front(rows: list[dict]) -> list[tuple[float, float]]:
    """Project serialized exact witnesses onto their two-objective envelope."""
    return list(local_front([(v["flow"], v["bill"]) for v in rows]))


def verify(problem: Any, result: dict) -> int:
    """Replay exact using serialized witnesses and check every commit clock."""
    budget = result["config"]["budget_s"]
    spatial_cutoff, tail_cutoff = stage_deadlines(budget)
    for event in result["upper_history"]:
        assert 0 <= event["elapsed_s"] < tail_cutoff
    count = 0
    pulses = result["pulses"]
    arm = result["config"]["arm"]
    version = result["config"].get("version")
    split = version in SHADOW_VERSIONS and arm != "base"
    if split:
        cached_prices = version == VERSION
        known_duals: set[tuple[str, float]] = set()
        pricing = arm == "pdcs_full"
        lp, aligned = Archive(), Archive()
        assert "shadow" in result
        history = result["upper_history"]
        times = [event["elapsed_s"] for event in history]
        assert times == sorted(times)
        physical, initial = result["physical_frame"], result["initial_frame"]
        span = tuple(b-a for a,b in zip(physical["ideal"], physical["reference"], strict=True))

        def raw_at(tick: float) -> list[tuple[float, float]]:
            i = bisect_right(times, tick)
            points = history[i-1]["front"] if i else result["initial_front"]
            return [tuple(point) for point in points]

        def measure(points: list[tuple[float, float]]) -> dict[str, float]:
            front = local_front(points+[c.evaluation.objectives for c in lp.members+aligned.members])
            return dict(hv_physical=hv(front, physical["ideal"], span, (1.,1.)),
                        hv_initial=hv(front, initial["low"], initial["span"], initial["reference"]),
                        min_bill=min(y for _,y in front), front_size=len(front))

        previous = None
    if budget in LONG_OPPORTUNITIES:
        expected = LONG_OPPORTUNITIES[budget] if result["config"]["arm"] != "base" else 0
        assert len(pulses) == expected, "Incomplete fixed pulse schedule"
    for i, pulse in enumerate(pulses, 1):
        assert pulse["pulse_index"] == i
        for name in ("physical", "initial"):
            hv_before, hv_after = (pulse[f"hv_{name}_{part}"] for part in ("before", "after"))
            delta = sum(pulse[f"delta_hv_from_{kind}_{name}"] for kind in ("pulse_lp","blocks"))
            assert abs(hv_after-hv_before-delta) < 1e-10
        assert pulse["pulse_total_s"] >= pulse["lp_seconds"]
        if pulse["scheduled_s"] is not None:
            assert 0 <= pulse["scheduled_s"] <= pulse["elapsed_s"] < spatial_cutoff
        if split:
            before = pulse["elapsed_s"]
            raw_before = raw_at(before)
            first = measure(raw_before)
            assert (pulse["lp_archive_size_before"], pulse["aligned_archive_size_before"]) == (
                len(lp.members), len(aligned.members)
            )
            assert pulse["raw_archive_size_before"] == pulse["raw_archive_size_after_lp"]
            assert pulse["raw_archive_ms_before"] == pulse["raw_archive_ms_after_lp"]
            available_lp = {witness_id(c) for c in lp.members}
            available_duals = {(e["root_id"], e["cap"]) for e in pulse["roots"] if e.get("dual")}
            attempted = pulse["parent_attempts"]
            assert len(attempted) <= 4 and len(pulse["blocks"]) <= 4 and len(pulse["roots"]) <= 3
            assert pulse["fallback_count"] == max(0, len(attempted)-1)
            if cached_prices:
                assert all(e["outcome"] == "certified" and e["solves"] == 1
                           for e in pulse["roots"] if e.get("dual"))
            for attempt in attempted:
                key = (attempt["parent_id"], attempt["cap"])
                source = "current" if key in available_duals else (
                    "cached" if key in known_duals else "none"
                )
                if cached_prices:
                    assert attempt["dual_source"] == source
                assert attempt["price_available"] == (source != "none")
                assert attempt["priced"] == (pricing and attempt["price_available"])
            if cached_prices:
                known_duals |= available_duals
            if pulse["parent_corner"] is not None:
                assert pulse["parent_corner"] == attempted[-1]["corner"] and attempted[-1]["generated"]
                assert all(x["generated"] == 0 for x in attempted[:-1])
            if arm == "early_lp_only":
                assert not (attempted or pulse["routes"] or pulse["blocks"])
            latest = before
            for root in pulse["roots"]:
                if root["anchor_archive"] == "lp":
                    assert root["root_id"] in available_lp
                if root["admitted"]:
                    assert root["archive_target"] == "lp"
                    assert root["root_id"] == physical_id(root["anchor"]["ms"], root["anchor"]["starts"])
                    assert latest <= root["committed_s"] < spatial_cutoff
                    latest = root["committed_s"]
                    assert lp.consider(cert(problem, root["primal"]))
            assert len(lp.members) == pulse["lp_archive_size_after_lp"] == pulse["lp_archive_size_after"]
            assert pulse["aligned_archive_size_before"] == pulse["aligned_archive_size_after_lp"]
            middle = measure(raw_before)
        for block in pulse["blocks"]:
            for key in ("committed_s", "aligned_s"):
                if block.get(key) is not None:
                    assert 0 <= block[key] < spatial_cutoff
            if (saved := block.get("aligned_witness")) is not None:
                candidate = cert(problem, saved)
                e = candidate.evaluation
                if split and block["aligned_admitted"]:
                    assert block["aligned_archive_target"] == "aligned"
                    assert latest <= block["aligned_s"] < spatial_cutoff
                    assert block["aligned_id"] == witness_id(candidate)
                    latest = block["aligned_s"]
                    assert aligned.consider(candidate)
                assert e.feasible and (e.flow,e.bill,e.tou,e.demand) == (
                    saved["flow"],saved["bill"],saved["tou"],tuple(saved["demand"])
                )
                count += 1
        for root in pulse["roots"]:
            if root.get("admitted"):
                assert 0 <= root["committed_s"] < spatial_cutoff
                independent(problem, root["anchor"], root["cap"], root["primal"], root["certificate"])
                count += 1
        if split:
            assert len(aligned.members) == pulse["aligned_archive_size_after"]
            assert before <= pulse["finished_s"] and latest <= pulse["finished_s"]
            final = measure(raw_at(pulse["finished_s"]))
            for key in final:
                assert abs(first[key]-pulse[f"{key}_before"]) < 1e-10
                assert abs(final[key]-pulse[f"{key}_after"]) < 1e-10
            for frame in ("physical", "initial"):
                key = f"hv_{frame}"
                assert abs(middle[key]-first[key]-pulse[f"delta_hv_from_pulse_lp_{frame}"]) < 1e-10
                inter = pulse[f"inter_pulse_delta_hv_{frame}"]
                if previous is None:
                    assert inter is None
                else:
                    assert abs(first[key]-previous[key]-inter) < 1e-10
            previous = final
        assert 0 <= pulse["elapsed_s"] < spatial_cutoff
        if pulse["lp_seconds"]:
            assert pulse["elapsed_s"]+pulse["lp_seconds"] < spatial_cutoff
    assert sum(p["lp_seconds"] for p in result["pulses"]) < .01*budget
    active_sets = [result["pre_lp"], result["archive"]]
    if split:
        shadow = result["shadow"]
        raw = shadow["raw_pre_lp"]
        lp_rows, aligned_rows = [row(x) for x in lp.members], [row(x) for x in aligned.members]
        assert canonical(shadow["lp_archive"]) == canonical(lp_rows)
        assert canonical(shadow["aligned_archive"]) == canonical(aligned_rows)
        assert canonical(result["pre_lp"]) == canonical(pareto(raw + lp_rows + aligned_rows))
        assert canonical(shadow["raw_after_t1"]) == canonical(objective_front(raw))
        assert canonical(shadow["raw_before_t1"]) == canonical(raw_at(spatial_cutoff))
        assert canonical(shadow["joint_after_t1"]) == canonical(objective_front(result["pre_lp"]))
        assert canonical(shadow["joint_before_t1"]) == canonical(local_front(
            list(map(tuple, shadow["raw_before_t1"])) + objective_front(lp_rows + aligned_rows)
        ))
        assert shadow["raw_pre_lp_ms"] == len({tuple(x["ms"]) for x in raw})
        assert spatial_cutoff <= shadow["merged_at_s"] == result["lp_started_s"] < budget
        assert canonical(result["archive"]) == canonical(pareto(result["pre_lp"] + [
            slot["cert"] for slot in result["slots"] if slot["cert"]
        ]))
        active_sets.append(raw)
    for points in active_sets:
        for v in points:
            c = cert(problem, v)
            e = c.evaluation
            assert e.feasible and (e.flow, e.bill, e.tou) == (v["flow"], v["bill"], v["tou"])
            assert tuple(v["demand"]) == e.demand
            count += 1
    slots = result["slots"]
    assert [s["label"] for s in slots] == [f"{r:.2f}" for r in RATIOS]+["max"]
    for s in slots:
        if s["cert"] is not None:
            assert 0 <= s["elapsed_s"] < budget
            assert independent(problem, s["anchor"], s["cap"], s["cert"], s["note"]) is not False
            count += 1
    return count


def run(config: dict, data: Path, output: Path, core: int | None = None) -> dict:
    """Run one official arm and publish a verified, resumable result."""
    configure(core)
    warm_kernel()
    model = config["power"]
    size = int(config["case"].rsplit("_", 1)[1])
    instance = data / "dev_30" / (config["case"]+".json")
    weights = data / "assets" / f"best_{size}.pt"
    if sha(instance) != config["instance_sha256"] or sha(weights) != config["weights_sha256"]:
        raise ValueError("Instance or frozen weight SHA256 differs from the manifest")
    previous = None
    if output.exists():
        try:
            previous = read(output)
            payload = previous["result"]
            if (previous["sha256"] == sha256(canonical(payload)).hexdigest()
                    and payload["config"] == config and payload["verification"]["errors"] == 0):
                problem = replace(load_instance(instance), power_model=PowerModel(*model))
                verify(problem, payload)
                return dict(path=str(output), state="verified_skip", **payload["verification"])
        except (AssertionError, AttributeError, ValueError, KeyError, TypeError):
            previous = None
    progress_path = output.parent.parent / "progress" / output.name
    started = perf_counter()

    def progress(update: dict) -> None:
        if config["budget_s"] >= 600:
            save(progress_path, dict(update, pid=os.getpid(), cpu=core))

    progress(dict(state="running", stage="initialization", elapsed_s=0., counts={}))
    problem = replace(load_instance(instance), power_model=PowerModel(*model))
    frame = physical_frame(problem)
    budget = config["budget_s"]
    spatial_cutoff, tail_cutoff = stage_deadlines(budget)
    loaded: list[str] = []
    expander = prepare(weights, loaded)
    arm, seed = config["arm"], config["seed"]
    from random import Random
    pulse: DualPulse | None = None
    if arm != "base":
        rng = Random(derive(seed, "pdcs-block"))
        if config["version"] in SHADOW_VERSIONS:
            pulse = ShadowPulse(arm, budget, rng, physical_frame=frame,
                                reuse_duals=config["version"] == VERSION)
        else:
            pulse = DualPulse(arm, budget, rng, physical_frame=frame)
    terminal = partial(neural_terminal, prepare=lambda: expander,
                       t1_budget_share=.5, pass1_budget_share=1., handoff_guard=True)
    result = search_spatial(
        problem, seed, tail_cutoff, started_at=started, est_only=True,
        optimize_est=True, terminal_polish=True, terminal_pass=terminal,
        macro_selector=StateTrigger(), protect_macro_parent_slots=True,
        retain_proposal_trace=False, compact_seen=True, committed_terminal_prefix=True,
        spatial_fraction=spatial_cutoff/tail_cutoff, pulse=pulse,
        on_progress=progress if budget >= 600 else None,
    )
    raw_pre_lp = result["archive"]
    if not raw_pre_lp or not result["initialization"]:
        raise RuntimeError("No committed initialization and archive under deadline")
    for v in raw_pre_lp:
        v.setdefault("os", [i//2 for i in range(problem.operation_count)])
    terminal_ledger = result["terminal"]
    pre_lp = raw_pre_lp
    shadow = None
    if isinstance(pulse, ShadowPulse):
        lp_rows = [row(c) for c in pulse.lp_archive.members]
        aligned_rows = [row(c) for c in pulse.aligned_archive.members]
        before = terminal_ledger["before"]["archive"] if terminal_ledger is not None else raw_pre_lp
        raw_front = objective_front(before)
        pre_lp = pareto(raw_pre_lp + lp_rows + aligned_rows)
        shadow = dict(raw_before_t1=raw_front, joint_before_t1=pulse.front(raw_front),
                      raw_after_t1=objective_front(raw_pre_lp), joint_after_t1=objective_front(pre_lp),
                      raw_pre_lp=raw_pre_lp, lp_archive=lp_rows, aligned_archive=aligned_rows,
                      raw_pre_lp_ms=len({tuple(v["ms"]) for v in raw_pre_lp}))
    minimum = min(v["flow"] for v in pre_lp)
    maximum = max(v["flow"] for v in pre_lp)
    labels = [(f"{r:.2f}", r*minimum) for r in RATIOS]+[("max", maximum)]
    slots = []
    replayed = {}
    lp_started = perf_counter()-started
    if shadow is not None:
        shadow["merged_at_s"] = lp_started
    progress(dict(state="running", stage="terminal_lp", elapsed_s=lp_started, counts=result["counts"]))
    for index, (label, cap) in enumerate(labels):
        t = perf_counter()
        remaining = started + budget - t
        receipt = dict(label=label, cap=cap, anchor=None, cert=None, elapsed_s=None,
                       note=dict(outcome="outer_deadline"))
        if remaining > .003:
            # A reserved slice gives later caps a chance even if an earlier one times out.
            hard = min(t+2., t+max(.040, .98*remaining/(8-index)), started+budget)
            anchor = cap_anchor(pre_lp, cap)
            key_id = id(anchor)
            if key_id not in replayed:
                replayed[key_id] = cert(problem, anchor)
            candidate = replayed[key_id]
            witness, note = oneb(problem, candidate, cap, deadline=hard, diagnostics=False)
            point = row(witness) if witness is not None else None
            instant = perf_counter()
            if point is not None and instant >= hard:
                note = dict(note, outcome="commit_deadline")
                point = None
            receipt.update(anchor=anchor, cert=point, note=note,
                           elapsed_s=instant-started if point is not None else None)
        receipt["wall_s"] = perf_counter()-t
        slots.append(receipt)
    t1 = None
    if terminal_ledger:
        t1 = {k: v for k, v in terminal_ledger.items() if k not in ("before", "polish")}
    payload = dict(
        config=config, physical_frame=frame, initial_frame=result["initial_frame"],
        initial_front=result["initial_front"], initial_s=result["initialization_s"],
        initial_sha256=sha256(canonical(result["initialization"])).hexdigest(),
        initialized=len(result["initialization"]), upper_counts=result["counts"],
        upper_history=result["history"], t1_loaded=loaded, terminal=t1,
        spatial_cutoff_s=spatial_cutoff, tail_cutoff_s=tail_cutoff, lp_started_s=lp_started,
        slots=slots, pre_lp=pre_lp, archive=pareto(pre_lp+[s["cert"] for s in slots if s["cert"]]),
        pulses=pulse.ledger if pulse is not None else [], wall_s=perf_counter()-started,
    )
    if shadow is not None:
        payload["shadow"] = shadow
    payload["verification"] = dict(exact=verify(problem, payload), errors=0, late=0)
    save(output, dict(sha256=sha256(canonical(payload)).hexdigest(), result=payload))
    progress(dict(state="complete", stage="verified", elapsed_s=perf_counter()-started,
                  counts=result["counts"]))
    return dict(path=str(output), state="complete", **payload["verification"])


def regimes(items: list[str]) -> dict[str, tuple[float, float, float]]:
    """Parse named model triples for runtime override."""
    values = {}
    for item in items:
        label, *coefficients = item.split(":")
        if not label.isascii() or not label.replace("_", "").isalnum() or label in values:
            raise ValueError(f"Invalid or repeated power regime name {label}")
        triple = tuple(map(float, coefficients))
        if len(triple) != 3 or not all(0 <= v <= 1 for v in triple):
            raise ValueError(f"Invalid power regime {item}")
        values[label] = triple
    return values


def preflight(data: Path, output: Path, fingerprint: str, hashes: dict) -> None:
    """Check isolated data, CPU tools, and execute an on-disk five-second smoke."""
    manifest = data.parent / "DEPLOY_MANIFEST.json"
    source = source_hashes()
    if not manifest.exists():
        raise ValueError("Preflight requires the packaged deployment manifest")
    package = read(manifest)
    if source != package["source"]:
        raise ValueError("Deployment source hash mismatch")
    for key, digest in {**hashes, **package["configuration"]}.items():
        target = (data / key) if key in hashes else (data.parent / key)
        if sha(target) != digest:
            raise ValueError(f"Bundle SHA256 mismatch: {key}")
    if len([n for n in hashes if n.startswith("dev_30/")]) != 30:
        raise ValueError("Preflight requires all 30 public development instances")
    if len([n for n in hashes if n.startswith("contract_28/")]) != 28:
        raise ValueError("Preflight requires all 28 public contract instances")
    import shutil
    memory_kb = None
    proc = Path("/proc/meminfo")
    if proc.exists():
        memory_kb = int(next(line for line in proc.read_text().splitlines()
                             if line.startswith("MemAvailable:")).split()[1])
    if memory_kb is not None and memory_kb < 1_048_576:
        raise RuntimeError("Less than 1 GiB available before preflight")
    if shutil.disk_usage(output.parent).free < 512*1024**2:
        raise RuntimeError("Less than 512 MiB free before preflight")
    versions = dict(python=platform.python_version(), numpy=np.__version__,
                    scipy=scipy.__version__, torch=torch.__version__,
                    highs=highs_version(), torch_cpu_only=not torch.version.cuda,
                    cpu_count=available_cpus(), memory_available_kib=memory_kb,
                    disk_free_bytes=shutil.disk_usage(output.parent).free)
    report = []
    for tag, power in regimes(list(DEFAULT_REGIMES)).items():
        case = "F07_50"
        config = dict(case=case, power=list(power), regime=tag, arm="pdcs_full", seed=52001,
                      budget_s=5., version=VERSION, source_sha256=fingerprint,
                      instance_sha256=hashes[f"dev_30/{case}.json"], weights_sha256=WEIGHTS[50])
        report.append(run(config, data, output / f"preflight_{tag}.json"))
    save(output / "PREFLIGHT.json", dict(versions=versions, results=report,
                                        source_sha256=fingerprint, file_count=len(hashes)))
    print(json.dumps(versions), flush=True)


def resource_check(workers: int) -> None:
    """Preserve shared-node memory headroom, including Linux cgroup limits."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return
    available = int(next(line for line in meminfo.read_text().splitlines()
                         if line.startswith("MemAvailable:")).split()[1])*1024
    limit = Path("/sys/fs/cgroup/memory.max")
    used = Path("/sys/fs/cgroup/memory.current")
    if limit.exists() and used.exists() and (value := limit.read_text().strip()) != "max":
        available = min(available, int(value)-int(used.read_text()))
    if available < (2*1024+workers*768)*1024**2:
        raise RuntimeError("Available Linux memory below 2 GiB reserve plus 768 MiB per worker")


def available_cpus() -> int:
    """Count the CPUs available to this process."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def highs_version() -> str:
    """Read SciPy's linked HiGHS version from an actual LP invocation."""
    import tempfile
    import warnings

    from scipy.optimize import OptimizeWarning, linprog
    with tempfile.TemporaryDirectory(prefix="pdcs-highs-") as tmp:
        path = Path(tmp) / "build.log"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            linprog([1.], bounds=[(0.,1.)], method="highs-ds",
                    options=dict(threads=1, log_file=str(path), log_to_console=False))
        if path.exists():
            return path.read_text().splitlines()[0]
    try:
        from scipy.optimize._highspy import _core
        return ".".join(str(getattr(_core, "HIGHS_VERSION_"+t)) for t in ("MAJOR","MINOR","PATCH"))
    except (AttributeError, ImportError) as exc:
        raise RuntimeError("Cannot identify the linked SciPy HiGHS version") from exc


def tasks_cli() -> None:
    """Expand the requested equal-budget matrix and dispatch largest runs first."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--sizes", nargs="+", type=int, choices=sorted(DEFAULT_BUDGETS))
    selection.add_argument("--cases", nargs="+")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--budget-mode", choices=("120s","default","smoke"), default="default")
    parser.add_argument("--smoke-seconds", type=float, default=15.)
    parser.add_argument("--seeds", nargs="+", type=int, default=[52001])
    parser.add_argument("--power-regimes", nargs="+", default=list(DEFAULT_REGIMES))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pin-cores", nargs="+", type=int)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--write-shard-plan", type=Path)
    parser.add_argument("--shard-workers", nargs="+", type=int)
    parser.add_argument("--shard-plan", type=Path)
    parser.add_argument("--shard")
    args = parser.parse_args()
    args.data, args.output = args.data.resolve(), args.output.resolve()
    if not 1 <= args.workers <= available_cpus():
        parser.error("workers exceeds available resources")
    resource_check(args.workers)
    if args.pin_cores is not None and (
        not hasattr(os, "sched_getaffinity") or len(set(args.pin_cores)) != args.workers
        or len(args.pin_cores) != args.workers
        or not set(args.pin_cores) <= os.sched_getaffinity(0)
    ):
        parser.error("specify one distinct Linux CPU ID per worker from available affinity")
    if not 5 <= args.smoke_seconds <= 30:
        parser.error("smoke duration must be 5 to 30 seconds")
    manifest = read(args.data / "INPUT_SHA256.json")
    if sha256(canonical(WEIGHTS)).hexdigest() != sha256(canonical(
        {int(i): manifest[f"assets/best_{i}.pt"] for i in WEIGHTS})).hexdigest():
        raise ValueError("Frozen T1 weight hashes do not match")
    source = sha256(canonical(source_hashes())).hexdigest()
    if args.preflight:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        preflight(args.data, args.output, source, manifest)
        return
    cases = args.cases or [f"F{i:02}_{size}" for size in args.sizes or DEFAULT_BUDGETS
                           for i in range(1,11)]
    regime_map = regimes(args.power_regimes)
    matrix = []
    for case, arm, seed, tag in dict.fromkeys(product(cases, args.arms, args.seeds, regime_map)):
        entry = f"dev_30/{case}.json"
        if entry not in manifest or not case.isascii() or not case.replace("_", "").isalnum():
            parser.error(f"Not a registered public Dev30 case: {case}")
        size = int(case.rsplit("_",1)[1])
        budget = {"120s":120., "default":float(DEFAULT_BUDGETS[size]),
                  "smoke":args.smoke_seconds}[args.budget_mode]
        config = dict(case=case, arm=arm, seed=seed, regime=tag, power=list(regime_map[tag]),
                      budget_s=budget, version=VERSION, source_sha256=source,
                      instance_sha256=manifest[entry], weights_sha256=WEIGHTS[size])
        path = args.output / "runs" / f"{case}__{tag}__{seed}__{arm}.json"
        matrix.append((config, path))
    matrix.sort(key=lambda x: (-x[0]["budget_s"], -int(x[0]["case"].rsplit("_",1)[1]), x[0]["case"]))
    configs = [config for config, _ in matrix]
    if args.write_shard_plan:
        if args.shard or args.shard_plan or not args.shard_workers:
            parser.error("planning requires --shard-workers and no shard index")
        document = shard_plan(configs, args.shard_workers)
        save(args.write_shard_plan, document)
        print(json.dumps({k: document["plan"][k] for k in ("worker_budget_s","eta_s")}))
        return
    campaign = dict(source_sha256=source, matrix=configs)
    if args.shard or args.shard_plan:
        if not (args.shard and args.shard_plan):
            parser.error("--shard and --shard-plan must be used together")
        document = read(args.shard_plan)
        plan = checked_plan(document)
        try:
            index, total = map(int,args.shard.split("/"))
        except ValueError:
            parser.error("--shard must be INDEX/TOTAL")
        if not 0 <= index < total == len(plan["shards"]):
            parser.error("--shard must match the global plan")
        if args.workers != plan["capacities"][index]:
            parser.error("--workers differs from the signed plan")
        if {run_key(c): c for c in configs} != {run_key(c):c for c in plan["matrix"]}:
            parser.error("runtime matrix differs from the global plan")
        paths = {run_key(c): p for c,p in matrix}
        matrix = [(c,paths[run_key(c)]) for c in plan["shards"][index]]
        campaign.update(matrix=[c for c,_ in matrix], shard_index=index, shards_total=total,
                        shard_plan_sha256=document["sha256"], workers=args.workers,
                        pin_cores=args.pin_cores)
        local_plan = args.output / "SHARD_PLAN.json"
        if local_plan.exists() and read(local_plan) != document:
            parser.error("output already has a different global plan")
        save(local_plan,document)
    if (args.output / "CAMPAIGN.json").exists() and read(args.output/"CAMPAIGN.json") != campaign:
        parser.error("output is occupied by a different campaign matrix or source")
    save(args.output / "CAMPAIGN.json", campaign)
    if args.workers == 1:
        for config, path in matrix:
            print(run(config, args.data, path, args.pin_cores[0] if args.pin_cores else None), flush=True)
    elif args.pin_cores:
        # Each independent single-worker queue retains its exclusively named CPU.
        pools = [ProcessPoolExecutor(max_workers=1) for _ in args.pin_cores]
        try:
            futures = []
            work = [0.]*len(pools)
            for config,path in matrix:
                i = lane_for(work)
                work[i] += config["budget_s"]
                futures.append(pools[i].submit(run,config,args.data,path,args.pin_cores[i]))
            for task in as_completed(futures):
                print(task.result(), flush=True)
        finally:
            for pool in pools:
                pool.shutdown()
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run, config, args.data, path) for config, path in matrix]
            for task in as_completed(futures):
                print(task.result(), flush=True)


if __name__ == "__main__":
    tasks_cli()

