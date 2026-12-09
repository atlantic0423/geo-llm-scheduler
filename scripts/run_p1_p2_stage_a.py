"""Run the local, public-only P1/P2 Stage A matched diagnostics."""

from __future__ import annotations

import argparse
import json
import random
import runpy
import statistics
from collections.abc import Callable, Sequence
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter, perf_counter_ns
from typing import Any

import numpy as np
import psutil  # type: ignore[import-untyped]
import torch

from geo_llm_scheduler.domain.models import Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.curve_union import Frame, Point, SkeletonCurve, local_front
from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.ms_policy import (
    KINDS,
    MACRO,
    RATIOS,
    WIDTH,
    CPUScorer,
    MSProposer,
)
from geo_llm_scheduler.neural_timing.pools import MS
from geo_llm_scheduler.neural_timing.space_policy import SpatialProposal
from geo_llm_scheduler.neural_timing.spatial_lns import LATE_KINDS, LateOperators, ParentCertificate
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain, apply_moves
from geo_llm_scheduler.neural_timing.spatial_search import ActorCheckpoint, search_spatial
from geo_llm_scheduler.scheduling.ssgs import decode

SEED = 31002
NORMAL_DRAWS = 192
FOLLOW = 128
MAX_PREFIX = 1024
START_PREFIX = 384
TARGET_STAGNANT = 64
PUBLIC = (
    "F04_50",
    "F04_100",
    "F04_200",
    "F08_50",
    "F08_100",
    "F08_200",
    "F03_50",
    "F06_200",
    "F01_200",
    "F05_100",
)
ROOT = Path(__file__).resolve().parents[3] / "outputs"


def _hash(value: object) -> str:
    return sha256(
        json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode()
    ).hexdigest()


def _write(path: Path, value: object) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _zero() -> CPUScorer:
    from geo_llm_scheduler.neural_timing.ms_policy import FEATURES

    return CPUScorer(((np.zeros((WIDTH, FEATURES)), np.zeros(WIDTH)),))


def _frame(result: dict[str, Any]) -> Frame:
    raw = result["initial_frame"]
    low = tuple(raw["low"])
    span = tuple(max(s, 0.01 * max(1.0, abs(x))) for x, s in zip(low, raw["span"], strict=True))
    return Frame((low[0], low[1]), (span[0], span[1]), tuple(raw["reference"]))


def _front(rows: Sequence[dict[str, Any]]) -> tuple[Point, ...]:
    return local_front([(r["flow"], r["bill"]) for r in rows])


def _hv(frame: Frame, front: Sequence[Point]) -> float:
    rx, low = frame.reference
    value = 0.0
    for x, y in (frame.project(point) for point in front):
        if x < rx and y < low:
            value += (rx - x) * (low - y)
            low = y
    return value


def _bill(front: Sequence[Point], cap: float) -> float | None:
    return min((b for f, b in front if f <= cap), default=None)


def _audit_archive(problem: ProblemInstance, rows: Sequence[dict[str, Any]]) -> int:
    checks = 0
    for row in rows:
        order = tuple(row.get("os", range(len(problem.jobs))))
        if "os" not in row:
            order = tuple(j for j in range(len(problem.jobs)) for _ in range(2))
        genotype = Genotype(tuple(row["ms"]), order)
        schedule = Schedule(tuple(row["starts"]))
        exact = evaluate(problem, genotype, schedule)
        assert exact.feasible and exact.objectives == (row["flow"], row["bill"])
        assert exact.tou == row["tou"] and exact.demand == tuple(row["demand"])
        if row["origin"].startswith("os_ssgs:"):
            assert decode(problem, genotype).starts == schedule.starts
        checks += 1
    return checks


class _Actor(MSProposer):
    def __init__(self, certs: dict[MS, ParentCertificate]) -> None:
        super().__init__(_zero(), "actor", horizon=768, collect=False)
        self.certs = certs
        self.stop: tuple[int, str, int] | None = None
        self.record: list[SpatialProposal] | None = None
        self.latest_proposal: SpatialProposal | None = None
        self.probe: dict[str, Any] = {}

    def __call__(
        self,
        domain: SpatialDomain,
        members: Sequence[SkeletonCurve],
        draws: int,
        rng: random.Random,
        macro_rng: random.Random,
    ) -> SpatialProposal:
        before_count = self.total_macro
        proposal = super().__call__(domain, members, draws, rng, macro_rng)
        if self.stop is not None and self.stop[0] == draws:
            _, kind, future = self.stop
            parent = proposal.parent
            local = random.Random(derive(future, kind, "head"))
            context = self._context(domain, parent.ms)
            indices, legal, _ = self.geometry
            peers = (indices[2], indices[3]) if 2 in legal else ()
            late = LateOperators(LATE_KINDS, self.certs, local)
            start = perf_counter_ns()
            if kind == "control":
                old = tuple(k for k in range(MACRO, len(KINDS)) if context.sources(k))
                if old:
                    k = local.choice(old)
                    src = self.regions[local.choice(context.sources(k))]
                    dst = self.regions[local.choice(context.receivers(k, src))]
                    moves = self._macro(
                        domain, parent.ms, context, k, src, dst, local.choice(RATIOS), local
                    )
                    mutation = apply_moves(
                        domain.problem,
                        parent.ms,
                        KINDS[k],
                        {j: p for j, p in moves.items() if p != parent.ms[2 * j : 2 * j + 2]},
                    )
                    proposal = SpatialProposal(
                        parent, "macro", mutation, () if mutation else (KINDS[k],), dst
                    )
                else:
                    mutation, empty = domain.propose(parent.ms, local)
                    proposal = SpatialProposal(parent, "micro", mutation, empty)
            else:
                proposal = late.propose(kind, domain, members, parent, peers)
            ms = (perf_counter_ns() - start) / 1e6
            # Record the forced action's actual family, then align future randomness.
            self.recent[-1] = proposal.family == "macro"
            self.total_macro = before_count + int(proposal.family == "macro")
            rng.seed(derive(future, "main"))
            macro_rng.seed(derive(future, "macro"))
            self.probe = dict(
                construct_ms=ms,
                operator=proposal.mutation.operator if proposal.mutation else None,
                parent=_hash(parent.ms),
                family=proposal.family,
                counters=dict(late.counts),
                child=_hash(proposal.mutation.ms) if proposal.mutation else None,
            )
        self.latest_proposal = proposal
        if self.record is not None:
            self.record.append(proposal)
        return proposal


def _run(
    p: ProblemInstance,
    actor: _Actor,
    draws: int,
    *,
    single_os: bool = False,
    os_library: bool = True,
    fixed: Sequence[SpatialProposal] | None = None,
    checked: tuple[int, Callable[[ActorCheckpoint], None]] | None = None,
    observe: Callable[[dict[str, Any], list[Point]], None] | None = None,
) -> tuple[dict[str, Any], float]:
    start = perf_counter()
    proposer = actor if fixed is None else lambda _d, _m, n, _r, _mr: fixed[n]

    def obs(row: dict[str, Any], front: list[Point]) -> None:
        actor.observe(row, front)
        if observe is not None:
            observe(row, front)

    result = search_spatial(
        p,
        SEED,
        3600.0,
        est_only=True,
        optimize_est=True,
        single_os=single_os,
        os_library=os_library,
        protect_macro_parent_slots=True,
        compact_seen=True,
        retain_proposal_trace=False,
        defer_archive_diagnostics=True,
        spatial_proposer=proposer,
        on_proposal=obs,
        max_proposals=draws,
        certified_by_ms=actor.certs,
        actor_checkpoint=checked,
    )
    return result, perf_counter() - start


def _audit_ms(problem: ProblemInstance, engine: BatchEngine, ms: MS) -> dict[str, Any]:
    group = engine.build_witnesses(ms, single_os=True, work_metrics=True)
    frontier = group.payload["frontier"]
    if not frontier:
        return dict(est=None, second=None, os=None, checks=0)
    for row in (*frontier, *group.payload["os_ssgs"]):
        os = row["origin"] == "all_prefill_then_decode"
        order = tuple(o // 2 for o in row["order"]) if os else group.genotype.os
        g = Genotype(ms, order)
        starts = tuple(row["starts"])
        ref = evaluate(problem, g, Schedule(starts))
        assert ref.feasible and ref.objectives == (row["flow"], row["bill"])
        assert ref.tou == row["tou"] and ref.demand == tuple(row["demand"])
        assert ref.windows == tuple(map(tuple, row["windows"]))
        if os:
            assert decode(problem, g).starts == starts
    est = frontier[0]
    second = frontier[1] if len(frontier) > 1 else None
    os_rows = group.payload["os_ssgs"]
    return dict(
        est=(est["flow"], est["bill"]),
        second=(second["flow"], second["bill"]) if second else None,
        os=(os_rows[0]["flow"], os_rows[0]["bill"]) if os_rows else None,
        checks=len(frontier) + len(os_rows),
    )


def _to_metrics(
    result: dict[str, Any], seconds: float, frame: Frame, cap: float, problem: ProblemInstance
) -> dict[str, Any]:
    front = _front(result["archive"])
    return dict(
        seconds=seconds,
        counts=result["counts"],
        front=front,
        library_sha=_hash(result["library"]),
        hv=_hv(frame, front),
        cap_bill=_bill(front, cap),
        exact_audit=_audit_archive(problem, result["archive"]),
        initialization_sha=_hash(result["initialization"]),
        seed_os_elapsed_s=result.get("seed_os_elapsed_s"),
    )


def _p1(problem: ProblemInstance) -> tuple[dict[str, Any], Frame, float]:
    collector = _Actor({})
    collector.record = []
    base, base_time = _run(problem, collector, NORMAL_DRAWS)
    frame = _frame(base)
    cap = 1.05 * frame.low[0]
    hist = [x["ms"] for x in base["initialization"]]
    todo = dict.fromkeys((*hist, *(p.mutation.ms for p in collector.record if p.mutation)))
    engine = BatchEngine(problem)
    rows = [_audit_ms(problem, engine, ms) for ms in todo]
    a, ta = _run(problem, _Actor({}), NORMAL_DRAWS, single_os=True, os_library=False)
    b, tb = _run(problem, _Actor({}), NORMAL_DRAWS, single_os=True)
    fa, fa_time = _run(
        problem,
        _Actor({}),
        len(collector.record),
        single_os=True,
        os_library=False,
        fixed=collector.record,
    )
    fb, fb_time = _run(
        problem, _Actor({}), len(collector.record), single_os=True, fixed=collector.record
    )
    assert fa["archive"] == fb["archive"]
    assert all(r["initialization"] == base["initialization"] for r in (a, b, fa, fb))
    metrics = {
        k: _to_metrics(data, elapsed, frame, cap, problem)
        for k, (data, elapsed) in (
            ("a0", (base, base_time)),
            ("archive_only", (a, ta)),
            ("library", (b, tb)),
            ("fixed_archive", (fa, fa_time)),
            ("fixed_library", (fb, fb_time)),
        )
    }
    return (
        dict(
            shared_cap=cap,
            reporting_frame=asdict(frame),
            arms=metrics,
            fixed_archive_matches=True,
            fixed_library_differs=fa["library"] != fb["library"],
            est2=sum(r["second"] is not None for r in rows),
            est2_tight_improvements=sum(
                r["second"] is not None and r["second"][0] <= cap and r["second"][1] < r["est"][1]
                for r in rows
            ),
            est2_max_bill_saving=max(
                (r["est"][1] - r["second"][1] for r in rows if r["second"]), default=0.0
            ),
            same_ms=rows,
            n_ms=len(rows),
            hv_delta=metrics["library"]["hv"] - metrics["archive_only"]["hv"],
            throughput_ratio=(b["counts"]["distinct_ms_evaluated"] / tb)
            / (base["counts"]["distinct_ms_evaluated"] / base_time),
            ms_per_draw_extra=(tb - base_time) * 1000.0 / NORMAL_DRAWS,
            fixed_ms_per_draw_extra=(fa_time - base_time) * 1000.0 / NORMAL_DRAWS,
        ),
        frame,
        cap,
    )


def _p2(problem: ProblemInstance, case: str, frame: Frame) -> dict[str, Any]:
    attempts = 0
    target: int | None = None
    last = -1
    seeker = _Actor({})

    def find(row: dict[str, Any], _front: list[Point]) -> None:
        nonlocal attempts, target, last
        attempts += 1
        last = row.get("stagnant_ms", last)
        if attempts >= START_PREFIX and last >= TARGET_STAGNANT and target is None:
            target = attempts

    _run(problem, seeker, MAX_PREFIX, observe=find)
    prefix = MAX_PREFIX - 1 if target is None else target
    future = derive(SEED, case, prefix, "future")
    branches: dict[str, Any] = {}
    for kind in ("control", *LATE_KINDS):
        actor = _Actor({})
        actor.stop = (prefix, kind, future)
        state: dict[str, Any] = {}
        head: dict[str, Any] = {}

        def capture(view: ActorCheckpoint) -> None:
            state.update(
                archive_sha=_hash([asdict(x) for x in view.archive]),
                members_sha=_hash([{"point_origin": (), **asdict(x)} for x in view.members]),
                seen_count=view.seen_count,
                total_macro=actor.total_macro,
                recent=list(actor.recent),
                stagnant_ms=view.stagnant_ms,
            )

        def observe(row: dict[str, Any], _front: list[Point]) -> None:
            if not head and actor.probe:
                head.update(row)

        result, seconds = _run(
            problem, actor, prefix + 1 + FOLLOW, checked=(prefix, capture), observe=observe
        )
        assert result["counts"]["proposal_draws"] == prefix + 1 + FOLLOW
        branch: dict[str, Any] = dict(
            prefix=state,
            head=head,
            probe=actor.probe,
            final_front=_front(result["archive"]),
            seconds=seconds,
            audit=_audit_archive(problem, result["archive"]),
        )
        branch["hv"] = _hv(frame, branch["final_front"])
        if kind != "control":
            assert state == branches["control"]["prefix"]
            assert actor.probe["parent"] == branches["control"]["probe"]["parent"]
        branches[kind] = branch
        print(f"{case} {kind} complete", flush=True)
    return dict(target=prefix, hit_stagnation=target is not None, branches=branches)


def _historical(out: Path) -> dict[str, Any]:
    dev = ROOT / "stress_bench_v2_dev_20261129" / "dev_30"
    launch = ROOT / "neural_timing_dev30_completion_20261202"
    old = ROOT / "neural_timing_priority1_formal_20261202"
    original = ROOT / "neural_timing_spatial_stage2_server_20261201" / "recovered"
    fields = runpy.run_path(str(launch / "deploy" / "bounded_json.py"))["fields"]
    source = original / "F08_200" / "default" / "result.json.gz"
    archive = fields(source, {"archive"})["archive"]
    winner = min(archive, key=lambda r: (r["bill"], r["flow"]))
    del archive
    problem = load_instance(dev / "F08_200.json")
    positive = _audit_ms(problem, BatchEngine(problem), tuple(winner["ms"]))
    assert (
        positive["os"] and positive["os"][0] == 302360.0 and round(positive["os"][1], 5) == 14.23910
    )
    historical = json.loads((launch / "DEV30_RESULTS.json").read_bytes())["cases"]
    probes = []
    for case, item in historical.items():
        diag = item.get("diagnostic")
        if not diag:
            continue
        batch = old if item["batch"] == old.name else launch
        source = batch / "recovered" / case / "v2" / "result.json.gz"
        if not source.exists():
            raise FileNotFoundError(source)
        archive = fields(source, {"archive"})["archive"]
        first = min(archive, key=lambda r: (r["flow"], r["bill"]))
        best = min(archive, key=lambda r: (r["bill"], r["flow"]))
        cap = diag["cap"]
        selected = min(
            (r for r in archive if cap is None or r["flow"] <= cap + 1e-9),
            key=lambda r: (r["bill"], r["flow"]),
            default=first,
        )
        skeletons = dict.fromkeys(tuple(r["ms"]) for r in (selected, first, best))
        assert len(skeletons) == diag["fixed_fast_ms_pool"]
        p = load_instance(dev / (case + ".json"))
        engine = BatchEngine(p)
        probes.append(
            dict(
                case=case,
                cap=cap,
                historical_bill=selected["bill"],
                rows=[_audit_ms(p, engine, ms) for ms in skeletons],
            )
        )
    assert sum(len(row["rows"]) for row in probes) == 50
    result = dict(positive=positive, probes=probes)
    _write(out / "historical.json", result)
    return result


def _summary(data: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for kind in LATE_KINDS:
        groups = []
        for case, record in data.items():
            block = record["p2"]
            if not block["hit_stagnation"]:
                continue
            b = block["branches"]
            attempt = b[kind]["head"]
            groups.append((case, b[kind]["hv"] - b["control"]["hv"], b[kind]["probe"], attempt))
        if not groups:
            result[kind] = dict(verdict="ELIMINATE", reason="no qualifying stagnation checkpoints")
            continue
        effect = [g[1] for g in groups]
        without = sorted(effect)[:-1]
        durations = [g[2]["construct_ms"] for g in groups]
        reliable = sum(bool(g[3].get("front_changed")) for g in groups)
        n = len(groups)
        valid = sum(g[3]["outcome"] != "empty" for g in groups) / n
        p95 = float(np.percentile(durations, 95))
        mean = statistics.mean(effect)
        median = statistics.median(durations)
        dropped = statistics.mean(without) if without else None
        passed = (
            mean > 0.0
            and dropped is not None
            and dropped >= 0.0
            and reliable >= 2
            and median <= 0.5
            and p95 <= 2.0
            and valid >= 0.5
        )
        result[kind] = dict(
            n=n,
            mean_delta_hv_128=mean,
            without_best=dropped,
            median_ms=median,
            p95_ms=p95,
            front_changes=reliable,
            changed_rate=valid,
            duplicate_rate=sum(g[3]["outcome"] == "duplicate" for g in groups) / n,
            fallback_no_cert_rate=sum(
                bool(g[2]["counters"].get("fallback_no_cert")) for g in groups
            )
            / n,
            retained_rate=sum(g[3]["outcome"] == "retained" for g in groups) / n,
            archive_insert_rate=sum(g[3].get("archive_insertions", 0) > 0 for g in groups) / n,
            verdict="PASS" if passed else "ELIMINATE",
        )
    return result


def main() -> None:
    """Execute frozen draws using only allowlisted public Dev and historical Dev archives."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case", choices=PUBLIC, action="append")
    p.add_argument("--cpu", type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    process = psutil.Process()
    if args.cpu is not None:
        process.cpu_affinity([args.cpu])
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    cases: dict[str, Any] = {}
    start = perf_counter()
    for case in args.case or PUBLIC:
        dest = out / f"{case}.json"
        if dest.exists():
            cases[case] = json.loads(dest.read_bytes())
            continue
        path = ROOT / "stress_bench_v2_dev_20261129" / "dev_30" / (case + ".json")
        problem = load_instance(path)
        one, frame, _ = _p1(problem)
        print(f"{case} P1 complete", flush=True)
        two = _p2(problem, case, frame)
        result = dict(p1=one, p2=two, sha256=sha256(path.read_bytes()).hexdigest())
        _write(dest, result)
        cases[case] = result
    hist = (
        _historical(out)
        if not (out / "historical.json").exists()
        else json.loads((out / "historical.json").read_bytes())
    )
    _write(
        out / "STAGE_A_RESULTS.json",
        dict(
            protocol=dict(
                seed=SEED,
                p1_draws=NORMAL_DRAWS,
                continuation=FOLLOW,
                max_prefix=MAX_PREFIX,
                start_prefix=START_PREFIX,
                target_stagnant=TARGET_STAGNANT,
                affinity=process.cpu_affinity(),
            ),
            seconds=perf_counter() - start,
            cases=cases,
            p2_summary=_summary(cases),
            historical=hist,
        ),
    )


if __name__ == "__main__":
    main()
