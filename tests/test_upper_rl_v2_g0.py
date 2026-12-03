"""G0 verification of exact, reproducible upper-v2 spatial transitions."""

from __future__ import annotations

import importlib
import random
import struct
import subprocess
from collections.abc import Callable
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch

from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import BatchEngine, NativeWitnesses
from geo_llm_scheduler.neural_timing.curve_union import Frame, SkeletonCurve
from geo_llm_scheduler.neural_timing.pools import random_ms
from geo_llm_scheduler.neural_timing.space_policy import StateTrigger
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial
from geo_llm_scheduler.neural_timing.upper_v2_candidates import (
    CandidateMenu,
    Parent,
    select_parents,
)
from geo_llm_scheduler.neural_timing.upper_v2_features import UtilityFrame
from geo_llm_scheduler.neural_timing.upper_v2_policy import (
    NewPoolZero,
    PreparedHead,
    PurePriorA,
    ResidualRLPolicy,
    UpperV2,
    choose,
)
from geo_llm_scheduler.neural_timing.upper_v2_snapshot import SearchSnapshot, SpatialHooks

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT.parents[1] / "outputs/stress_bench_v2_dev_20261129/contract_28"
SEED = 31002


def _contract(name: str) -> ProblemInstance:
    return load_instance(PUBLIC / f"{name}.json")


@pytest.fixture
def problem() -> ProblemInstance:
    """Repeat small public jobs in-memory to exercise continuation and hash-set growth."""
    p = _contract("K7_1")
    jobs = tuple(replace(p.jobs[j % 2], name=f"job-{j}", release=j * 30.0) for j in range(8))
    return replace(p, jobs=jobs)


def _run(
    problem: ProblemInstance,
    limit: int,
    *,
    compact: bool = True,
    hooks: SpatialHooks | None = None,
    resume: SearchSnapshot | None = None,
    clock: Callable[[], float] = lambda: 0.0,
    budget: float = 100.0,
    on_proposal: Callable[..., None] | None = None,
    on_front: Callable[..., None] | None = None,
) -> dict[str, Any]:
    return search_spatial(
        problem,
        SEED,
        budget,
        capacity=16,
        est_only=True,
        optimize_est=True,
        defer_archive_diagnostics=True,
        protect_macro_parent_slots=True,
        compact_seen=compact,
        retain_proposal_trace=False,
        max_proposals=limit,
        clock=clock,
        upper_hooks=hooks,
        resume=resume,
        on_proposal=on_proposal,
        on_front_change=on_front,
        macro_selector=StateTrigger() if hooks is None or hooks.observe_only else None,
    )


def _core(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return tuple((f.name, _core(getattr(value, f.name))) for f in fields(value))
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    if isinstance(value, float):
        return struct.pack("!d", value)
    if isinstance(value, dict):
        return tuple((k, _core(v)) for k, v in value.items() if k != "evaluation_s")
    if isinstance(value, (tuple, list)):
        return tuple(map(_core, value))
    return value


@pytest.mark.parametrize("compact", [False, True])
def test_hook_off_matches_frozen_code(problem: ProblemInstance, compact: bool) -> None:
    path = "src/geo_llm_scheduler/neural_timing/spatial_search.py"
    frozen = subprocess.check_output(["git", "show", f"a0e4f63:{path}"], cwd=ROOT)
    module = ModuleType("baseline_spatial_search")
    exec(compile(frozen, path, "exec"), module.__dict__)
    kwargs: dict[str, Any] = dict(
        max_proposals=37,
        clock=lambda: 0.0,
        compact_seen=compact,
        est_only=True,
        optimize_est=True,
        defer_archive_diagnostics=True,
        protect_macro_parent_slots=True,
        retain_proposal_trace=False,
        macro_selector=StateTrigger(),
    )
    assert _core(module.search_spatial(problem, SEED, 100.0, **kwargs)) == _core(
        search_spatial(problem, SEED, 100.0, **kwargs)
    )


def _snapshot(result: dict[str, Any]) -> SearchSnapshot:
    value = result["upper_v2_snapshot"]
    assert isinstance(value, SearchSnapshot)
    return value


def _snapshot_equal(left: SearchSnapshot, right: SearchSnapshot) -> None:
    for name in (
        "counts",
        "initial",
        "families",
        "ops",
        "seed_rows",
        "proposal_rows",
        "history",
        "archive_front",
        "members",
        "frame",
        "initial_frame",
        "seen",
        "sink",
        "pending",
        "init_rng",
        "proposal_rng",
        "macro_rng",
        "stopped",
    ):
        assert _core(getattr(left, name)) == _core(getattr(right, name)), name
    assert _core(left.archive.members) == _core(right.archive.members)
    assert left.archive.identity_keys() == right.archive.identity_keys()
    assert (left.archive.attempts, left.archive.insertions, left.archive.peak_size) == (
        right.archive.attempts,
        right.archive.insertions,
        right.archive.peak_size,
    )
    a, b = left.controller, right.controller
    assert a and b and a.initial == b.initial
    assert a.observations.rows == b.observations.rows
    assert a.observations.entry_draw == b.observations.entry_draw
    assert a.observations.work_windows == b.observations.work_windows
    assert a.observations.last_front_change_draw == b.observations.last_front_change_draw
    assert (a.candidate_seed, a.scoring_rng, a.continuation_rng) == (
        b.candidate_seed,
        b.scoring_rng,
        b.continuation_rng,
    )
    if a.latest is not None:
        assert b.latest is not None
        assert _core(a.latest.head) == _core(b.latest.head)
        assert _core(a.latest.all_logp) == _core(b.latest.all_logp)
        assert a.latest.action == b.latest.action


@pytest.mark.parametrize(("start", "compact"), [(0, False), (47, True)])
def test_clone_matches_uninterrupted_256_draws(
    problem: ProblemInstance,
    start: int,
    compact: bool,
) -> None:
    def run(limit: int, saved: SearchSnapshot | None = None) -> tuple[SearchSnapshot, list[Any]]:
        events: list[Any] = []
        s = _snapshot(
            _run(
                problem,
                limit,
                compact=compact,
                resume=saved,
                hooks=SpatialHooks(UpperV2(PurePriorA()), capture=True),
                on_proposal=lambda row, front: events.append(_core((row, front))),
            )
        )
        return s, events

    reference, expected = run(start + 256)
    original, _ = run(start)
    a, b = original.clone(), original.clone()
    left, seen = run(start + 256, a)
    assert len(seen) == 256 and seen == expected[start:]
    _snapshot_equal(reference, left)
    _snapshot_equal(original, b)
    assert original.completed_draws == start
    other, _ = run(start + 1, b)
    assert other.completed_draws == start + 1
    assert left.completed_draws == start + 256
    assert left.archive is not a.archive and left.seen is not a.seen


def test_pending_is_retried_once_from_saved_trace(
    problem: ProblemInstance,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search = importlib.import_module("geo_llm_scheduler.neural_timing.spatial_search")

    def interrupt() -> SearchSnapshot:
        now = 0.0
        calls = 0
        original = BatchEngine.certify_row

        def certify(self: BatchEngine, *args: Any, **kwargs: Any) -> Candidate:
            nonlocal now, calls
            candidate = original(self, *args, **kwargs)
            calls += 1
            if calls == 17:
                now = 101.0
            return candidate

        with monkeypatch.context() as m:
            m.setattr(search.BatchEngine, "certify_row", certify)
            return _snapshot(
                _run(
                    problem,
                    500,
                    clock=lambda: now,
                    hooks=SpatialHooks(UpperV2(NewPoolZero()), capture=True),
                )
            )

    source, control = interrupt(), interrupt()
    assert source.pending is not None
    assert source.proposal_rows[-1]["outcome"] == "unfinished"
    assert source.proposal_rows[-1]["reward_exact_before"] < source.exact
    seen = len(source.seen)
    target = source.completed_draws + 256

    def resume(s: SearchSnapshot) -> SearchSnapshot:
        return _snapshot(
            _run(
                problem,
                target,
                budget=500.0,
                resume=s,
                hooks=SpatialHooks(UpperV2(NewPoolZero()), capture=True),
            )
        )

    left, right = resume(source.clone()), resume(control)
    _snapshot_equal(left, right)
    assert left.completed_draws == target
    assert len(source.seen) == seen and source.pending is not None
    assert left.counts["deadline_stops"] == 1


def _prepare(problem: ProblemInstance, block: int = 0) -> tuple[UpperV2, PreparedHead]:
    control = UpperV2(PurePriorA())
    candidates = CandidateMenu(problem)
    rng = random.Random(10)
    members = tuple(
        SkeletonCurve(
            random_ms(problem, candidates.domain.routes, rng, by_region=True),
            ((100.0 + i, 100.0 - i),),
        )
        for i in range(5)
    )
    members = tuple({c.ms: c for c in members}.values())
    frame = Frame.fit([c.points[0] for c in members])
    control.initialize(problem, SEED, members, 5)
    return control, control.prepare(members, [c.points[0] for c in members], frame, block * 32, 5)


@pytest.mark.parametrize("block", [0, 1, 2, 3])
def test_canonical_menu_and_scorers(problem: ProblemInstance, block: int) -> None:
    permuted = replace(
        problem,
        regions=problem.regions[::-1],
        instances=tuple(replace(m, region=1 - m.region) for m in problem.instances),
    )
    a, h = _prepare(problem, block)
    _, hp = _prepare(permuted, block)
    assert [o.child for o in h.menu] == [o.child for o in hp.menu]
    assert len({o.child for o in h.menu}) == len(h.menu) <= 8
    for option, peer in zip(h.menu, hp.menu, strict=True):
        assert option.parent == peer.parent and option.kind == peer.kind
        assert option.proposal.mutation == peer.proposal.mutation
        if option.proposal.receiver is not None:
            assert peer.proposal.receiver is not None
            assert option.proposal.receiver == 1 - peer.proposal.receiver
        ms = option.child
        assert ms is not None and a.candidates.domain.valid(ms)
        scores = []
        for instance in (problem, permuted):
            engine = BatchEngine(instance)
            g = engine.build_witnesses(ms)
            assert g.fastest is not None
            rows = dict(
                starts=[g.fastest["starts"]],
                commit_orders=[g.fastest["order"]],
                feasible=[True],
                fell_back=[False],
            )
            row = engine.certify_row(g, rows, 0, diagnostics=False)
            independent = evaluate(instance, row.genotype, row.schedule)
            assert independent == row.evaluation and independent.feasible
            scores.append(independent.objectives)
        assert scores[0] == pytest.approx(scores[1], abs=1e-9, rel=1e-9)
    policy = ResidualRLPolicy(SEED)
    for scorer in (PurePriorA(), NewPoolZero(), policy):
        d, dp = choose(h, scorer, random.Random(37)), choose(hp, scorer, random.Random(37))
        assert d.all_logp == pytest.approx(dp.all_logp, abs=1e-12, rel=0)
        assert d.action == dp.action
        assert d.ratio(scorer).item() == 1.0
    zero = choose(h, NewPoolZero(), random.Random(37))
    assert np.exp(zero.all_logp) == pytest.approx(1.0 / len(h.menu), abs=1e-12)
    assert (
        choose(h, policy, random.Random(37)).all_logp
        == choose(h, PurePriorA(), random.Random(37)).all_logp
    )


def test_empty_and_singleton_and_role_collisions() -> None:
    p = _contract("K1_1")
    c = CandidateMenu(p)
    member = SkeletonCurve((0, 0), ((1.0, 1.0),))
    parents, _, _ = select_parents((member,))
    assert parents == (Parent(member, True, True, False, False, False),)
    assert c.build(parents, 0, SEED)[0].child is None
    result = _run(p, 256, hooks=SpatialHooks(UpperV2(PurePriorA()), capture=True))
    s = _snapshot(result)
    assert s.stopped == "no_moves" and s.completed_draws == 1 and s.controller is not None
    decision = s.controller.latest
    assert decision and decision.logp == decision.entropy == 0.0 and not decision.actor_eligible


def test_forced_decision_and_no_hidden_evaluator(
    problem: ProblemInstance,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("menu leaked into the exact transaction")

    for mod, name in (
        ("geo_llm_scheduler.evaluation.exact", "evaluate"),
        ("geo_llm_scheduler.scheduling.ssgs", "decode"),
        ("geo_llm_scheduler.neural_timing.pools", "evaluate"),
        ("geo_llm_scheduler.neural_timing.batch", "evaluate"),
    ):
        monkeypatch.setattr(importlib.import_module(mod), name, forbidden)
    monkeypatch.setattr(BatchEngine, "build_witnesses", forbidden)
    py_random, np_random, torch_random = (
        random.getstate(),
        np.random.get_state(legacy=True),
        torch.get_rng_state(),
    )
    control, head = _prepare(problem)
    model = ResidualRLPolicy(SEED)
    stream, peer = random.Random(30), random.Random(30)
    ordinary, forced = (
        choose(head, model, stream),
        choose(head, model, peer, forced=len(head.menu) - 1),
    )
    assert stream.getstate() == peer.getstate()
    assert forced.all_logp == ordinary.all_logp and forced.logp == ordinary.all_logp[-1]
    with pytest.raises(ValueError, match="Counterfactual"):
        forced.ratio(model)
    assert random.getstate() == py_random and torch.equal(torch.get_rng_state(), torch_random)
    after = np.random.get_state(legacy=True)
    assert isinstance(after, tuple) and isinstance(np_random, tuple)
    assert np.array_equal(after[1], np_random[1]) and after[2:] == np_random[2:]
    assert control.features.cached_parents <= 32


def test_utility_keeps_gains_beyond_the_initial_ideal() -> None:
    frame = UtilityFrame.fit(((100.0, 20.0),))
    initial = frame.scores(((100.0, 20.0),))
    first = frame.scores(((99.0, 19.9),))
    second = frame.scores(((98.0, 19.8),))
    assert all(a < b < c for a, b, c in zip(initial, first, second, strict=True))
    assert frame.scores(()) == pytest.approx((0.0, -1.1, -0.275))
    assert UtilityFrame((0.0, 0.0), (100.0, 100.0)).scores(((110.0, 0.0),))[0] == 0.0
    # The first bin is absent; the two relaxed bins can use the point.
    assert frame.scores(((104.0, 19.8),))[1] == pytest.approx((-1.1 + 1 + 1) / 3)


def test_committed_and_final_archive_independent_exact(problem: ProblemInstance) -> None:
    audited: list[Candidate] = []
    result = _run(
        problem,
        256,
        hooks=SpatialHooks(
            UpperV2(ResidualRLPolicy(SEED)), capture=True, on_certified=audited.extend
        ),
    )
    snapshot = _snapshot(result)
    assert snapshot.completed_draws == 256 and audited and snapshot.archive.members
    for candidate in (*audited, *snapshot.archive.members):
        score = evaluate(
            problem,
            Genotype(candidate.genotype.ms, candidate.genotype.os),
            Schedule(candidate.schedule.starts),
        )
        assert score.feasible and score == candidate.evaluation


def test_physical_singleton_collapses_delegate_and_targeted_collision() -> None:
    problem = _contract("K5_4")
    member = SkeletonCurve((0, 0), ((20.0, 1.0),))
    controller = UpperV2(PurePriorA())
    controller.initialize(problem, SEED, (member,), 1)
    head = controller.prepare((member,), member.points, Frame.fit(member.points), 0, 1)
    assert len(head.menu) == 1
    assert head.menu[0].child == (1, 1) and head.menu[0].kind == 0
    assert head.features is not None and head.features.options.shape == (1, 14)
    model = ResidualRLPolicy(SEED)
    decision = choose(head, model, random.Random(99))
    assert decision.logp == decision.entropy == 0.0
    assert decision.ratio(model).item() == 1.0 and not decision.actor_eligible


def test_counterfactual_uses_frozen_head_from_passive_v2fast_snapshot(
    problem: ProblemInstance,
) -> None:
    source = UpperV2(NewPoolZero())
    passive = _snapshot(
        _run(problem, 32, hooks=SpatialHooks(source, observe_only=True, capture=True))
    )
    prepared = source.prepare(
        passive.members, passive.archive_front, passive.frame, 32, passive.exact
    )
    assert len(prepared.menu) > 1
    branches = []
    for index in (0, len(prepared.menu) - 1):
        action = UpperV2(PurePriorA())
        branch = _snapshot(
            _run(
                problem,
                33,
                resume=passive,
                hooks=SpatialHooks(
                    action,
                    capture=True,
                    forced=index,
                    prepared=prepared,
                    future_seed=4048,
                ),
            )
        )
        assert action.latest is not None and action.latest.forced
        assert action.latest.head.menu == prepared.menu and action.latest.action == index
        assert action.observations.rows[-1].family == prepared.menu[index].proposal.family
        branches.append(branch)
    left, right = (branch.controller for branch in branches)
    assert left and right
    assert left.scoring_rng == right.scoring_rng
    assert left.continuation_rng == right.continuation_rng
    assert left.candidate_seed == right.candidate_seed
    assert passive.completed_draws == 32 and passive.controller is not None
    assert passive.controller.latest is None

    with pytest.raises(ValueError, match="identify the active boundary"):
        source.propose(
            passive.members,
            passive.archive_front,
            passive.frame,
            32,
            passive.exact + 1,
            head=prepared,
        )


def test_resume_rebinds_front_sink(problem: ProblemInstance) -> None:
    parent_events: list[Any] = []
    reference_events: list[Any] = []
    suffix: list[Any] = []

    def collect(items: list[Any]) -> Callable[[dict[str, Any]], None]:
        return lambda row: items.append(_core(row))

    def run(limit: int, items: list[Any], snapshot: SearchSnapshot | None = None) -> SearchSnapshot:
        return _snapshot(
            _run(
                problem,
                limit,
                resume=snapshot,
                on_front=collect(items),
                hooks=SpatialHooks(UpperV2(NewPoolZero()), capture=True),
            )
        )

    parent = run(40, parent_events)
    first_cursor = parent.sink.ordinal
    reference = run(296, reference_events)
    branch = run(296, suffix, parent)
    _snapshot_equal(reference, branch)
    assert parent_events + suffix == reference_events
    assert first_cursor == parent.sink.ordinal == len(parent_events)
    assert branch.sink.ordinal == len(reference_events)


def test_reclaimed_spatial_snapshot_does_not_restart_terminal(problem: ProblemInstance) -> None:
    tail_calls = []

    def tail(p: Any, archive: Any, rng: Any, clock: Any, cutoff: float) -> Any:
        tail_calls.append((rng.getstate(), clock(), cutoff))
        return archive, {"exact": 0}, []

    def run(limit: int, resume: SearchSnapshot | None = None) -> SearchSnapshot:
        return _snapshot(
            search_spatial(
                problem,
                SEED,
                100,
                clock=lambda: 0.0,
                est_only=True,
                optimize_est=True,
                protect_macro_parent_slots=True,
                terminal_pass=tail,
                terminal_polish=True,
                reclaim_tail=True,
                spatial_exact_limit=48,
                max_proposals=limit,
                upper_hooks=SpatialHooks(
                    UpperV2(NewPoolZero()), capture=True, capture_reclaimed=True
                ),
                resume=resume,
            )
        )

    prefix = run(50)
    assert prefix.stage == "reclaimed-search" and prefix.terminal is not None
    branch = run(306, prefix.clone())
    assert branch.stage == "reclaimed-search" and branch.completed_draws == 306
    assert len(tail_calls) == 1
    assert branch.counts["custom_tail_exact"] == 0


def test_no_witness_consumes_one_draw_and_never_admits(
    problem: ProblemInstance,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arm = SpatialHooks(UpperV2(PurePriorA()), capture=True)
    source = _snapshot(_run(problem, 0, hooks=arm))
    original = BatchEngine.build_witnesses

    def no_witness(self: BatchEngine, *args: Any, **kwargs: Any) -> NativeWitnesses:
        witness = original(self, *args, **kwargs)
        return replace(witness, payload={**witness.payload, "frontier": []})

    monkeypatch.setattr(BatchEngine, "build_witnesses", no_witness)
    result = _snapshot(
        _run(problem, 32, resume=source, hooks=SpatialHooks(UpperV2(PurePriorA()), capture=True))
    )
    assert result.completed_draws == 32 and result.counts["no_est_witness"] > 0
    assert result.exact == source.exact
    assert result.archive.members == source.archive.members and result.members == source.members
    assert result.controller is not None
    assert result.controller.observations.work_windows == 0
    assert all(
        event.outcome in ("no_witness", "duplicate", "empty")
        for event in result.controller.observations.rows
    )
