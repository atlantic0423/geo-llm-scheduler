"""Stage 1 reference comparisons and isolated-clock regression tests."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

import geo_llm_scheduler.lsv2.residual_circuit as circuit
from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.config import Config
from geo_llm_scheduler.domain.models import (
    Candidate,
    EvaluationResult,
    Genotype,
    Job,
    PowerModel,
    ProblemInstance,
    Profile,
    Region,
    Schedule,
    ServingInstance,
    Tariff,
)
from geo_llm_scheduler.engine.evaluation import CommitDeadlineReached, EvaluationGateway
from geo_llm_scheduler.evaluation.exact import evaluate, tied_peaks
from geo_llm_scheduler.io.validation import validate_genotype
from geo_llm_scheduler.lsv2.guided_variation import GuidedOptions, GuidedVariation
from geo_llm_scheduler.lsv2.residual_circuit import (
    Batch,
    Delta,
    Frame,
    Group,
    Move,
    RootIndex,
    _build,
    _closed,
    _flow_pruned,
    _Graph,
    _lands_in_valley,
    _move_key,
    _Offer,
    _pack_offer,
    _Prefix,
    _source_peak_credit,
    _track,
    assignment_bound,
    generate,
    materialize,
)
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.scheduling.ssgs import decode
from geo_llm_scheduler.utils.numeric import identity
from geo_llm_scheduler.utils.rng import RNGManager
from research.i05.bridge import (
    ActiveClock,
    Pending,
    PhaseGuard,
    ProposalRouter,
    RootIndexCache,
    extract_new_members,
    merge_archive,
    tail_budgets,
)
from research.i05.end_to_end import _lpt_assignments, _ood_entry
from research.pdcs.v2py.shadow_pulse import ShadowPulse


def tiny(*, vram: float = 0.2, release: float = 0.0) -> ProblemInstance:
    """Use two phases, two same-region weighted machines and one unaffected idle region."""
    p = Profile(10.0, 0.25, vram)
    d = Profile(10.0, 0.25, vram)
    tariffs = (Tariff(0, 900, 2), Tariff(900, 3600, 5))
    return ProblemInstance(
        (Job("j0", 0, p, d, 3), Job("j1", release, p, d, 3), Job("j2", 0, p, d, 3)),
        (Region("a", tariffs, 3.0), Region("b", tariffs, 5.0)),
        (
            ServingInstance("a0", 0, 1.0, 0.2, 1.2),
            ServingInstance("a1", 0, 1.0, 0.1, 1.1),
            ServingInstance("b0", 1, 1.0, 0.4, 1.4),
        ),
        PowerModel(0.35, 1.0, 0.35),
    )


def cand(p: ProblemInstance, ms: tuple[int, ...], times: tuple[float, ...]) -> Candidate:
    """Create an independently certified fixed-time fixture."""
    g = Genotype(ms, (0, 0, 1, 1, 2, 2))
    s = Schedule(times)
    e = evaluate(p, g, s)
    assert e.feasible, e.violations
    return Candidate(g, s, e, "fixture")


def diff(problem: ProblemInstance, root: Candidate, edits: tuple[Move, ...]) -> tuple:
    """Compare the indexed signed difference to two independent reference evaluations."""
    index = RootIndex(problem, root)
    ms = list(root.genotype.ms)
    starts = list(root.schedule.starts)
    for m in edits:
        ms[2 * m.job : 2 * m.job + 2] = m.p, m.d
        starts[2 * m.job : 2 * m.job + 2] = m.sp, m.sd
    truth = evaluate(problem, Genotype(tuple(ms), root.genotype.os), Schedule(tuple(starts)))
    actual = index.delta(edits)
    assert actual.feasible == truth.feasible
    if truth.feasible:
        assert actual.tou == pytest.approx(truth.tou - root.evaluation.tou, abs=1e-10)
        assert actual.demand == pytest.approx(
            sum(truth.demand) - sum(root.evaluation.demand), abs=1e-10
        )
        assert actual.flow == pytest.approx(truth.flow - root.evaluation.flow, abs=1e-10)
        assert actual.peaks == pytest.approx(tuple(max(x) for x in truth.windows), abs=1e-10)
    return truth, actual


@pytest.mark.parametrize(
    "times, ed",
    [
        ((0, 10, 0, 10, 870, 880), (Move(0, 1, 1, 0, 10, 0),)),  # empty destination
        ((0, 10, 0, 10, 870, 880), (Move(0, 0, 1, 0, 13, 0), Move(1, 1, 1, 0, 10, 0))),  # busy D
        ((0, 10, 0, 10, 870, 880), (Move(2, 1, 1, 870, 880, 0),)),  # last busy source
        (
            (0, 10, 0, 10, 870, 880),
            (Move(0, 1, 1, 0, 10, 0), Move(1, 1, 1, 0, 10, 0)),
        ),  # shared floor
        ((0, 10, 0, 10, 870, 880), (Move(2, 1, 1, 890, 900, 0),)),  # 890 to 910, every idle region
        ((0, 10, 0, 10, 890, 900), (Move(2, 1, 1, 870, 880, 0),)),  # 910 to 890, remove window
    ],
)
def test_power_edits(times: tuple[float, ...], ed: tuple[Move, ...]) -> None:
    problem = tiny()
    original = cand(problem, (0, 0, 0, 0, 0, 0), times)
    truth, delta = diff(problem, original, ed)
    assert truth.feasible
    if times[-1] == 880 and ed[0].sd == 900:
        assert truth.windows[1][1] == pytest.approx(0.4 * 10 / 900)
        assert original.evaluation.windows[1] == (0.4 * 890 / 900,)
        assert delta.flow == 20


def test_peak_pressure_single_and_double() -> None:
    problem = tiny()
    root = cand(problem, (0, 0, 0, 0, 1, 1), (0, 10, 900, 910, 1780, 1790))
    # Use zero idle power on a separate same-region machine so equal total
    # loads across two windows can be created without a background active tail.
    machines = (
        problem.instances[0],
        replace(problem.instances[1], active_kw=0.1),
        problem.instances[2],
    )
    problem = replace(problem, instances=machines)
    root = cand(problem, root.genotype.ms, root.schedule.starts)
    assert tied_peaks(root.evaluation.windows[0]) == (0, 1)
    _, one = diff(problem, root, (Move(0, 1, 1, 0, 10, 0),))
    _, both = diff(problem, root, (Move(0, 1, 1, 0, 10, 0), Move(1, 1, 1, 900, 910, 0)))
    assert one.demand == pytest.approx(0)
    assert both.demand < 0


def test_vram_and_kv() -> None:
    problem = tiny(vram=0.6)
    root = cand(problem, (0, 0, 1, 1, 1, 1), (0, 10, 0, 10, 30, 40))
    _, too_much = diff(problem, root, (Move(0, 1, 1, 0, 10, 0),))
    assert not too_much.feasible
    _, too_early = diff(problem, root, (Move(0, 0, 1, 0, 12, 0),))
    assert not too_early.feasible
    _, legal = diff(problem, root, (Move(0, 0, 1, 0, 20, 0),))
    assert legal.feasible


def test_repair_and_ssgs_reproduction_boundary() -> None:
    problem = tiny()
    root = cand(problem, (0, 0, 0, 0, 0, 0), (0, 10, 5, 15, 30, 40))
    idx = RootIndex(problem, root)
    moves = (Move(0, 1, 1, 5, 15, 0),)
    group = Group("B", moves, idx.delta(moves), 0.0)
    genotype = materialize(idx, group)
    assert Counter(genotype.os) == {0: 2, 1: 2, 2: 2}
    assert tuple(j for j in genotype.os if j != 0) == tuple(j for j in root.genotype.os if j != 0)
    decoded = decode(problem, genotype)
    assert decoded == decode(problem, genotype)
    assert decoded.starts[0] == 0 and decoded.starts[0] != moves[0].sp
    exact = evaluate(problem, genotype, decoded)
    bound = assignment_bound(problem, genotype.ms)
    assert bound.flow <= exact.flow and bound.bill <= exact.bill


def test_deadline_staging_discards_all_governing_state() -> None:
    p = tiny()
    gateway = EvaluationGateway(p, Archive())
    ready = iter((True, True, False))
    gateway.commit_guard = lambda: next(ready)
    seen = []
    gateway.candidate_sink = seen.append
    with pytest.raises(CommitDeadlineReached):
        gateway.evaluate(Genotype((0, 0, 0, 0, 0, 0), (0, 0, 1, 1, 2, 2)))
    assert not gateway.archive.members and not seen
    assert gateway.ideal == (float("inf"), float("inf"))
    assert gateway.counts["exact"] == gateway.counts["late_uncommitted"] == 1


def test_fake_shadow_pulse_excludes_clock_and_preserves_raw_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = tiny()
    g = Genotype((0, 0, 0, 0, 0, 0), (0, 0, 1, 1, 2, 2))

    def scenario(early: bool) -> tuple:
        wall = [0.0]
        active = ActiveClock(lambda: wall[0])
        gateway = EvaluationGateway(p, Archive())
        engine = RNGManager(55)
        pulse = ShadowPulse(
            "early_lp_only", 20.0, RNGManager(4).stream("I05:shadow"), clock=lambda: wall[0]
        )
        candidate = gateway.evaluate(g)
        pulse.initial_min_flow = candidate.evaluation.flow
        shifted = cand(p, g.ms, (10, 20, 10, 20, 10, 20))

        def probe(*_args: object) -> dict:
            wall[0] += 3.0
            assert pulse.admit_timing(shifted) is not None
            return {}

        monkeypatch.setattr(pulse, "_probe_roots", probe)
        draws = []
        ticks = []
        for i in range(5):
            wall[0] += 0.1
            draws.append(engine.stream("variation").random())
            if i == 2:
                if early:
                    active.run_excluded(
                        lambda: pulse.run(
                            "fake",
                            SpatialDomain(p),
                            tuple(gateway.archive.members),
                            0.0,
                            19.0,
                            lambda _: None,
                            lambda _: False,
                        )
                    )
            ticks.append(active.active())
            gateway.evaluate(g)
        assert bool(pulse.lp_archive.members) == early
        assert active.excluded == pytest.approx(3.0 if early else 0.0)
        return draws, ticks, engine.snapshot(), gateway.archive.members, gateway.ideal

    base = scenario(False)
    lp = scenario(True)
    assert base[0] == lp[0] and base[2:] == lp[2:]
    assert base[1] == pytest.approx(lp[1])


def test_group_generation_and_router_are_named_and_deterministic() -> None:
    p = tiny()
    g = Genotype((0, 0, 0, 0, 0, 0), (0, 0, 1, 1, 2, 2))
    gw = EvaluationGateway(p, Archive())
    root = gw.evaluate(g)
    rng = RNGManager(5)
    snapshot = rng.stream("variation").getstate()
    frame = Frame((0.0, 1.0), (0.0, 0.0), root.evaluation.objectives)
    index = RootIndex(p, root)
    batch = generate(index, frame, rng)
    assert batch.groups == generate(index, frame, RNGManager(5)).groups
    assert rng.stream("variation").getstate() == snapshot
    assert {"I05:seed", "I05:route", "I05:audit"} <= rng.snapshot().keys()
    router = ProposalRouter(1.0, lambda: 2.0)
    assert router([root], 0, ((0.0, 1.0),), gw, rng) is None
    router.clear()
    assert not router.pending


def test_bracket_consumer_requires_same_root_slot_and_deadline() -> None:
    p = tiny()
    g = Genotype((0, 0, 0, 0, 0, 0), (0, 0, 1, 1, 2, 2))
    gw = EvaluationGateway(p, Archive())
    root = gw.evaluate(g)
    idx = RootIndex(p, root)
    moves = (Move(0, 1, 1, 0, 10, 0), Move(1, 1, 1, 0, 10, 0))
    second = Group("B", moves, idx.delta(moves), 0.0, 1, 1)
    now = [0.0]
    router = ProposalRouter(1.0, lambda: now[0])
    router.pending[1] = Pending(root, idx, second, g)
    router.first[1] = (g, -1.0, None)
    router.observe(1, root)
    result = router([root, root], 1, ((0.0, 1.0),) * 2, gw, RNGManager(2))
    assert result == materialize(idx, second)
    assert router.second == 1 and not router.pending

    router.pending[1] = Pending(root, idx, second, g)
    router.missed.add(1)
    distinct = replace(root, origin="different physical witness")
    router([root, distinct], 1, ((0.0, 1.0),) * 2, gw, RNGManager(2))
    assert router.second == 1 and router.cancelled == 1
    router.pending[1] = Pending(root, idx, second, g)
    router.missed.add(1)
    now[0] = 1.0
    assert router([root, root], 1, ((0.0, 1.0),) * 2, gw, RNGManager(2)) is None
    assert router.second == 1 and router.cancelled == 2


@pytest.mark.parametrize(
    "root_starts,moves",
    [
        (
            (860, 870, 870, 880, 0, 10),
            (
                Move(0, 1, 1, 20, 30, 0),
                Move(1, 1, 1, 22, 32, 0),
                Move(2, 2, 2, 890, 900, 1),
            ),
        ),
        (
            (0, 10, 900, 910, 1780, 1790),
            (
                Move(0, 1, 1, 0, 10, 0),
                Move(1, 1, 1, 900, 910, 0),
                Move(2, 2, 2, 1780, 1790, 1),
            ),
        ),
    ],
)
def test_incremental_prefix_matches_full_and_independent_exact(
    root_starts: tuple[float, ...], moves: tuple[Move, ...]
) -> None:
    p = tiny()
    if root_starts[-1] > 900:
        p = replace(
            p, instances=(p.instances[0], replace(p.instances[1], active_kw=0.1), p.instances[2])
        )
    root = cand(p, (0, 0, 0, 0, 1, 1), root_starts)
    index = RootIndex(p, root)
    prefix = _Prefix(index)
    for i, move in enumerate(moves):
        trial = prefix.trial(move)
        assert trial is not None
        exact, full = diff(p, root, moves[: i + 1])
        assert trial.delta.feasible == exact.feasible
        assert trial.delta.flow == pytest.approx(full.flow, abs=1e-9)
        assert trial.delta.tou == pytest.approx(full.tou, abs=1e-9)
        assert trial.delta.demand == pytest.approx(full.demand, abs=1e-9)
        assert trial.delta.peaks == pytest.approx(full.peaks, abs=1e-9)
        previous = {m: d for m, d in prefix.machines.items() if m not in trial.machines}
        assert not prefix.trial(Move(move.job, 0, 2, move.sp, move.sd, 1))
        prefix.commit(trial)
        assert all(prefix.machines[m] is d for m, d in previous.items())
    if root_starts[-1] < 900:
        assert index.decode_order[:2] == (3, 1)
        assert index._horizon({0, 1}, 42.0) == 42.0
        assert index._horizon(prefix.jobs, prefix.newest_end) == 910.0


def test_multi_pair_offer_uses_feasible_alternative() -> None:
    p = tiny(vram=0.6)
    root = cand(p, (2, 2, 1, 1, 1, 1), (0, 10, 0, 10, 30, 40))
    idx = RootIndex(p, root)
    graph = _build(idx, RNGManager(12), float("inf"), lambda: 0.0)
    choices = next(offer.paths for offer in graph.sinks[0] if offer.job == 0)
    assert len({(m.p, m.d) for m in choices}) >= 2
    frame = Frame((0.75, 0.25), (0.0, 0.0), (100.0, 100.0))
    offered = _Offer(0, (Move(0, 1, 1, 0, 10, 0), Move(0, 0, 0, 0, 10, 0)))
    trial, _ = _pack_offer(
        idx, _Prefix(idx), offered, 0, frame, float("inf"), float("inf"), lambda: 0.0
    )
    assert trial and (trial.move.p, trial.move.d) == (0, 0)
    assert trial.move.sd == 10.0


def test_physical_arcs_have_overlap_and_identity_is_full_mapping() -> None:
    p = tiny()
    root = cand(p, (0, 0, 1, 1, 2, 2), (0, 10, 0, 10, 30, 40))
    graph = _build(RootIndex(p, root), RNGManager(9), float("inf"), lambda: 0.0)
    assert any(m.target == 1 for m in graph.arcs[0])
    assert any(m.target == 0 for m in graph.arcs[1])
    c = (Move(0, 1, 1, 0, 10, 1), Move(1, 2, 2, 0, 10, 2), Move(2, 0, 0, 0, 10, 0))
    opposite = (Move(0, 2, 2, 0, 10, 2), Move(1, 0, 0, 0, 10, 0), Move(2, 1, 1, 0, 10, 1))
    assert _move_key(c) == _move_key(c[1:] + c[:1])
    assert _move_key(c) != _move_key(opposite)


def test_recovery_and_direct_use_different_flow_certificates() -> None:
    p = tiny()
    root = cand(p, (0, 0, 1, 1, 2, 2), (0, 10, 0, 10, 30, 40))
    index = RootIndex(p, root)
    f = root.evaluation.flow
    frame = Frame((0.9, 0.1), (0.0, 0.0), (f, 10.0), f - 20, True)
    assert _track(index, Delta(True, -5.0), frame, "A") == "recovery"
    assert _track(index, Delta(True, -25.0), frame, "A") == "direct"
    assert _track(index, Delta(True, 0.0, -1.0), frame, "A") is None
    assert _flow_pruned(index, frame, "direct", f - 10)
    assert not _flow_pruned(index, frame, "recovery", f - 10)
    assert _flow_pruned(index, frame, "recovery", f)


def test_tight_B_is_opt_in_and_zero_peak() -> None:
    p = tiny()
    root = cand(p, (0, 0, 0, 0, 2, 2), (0, 10, 0, 10, 30, 40))
    idx = RootIndex(p, root)
    f = root.evaluation.flow
    frame = Frame((0.9, 0.1), (0.0, 0.0), (100.0, 100.0), f + 1, True)
    for mode in ("A", "AB"):
        batch = generate(idx, frame, RNGManager(5), mode=mode)
        assert "open_states" not in batch.counts
    batch = generate(idx, frame, RNGManager(5), mode="AB_tightB")
    assert "open_states" in batch.counts
    for group in batch.groups:
        if group.mode == "B":
            region = group.moves[0].target
            assert group.tight_b and len(group.moves) <= 4
            assert group.delta.peaks[region] <= idx.peaks[region] + 1e-9
    offer = _Offer(0, (Move(0, 1, 1, 0, 10, 0),))
    trial, blocked = _pack_offer(
        idx, _Prefix(idx), offer, 0, frame, 0.0, float("inf"), lambda: 0.0, tight=True
    )
    assert trial is None and blocked


def test_tight_b_generates_an_exactly_cap_feasible_zero_peak_move() -> None:
    p = tiny()
    heavy = Profile(400.0, 0.8, 0.5)
    cheap = replace(p.regions[1], tariffs=(Tariff(0, 3600, 0.2),))
    p = replace(
        p,
        jobs=(*p.jobs[:2], replace(p.jobs[2], release=900.0, prefill=heavy, decode=heavy)),
        regions=(p.regions[0], cheap),
    )
    root = cand(p, (0, 0, 0, 0, 2, 2), (0, 10, 0, 10, 900, 1300))
    idx = RootIndex(p, root)
    f, b = root.evaluation.objectives
    frame = Frame((0.95, 0.05), (0.0, 0.0), (f, b), f * 1.05, True)
    assert all(g.mode == "A" for g in generate(idx, frame, RNGManager(5), mode="AB").groups)
    groups = generate(idx, frame, RNGManager(5), mode="AB_tightB").groups
    group = next(g for g in groups if g.mode == "B")
    assert group.tight_b and len(group.moves) <= 4
    assert idx.peaks[1] == pytest.approx(group.delta.peaks[1])
    genotype = materialize(idx, group)
    assert genotype is not None
    truth = evaluate(p, genotype, decode(p, genotype))
    assert truth.feasible and truth.flow <= frame.cap
    assert truth.bill < b


def test_peak_promotion_recovers_a_group_above_sampled_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = tiny()
    cheap = replace(p.regions[1], tariffs=(Tariff(0, 3600, 0.2),), demand_rate=0.0)
    p = replace(p, regions=(replace(p.regions[0], demand_rate=0.0), cheap))
    root = cand(p, (0, 0, 0, 0, 2, 2), (0, 10, 0, 10, 30, 40))
    idx = RootIndex(p, root)
    frame = Frame((0.0, 1.0), (0.0, 0.0), root.evaluation.objectives)
    monkeypatch.setattr(circuit, "_peak_tiers", lambda *_: [0.0])
    batch = generate(idx, frame, RNGManager(5))
    promoted = [g for g in batch.groups if g.mode == "B" and g.delta.peaks[1] > idx.peaks[1] + 1e-9]
    assert batch.counts["tier_rejections"] > 0
    assert 0 < batch.counts["peak_promotions"] <= 4 * len(p.regions)
    assert any(len(g.moves) >= 2 and g.delta.bill < 0.0 for g in promoted)
    assert not any("tier" in cert["domain"] for cert in batch.certificates)


def test_bridge_cache_is_physical_bounded_and_tails_share_raw() -> None:
    p = tiny()
    root = cand(p, (0, 0, 0, 0, 2, 2), (0, 10, 0, 10, 30, 40))
    cache = RootIndexCache(1)
    first, hit = cache.lookup(p, root)
    assert not hit
    assert cache.lookup(p, replace(root)) == (first, True)
    shifted = cand(p, root.genotype.ms, (1, 11, 1, 11, 31, 41))
    assert not cache.lookup(p, shifted)[1]
    assert not cache.lookup(p, root)[1]
    assert not cache.lookup(replace(p), root)[1]
    cache.clear()
    assert not cache.entries
    assert tail_budgets(2400, False) == (2280.0, 120.0, 0.0)
    assert tail_budgets(2400, True) == (2280.0, 104.0, 16.0)
    raw, p1, lp = tail_budgets(15, True)
    assert raw == tail_budgets(15, False)[0] == 14.25
    assert min(p1, lp) > 0.30
    assert raw + p1 + lp == pytest.approx(15.0)


def test_pack_offer_does_not_artificially_delay_past_window_boundary() -> None:
    p = tiny()
    # Keep horizon > 900 so a 900 s window-boundary shift would fit if attempted.
    root = cand(p, (0, 0, 0, 0, 2, 2), (0, 10, 0, 10, 920, 930))
    idx = RootIndex(p, root)
    frame = Frame((0.0, 1.0), (0.0, 0.0), root.evaluation.objectives)
    offer = _Offer(0, (Move(0, 1, 1, 0, 10, 0),))
    trial, blocked = _pack_offer(
        idx, _Prefix(idx), offer, 0, frame, 0.0, float("inf"), lambda: 0.0, promote=False
    )
    assert trial is None and blocked


def test_closed_loop_closes_asymmetric_physical_arc() -> None:
    p = tiny()
    machines = (p.instances[0], replace(p.instances[1], active_kw=0.5), p.instances[2])
    p = replace(
        p,
        jobs=(p.jobs[0], replace(p.jobs[1], decode=Profile(20.0, 0.25, 0.2)), p.jobs[2]),
        instances=machines,
    )
    root = cand(p, (1, 1, 0, 0, 2, 2), (0, 10, 0, 10, 30, 40))
    idx = RootIndex(p, root)
    frame = Frame((0.5, 0.5), (0.0, 0.0), root.evaluation.objectives)
    # Provide only the forward arc 0 -> 1; _closed must still close back to 0.
    graph = _Graph({0: [Move(0, 0, 0, 0.0, 10.0, 1, 0.0)]}, {}, 1)
    groups = _closed(idx, graph, frame, Batch(), float("inf"), lambda: 0.0)
    assert len(groups) == 1
    assert {m.job for m in groups[0].moves} == {0, 1}
    assert groups[0].delta.bill < 0.0


def test_bill_focused_pack_offer_reuses_warm_primary_pair() -> None:
    p = tiny(vram=0.6)
    root = cand(p, (2, 2, 1, 1, 1, 1), (0, 10, 0, 10, 30, 40))
    idx = RootIndex(p, root)
    frame = Frame((0.0, 1.0), (0.0, 0.0), (100.0, 100.0))
    offered = _Offer(0, (Move(0, 1, 1, 0, 10, 0), Move(0, 0, 0, 0, 10, 0)))
    trial, _ = _pack_offer(
        idx, _Prefix(idx), offered, 0, frame, float("inf"), float("inf"), lambda: 0.0
    )
    assert trial is not None and (trial.move.p, trial.move.d) == (1, 1)


def test_valley_prepass_prefers_source_peak_shaving_with_zero_target_peak() -> None:
    src_tariffs = (Tariff(0, 900, 10), Tariff(900, 1800, 3), Tariff(1800, 3600, 10))
    dst_tariffs = (Tariff(0, 3600, 1),)
    small = Profile(50.0, 0.8, 0.2)
    medium = Profile(200.0, 0.8, 0.2)
    heavy = Profile(300.0, 0.8, 0.2)
    p = ProblemInstance(
        (
            Job("j0", 600.0, small, small, 0),
            Job("j1", 900.0, medium, medium, 0),
            Job("j2", 0.0, heavy, heavy, 0),
            Job("j3", 1800.0, small, small, 0),
        ),
        (Region("a", src_tariffs, 10.0), Region("b", dst_tariffs, 10.0)),
        (
            ServingInstance("a0", 0, 1.0, 0.2, 1.2),
            ServingInstance("a1", 0, 1.0, 0.1, 1.1),
            ServingInstance("b0", 1, 1.0, 0.4, 1.4),
        ),
        PowerModel(0.35, 1.0, 0.35),
    )
    g = Genotype((0, 0, 0, 0, 2, 2, 0, 0), (0, 0, 1, 1, 2, 2, 3, 3))
    s = Schedule((600.0, 650.0, 900.0, 1100.0, 0.0, 300.0, 1800.0, 1850.0))
    e = evaluate(p, g, s)
    assert e.feasible, e.violations
    root = Candidate(g, s, e, "fixture")
    idx = RootIndex(p, root)
    frame = Frame(
        (0.05, 0.95),
        (e.flow, e.bill),
        (e.flow + 1000.0, e.bill + 10.0),
    )
    assert _source_peak_credit(idx, 1) > _source_peak_credit(idx, 3) == 0.0
    assert not _lands_in_valley(idx, Move(0, 2, 2, 600.0, 650.0, 1))
    assert _lands_in_valley(idx, Move(1, 2, 2, 900.0, 1100.0, 1))

    batch = generate(idx, frame, RNGManager(0), mode="AB")
    valley_groups = [
        group
        for group in batch.groups
        if group.mode == "B" and group.moves and group.moves[0].job == 1
    ]
    assert valley_groups
    best_valley = valley_groups[0]
    assert best_valley.delta.peaks[1] == pytest.approx(idx.peaks[1])
    assert best_valley.delta.peaks[0] < idx.peaks[0]

    new_ms = list(g.ms)
    for m in best_valley.moves:
        new_ms[2 * m.job : 2 * m.job + 2] = m.p, m.d
    new_g = Genotype(tuple(new_ms), g.os)
    truth = evaluate(p, new_g, decode(p, new_g))
    assert truth.feasible and truth.bill < e.bill


def test_end_to_end_ood_lpt_and_manifest_guard(tmp_path: Path) -> None:
    matrix_dev = (
        [("c200", "arm", i, 2400.0) for i in range(40)]
        + [("c100", "arm", i, 1200.0) for i in range(40)]
        + [("c050", "arm", i, 600.0) for i in range(40)]
    )
    slots_dev = _lpt_assignments(matrix_dev, 18)
    loads_dev = [0.0] * 18
    for item, slot in zip(matrix_dev, slots_dev, strict=True):
        loads_dev[slot] += item[3]
    assert max(loads_dev) == 9600.0

    matrix_ood = (
        [("o200", "arm", i, 2400.0) for i in range(16)]
        + [("o100", "arm", i, 1200.0) for i in range(16)]
        + [("o050", "arm", i, 600.0) for i in range(16)]
    )
    slots_ood = _lpt_assignments(matrix_ood, 18)
    loads_ood = [0.0] * 18
    for item, slot in zip(matrix_ood, slots_ood, strict=True):
        loads_ood[slot] += item[3]
    assert max(loads_ood) == 4200.0

    ood = tmp_path / "ood"
    (ood / "instances").mkdir(parents=True)
    inst = ood / "instances" / "mx_n050_f02_r01.json"
    inst.write_bytes(b"{}")
    good_sha = hashlib.sha256(b"{}").hexdigest()
    (ood / "manifest.json").write_text(
        json.dumps(
            {
                "instances": [
                    {
                        "key": "mx_n050_f02_r01",
                        "family": "F02",
                        "jobs": 50,
                        "path": "instances/mx_n050_f02_r01.json",
                        "sha256": good_sha,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    row = _ood_entry(ood, "mx_n050_f02_r01")
    assert row["resolved"] == inst.resolve() and row["sha256"] == good_sha

    inst.write_bytes(b'{"tampered": true}')
    with pytest.raises(ValueError, match="SHA mismatch"):
        _ood_entry(ood, "mx_n050_f02_r01")

    frozen_dir = tmp_path / "frozen_holdout"
    frozen_dir.mkdir()
    with pytest.raises(ValueError, match="Frozen"):
        _ood_entry(frozen_dir, "mx_n050_f02_r01")


def test_phase_guard_single_clock_prevents_post_guard_race_and_blocks_overrun() -> None:
    with pytest.raises(ValueError):
        PhaseGuard(0.0, 0.0)
    with pytest.raises(ValueError):
        PhaseGuard(-1.0, 0.0)

    p = tiny()
    gateway = EvaluationGateway(p, Archive())
    readings = iter((100.9998, 100.9999, 100.9999, 100.99992, 100.99995, 101.0))
    now = [0.0]

    def stepped_clock() -> float:
        now[0] = next(readings)
        return now[0]

    guard = PhaseGuard(1.0, 100.0, clock=stepped_clock)
    gateway.commit_guard = guard
    recorded: list[float] = []

    def sink(_candidate: Candidate) -> None:
        # Simulate the post-swap wall clock stepping past cutoff after guard passed.
        now[0] = 101.0005
        assert guard.passed_s is not None
        recorded.append(guard.passed_s)

    gateway.candidate_sink = sink

    g1 = Genotype((0, 0, 0, 0, 0, 0), (0, 0, 1, 1, 2, 2))
    gateway.evaluate(g1)
    assert len(gateway.archive.members) == 1
    assert recorded == [pytest.approx(0.9999)]
    assert recorded[0] < 1.0 and now[0] > 101.0

    # A candidate whose second guard check crosses the cutoff must still be rejected.
    g2 = Genotype((1, 1, 0, 0, 0, 0), (0, 0, 1, 1, 2, 2))
    with pytest.raises(CommitDeadlineReached):
        gateway.evaluate(g2)
    assert gateway.counts["late_uncommitted"] == 1
    assert len(gateway.archive.members) == 1
    assert len(recorded) == 1
    assert guard.passed_s == pytest.approx(0.99995)

    large_ticks = iter((1e7 + 0.29999, 1e7 + 0.300001))
    large_guard = PhaseGuard(0.3, 1e7, clock=lambda: next(large_ticks))
    assert large_guard()
    assert large_guard.passed_s is not None and large_guard.passed_s < 0.3
    assert not large_guard()


def test_extract_new_members_and_merge_archive_match_full_archive() -> None:
    cheap_late = (Tariff(0, 900, 10), Tariff(900, 920, 5), Tariff(920, 3600, 0))
    p = tiny()
    p = replace(p, regions=(Region("a", cheap_late, 0.0), Region("b", cheap_late, 0.0)))
    keep_a = cand(p, (0, 0, 0, 0, 2, 2), (900.0, 910.0, 0.0, 10.0, 900.0, 910.0))
    tie_os = Genotype(keep_a.genotype.ms, (0, 1, 0, 1, 2, 2))
    tie_eval = evaluate(p, tie_os, keep_a.schedule)
    assert tie_eval.feasible
    keep_tie = Candidate(tie_os, keep_a.schedule, tie_eval, "tie")
    # Non-overlapping jobs on m0 stay in the high-tariff early window with higher flow than (0, 10).
    keep_faster_costly = cand(p, (0, 0, 0, 0, 2, 2), (20.0, 30.0, 0.0, 10.0, 900.0, 910.0))

    raw_archive = Archive()
    for item in (keep_a, keep_tie, keep_faster_costly):
        assert raw_archive.consider(item)
    raw = list(raw_archive.members)
    raw_fingerprint = tuple(raw)

    # Concurrent early execution halves active floor energy vs keep_faster_costly and evicts it.
    p1_dominating = cand(p, (0, 0, 0, 0, 2, 2), (0.0, 10.0, 0.0, 10.0, 900.0, 910.0))
    p1_extra = cand(p, (0, 0, 0, 0, 2, 2), (900.0, 910.0, 900.0, 910.0, 900.0, 910.0))
    timing_archive = Archive()
    for item in raw:
        timing_archive.consider(item)
    for item in (p1_dominating, p1_extra):
        assert timing_archive.consider(item)
    assert keep_faster_costly not in timing_archive.members

    reconstructed = replace(keep_a)
    assert reconstructed == keep_a and reconstructed is not keep_a
    assert extract_new_members([reconstructed, *timing_archive.members], raw_fingerprint) == [
        x for x in timing_archive.members if x not in raw_fingerprint
    ]
    p1 = extract_new_members(timing_archive.members, raw_fingerprint)
    assert p1 == [x for x in timing_archive.members if x not in raw_fingerprint]

    lp_point = cand(p, (0, 0, 0, 0, 2, 2), (920.0, 930.0, 920.0, 930.0, 940.0, 950.0))
    tail_point = cand(p, (0, 0, 0, 0, 2, 2), (920.0, 930.0, 920.0, 930.0, 920.0, 930.0))

    empty_add = merge_archive(timing_archive.members, ())
    assert (
        empty_add.members == timing_archive.members
        and empty_add.members is not timing_archive.members
    )

    pre_lp_new = merge_archive(timing_archive.members, [lp_point])
    pre_lp_ref = Archive()
    for item in raw + p1 + [lp_point]:
        pre_lp_ref.consider(item)
    assert pre_lp_new.members == pre_lp_ref.members

    front_new = merge_archive(pre_lp_new.members, [tail_point])
    front_ref = Archive()
    for item in raw + p1 + [lp_point, tail_point]:
        front_ref.consider(item)
    assert front_new.members == front_ref.members


def test_merge_archive_and_extract_new_members_scale_on_ten_thousand_front() -> None:
    def synth(idx: float, tag: str) -> Candidate:
        return Candidate(
            Genotype((0, 0), (0, 0)),
            Schedule((idx, idx + 1.0)),
            EvaluationResult(True, 100.0 + 0.01 * idx, 1000.0 - 0.01 * idx, (0.0,), ((0.0,),)),
            tag,
        )

    raw_members = [synth(float(i), "raw") for i in range(10_000)]
    p1_new = [synth(200.0 * k + 0.5, "p1") for k in range(50)]
    timing_members = sorted([*raw_members, *p1_new], key=identity)
    lp_points = [synth(600.0 * k + 0.25, "lp") for k in range(15)]
    tail_points = [synth(1200.0 * k + 0.75, "tail") for k in range(8)]

    t0 = time.perf_counter()
    extracted = extract_new_members(timing_members, tuple(raw_members))
    pre_lp = merge_archive(timing_members, lp_points)
    front = merge_archive(pre_lp.members, tail_points)
    elapsed = time.perf_counter() - t0

    assert elapsed < 3.0
    assert extracted == p1_new
    assert len(pre_lp.members) == 10_065
    assert len(front.members) == 10_073
    keys = [identity(member) for member in front.members]
    assert keys == sorted(keys)


def test_flexible_closed_swap_uses_place_and_single_phase_same_region() -> None:
    cheap_late = (Tariff(0, 900, 10), Tariff(900, 3600, 1))
    p = ProblemInstance(
        (
            Job("j0", 0.0, Profile(5.0, 1.0, 0.2), Profile(5.0, 1.0, 0.2), 0),
            Job("j1", 15.0, Profile(10.0, 1.0, 0.2), Profile(10.0, 1.0, 0.2), 0),
            Job("j2", 12.0, Profile(5.0, 1.0, 0.2), Profile(5.0, 1.0, 0.2), 0),
            Job("j3", 60.0, Profile(5.0, 1.0, 0.2), Profile(5.0, 1.0, 0.2), 0),
        ),
        (Region("a", cheap_late, 0.0), Region("b", cheap_late, 0.0)),
        (
            ServingInstance("a0", 0, 1.0, 0.2, 1.1),
            ServingInstance("a1", 0, 1.0, 0.1, 2.5),
            ServingInstance("b0", 1, 1.0, 0.4, 1.4),
        ),
        PowerModel(0.35, 1.0, 0.35),
    )
    g = Genotype((0, 0, 1, 1, 0, 0, 2, 2), (0, 0, 1, 1, 2, 2, 3, 3))
    s = Schedule((0.0, 5.0, 20.0, 30.0, 12.0, 17.0, 60.0, 65.0))
    ev = evaluate(p, g, s)
    assert ev.feasible, ev.violations
    root = Candidate(g, s, ev, "fixture")
    idx = RootIndex(p, root)
    frame = Frame((0.2, 0.8), (0.0, 0.0), root.evaluation.objectives)
    graph = _Graph(
        {
            0: [
                Move(0, 1, 1, 20.0, 30.0, 1, 0.1),
                Move(0, 2, 2, 60.0, 65.0, 3, 0.1),
            ],
            1: [Move(1, 0, 0, 0.0, 5.0, 0, 0.1)],
        },
        {},
        3,
    )
    groups = _closed(idx, graph, frame, Batch(), float("inf"), lambda: 0.0)
    assert groups
    assert any(group.delta.bill < -1e-6 for group in groups)
    for group in groups:
        gen = materialize(idx, group)
        validate_genotype(p, gen)
        truth = evaluate(p, gen, decode(p, gen))
        assert truth.feasible


def test_generate_true_single_shape_routing_skips_secondary_when_primary_hits() -> None:
    src_tariffs = (Tariff(0, 900, 10), Tariff(900, 3600, 10))
    dst_tariffs = (Tariff(0, 3600, 1),)
    heavy = Profile(10.0, 0.8, 0.2)
    p = tiny()
    p = replace(
        p,
        jobs=tuple(replace(job, prefill=heavy, decode=heavy) for job in p.jobs),
        regions=(Region("a", src_tariffs, 0.0), Region("b", dst_tariffs, 0.0)),
    )
    root = cand(p, (0, 0, 0, 0, 2, 2), (0.0, 10.0, 20.0, 30.0, 0.0, 10.0))
    idx = RootIndex(p, root)
    frame_b = Frame((0.0, 1.0), (0.0, 0.0), root.evaluation.objectives)
    batch_b = generate(idx, frame_b, RNGManager(7), mode="AB")
    assert any(g.mode == "B" and g.track == "direct" for g in batch_b.groups)
    assert "open" in batch_b.times and "closed" not in batch_b.times

    p_a = replace(
        tiny(),
        jobs=(
            Job("j0", 0.0, Profile(10.0, 1.0, 0.2), Profile(10.0, 1.0, 0.2), 0),
            Job("j1", 0.0, Profile(10.0, 1.0, 0.2), Profile(10.0, 1.0, 0.2), 0),
            Job("j2", 0.0, Profile(10.0, 1.0, 0.2), Profile(10.0, 1.0, 0.2), 0),
        ),
        instances=(
            ServingInstance("a0", 0, 1.0, 0.2, 1.2),
            ServingInstance("a1", 0, 1.0, 0.1, 2.5),
            ServingInstance("b0", 1, 1.0, 0.4, 1.4),
        ),
    )
    root_a = cand(p_a, (0, 0, 1, 1, 2, 2), (30.0, 40.0, 0.0, 10.0, 0.0, 10.0))
    idx_a = RootIndex(p_a, root_a)
    frame_a = Frame((0.6, 0.4), (0.0, 0.0), root_a.evaluation.objectives)
    rng_a = RNGManager(11)
    # Use a draw slot >= 0.9 so order deterministically starts with ("A", "B").
    while True:
        snap = rng_a.stream("I05:route").getstate()
        if rng_a.stream("I05:route").random() >= 0.9:
            break
    rng_check = RNGManager(11)
    rng_check.stream("I05:route").setstate(snap)
    batch_a = generate(idx_a, frame_a, rng_check, mode="AB")
    assert any(g.mode == "A" and g.track == "direct" for g in batch_a.groups)
    assert "closed" in batch_a.times and "open" not in batch_a.times


def test_guided_variation_coexist_adapts_share_falls_back_and_preserves_base_rng() -> None:
    p = tiny()
    gw_base = EvaluationGateway(p, Archive())
    gw_ctrl = EvaluationGateway(p, Archive())
    g0 = Genotype((0, 0, 0, 0, 2, 2), (0, 0, 1, 1, 2, 2))
    pop = [gw_base.evaluate(g0) for _ in range(3)]
    for _ in range(3):
        gw_ctrl.evaluate(g0)

    cfg = Config(population=3, neighborhood=2, seconds=60.0)
    opt = GuidedOptions(probability=1.0, warmup_seconds=5.0, controller="switch")
    clock = [0.0]
    base_gv = GuidedVariation(cfg, opt, timer=lambda: clock[0])
    ctrl_gv = GuidedVariation(cfg, opt, timer=lambda: clock[0], group_coexist=False)
    rng_base = RNGManager(19)
    rng_ctrl = RNGManager(19)
    weights = ((0.0, 1.0), (0.5, 0.5), (1.0, 0.0))
    c_base = base_gv(pop, 1, (0, 1), weights, gw_base, rng_base)
    c_ctrl = ctrl_gv(pop, 1, (0, 1), weights, gw_ctrl, rng_ctrl)
    assert c_base == c_ctrl
    assert rng_base.snapshot() == rng_ctrl.snapshot()

    gw_coexist = EvaluationGateway(p, Archive())
    for _ in range(3):
        gw_coexist.evaluate(g0)
    coexist_gv = GuidedVariation(
        cfg,
        opt,
        timer=lambda: clock[0],
        group_proposal=lambda *_: None,
        group_coexist=True,
    )
    assert coexist_gv.group_share(1.0) == 0.5
    coexist_gv.group_rates.observe("g", 6.0, 1.2, 6.0)
    coexist_gv.group_rates.observe("o", 6.0, 0.3, 6.0)
    assert coexist_gv.group_share(6.0) == pytest.approx(0.65)
    coexist_gv.group_rates.observe("o", 6.0, 10.0, 7.0)
    assert coexist_gv.group_share(7.0) == pytest.approx(0.20)

    # Smooth proportional response, anti-lock-in against rho_ord, calm stall nudge, and budget pullback.
    smooth_gv = GuidedVariation(
        cfg,
        opt,
        timer=lambda: clock[0],
        group_proposal=lambda *_: None,
        group_coexist=True,
    )
    smooth_gv.group_rates.observe("g", 6.0, 1.3, 6.0)
    smooth_gv.group_rates.observe("o", 6.0, 1.0, 6.0)
    assert smooth_gv.group_share(6.0) == pytest.approx(1.3 / 2.3)

    anti_lock_gv = GuidedVariation(
        cfg,
        opt,
        timer=lambda: clock[0],
        group_proposal=lambda *_: None,
        group_coexist=True,
    )
    anti_lock_gv.group_rates.observe("g", 6.0, 0.12, 6.0)  # rho_g = 0.02
    anti_lock_gv.group_rates.observe("o", 6.0, 0.0, 6.0)  # rho_o = 0.0
    assert anti_lock_gv.group_share(6.0) == pytest.approx(0.575)
    anti_lock_gv.rates.observe("o", 6.0, 1.8, 6.0)  # rho_ord = 0.30 -> rho_ref = 0.15
    assert anti_lock_gv.group_share(6.0) == pytest.approx(0.20)
    anti_lock_gv.group_rates.observe("g", 6.0, 6.0, 7.0)  # strong g still reaches 0.65 ceiling
    assert anti_lock_gv.group_share(7.0) == pytest.approx(0.65)

    budget_gv = GuidedVariation(
        Config(population=3, neighborhood=2, seconds=100.0),
        opt,
        timer=lambda: clock[0],
        group_proposal=lambda *_: None,
        group_coexist=True,
    )
    budget_gv.group_rates.observe("g", 6.0, 2.4, 6.0)
    budget_gv.group_rates.observe("o", 6.0, 0.1, 6.0)
    budget_gv.group_overhead_seconds = 8.0
    assert budget_gv.group_share(6.0) == pytest.approx(0.65)
    budget_gv.group_overhead_seconds = 11.0
    assert budget_gv.group_share(6.0) == pytest.approx(0.425)
    budget_gv.group_overhead_seconds = 14.0
    assert budget_gv.group_share(6.0) == pytest.approx(0.20)

    warmup_budget_gv = GuidedVariation(
        Config(population=3, neighborhood=2, seconds=100.0),
        opt,
        timer=lambda: clock[0],
        group_proposal=lambda *_: None,
        group_coexist=True,
    )
    warmup_budget_gv.group_overhead_seconds = 14.0
    assert warmup_budget_gv.group_share(1.0) == pytest.approx(0.20)

    with pytest.raises(ValueError, match="Invalid group budget cap bounds"):
        GuidedVariation(cfg, opt, group_budget_soft_cap=-0.1)
    with pytest.raises(ValueError, match="Invalid group budget cap bounds"):
        GuidedVariation(cfg, opt, group_budget_soft_cap=0.10, group_budget_hard_cap=0.05)

    # Fallback path charges only group_proposal time to group_overhead_seconds.
    fb_clock = [0.0]

    def slow_none(*_args: object) -> None:
        fb_clock[0] += 1.5
        return None

    # Pick deterministic seed whose first I05:mix draw is < 0.5.
    fb_opt = GuidedOptions(probability=1.0, p_probe=1.0, warmup_seconds=5.0, controller="switch")
    fb_gv = GuidedVariation(
        cfg,
        fb_opt,
        timer=lambda: fb_clock[0],
        group_proposal=slow_none,
        group_coexist=True,
    )
    seed = next(s for s in range(1, 50) if RNGManager(s).stream("I05:mix").random() < 0.5)
    child = fb_gv(pop, 1, (0, 1), weights, gw_coexist, RNGManager(seed))
    assert fb_gv.group_attempts == 1
    assert fb_gv.group_fallbacks == 1
    assert fb_gv.tdr_coexist_attempts == 1
    assert fb_gv.group_overhead_seconds == pytest.approx(1.5)
    assert fb_gv.group_rates.seconds["g"] == pytest.approx(1.5)
    assert child is not None and child.evaluation.feasible


def test_root_index_cache_default_capacity_covers_moead_population() -> None:
    assert RootIndexCache().capacity == 128
    assert RootIndexCache().capacity >= Config().population


def test_tight_b_skips_open_on_out_of_cap_root() -> None:
    p = tiny()
    root = cand(p, (0, 0, 0, 0, 2, 2), (0, 10, 0, 10, 30, 40))
    idx = RootIndex(p, root)
    f = root.evaluation.flow
    frame = Frame((0.9, 0.1), (0.0, 0.0), (100.0, 100.0), f - 1.0, True)
    batch = generate(idx, frame, RNGManager(5), mode="AB_tightB")
    assert "closed_states" in batch.counts
    assert "open_states" not in batch.counts


def test_linear_fit_matches_bruteforce_reference() -> None:
    from geo_llm_scheduler.lsv2.residual_circuit import _fit
    from geo_llm_scheduler.utils.numeric import TOL, less

    def fit_ref(idx, o, m, start, excluded, extras, latest):
        duration = idx.duration[o]
        rows = [r for r in idx.rows[m] if r[0] not in excluded and r[2] > start]
        rows.extend(extras)
        for _ in range(len(rows) + 1):
            if start > latest:
                return None
            end = start + duration
            overlaps = [(x, a, b) for x, a, b in rows if a < end and b > start]
            if not overlaps:
                return start
            points = sorted({start, *(a for _, a, _ in overlaps if a > start)})
            stop = None
            for t in points:
                active = [(x, b) for x, a, b in overlaps if a <= t < b]
                if less(
                    1.0, idx.compute[o] + sum(idx.compute[x] for x, _ in active), TOL.compute
                ) or less(
                    idx.problem.instances[m].vram,
                    idx.vram[o] + sum(idx.vram[x] for x, _ in active),
                    TOL.vram,
                ):
                    stop = min(b for _, b in active)
                    break
            if stop is None:
                return start
            start = stop
        return None

    rng = RNGManager(1234).stream("fit")
    base_p = tiny()
    # Build varied compute/vram jobs including exact tolerance boundary values and zero duration.
    profiles = (
        Profile(10.0, 0.6, 0.3),
        Profile(10.0, 0.4 + 5e-10, 0.3),
        Profile(10.0, 0.4 + 2e-9, 0.3),
        Profile(0.0, 0.8, 0.2),
        Profile(7.5, 0.5, 0.7),
        Profile(12.0, 0.3, 0.5),
    )
    jobs = tuple(
        Job(
            f"j{i}", float(i * 3), profiles[i % len(profiles)], profiles[(i + 1) % len(profiles)], 0
        )
        for i in range(8)
    )
    p = ProblemInstance(
        jobs,
        base_p.regions,
        (
            ServingInstance("a0", 0, 1.0, 0.2, 1.2),
            ServingInstance("a1", 0, 1.0, 0.1, 1.1),
            ServingInstance("b0", 1, 1.0, 0.4, 1.4),
        ),
        base_p.power_model,
    )
    ms = (0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2)
    os_seq = tuple(i // 2 for i in range(16))
    gen = Genotype(ms, os_seq)
    sched = decode(p, gen)
    ev = evaluate(p, gen, sched)
    assert ev.feasible, ev.violations
    idx = RootIndex(p, Candidate(gen, sched, ev, "fit-ref"))
    for _ in range(300):
        o = rng.randrange(len(ms))
        m = rng.randrange(3)
        start = float(rng.choice((0.0, 2.0, 5.0, 10.0, 15.0, 25.0, 40.0)))
        latest = float(rng.choice((start + 5.0, start + 30.0, idx.limit)))
        ex_count = rng.randrange(5)
        excluded = {rng.randrange(len(ms)) for _ in range(ex_count)}
        extra_ops = (
            rng.sample(list(excluded), min(len(excluded), rng.randrange(4))) if excluded else []
        )
        extras = [
            (
                op,
                s := float(rng.choice((0.0, 2.0, 7.0, 10.0, 15.0))),
                s + float(rng.choice((0.0, 5.0, 10.0))),
            )
            for op in extra_ops
        ]
        assert _fit(idx, o, m, start, excluded, extras, latest) == fit_ref(
            idx, o, m, start, excluded, extras, latest
        )


def test_lazy_build_and_root_index_caches_match_eager_build() -> None:
    src_tariffs = (Tariff(0, 900, 10), Tariff(900, 3600, 10))
    dst_tariffs = (Tariff(0, 3600, 1),)
    heavy = Profile(10.0, 0.8, 0.2)
    p_b = replace(
        tiny(),
        jobs=tuple(replace(job, prefill=heavy, decode=heavy) for job in tiny().jobs),
        regions=(Region("a", src_tariffs, 0.0), Region("b", dst_tariffs, 0.0)),
    )
    root_b = cand(p_b, (0, 0, 0, 0, 2, 2), (0.0, 10.0, 20.0, 30.0, 0.0, 10.0))
    idx_b = RootIndex(p_b, root_b)
    g1 = _build(idx_b, RNGManager(7), float("inf"), lambda: 0.0, build_b=True)
    g2 = _build(idx_b, RNGManager(7), float("inf"), lambda: 0.0, build_b=True)
    assert g1 == g2
    assert idx_b._offer_cache and idx_b._by_machine is not None

    idx_lazy_b = RootIndex(p_b, root_b)
    batch_b = generate(
        idx_lazy_b,
        Frame((0.0, 1.0), (0.0, 0.0), root_b.evaluation.objectives),
        RNGManager(7),
        mode="AB",
    )
    assert any(g.mode == "B" and g.track == "direct" for g in batch_b.groups)
    assert idx_lazy_b._offer_cache and idx_lazy_b._by_machine is None

    p_a = replace(
        tiny(),
        jobs=(
            Job("j0", 0.0, Profile(10.0, 1.0, 0.2), Profile(10.0, 1.0, 0.2), 0),
            Job("j1", 0.0, Profile(10.0, 1.0, 0.2), Profile(10.0, 1.0, 0.2), 0),
            Job("j2", 0.0, Profile(10.0, 1.0, 0.2), Profile(10.0, 1.0, 0.2), 0),
        ),
        instances=(
            ServingInstance("a0", 0, 1.0, 0.2, 1.2),
            ServingInstance("a1", 0, 1.0, 0.1, 2.5),
            ServingInstance("b0", 1, 1.0, 0.4, 1.4),
        ),
    )
    root_a = cand(p_a, (0, 0, 1, 1, 2, 2), (30.0, 40.0, 0.0, 10.0, 0.0, 10.0))
    idx_a = RootIndex(p_a, root_a)
    rng_a = RNGManager(11)
    while True:
        snap = rng_a.stream("I05:route").getstate()
        if rng_a.stream("I05:route").random() >= 0.9:
            break
    rng_check = RNGManager(11)
    rng_check.stream("I05:route").setstate(snap)
    batch_a = generate(
        idx_a, Frame((0.6, 0.4), (0.0, 0.0), root_a.evaluation.objectives), rng_check, mode="AB"
    )
    assert any(g.mode == "A" and g.track == "direct" for g in batch_a.groups)
    assert not idx_a._offer_cache and idx_a._by_machine is not None
