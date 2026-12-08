"""Stage 1 reference comparisons and isolated-clock regression tests."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import (
    Candidate,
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
from geo_llm_scheduler.lsv2.residual_circuit import (
    Frame,
    Group,
    Move,
    RootIndex,
    assignment_bound,
    generate,
    materialize,
)
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.scheduling.ssgs import decode
from geo_llm_scheduler.utils.rng import RNGManager
from research.i05.bridge import ActiveClock, Pending, ProposalRouter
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
