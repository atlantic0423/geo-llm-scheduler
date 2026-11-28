"""L3 initialization, native GS4, physical targets, and replay isolation."""

import gzip
import pickle
from dataclasses import replace
from itertools import product

import pytest
from test_component_search_v4 import CAL, panel

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.config import Config
from geo_llm_scheduler.domain.models import Candidate, Genotype, Job, PowerModel, Profile, Schedule
from geo_llm_scheduler.engine.evaluation import EvaluationGateway
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.l3_campaign import BUDGETS, _matrix
from geo_llm_scheduler.experiments.l3_rules import diagnose, specialist
from geo_llm_scheduler.experiments.l3_statistics import analyze
from geo_llm_scheduler.experiments.l3_step1 import ARMS, Reservoir, _marginal, replay, run_baseline
from geo_llm_scheduler.lsv2.billing import PowerProfile
from geo_llm_scheduler.lsv2.frontier import FrozenFrame, nondominated
from geo_llm_scheduler.lsv2.guided_variation import GuidedOptions, GuidedVariation
from geo_llm_scheduler.moead.core import weights
from geo_llm_scheduler.utils.rng import RNGManager


def test_step1_matrix_and_cluster_pairing():
    a, b = _matrix(0), _matrix(1)
    assert len(a) == len(b) == 72
    assert sum(BUDGETS[t.size] for t in a + b) == 56 * 3600
    assert not {t.key for t in a} & {t.key for t in b}
    for tasks in (a, b):
        for instance, seed in {(t.instance, t.seed) for t in tasks}:
            assert {t.arm for t in tasks if (t.instance, t.seed) == (instance, seed)} == set(ARMS)
    assert analyze([], [])["step1b_mother_rows"] == 0


@pytest.mark.parametrize("arm", ("DEFAULT", "FULL_M1"))
def test_collection_is_invisible_to_actual_solver(arm, tmp_path):
    problem = panel()
    outputs = []
    for collect in (False, True):
        sequence = []
        meta = {}
        run, snapshots = run_baseline(
            problem,
            arm,
            19,
            30,
            CAL,
            meta,
            key="n",
            collect=collect,
            generations=5,
            clock=lambda: 0.0,
            candidate_sink=lambda c: sequence.append(c.genotype),
        )
        f = [(c.evaluation.flow, c.evaluation.bill) for c in run.archive.members]
        outputs.append((sequence, run.population, run.archive.members, run.gateway.counts, f))
        assert bool(snapshots.samples) == collect
        if collect:
            assert sum(snapshots.counts.values()) > 0
            path = tmp_path / "reservoir.pkl.gz"
            snapshots.write(path)
            assert isinstance(pickle.load(gzip.open(path, "rb")), Reservoir)
            pick = next(iter(snapshots.samples.values()))
            before = pickle.dumps(pick)
            rows = replay(problem, pick, snapshots.counts[pick["cell"]])
            assert pickle.dumps(pick) == before
            assert len(rows) == 16
            assert len({r["repair_root"] for r in rows}) == 4
            for repeat in range(4):
                assert len({r["repair_root"] for r in rows if r["repeat"] == repeat}) == 1
                assert sum(r["exact"] for r in rows if r["repeat"] == repeat) == 4
    assert outputs[0] == outputs[1]


def test_f_uses_identical_mode_width_and_genotype():
    problem = panel()
    population = run_baseline(
        problem,
        "DEFAULT",
        21,
        30,
        CAL,
        {},
        key="n",
        collect=False,
        generations=1,
        clock=lambda: 0.0,
    )[0].population
    config = Config()
    options = GuidedOptions(probability=1.0, direction_aware=False, destroy_count=4)
    a, b = (EvaluationGateway(problem, Archive(), decode_cache_size=4) for _ in range(2))
    solver = GuidedVariation(config, options)
    direct = GuidedVariation(config, options)
    w, neighbors = weights(len(population)), tuple(range(2))
    streams = RNGManager(893)
    expected = solver(population, 0, neighbors, w, a, streams)
    ref = RNGManager(893)
    rng = ref.stream("F3:destroy")
    mode = direct.mode_for(0, rng)
    native = direct.native_repair(population, 0, neighbors, w, b, mode)
    assert (native.paths_k, native.slots_k, native.weight) == (4, 3, (0.5, 0.5))
    proposal = native.propose(problem, population[0], 1, config, rng)
    child = b.evaluate(proposal.proposals[0].genotype) if proposal.proposals else None
    assert expected == child
    assert a.counts == b.counts
    assert a.archive.members == b.archive.members
    assert streams.stream("F3:destroy").getstate() == rng.getstate()


def test_specialists_check_busy_floor_and_exact_without_future_results(monkeypatch):
    template = panel()
    problem = replace(
        template,
        instances=tuple(replace(m, region=0) for m in template.instances[:2]),
        jobs=tuple(Job(str(i), 0, Profile(10, 0.4, 1), Profile(10, 0.4, 1), 0) for i in range(3)),
        power_model=PowerModel(0.4, 1.0, 0.25),
    )
    g = Genotype((0, 0, 1, 1, 0, 0), (0, 1, 0, 1, 2, 2))
    p = Schedule((0, 10, 0, 10, 15, 25))
    ev = evaluate(problem, g, p)
    assert ev.feasible
    parent = Candidate(g, p, ev)
    assert sum(b - a for u in PowerProfile(problem, g.ms, p.starts).unions for a, b in u) == 55
    with monkeypatch.context() as m:
        m.setattr(
            EvaluationGateway,
            "evaluate",
            lambda *_a, **_k: pytest.fail("prescreen evaluated a child"),
        )
        state = diagnose(problem, parent)
    assert state.power.bill() == pytest.approx(ev.bill)
    assert state.packing is not None
    assert state.congested is not None
    for action in ("C", "D"):
        operator = specialist(action, state, (0.5, 0.5), (50, 1))
        assert operator is not None
        assert len(operator.targets) == 2
        assert (operator.paths_k, operator.slots_k) == (2, 2)
        result = operator.propose(problem, parent, 1, Config(), RNGManager(12).stream(action))
        for proposal in result.proposals:
            cand = EvaluationGateway(problem, Archive()).evaluate(proposal.genotype)
            assert cand.evaluation.feasible
            assert evaluate(problem, cand.genotype, cand.schedule) == cand.evaluation


def test_marginal_matches_full_hv():
    f = [(0.1, 0.9), (0.3, 0.6), (0.8, 0.2), (1.3, 0)]
    frame = FrozenFrame((0, 0), (1, 1))
    for p in product((-0.1, 0.1, 0.4, 0.9, 1.3), repeat=2):
        assert _marginal(nondominated(f), p) == pytest.approx(frame.hv_gain(f, [p]))
