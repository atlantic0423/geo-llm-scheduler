"""Verify Stage 2 interventions against the original EST search path."""

from dataclasses import replace
from random import Random

import pytest
from test_neural_spatial import make_problem

from geo_llm_scheduler.neural_timing.space_policy import (
    MacroAction,
    RegionSignal,
    RegionTransfer,
    SpatialFeedback,
    StateTrigger,
)
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.neural_timing.spatial_search import search_spatial


def test_state_trigger_uses_progress_and_cost_without_wall_jitter() -> None:
    feedback = SpatialFeedback()
    feedback.regions = (
        RegionSignal(0, 1.0, 0.9, 1.0, 1.0),
        RegionSignal(1, 2.0, 0.2, 0.5, 0.5),
    )
    policy = StateTrigger()
    assert policy.choose(feedback.state(0, 32)) == MacroAction(0)
    dull = replace(
        feedback.state(0, 32),
        regions=(replace(feedback.regions[0], offpeak_discount=0.5), feedback.regions[1]),
    )
    assert policy.choose(dull) is None
    feedback.update(0, 33, "macro", False, 100, 0.2)
    feedback.update(1, 34, "micro", True, 10, 0.01)
    assert policy.choose(feedback.state(256, 290)) is None
    late = feedback.state(1100, 1200)
    assert late.exact_work_ratio == 10.0
    assert policy.choose(late) == MacroAction(1)
    assert policy.choose(replace(late, macro_evaluation_s=5.0)) == MacroAction(1)
    feedback.update(1100, 1201, "macro", True, 100, 0.3)
    assert policy.choose(feedback.state(1105, 1210)) is None
    assert policy.choose(feedback.state(1230, 1236)) == MacroAction(2)


def test_macro_action_can_control_the_receiving_region() -> None:
    from geo_llm_scheduler.neural_timing.curve_union import SkeletonCurve

    domain = SpatialDomain(make_problem())
    parent = SkeletonCurve((0, 1) * 12, ((1.0, 2.0),))
    proposal = RegionTransfer().macro(domain, (parent,), MacroAction(0, 1), Random(5))
    assert proposal.receiver == 1 and proposal.template == 0
    assert proposal.mutation is not None and domain.valid(proposal.mutation.ms)
    assert all(domain.regions[m] == 1 for m in proposal.mutation.ms)
    missing = RegionTransfer().macro(domain, (parent,), MacroAction(0, 90), Random(5))
    assert missing.receiver is None and missing.mutation is None


def test_logical_exact_budget_matches_original_prefix_and_isolates_reclaim() -> None:
    pytest.importorskip("_neural_timing")
    problem = make_problem()

    def run(
        *,
        exact: int | None = None,
        draws: int | None = None,
        reclaim: bool = False,
        compact: bool = False,
        on_change=None,
    ):
        ticks = iter(range(10_000_000))

        def clock():
            return next(ticks) / 1000

        def tail(problem, archive, rng, elapsed, cutoff):
            assert elapsed() < cutoff
            return archive, {"exact": 0}, []

        return search_spatial(
            problem,
            817,
            100.0,
            clock=clock,
            est_only=True,
            terminal_polish=True,
            terminal_pass=tail,
            spatial_proposer=RegionTransfer(),
            spatial_exact_limit=exact,
            max_proposals=draws,
            diagnostic_tail_seconds=0.15,
            reclaim_tail=reclaim,
            compact_seen=compact,
            on_front_change=on_change,
        )

    capped = run(exact=65)
    original = run(draws=len(capped["proposal_trace"]))
    assert capped["stop"] == "exact_limit"
    assert capped["exact_scoring_count"] == capped["terminal"]["prefix_exact"] == 65
    assert original["initialization"] == capped["initialization"]
    assert original["archive"] == capped["terminal"]["before"]["archive"]
    assert [p["child"] for p in original["proposal_trace"]] == [
        p["child"] for p in capped["proposal_trace"]
    ]
    resumed = run(exact=65, reclaim=True)
    tail = resumed["terminal"]
    assert capped["terminal"]["after"]["archive"] == tail["after"]["archive"]
    assert tail["reclaimed_exact"] > 0
    assert tail["reclaimed_prefix_exact"] == 65
    assert all(row["elapsed_s"] < tail["deadline_s"] for row in resumed["history"])
    streamed = []
    compact = run(exact=65, reclaim=True, compact=True, on_change=streamed.append)
    assert compact["history"] == []
    assert streamed == resumed["history"]
    for key in ("archive", "library", "initialization", "counts", "action_families", "terminal"):
        assert compact[key] == resumed[key]
    for a, b in zip(compact["proposal_trace"], resumed["proposal_trace"], strict=True):
        assert (a["child"], a["outcome"]) == (b["child"], b["outcome"])


@pytest.mark.parametrize("exact_limit", [100, None])
def test_state_guard_blocks_only_macro_parent_replacement(
    monkeypatch: pytest.MonkeyPatch, exact_limit: int | None
) -> None:
    pytest.importorskip("_neural_timing")
    from geo_llm_scheduler.neural_timing import spatial_search
    from geo_llm_scheduler.neural_timing.curve_union import LibraryChoice, update_library
    from geo_llm_scheduler.neural_timing.space_policy import SpaceState

    class ProbeOnce:
        def choose(self, state: SpaceState) -> MacroAction | None:
            return MacroAction(0) if state.draws == 0 else None

    def run(protect: bool):
        calls = 0

        def force_first_tie(members, child, frame, capacity):
            nonlocal calls
            observed = update_library(members, child, frame, capacity)
            calls += 1
            if calls == 1:
                assert len(members) == capacity
                return LibraryChoice(
                    (*members[1:], child),
                    observed.frame,
                    members[0].ms,
                    (*observed.contributions[:-1], 0.0),
                    (1,),
                )
            return observed

        monkeypatch.setattr(spatial_search, "update_library", force_first_tie)
        return search_spatial(
            make_problem(),
            817,
            15.0,
            capacity=4,
            max_proposals=1,
            est_only=True,
            terminal_polish=True,
            spatial_exact_limit=exact_limit,
            macro_selector=ProbeOnce(),
            protect_macro_parent_slots=protect,
        )

    baseline, guarded = run(False), run(True)
    first = baseline["proposal_trace"][0]
    probe = guarded["proposal_trace"][0]
    assert first["family"] == probe["family"] == "macro"
    assert first["child"] == probe["child"]
    assert first["outcome"] == "retained"
    assert probe["outcome"] == "rejected" and probe["parent_guard_rejected"]
    assert guarded["archive"] == baseline["archive"]
    assert guarded["search_frame"] == baseline["search_frame"]
    assert guarded["library"] != baseline["library"]
