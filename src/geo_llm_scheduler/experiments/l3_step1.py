"""Collect actual GS4 triggers and replay independent counterfactual repairs."""

from __future__ import annotations

import gzip
import math
import pickle
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, ProblemInstance, Schedule
from geo_llm_scheduler.engine.evaluation import EvaluationGateway
from geo_llm_scheduler.engine.offspring import create_offspring
from geo_llm_scheduler.engine.run import RunResult
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments import s4_moead
from geo_llm_scheduler.experiments.component_search_v4 import offspring_factory
from geo_llm_scheduler.experiments.l3_rules import diagnose, specialist
from geo_llm_scheduler.experiments.runner import digest, solution
from geo_llm_scheduler.experiments.stage0a_outer_config import (
    PausableClock,
    ScriptedSwitchPolicy,
    run_stage0a_arm,
)
from geo_llm_scheduler.experiments.stage0b_catalog import STAGE0B_TEMPLATES
from geo_llm_scheduler.lsv2.billing import PowerProfile
from geo_llm_scheduler.lsv2.destroy_repair import TargetedDestroyRepair
from geo_llm_scheduler.lsv2.frontier import REF, FrozenFrame, nondominated
from geo_llm_scheduler.lsv2.guided_variation import (
    REINSERTION_FAILURE,
    GuidedOptions,
    GuidedVariation,
    PathRates,
)
from geo_llm_scheduler.moead.core import NormalizationContext, maximum
from geo_llm_scheduler.rl.state import preference
from geo_llm_scheduler.utils.numeric import EPS_NORM, TOL, identity
from geo_llm_scheduler.utils.rng import RNGManager

ARMS = ("DEFAULT", "FULL_M1", "FULL_M7")
ACTIONS = ("F", "C", "D", "F_BOUNDED")
REPAIR_ROOT = 91723
LOG_ROOT = 44309


@dataclass
class Reservoir:
    """Uniform per-cell sample without consuming the production random streams."""

    counts: dict[tuple[int, int], int]
    samples: dict[tuple[int, int], dict[str, Any]]

    def write(self, path: Path) -> None:
        """Serialize only final reservoir winners, with their final exposure counts."""
        with gzip.open(path, "wb", compresslevel=1) as stream:
            pickle.dump(self, stream, protocol=5)


def run_baseline(
    problem: ProblemInstance,
    arm: str,
    seed: int,
    seconds: float,
    calibration: dict,
    evidence: dict,
    *,
    key: str,
    collect: bool,
    generations: int | None = None,
    clock: Callable[[], float] = perf_counter,
    heartbeat: Callable[[dict], None] | None = None,
    candidate_sink: Callable[[Candidate], None] | None = None,
) -> tuple[RunResult, Reservoir]:
    """Run the adopted solver or frozen M1/M7 search with common native BILL4 initialization."""
    if arm not in ARMS:
        raise ValueError(f"Unknown Step 1a arm: {arm}")
    reservoirs = Reservoir({(s, d): 0 for s in range(3) for d in range(3)}, {})
    log_rng = RNGManager(LOG_ROOT).stream(f"{key}:{seed}:{arm}")
    clk = PausableClock(clock)
    stage_clock = clk if arm == "DEFAULT" else PausableClock(clk)
    slot: dict[str, Any] = {}
    tick = -10.0

    def observe(event: str, data: dict) -> None:
        nonlocal tick
        if event == "initialization":
            with stage_clock.paused():
                gw = data["gateway"]
                roster = [*data["population"], *gw.archive.members]
                for c in roster[:: max(1, len(roster) // 8)]:
                    if (
                        not c.evaluation.feasible
                        or evaluate(problem, c.genotype, c.schedule) != c.evaluation
                    ):
                        raise ValueError("Independent initialization exact audit failed")
                evidence["initialization_fingerprint"] = digest(
                    [
                        [solution(c) for c in data["population"]],
                        [solution(c) for c in gw.archive.members],
                    ]
                )
                evidence["initialization_elapsed_inclusive"] = data["elapsed"]
                if candidate_sink is not None:
                    original_sink = gw.candidate_sink

                    def sink(c: Candidate) -> None:
                        if original_sink is not None:
                            original_sink(c)
                        candidate_sink(c)

                    gw.candidate_sink = sink
        if event == "before_offspring" and collect:
            slot["elapsed"] = data["elapsed"]
            slot["stagnation"] = data["stagnation"][data["subproblem"]]
            slot["generation"] = data["generation"]
        if (
            heartbeat is not None
            and event in ("initialization", "offspring")
            and data["elapsed"] >= tick + 10
        ):
            tick = data["elapsed"]
            with stage_clock.paused():
                heartbeat({"elapsed": tick, "exact": data["gateway"].counts["exact"]})

    def sample(
        guided: GuidedVariation,
        population: list[Candidate],
        i: int,
        neighbors: tuple[int, ...],
        weights: tuple[tuple[float, float], ...],
        gateway: EvaluationGateway,
        streams: RNGManager,
        now: float,
    ) -> None:
        elapsed = float(slot["elapsed"])
        # The existing LS preference helper defines the three frozen weight bands.
        cell = min(2, int(3 * elapsed / seconds)), preference(i, len(population))
        with stage_clock.paused():
            reservoirs.counts[cell] += 1
            count = reservoirs.counts[cell]
            if log_rng.randrange(count) != 0:
                return
            if gateway.refine is not None:
                raise ValueError("Step 1 replay expects structural SSGS without a refine class")
            reservoirs.samples[cell] = {
                "cell": cell,
                "key": key,
                "arm": arm,
                "seed": seed,
                "ordinal": count,
                "population": tuple(population),
                "subproblem": i,
                "neighbors": neighbors,
                "lambdas": weights,
                "weight": weights[i],
                "ideal": gateway.ideal,
                "maximum": maximum(population),
                "archive": tuple(gateway.archive.members),
                "cache": gateway._decoded.copy(),
                "cache_size": gateway.decode_cache_size,
                "archive_attempts": gateway.archive.attempts,
                "archive_insertions": gateway.archive.insertions,
                "archive_peak_size": gateway.archive.peak_size,
                "config": guided.config,
                "options": guided.options,
                "rates": asdict(guided.rates),
                "route_elapsed": now - guided.t0,
                "elapsed": elapsed,
                "budget": seconds,
                "elapsed_fraction": elapsed / seconds,
                "remaining_fraction": max(0.0, 1 - elapsed / seconds),
                "stagnation": slot["stagnation"],
                "generation": slot["generation"],
                "guided_seconds": sum(b.seconds for b in guided.guided_bins),
                "attempts": sum(b.slots for b in guided.guided_bins),
                "successes": sum(b.successes for b in guided.guided_bins),
                "solver_rng": streams.snapshot(),
            }

    if arm == "DEFAULT":
        config = s4_moead.arm_config("GS4_GUIDED_RAND_SWITCH_D4", seed, seconds)
        if generations is not None:
            config = replace(config, generations=generations)
        result = s4_moead.run_arm(
            problem,
            "GS4_GUIDED_RAND_SWITCH_D4",
            config,
            calibration,
            evidence,
            observer=observe,
            clock=stage_clock,
            guided_attempt_observer=sample if collect else None,
        )
    else:
        result = run_stage0a_arm(
            problem,
            "S0-P0-LS1",
            seed,
            seconds,
            calibration,
            evidence,
            instance_id=key,
            probe=True,
            policy_override=ScriptedSwitchPolicy((arm[5:],), probe=True),
            observer=observe,
            clock=stage_clock,
            generations=generations,
            initialization_override="current_bill4",
            guided_attempt_observer=sample if collect else None,
        )
    evidence["observation_clock_excluded_seconds"] = stage_clock.paused_seconds
    return result, reservoirs


def _marginal(front: list[tuple[float, float]], point: tuple[float, float]) -> float:
    """Intersect the new 2D rectangle with just the already-covered staircase."""
    x, y = point
    if x >= REF or y >= REF:
        return 0.0
    area, left, height = 0.0, x, REF
    for u, v in front:
        if u >= REF or v <= y and u <= x:
            if v <= y and u <= x:
                return 0.0
            break
        if u > left:
            area += (u - left) * max(0.0, height - y)
            left = u
        height = min(height, v)
        if height <= y:
            return area
    return area + (REF - left) * max(0.0, height - y)


def _power_metrics(problem: ProblemInstance, candidate: Candidate) -> dict[str, float]:
    power = PowerProfile(problem, candidate.genotype.ms, candidate.schedule.starts)
    ev = candidate.evaluation
    if not (
        math.isclose(power.tou, ev.tou, abs_tol=TOL.cost, rel_tol=0)
        and math.isclose(power.demand(), sum(ev.demand), abs_tol=TOL.cost, rel_tol=0)
    ):
        raise ValueError("PowerProfile and exact evaluator disagree")
    return {
        "flow": ev.flow,
        "tou": ev.tou,
        "demand": sum(ev.demand),
        "bill": ev.bill,
        "active_union": sum(b - a for union in power.unions for a, b in union),
    }


def replay(
    problem: ProblemInstance,
    sample: dict[str, Any],
    exposure_count: int,
) -> list[dict[str, Any]]:
    """Evaluate four paired roots, cloning the original archive, LRU and route context per action."""
    i = int(sample["subproblem"])
    population = list(sample["population"])
    parent = population[i]
    weight = sample["weight"]
    ctx = NormalizationContext(sample["ideal"], sample["maximum"])
    span = (
        max(ctx.maximum[0] - ctx.ideal[0], EPS_NORM),
        max(ctx.maximum[1] - ctx.ideal[1], EPS_NORM),
    )
    frame = FrozenFrame(ctx.ideal, (ctx.ideal[0] + span[0], ctx.ideal[1] + span[1]))
    front = nondominated([frame.normalize(c.evaluation.objectives) for c in sample["archive"]])
    parent_metrics = _power_metrics(problem, parent)
    prepare = perf_counter()
    dx = diagnose(problem, parent)
    point = frame.normalize(parent.evaluation.objectives)
    nearest = sorted((math.dist(point, p) for p in front if p != point))[:2]
    features = {
        "lambda_f": weight[0],
        "remaining": sample["remaining_fraction"],
        "stagnation_generations": sample["stagnation"] / max(1, sample["generation"] + 1),
        "flow": point[0],
        "bill": point[1],
        "front_gap": sum(nearest),
        "guided_share": sample["guided_seconds"] / max(1e-9, sample["elapsed"]),
        "guided_ms_ratio": sample["guided_seconds"]
        * 1000
        / max(1, sample["attempts"])
        / {50: 6.81, 100: 10.76, 200: 21.50}.get(len(problem.jobs), 6.81),
        "recent_success": sample["successes"] / max(1, sample["attempts"]),
        "demand": dx.demand,
        "peak_gap": dx.peak_gap,
        "peak_upper": dx.peak_upper,
        "high_price_load": dx.high_price_load,
        "packable": dx.packing.score / max(1e-9, parent.evaluation.bill) if dx.packing else 0.0,
        "waiting": dx.waiting,
        "kv": dx.kv,
        "wait_concentration": dx.concentration,
        "idle_tail": dx.idle_tail,
        "available": dx.available,
    }
    feature_ms = (perf_counter() - prepare) * 1000
    identities = {identity(c) for c in (*population, *sample["archive"])}
    for genotype, (schedule, ev) in sample["cache"].items():
        if ev.feasible:
            identities.add(identity(Candidate(genotype, schedule, ev)))

    def tracked_deltas(c: Candidate) -> dict[str, float]:
        return {k: value - parent_metrics[k] for k, value in _power_metrics(problem, c).items()}

    rows: list[dict[str, Any]] = []
    cell = sample["cell"]
    # Use independent namespaces and common roots across all arms in the block.
    streams = RNGManager(REPAIR_ROOT)
    label = f"{sample['key']}:{sample['arm']}:{sample['seed']}:{cell}"
    ordinary = (
        create_offspring
        if sample["arm"] == "DEFAULT"
        else offspring_factory(STAGE0B_TEMPLATES["M1"])
    )
    for repeat in range(4):
        root = streams.stream(f"root:{label}:{repeat}").getrandbits(128)
        order = list(ACTIONS)
        streams.stream(f"order:{label}:{repeat}").shuffle(order)
        for action in order:
            archive = Archive()
            archive.members = list(sample["archive"])
            archive.attempts, archive.insertions, archive.peak_size = (
                sample["archive_attempts"],
                sample["archive_insertions"],
                sample["archive_peak_size"],
            )
            gateway = EvaluationGateway(problem, archive, None, sample["cache_size"])
            gateway._decoded = sample["cache"].copy()
            gateway.ideal = sample["ideal"]
            repair_rng = RNGManager(root)
            config = sample["config"]
            options: GuidedOptions = sample["options"]
            guided = GuidedVariation(config, options, timer=lambda: 0.0)
            guided.rates = PathRates(**sample["rates"])
            rng = repair_rng.stream("F3:destroy")
            start = perf_counter()
            operator: TargetedDestroyRepair | None
            if action in ("F", "F_BOUNDED"):
                mode = guided.mode_for(preference(i, len(population)), rng)
                operator = guided.native_repair(
                    population, i, sample["neighbors"], sample["lambdas"], gateway, mode
                )
                operator.record_timetable_schedule = True
                if action == "F_BOUNDED":
                    operator.bounded_paths, operator.paths_k, operator.slots_k = True, 2, 2
            else:
                operator = specialist(action, dx, weight, span)
            setup_ms = (perf_counter() - start) * 1000
            reason = None
            proposal_start = perf_counter()
            batch = None
            if operator is None:
                reason = "ineligible"
            else:
                try:
                    batch = operator.propose(problem, parent, 1, config, rng)
                except ValueError as exc:
                    if REINSERTION_FAILURE not in str(exc):
                        raise
                    reason = "no_reinsertion"
            proposal_ms = (perf_counter() - proposal_start) * 1000
            if batch is not None and not batch.proposals:
                reason = "unchanged"
            success = reason is None
            eval_start = perf_counter()
            if success:
                assert batch is not None
                c = gateway.evaluate(batch.proposals[0].genotype)
            else:
                c = ordinary(population, i, sample["neighbors"], config, gateway, repair_rng)
            eval_ms = (perf_counter() - eval_start) * 1000
            full_ms = setup_ms + proposal_ms + eval_ms + (feature_ms if action in ("C", "D") else 0)
            if (
                not c.evaluation.feasible
                or evaluate(problem, c.genotype, c.schedule) != c.evaluation
            ):
                raise ValueError("Counterfactual candidate failed fresh exact audit")
            dg = ctx.scalar(parent, weight) - ctx.scalar(c, weight) if success else 0.0
            dh = _marginal(front, frame.normalize(c.evaluation.objectives)) if success else 0.0
            plan = None
            if success:
                assert batch is not None
                proposed = batch.instrumentation["timetable"][0]
                schedule = Schedule(tuple(proposed["starts"]))
                ev = evaluate(problem, c.genotype, schedule)
                if not ev.feasible:
                    raise ValueError("Repair plan failed exact audit")
                plan = tracked_deltas(Candidate(c.genotype, schedule, ev))
                if not math.isclose(proposed["bill"], ev.bill, abs_tol=TOL.cost, rel_tol=0):
                    raise ValueError("Repair ranking ledger failed exact audit")
            actual = tracked_deltas(c)
            counts = gateway.counts
            rows.append(
                {
                    "instance": sample["key"],
                    "arm": sample["arm"],
                    "seed": sample["seed"],
                    "cell": cell,
                    "ordinal": sample["ordinal"],
                    "exposure_count": exposure_count,
                    "selection_probability": 1 / exposure_count,
                    "action": action,
                    "repeat": repeat,
                    "repair_root": str(root),
                    "order": order,
                    "eligible": operator is not None,
                    "fallback": reason,
                    "features": features,
                    "parent_score": ctx.scalar(parent, weight),
                    "delta_g": dg,
                    "delta_h": dh,
                    "positive": dg > TOL.scalar,
                    "cost_positive": success and actual["bill"] < -TOL.cost,
                    "plan": plan,
                    "decoded": actual if success else None,
                    "fallback_decoded": actual if not success else None,
                    "decoded_minus_plan": {k: actual[k] - v for k, v in plan.items()}
                    if plan
                    else None,
                    "exact": counts["exact"],
                    "cache_hit": counts["ssgs_cache_hits"] > 0,
                    "fresh_ssgs": counts["ssgs"] - counts["ssgs_cache_hits"],
                    "unique": identity(c) not in identities,
                    "child": digest(solution(c)),
                    "feature_ms": feature_ms,
                    "setup_ms": setup_ms,
                    "proposal_ms": proposal_ms,
                    "gateway_ms": eval_ms,
                    "ssgs_ms": 1000 * gateway.seconds["ssgs"],
                    "exact_ms": 1000 * gateway.seconds["exact"],
                    "total_ms": full_ms,
                }
            )
    return rows
