"""Run orchestration for the exact-evaluated plain MOEA/D reference baseline."""

from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import Any, Callable

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.config import Config
from geo_llm_scheduler.domain.models import Candidate, Genotype, ProblemInstance
from geo_llm_scheduler.engine.evaluation import EvaluationCapReached, EvaluationGateway
from geo_llm_scheduler.engine.offspring import create_offspring
from geo_llm_scheduler.engine.trajectory import improve
from geo_llm_scheduler.engine.trigger import triggered
from geo_llm_scheduler.initialization.generators import initial_genotypes
from geo_llm_scheduler.io.validation import validate_problem
from geo_llm_scheduler.macrosearch.adaptive import AdaptiveBudget
from geo_llm_scheduler.moead.core import (
    NormalizationContext,
    maximum,
    neighborhoods,
    replace_neighbors,
    weights,
)
from geo_llm_scheduler.moead.replacement import replacement_neighborhood
from geo_llm_scheduler.operators.base import Operator
from geo_llm_scheduler.rl.controller import Controller
from geo_llm_scheduler.utils.numeric import TOL, less
from geo_llm_scheduler.utils.rng import RNGManager


@dataclass
class RunResult:
    """Final population, archive and reproducibility trace for a single run."""

    population: list[Candidate]
    archive: Archive
    gateway: EvaluationGateway
    trace: list[dict]
    elapsed: float
    controller: Controller
    termination_reason: str
    adaptive: AdaptiveBudget | None = None
    offspring_count: int = 0
    observer_seconds: float = 0.0


def run(
    problem: ProblemInstance,
    config: Config,
    initial: list[Genotype] | None = None,
    *,
    retain_trace: bool = True,
    observer: Callable[[str, dict], None] | None = None,
    operator_overrides: dict[int, Operator] | None = None,
    initializer: Callable[[EvaluationGateway, RNGManager], list[Candidate]] | None = None,
    trajectory_override: Callable[..., tuple[Candidate, list[dict]]] | None = None,
    offspring_transform: Callable[[Candidate, bool, EvaluationGateway, RNGManager], Candidate]
    | None = None,
    safe_boundary_deadline: bool = False,
    budget_excluded_seconds: Callable[[], float] | None = None,
    generation_transform: Callable[
        [int, list[Candidate], EvaluationGateway, RNGManager, list[int]], None
    ]
    | None = None,
    interleave: Callable[
        [list[Candidate], EvaluationGateway, RNGManager, Callable[[], float]], None
    ]
    | None = None,
    guided_offspring: Callable[
        [
            list[Candidate],
            int,
            tuple[int, ...],
            tuple[tuple[float, float], ...],
            EvaluationGateway,
            RNGManager,
        ],
        Candidate | None,
    ]
    | None = None,
    ordinary_path: Callable[[Callable[[], Candidate]], Candidate] | None = None,
    offspring_factory: Callable[..., Candidate] | None = None,
    replacement_sorter: Callable[..., tuple[int, ...]] | None = None,
    post_replacement: Callable[
        [
            list[Candidate],
            Candidate,
            tuple[int, ...],
            tuple[tuple[float, float], ...],
            EvaluationGateway,
            RNGManager,
        ],
        None,
    ]
    | None = None,
    traversal: Callable[
        [
            int,
            list[Candidate],
            tuple[tuple[float, float], ...],
            EvaluationGateway,
            RNGManager,
        ],
        list[int],
    ]
    | None = None,
    topology: Callable[
        [tuple[tuple[float, float], ...], int],
        tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]],
    ]
    | None = None,
    clock: Callable[[], float] | None = None,
    pre_interleave: Callable[[dict[str, Any]], bool | None] | None = None,
    slot_neighborhoods: Callable[[], tuple[tuple[int, ...], ...]] | None = None,
    replacement_cap_provider: Callable[[], int] | None = None,
    resume_state: dict[str, Any] | None = None,
    initial_elapsed: float = 0.0,
) -> RunResult:
    """Execute generations; optional synchronous observers never own algorithm RNGs.

    ``retain_trace=False`` omits historical snapshots without trimming the archive.
    Observer work is included in the engine wall-clock budget.
    ``offspring_factory`` optionally builds the ordinary child under the same
    path timer. ``replacement_sorter`` orders the birth neighborhood using the
    frozen comparison context; callers must return a permutation of that scope.
    Omitting these v4 seams retains the historical factory and replacement RNG.
    A custom initializer runs inside that same clock and owns gateway dispatch;
    it is mutually exclusive with precomputed genotype input.
    ``trajectory_override`` is an explicit research seam for Polish-only studies;
    omitted callbacks preserve the original trajectory and RNG behavior.
    ``offspring_transform`` is an optional charged post-trajectory research seam
    for both selected and unselected offspring; it runs before replacement.
    ``safe_boundary_deadline`` rechecks after a potentially blocking observer;
    only explicit online-policy callers opt in, preserving historical controls.
    ``budget_excluded_seconds`` optionally reports cumulative synchronous API
    blocking time. Only deadline/progress calculations subtract it; result and
    observer elapsed values remain actual wall time. Initialization is charged.
    ``generation_transform`` is an opt-in charged round-boundary research seam.
    It runs only after a complete traversal and may refine the current population.
    Omitting it preserves the original child trigger, replacement and RNG path.
    ``interleave`` is an opt-in charged research seam called before every offspring
    slot with the population, gateway, streams and the budget clock. It may run
    its own search on separately named streams and replace population members;
    the deadline is rechecked after it returns. Omitting it preserves every path.
    ``guided_offspring`` is an opt-in variation-routing seam called with
    ``(population, subproblem, neighbors, lambdas, gateway, streams)`` right before
    the usual crossover-plus-mutation child. It may return an exact-evaluated child
    (used instead) or ``None`` to fall back to the unchanged variation path. It owns
    its streams; omitting it creates no stream and preserves every draw.
    ``ordinary_path`` is an opt-in observation seam around the usual variation child:
    it receives a thunk that builds and exact-evaluates that child and must return
    its result (it may time or count it, but must not consume algorithm streams).
    The engine reads no clock for it; omitting it preserves every path.
    ``post_replacement`` is an opt-in charged research seam called after the usual
    replacement with ``(population, child, replacement order, lambdas, gateway,
    streams)``; it may evaluate candidates and replace members. Omitting it
    preserves every path.
    ``traversal`` is an opt-in charged research seam called at every generation
    start with ``(generation, population, lambdas, gateway, streams)``; it returns
    the subproblem indices to visit this generation (any length, repeats allowed)
    and owns its streams. Omitting it keeps the shuffled full traversal and its draw.
    ``topology`` is an opt-in research seam called once with ``(lambdas,
    neighborhood size)``; it returns each subproblem's mating/replacement
    neighborhood and its global mating pool (used instead of the whole population
    when the neighbor-probability draw fails). It draws no random numbers.
    Omitting it keeps the Euclidean neighborhoods and the whole-population pool.
    """
    if resume_state is not None and (initial is not None or initializer is not None):
        raise ValueError("Cannot supply initial genotypes or initializer when resuming")
    if initial is not None and initializer is not None:
        raise ValueError("Choose initial genotypes or a charged initializer")
    validate_problem(problem)

    _clock = perf_counter if clock is None else clock

    elapsed_offset = (
        float(initial_elapsed) if resume_state is None else float(resume_state["elapsed"])
    )
    if not isfinite(elapsed_offset) or elapsed_offset < 0:
        raise ValueError("Invalid initial elapsed time")
    begin = _clock()

    def budget_elapsed() -> float:
        wall = elapsed_offset + (_clock() - begin)
        excluded = 0.0 if budget_excluded_seconds is None else budget_excluded_seconds()
        if not isfinite(excluded) or excluded < 0 or excluded > wall:
            raise ValueError("Invalid excluded API time")
        return wall - excluded

    observer_seconds = 0.0 if resume_state is None else float(resume_state["observer_seconds"])

    observe_candidate: Callable[[Candidate], None] | None = None
    if observer is not None:

        def _observe_candidate(candidate: Candidate) -> None:
            nonlocal observer_seconds
            tick = _clock()
            assert observer is not None
            observer(
                "candidate",
                {
                    "candidate": candidate,
                    "gateway": gateway,
                    "elapsed": elapsed_offset + (_clock() - begin),
                },
            )
            observer_seconds += _clock() - tick

        setattr(_observe_candidate, "_is_engine_observer_sink", True)
        observe_candidate = _observe_candidate

    if resume_state is None:
        streams = RNGManager(config.seed)
        gateway = EvaluationGateway(
            problem, Archive(), config.exact_evaluation_cap, config.decode_cache_size
        )
        if observe_candidate is not None:
            gateway.candidate_sink = observe_candidate
        adaptive = (
            AdaptiveBudget()
            if config.budget_policy in ("coverage_v2", "severity_v2", "sequential")
            else None
        )
        initialization_start = _clock()
        population = (
            initializer(gateway, streams)
            if initializer is not None
            else [
                gateway.evaluate(g, origin="initialization")
                for g in (
                    initial
                    if initial is not None
                    else initial_genotypes(problem, config, streams.stream("initialization"))
                )
            ]
        )
        if len(population) != config.population:
            raise ValueError("Frozen initialization size does not match population")
        gateway.seconds["initialization"] += _clock() - initialization_start
        lambdas = weights(config.population)
        pools: tuple[tuple[int, ...], ...] | None = None
        if topology is None:
            neighbors = neighborhoods(lambdas, config.neighborhood)
        else:
            neighbors, pools = topology(lambdas, config.neighborhood)
            if len(neighbors) != config.population or len(pools) != config.population:
                raise ValueError("Topology must cover every subproblem")
        trace: list[dict] = []
        controller = Controller(config)
        stagnation = [0] * config.population
        processed = 0
        start_generation = 0
        resume_order: list[int] | None = None
        start_cursor = 0
    else:
        streams = resume_state["streams"]
        gateway = resume_state["gateway"]
        adaptive = resume_state["adaptive"]
        population = resume_state["population"]
        trace = list(resume_state.get("trace", []))
        controller = resume_state["controller"]
        stagnation = resume_state["stagnation"]
        processed = int(resume_state["processed"])
        start_generation = int(resume_state["generation"])
        resume_order = list(resume_state["order"])
        start_cursor = int(resume_state["cursor"])
        lambdas = weights(config.population)
        pools = None
        if topology is None:
            neighbors = neighborhoods(lambdas, config.neighborhood)
        else:
            neighbors, pools = topology(lambdas, config.neighborhood)
            if len(neighbors) != config.population or len(pools) != config.population:
                raise ValueError("Topology must cover every subproblem")
        rebind_sink = resume_state.get("rebind_candidate_sink")
        if callable(rebind_sink):
            gateway.candidate_sink = rebind_sink(observe_candidate)
        else:
            previous_sink = gateway.candidate_sink
            if getattr(previous_sink, "_is_engine_observer_sink", False):
                previous_sink = getattr(previous_sink, "_previous_sink", None)
            if observe_candidate is None:
                gateway.candidate_sink = previous_sink
            elif previous_sink is None:
                gateway.candidate_sink = observe_candidate
            else:

                def _chained_sink(candidate: Candidate) -> None:
                    previous_sink(candidate)
                    assert observe_candidate is not None
                    observe_candidate(candidate)

                setattr(_chained_sink, "_is_engine_observer_sink", True)
                setattr(_chained_sink, "_previous_sink", previous_sink)
                gateway.candidate_sink = _chained_sink

    def observe(event: str, extra: dict) -> None:
        nonlocal observer_seconds
        if observer is not None:
            tick = _clock()
            observer(
                event,
                {
                    "population": population,
                    "gateway": gateway,
                    "controller": controller,
                    "streams": streams,
                    "stagnation": stagnation,
                    "elapsed": elapsed_offset + (_clock() - begin),
                    **extra,
                },
            )
            observer_seconds += _clock() - tick

    if resume_state is None:
        observe("initialization", {})
    elif resume_state.get("on_ready") is not None:
        resume_state["on_ready"]()

    def finish(reason: str) -> RunResult:
        return RunResult(
            population,
            gateway.archive,
            gateway,
            trace,
            elapsed_offset + (_clock() - begin),
            controller,
            reason,
            adaptive,
            processed,
            observer_seconds,
        )

    for generation in range(start_generation, config.generations):
        if generation == start_generation and resume_order is not None:
            order = resume_order
            cursor_start = start_cursor
        elif traversal is None:
            order = list(range(config.population))
            streams.stream("traversal").shuffle(order)
            cursor_start = 0
        else:
            order = traversal(generation, population, lambdas, gateway, streams)
            if not all(0 <= i < config.population for i in order):
                raise ValueError("Traversal returned an invalid subproblem")
            cursor_start = 0
        for cursor in range(cursor_start, len(order)):
            i = order[cursor]
            if config.seconds is not None and budget_elapsed() >= config.seconds:
                return finish("time_budget")
            if (
                config.exact_evaluation_cap is not None
                and gateway.counts["exact"] >= config.exact_evaluation_cap
            ):
                return finish("exact_evaluation_cap")
            if pre_interleave is not None:
                stop_at_boundary = pre_interleave(
                    {
                        "generation": generation,
                        "cursor": cursor,
                        "order": order,
                        "subproblem": i,
                        "population": population,
                        "gateway": gateway,
                        "streams": streams,
                        "stagnation": stagnation,
                        "processed": processed,
                        "controller": controller,
                        "adaptive": adaptive,
                        "trace": trace,
                        "observer_seconds": observer_seconds,
                        "elapsed": budget_elapsed(),
                        "budget_elapsed": budget_elapsed,
                    }
                )
                if stop_at_boundary is True:
                    return finish("checkpoint_boundary")
            slot_neighbors = neighbors if slot_neighborhoods is None else slot_neighborhoods()
            if interleave is not None:
                try:
                    interleave(population, gateway, streams, budget_elapsed)
                except EvaluationCapReached:
                    return finish("exact_evaluation_cap")
                if config.seconds is not None and budget_elapsed() >= config.seconds:
                    return finish("time_budget")
            streams.stream("variation")
            observe("before_offspring", {"generation": generation, "subproblem": i})
            if (
                safe_boundary_deadline
                and config.seconds is not None
                and budget_elapsed() >= config.seconds
            ):
                return finish("time_budget")

            def observe_structure(event: str, values: dict) -> None:
                nonlocal observer_seconds
                tick = _clock()
                payload = {
                    "generation": generation,
                    "subproblem": i,
                    "weight": lambdas[i],
                    "context": values.get("context")
                    or NormalizationContext(gateway.ideal, maximum(population)),
                    **values,
                }
                observer_seconds += _clock() - tick
                observe(event, payload)

            guided_child = (
                guided_offspring(population, i, slot_neighbors[i], lambdas, gateway, streams)
                if guided_offspring is not None
                else None
            )
            if guided_child is not None:
                child = guided_child
            else:

                def ordinary_child(i: int = i) -> Candidate:
                    return (offspring_factory or create_offspring)(
                        population,
                        i,
                        slot_neighbors[i],
                        config,
                        gateway,
                        streams,
                        observer=observe_structure if observer is not None else None,
                        global_pool=pools[i] if pools is not None else None,
                    )

                child = ordinary_path(ordinary_child) if ordinary_path else ordinary_child()
            offspring_route = child.origin
            context = NormalizationContext(gateway.ideal, maximum(population))
            previous = population[i]
            steps: list[dict] = []
            hit = False
            before_search = child
            if config.method == "full":
                gateway.counts["trigger_attempts"] += 1
                hit = triggered(
                    child, previous, i, lambdas, context, config, streams.stream("trigger")
                )
                if hit:
                    gateway.counts["trigger_hits"] += 1
                    progress = (generation * config.population + processed % config.population) / (
                        config.generations * config.population
                    )
                    if config.seconds is not None:
                        progress = min(1.0, budget_elapsed() / config.seconds)
                    elif config.exact_evaluation_cap is not None:
                        progress = min(1.0, gateway.counts["exact"] / config.exact_evaluation_cap)
                    try:
                        child, steps = (trajectory_override or improve)(
                            child,
                            i,
                            stagnation[i],
                            progress,
                            lambdas,
                            maximum(population),
                            gateway,
                            controller,
                            config,
                            streams,
                            population,
                            adaptive,
                            observer=observe_structure if observer is not None else None,
                            operator_overrides=operator_overrides,
                        )
                    except EvaluationCapReached:
                        return finish("exact_evaluation_cap")
            if offspring_transform is not None:
                try:
                    child = offspring_transform(child, hit, gateway, streams)
                except EvaluationCapReached:
                    return finish("exact_evaluation_cap")
            if hit:
                final_context = NormalizationContext(gateway.ideal, maximum(population))
                if less(
                    final_context.scalar(child, lambdas[i]),
                    final_context.scalar(before_search, lambdas[i]),
                    TOL.scalar,
                ):
                    gateway.counts["trigger_successes"] += 1
            context = NormalizationContext(gateway.ideal, maximum(population))
            replacement_order = (
                replacement_sorter(population, child, slot_neighbors[i], lambdas, context)
                if replacement_sorter is not None
                else replacement_neighborhood(
                    config.replacement_policy, i, child, slot_neighbors, lambdas, context, streams
                )
            )
            observe(
                "before_replacement",
                {
                    "candidate": child,
                    "context": context,
                    "neighbors": replacement_order,
                    "generation": generation,
                    "subproblem": i,
                },
            )
            cap = (
                config.replacement_cap
                if replacement_cap_provider is None
                else replacement_cap_provider()
            )
            replaced = replace_neighbors(
                population, child, replacement_order, lambdas, context, cap
            )
            if post_replacement is not None:
                try:
                    post_replacement(
                        population, child, tuple(replacement_order), lambdas, gateway, streams
                    )
                except EvaluationCapReached:
                    return finish("exact_evaluation_cap")
            improved = less(
                context.scalar(population[i], lambdas[i]),
                context.scalar(previous, lambdas[i]),
                TOL.scalar,
            )
            stagnation[i] = 0 if improved else stagnation[i] + 1
            processed += 1
            row = {
                "generation": generation,
                "subproblem": i,
                "objectives": child.evaluation.objectives,
                "replaced": replaced,
                "elapsed": elapsed_offset + (_clock() - begin),
                "exact_count": gateway.counts["exact"],
                "trigger": hit,
                "steps": steps,
            }
            if config.offspring_policy != "variation":
                row["offspring_route"] = offspring_route
            if config.replacement_policy != "birth":
                row["replacement_neighbors"] = replacement_order
            if retain_trace:
                row["archive_objectives"] = [
                    c.evaluation.objectives for c in gateway.archive.members
                ]
                trace.append(row)
            observe("offspring", {"row": row, "processed": processed})
        if generation_transform is not None:
            if config.seconds is not None and budget_elapsed() >= config.seconds:
                return finish("time_budget")
            try:
                generation_transform(generation, population, gateway, streams, stagnation)
            except EvaluationCapReached:
                return finish("exact_evaluation_cap")
    return finish("generation_limit")
