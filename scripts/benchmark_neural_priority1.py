"""Serial Pure-MS Priority 1 benchmark with one common reference per public instance."""

from __future__ import annotations

import argparse
import gc
import json
import random
from collections import defaultdict
from collections.abc import Callable
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch

from geo_llm_scheduler.domain.models import Genotype, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.metrics import hypervolume
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing import decoder, spatial_search
from geo_llm_scheduler.neural_timing.batch import BatchEngine
from geo_llm_scheduler.neural_timing.curve_union import Frame, local_front
from geo_llm_scheduler.neural_timing.space_policy import StateTrigger
from geo_llm_scheduler.neural_timing.spatial_moves import SpatialDomain
from geo_llm_scheduler.neural_timing.terminal_neural import Expander, neural_terminal
from geo_llm_scheduler.scheduling.ssgs import decode

ARMS = {
    "baseline_v2": (False, False),
    "optimized_v2": (True, False),
    "optimized_multi_os": (True, True),
}


def _opts(label: str) -> dict[str, Any]:
    opt, extra = ARMS[label]
    return dict(
        est_only=True,
        optimize_est=opt,
        extra_os=extra,
        macro_selector=StateTrigger(),
        protect_macro_parent_slots=True,
    )


def _write(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf-8"
    )


def _audit(problem: ProblemInstance, rows: list[dict]) -> int:
    for row in rows:
        ms = tuple(row["ms"])
        os = tuple(row["os"]) if "os" in row else tuple(i // 2 for i in range(len(ms)))
        g = Genotype(ms, os)
        schedule = Schedule(tuple(row["starts"]))
        score = evaluate(problem, g, schedule)
        assert score.feasible
        assert (score.flow, score.bill, score.tou, score.demand) == (
            row["flow"],
            row["bill"],
            row["tou"],
            tuple(row["demand"]),
        )
        if row["origin"].startswith("os_ssgs:"):
            assert decode(problem, g).starts == schedule.starts
    return len(rows)


def _native_probe(problem: ProblemInstance) -> dict[str, Any]:
    domain = SpatialDomain(problem)
    engine = BatchEngine(problem)
    rng = random.Random(148)
    samples: dict[str, list[float]] = defaultdict(list)
    base_checks = os_checks = 0
    names: dict[str, int] = defaultdict(int)
    for trial in range(48):
        ms = tuple(m for routes in domain.routes for m in rng.choice(routes))
        results = {}
        for extra in (bool(trial % 2), not bool(trial % 2)):
            then = perf_counter()
            results[extra] = engine.build_witnesses(ms, extra_os=extra)
            samples[str(extra)].append(1000 * (perf_counter() - then))
        a, b = results[False], results[True]
        assert {k: b.payload[k] for k in a.payload} == a.payload
        for row in a.payload["frontier"] + b.payload["os_ssgs"]:
            explicit_os = row["origin"] in ("all_prefill_then_decode", "phase_lpt")
            g = Genotype(ms, tuple(o // 2 for o in row["order"])) if explicit_os else a.genotype
            schedule = Schedule(tuple(row["starts"]))
            exact = evaluate(problem, g, schedule)
            assert exact.feasible and (row["flow"], row["bill"], row["tou"]) == (
                exact.flow,
                exact.bill,
                exact.tou,
            )
            assert tuple(row["demand"]) == exact.demand
            assert tuple(map(tuple, row["windows"])) == exact.windows
            assert row["horizon"] == schedule.horizon(problem)
            if explicit_os:
                assert decode(problem, g).starts == schedule.starts
                os_checks += 1
                names[row["origin"]] += 1
            else:
                base_checks += 1
    return {
        "median_ms": {name: median(values) for name, values in samples.items()},
        "base_exact": base_checks,
        "os_exact": os_checks,
        "os_by_rule": names,
        "max_absolute_error": 0.0,
    }


def _profile(problem: ProblemInstance, seed: int, draws: int) -> dict[str, Any]:
    timings: dict[str, Any] = {}
    prior: dict[str, Any] | None = None
    trace_keys = ("parent", "child", "outcome", "evicted", "family", "est_objectives")
    for label in ARMS:
        samples: dict[str, list[float]] = defaultdict(list)

        def timed(name: str, fn: Callable) -> Callable:
            def call(*args: Any, **kwargs: Any) -> Any:
                then = perf_counter()
                try:
                    return fn(*args, **kwargs)
                finally:
                    samples[name].append(perf_counter() - then)

            return call

        with (
            patch.object(
                spatial_search,
                "update_library",
                timed("parent_library", spatial_search.update_library),
            ),
            patch.object(
                BatchEngine, "build_witnesses", timed("native", BatchEngine.build_witnesses)
            ),
            patch.object(decoder, "evaluate", timed("exact", decoder.evaluate)),
            patch.object(
                decoder, "refresh_diagnostics", timed("diagnostics", decoder.refresh_diagnostics)
            ),
            patch.object(
                spatial_search,
                "refresh_diagnostics",
                timed("diagnostics", spatial_search.refresh_diagnostics),
            ),
        ):
            result = spatial_search.search_spatial(
                problem, seed, 180.0, max_proposals=draws, **_opts(label)
            )
        assert result["stop"] == "proposal_limit"
        signature = {
            **{
                k: result[k]
                for k in ("initialization", "library", "archive", "archive_totals", "search_frame")
            },
            "trace": [tuple(q.get(k) for k in trace_keys) for q in result["proposal_trace"]],
        }
        if prior is None:
            prior = signature
        elif label == "optimized_v2":
            assert signature == prior
        else:
            assert signature["initialization"] == prior["initialization"]
        n = result["counts"]["evaluated_skeletons"]
        timings[label] = {
            "clock_seconds": result["elapsed_s"],
            "skeletons": n,
            "logical_exact": result["exact_scoring_count"],
            "wall_ms_per_skeleton": 1000 * result["elapsed_s"] / n,
            "stage_ms_per_skeleton": {
                key: 1000 * sum(values) / n for key, values in samples.items()
            },
            "stage_calls": {key: len(values) for key, values in samples.items()},
        }
    return timings


def _hv(points: list[tuple[float, float]], frame: Frame) -> float:
    # Intersect each box with the one frozen reference, also for earlier prefixes.
    projected = [frame.project(point) for point in points]
    return hypervolume(
        [p for p in projected if p[0] <= frame.reference[0] and p[1] <= frame.reference[1]],
        frame.reference,
    )


def _wall(
    problem: ProblemInstance, seed: int, seconds: float, weight: Path, output: Path, resume: bool
) -> dict:
    import torch

    from geo_llm_scheduler.neural_timing.model import TimingPolicy
    from geo_llm_scheduler.neural_timing.run2 import infer

    device = torch.device("cpu")
    weights = torch.load(weight, map_location=device, weights_only=True)
    assert weights["settings"]["run2_caps"]["200"] == 8

    def prepare() -> Expander:
        policy = TimingPolicy()
        policy.load_state_dict(weights["model"])
        policy.eval()
        return lambda engine, group: infer(policy, engine, group, device, 8)

    runs: dict[str, dict] = {}
    for label in ARMS:
        path = output / f"{label}.json"
        reused = resume and path.is_file()
        if reused:
            result = json.loads(path.read_bytes())
            assert result["seed"] == seed and result["budget_s"] == seconds
            assert bool(result["counts"].get("archive_diagnostics_checks")) == ARMS[label][0]
            assert bool(result["counts"].get("os_ssgs_slots")) == ARMS[label][1]
            print(f"{output.name} {label} replaying saved result", flush=True)
        else:
            print(f"{output.name} {label} {seconds:.0f}s", flush=True)
            result = spatial_search.search_spatial(
                problem,
                seed,
                seconds,
                terminal_polish=True,
                terminal_pass=partial(neural_terminal, prepare=prepare),
                reclaim_tail=True,
                **_opts(label),
            )
        tail = result["terminal"]
        assert tail and result["archive"] and tail["native_max_abs_error"] == 0.0
        assert all(row["elapsed_s"] <= seconds for row in result["history"])
        ending_checks = sum(
            _audit(problem, rows)
            for rows in (result["archive"], tail["before"]["archive"], tail["after"]["archive"])
        )
        fields = (
            "initialization",
            "history",
            "archive",
            "archive_totals",
            "operator_stats",
            "counts",
            "elapsed_s",
            "exact_scoring_count",
        )
        runs[label] = {key: result[key] for key in fields}
        runs[label].update(
            prefix_exact=tail["prefix_exact"],
            final_exact_audits=ending_checks,
            terminal_after=tail["after"]["archive"],
            terminal_reclaimed=tail.get("reclaimed_exact", 0),
        )
        if not reused:
            _write(path, result)
        del result, tail
        gc.collect()
    initial = json.dumps(next(iter(runs.values()))["initialization"])
    assert all(json.dumps(run["initialization"]) == initial for run in runs.values())
    final_points = local_front(
        [(row["flow"], row["bill"]) for r in runs.values() for row in r["archive"]]
    )
    frame = Frame.fit(final_points)
    at_exact = min(r["prefix_exact"] for r in runs.values())
    flow_cap = 1.05 * min(a for a, _ in final_points)
    metrics = {}
    for label, r in runs.items():
        points = [(row["flow"], row["bill"]) for row in r["archive"]]
        at_prefix = [row["front"] for row in r["history"] if row["exact"] <= at_exact]
        metrics[label] = {
            "wall_hv": _hv(points, frame),
            "exact_hv": _hv([tuple(point) for point in at_prefix[-1]], frame),
            "first_flow": min(a for a, _ in points),
            "min_bill": min(b for _, b in points),
            "flow_cap_bill": min((b for a, b in points if a <= flow_cap), default=None),
            "f08_reference_cap_bill": min((b for a, b in points if a <= 208174), default=None),
            "prefix_exact": r["prefix_exact"],
            "total_exact": r["exact_scoring_count"],
            "archive_members": len(r["archive"]),
            "final_exact_audits": r["final_exact_audits"],
            "reclaimed_exact": r["terminal_reclaimed"],
            "counts": r["counts"],
        }
    return {
        "seconds": seconds,
        "common_exact": at_exact,
        "flow_cap": flow_cap,
        "normalization": vars(frame),
        "arms": metrics,
    }


def main() -> None:
    """Run paired local profiles and optionally the shared-wall T1 comparison."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--instances", nargs="+", type=Path, required=True)
    ap.add_argument("--weight", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=45)
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--seed", type=int, default=31002)
    ap.add_argument("--resume", action="store_true", help="Re-audit saved runs in this campaign")
    args = ap.parse_args()
    if args.weight:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
    for path in args.instances:
        case = path.stem
        print(f"{case} profiling", flush=True)
        output = args.out / case
        output.mkdir(parents=True, exist_ok=True)
        problem = load_instance(path)
        profile = output / "PROFILE.json"
        if not (args.resume and profile.is_file()):
            _write(
                profile,
                {
                    "native": _native_probe(problem),
                    "fixed_proposals": _profile(problem, args.seed, args.draws),
                },
            )
        if args.weight:
            _write(
                output / "COMPARISON.json",
                _wall(problem, args.seed, args.seconds, args.weight, output, args.resume),
            )
        del problem
        gc.collect()


if __name__ == "__main__":
    main()
