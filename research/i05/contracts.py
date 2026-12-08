"""Independent public contract_28 bound and edit certificate audit."""

from __future__ import annotations

import argparse
from pathlib import Path
from random import Random

from geo_llm_scheduler.domain.models import Candidate, Genotype, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.trans_runner import write_json
from geo_llm_scheduler.lsv2.residual_circuit import Move, RootIndex, _Prefix, assignment_bound
from geo_llm_scheduler.scheduling.ssgs import decode
from geo_llm_scheduler.utils.numeric import TOL, close, less
from research.i05.stage1 import _problem, _read


def main() -> None:
    """Prove sampled fixed assignments stay above both whole-timing bounds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = _read(args.dev / "manifest.json")
    names = sorted(
        Path(name).stem for name in manifest["inputs"] if name.startswith("contract_28/")
    )
    assert len(names) == 28
    guide = _read(args.dev / "contract_28" / "receipts" / "verification.json")
    cases = []
    for i, name in enumerate(names):
        try:
            problem = _problem(args.dev, name, "contract_28")
        except ValueError as error:
            if name not in {"K1_3", "K1_4"} or str(error) != "No same-region eligible P/D path":
                raise
            cases.append(
                dict(
                    case=name,
                    timings=0,
                    delta_checks=0,
                    max_abs_delta_error=0.0,
                    expected_rejection=str(error),
                )
            )
            continue
        if name in {"K1_3", "K1_4"}:
            raise AssertionError(f"Expected input rejection disappeared: {name}")
        rng = Random(29101 + i)
        checked = 0
        delta_checks = 0
        maximum_error = 0.0
        attempts_outside_tariff = 0
        for attempt in range(9):
            ms = []
            os = list(range(len(problem.jobs))) * 2
            rng.shuffle(os)
            for j in range(len(problem.jobs)):
                choices = [
                    (problem.eligible(2 * j, r), problem.eligible(2 * j + 1, r))
                    for r in range(len(problem.regions))
                ]
                p, d = rng.choice([(p, d) for p, d in choices if p and d])
                ms.extend((rng.choice(p), rng.choice(d)))
            g = Genotype(tuple(ms), tuple(os))
            schedule = decode(problem, g)
            if attempt == 0:
                g = Genotype(
                    tuple(guide[name]["ms"]),
                    tuple(j for j in range(len(problem.jobs)) for _ in range(2)),
                )
                schedule = Schedule(tuple(guide[name]["starts"]))
                ms = list(g.ms)
            covered = min(r.tariffs[-1].end for r in problem.regions)
            if schedule.horizon(problem) > covered:
                attempts_outside_tariff += 1
                if attempt == 0:
                    assert guide[name]["expected_layer"] == "evaluate", name
                    try:
                        evaluate(problem, g, schedule)
                    except ValueError as error:
                        assert "Tariff coverage ends before batch" in str(error), (name, error)
                    else:
                        raise AssertionError("Expected tariff rejection disappeared")
                continue
            exact = evaluate(problem, g, schedule)
            assert exact.feasible, name
            bound = assignment_bound(problem, g.ms)
            for extra in (0.0, 0.01, 3.0):
                s = Schedule(tuple(t + extra for t in schedule.starts))
                if s.horizon(problem) > min(r.tariffs[-1].end for r in problem.regions):
                    continue
                true = evaluate(problem, g, s)
                assert true.feasible and not less(true.flow, bound.flow, TOL.time), name
                assert not less(true.bill, bound.bill, TOL.cost), name
                checked += 1
            root = Candidate(g, schedule, exact)
            index = RootIndex(problem, root)
            j = rng.randrange(len(problem.jobs))
            op = 2 * j
            new_time = schedule.starts[op + 1] + 1.0
            moved = Move(
                j,
                ms[op],
                ms[op + 1],
                schedule.starts[op],
                new_time,
                problem.instances[ms[op]].region,
            )
            starts = list(schedule.starts)
            starts[op + 1] = new_time
            if Schedule(tuple(starts)).horizon(problem) > index.limit:
                continue
            truth = evaluate(problem, g, Schedule(tuple(starts)))
            trial = index.delta((moved,))
            incremental = _Prefix(index).trial(moved)
            assert (incremental is not None) == trial.feasible == truth.feasible, name
            if incremental is not None:
                assert close(incremental.delta.tou, trial.tou, TOL.cost), name
                assert close(incremental.delta.demand, trial.demand, TOL.cost), name
                assert close(incremental.delta.flow, trial.flow, TOL.time), name
                assert all(
                    close(a, b, TOL.power)
                    for a, b in zip(incremental.delta.peaks, trial.peaks, strict=True)
                ), name
            if truth.feasible:
                error = max(
                    abs(trial.flow - (truth.flow - exact.flow)),
                    abs(trial.bill - (truth.bill - exact.bill)),
                )
                assert close(trial.bill, truth.bill - exact.bill, TOL.cost) and close(
                    trial.flow, truth.flow - exact.flow, TOL.time
                ), name
                maximum_error = max(maximum_error, error)
                delta_checks += 1
        cases.append(
            dict(
                case=name,
                outside_tariff=attempts_outside_tariff,
                timings=checked,
                delta_checks=delta_checks,
                max_abs_delta_error=maximum_error,
            )
        )
    summary = dict(
        cases=cases,
        false_prunes=0,
        incremental_checks=sum(x["delta_checks"] for x in cases),
        timings=sum(x["timings"] for x in cases),
        delta_checks=sum(x["delta_checks"] for x in cases),
        max_abs_delta_error=max(x["max_abs_delta_error"] for x in cases),
    )
    write_json(args.output, summary)
    print(summary["timings"], summary["delta_checks"], summary["max_abs_delta_error"])


if __name__ == "__main__":
    main()
