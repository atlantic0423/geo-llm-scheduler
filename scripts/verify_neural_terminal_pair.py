"""Replay a same-arm Step 4 ablation from archived candidates and timing proposals."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from verify_neural_spatial_pair import _envelope, _exact_archive, _load, _problem, _score, _sha

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, ProblemInstance, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.neural_timing.curve_union import Frame, local_front
from geo_llm_scheduler.scheduling.ssgs import refresh_diagnostics
from geo_llm_scheduler.utils.numeric import TOL, close, identity


def _replay(problem: ProblemInstance, result: dict[str, Any]) -> dict[str, dict[str, int]]:
    terminal = result["terminal"]
    before = terminal["before"]
    cutoff = result["budget_s"] * 0.95
    assert before["cutoff_s"] == cutoff <= before["observed_transition_s"]
    assert before["observed_transition_s"] <= terminal["started_s"] <= terminal["finished_s"]
    assert before["archive_attempts"] == result["counts"]["committed_slots"]
    assert before["evaluated_skeletons"] == result["counts"]["evaluated_skeletons"]
    library = json.dumps(result["library"], separators=(",", ":")).encode()
    assert hashlib.sha256(library).hexdigest() == before["library_sha256"]
    sources, _ = _exact_archive(problem, before["archive"])
    assert sorted(terminal["source_order"]) == list(range(len(sources)))
    visited = list(dict.fromkeys(call["source"] for call in terminal["calls"]))
    assert visited == terminal["source_order"][: len(visited)]
    keys = [(call["source"], call["operator"]) for call in terminal["calls"]]
    assert len(set(keys)) == len(keys)
    assert terminal["candidate_limit"] == 3
    initial = [h for h in result["history"] if h["elapsed_s"] < cutoff]
    assert tuple(map(tuple, initial[-1]["front"])) == local_front(
        [c.evaluation.objectives for c in sources]
    )
    recorded_updates = [h for h in result["history"] if h["elapsed_s"] >= cutoff]

    archive = Archive()
    archive.members = sources
    archive.attempts = before["archive_attempts"]
    archive.insertions = before["archive_insertions"]
    calls: dict[str, Counter[str]] = defaultdict(Counter)
    total: Counter[str] = Counter()
    updates: list[dict[str, Any]] = []
    previous_end = terminal["started_s"]
    for call in terminal["calls"]:
        source = sources[call["source"]]
        operator = call["operator"]
        assert operator in {"right_shift", "active_pack", "peak_coalition"}
        counts = calls[operator]
        counts["calls"] += 1
        counts["construction_attempts"] += call["construction_attempts"]
        counts["generated"] += call["generated"]
        assert 0 <= len(call["candidates"]) <= call["generated"] <= terminal["candidate_limit"]
        assert previous_end <= call["started_s"] < result["budget_s"]
        assert call["started_s"] <= call["proposal_finished_s"] <= call["finished_s"]
        assert call["finished_s"] <= terminal["finished_s"]
        previous_end = call["finished_s"]
        if "cutoff" in call:
            counts["cutoff"] += 1
        for row in call["candidates"]:
            assert row["exact_started_s"] >= call["proposal_finished_s"]
            assert row["exact_started_s"] < result["budget_s"]
            assert row["exact_started_s"] <= row["exact_finished_s"] <= call["finished_s"]
            starts = tuple(row["starts"])
            selected = set(row["selected"])
            assert selected and len(selected) == len(row["selected"])
            assert all(type(i) is int and 0 <= i < len(starts) for i in selected)
            assert all(
                a == b
                for i, (a, b) in enumerate(zip(starts, source.schedule.starts, strict=True))
                if i not in selected
            )
            schedule = Schedule(starts)
            value = evaluate(problem, source.genotype, schedule)
            counts["exact_checks"] += 1
            assert value.feasible == row["feasible"]
            if value.feasible:
                counts["feasible_exact"] += 1
                assert close(value.flow, row["flow"], TOL.time)
                assert close(value.bill, row["bill"], TOL.cost)
                assert close(value.tou, row["tou"], TOL.cost)
                assert all(
                    close(a, b, TOL.cost) for a, b in zip(value.demand, row["demand"], strict=True)
                )
                counts["bill_reduced"] += int(value.bill < source.evaluation.bill - TOL.cost)
                counts["demand_reduced"] += int(
                    sum(value.demand) < sum(source.evaluation.demand) - TOL.cost
                )
            if row["outcome"] == "deadline":
                assert call["finished_s"] >= result["budget_s"] and "completed_s" not in row
                continue
            if not value.feasible:
                assert row["outcome"] == "infeasible"
                continue

            assert row["exact_finished_s"] <= row["completed_s"] < result["budget_s"]
            assert row["completed_s"] <= call["finished_s"]
            candidate = Candidate(source.genotype, schedule, value, "terminal:" + operator)
            inserted = archive.consider(candidate)
            counts["archive_attempts"] += 1
            counts["archive_insertions"] += int(inserted)
            assert row["outcome"] == ("inserted" if inserted else "rejected")
            if inserted:
                diagnostic = refresh_diagnostics(problem, source.genotype, schedule)
                assert tuple(row["resource_wait"]) == diagnostic.resource_wait
                assert tuple(row["intentional_wait"]) == diagnostic.intentional_wait
                updates.append(
                    {
                        "elapsed_s": row["completed_s"],
                        "front": list(
                            map(
                                list,
                                local_front([c.evaluation.objectives for c in archive.members]),
                            )
                        ),
                        "archive_attempts": archive.attempts,
                    }
                )

    final, _ = _exact_archive(problem, result["archive"])
    assert [(identity(c), c.origin) for c in final] == [
        (identity(c), c.origin) for c in archive.members
    ]
    assert recorded_updates == updates
    for stats in calls.values():
        total.update(stats)
    for key in (
        "calls",
        "construction_attempts",
        "generated",
        "exact_checks",
        "feasible_exact",
        "archive_attempts",
        "archive_insertions",
    ):
        assert terminal["counts"].get(key, 0) == total[key]
    assert archive.attempts == result["archive_totals"]["attempts"]
    assert archive.insertions == result["archive_totals"]["insertions"]
    return {key: dict(value) for key, value in calls.items()}


def verify_terminal_pair(data: Path, continuation: Path, polished: Path) -> dict[str, Any]:
    """Verify an equal-budget same-arm comparison and score both terminal effects."""
    left, right = _load(continuation), _load(polished)
    assert not left.get("terminal_enabled") and right["terminal_enabled"]
    for key in ("arm", "budget_s", "seed", "initialization", "initial_frame"):
        assert left[key] == right[key], key
    for key in (
        "instance",
        "input_sha256",
        "index_sha256",
        "source_commit",
        "native_sha256",
        "checkpoint_sha256",
        "jobs",
        "case_index",
        "learned_slots",
        "device",
        "mode",
    ):
        assert left["manifest"][key] == right["manifest"][key], key
    assert not left["manifest"]["source_git_status"] and not right["manifest"]["source_git_status"]
    prefixes = [
        [t for t in result["proposal_trace"] if t["outcome"] != "unfinished"]
        for result in (left, right)
    ]
    shared = min(map(len, prefixes))
    assert shared > 0 and prefixes[0][:shared] == prefixes[1][:shared]
    problem = _problem(data, right["manifest"])
    calls = _replay(problem, right)
    frame = Frame.fit([(c["flow"], c["bill"]) for r in (left, right) for c in r["archive"]])
    init_flow = min(x for row in left["initialization"] for x, _ in row["rule_points"])
    cap = 1.02 * init_flow
    baseline = _score(data, left, frame, cap)
    refined = _score(data, right, frame, cap)
    before = right["terminal"]["before"]
    points = [(row["flow"], row["bill"]) for row in before["archive"]]
    pre_hv = _envelope(points, frame)
    base_at_cutoff = [h for h in left["history"] if h["elapsed_s"] < before["cutoff_s"]][-1][
        "front"
    ]
    pre_bill = min(y for x, y in points if x <= cap + TOL.time)
    return {
        "state": "verified",
        "arm": left["arm"],
        "case_index": left["manifest"]["case_index"],
        "instance": left["manifest"]["instance"],
        "jobs": left["manifest"]["jobs"],
        "source_commit": left["manifest"]["source_commit"],
        "seed": left["seed"],
        "budget_s": left["budget_s"],
        "shared_complete_proposals": shared,
        "common_evaluation_frame": {
            "ideal": frame.low,
            "span": frame.span,
            "reference": frame.reference,
        },
        "common_flow_cap_s": cap,
        "continuation": baseline,
        "polished": refined,
        "continuation_95pct_hv": _envelope(list(map(tuple, base_at_cutoff)), frame),
        "polished_before_hv": pre_hv,
        "polished_before_bill_at_flow_cap_cny": pre_bill,
        "polished_before_archive_size": len(points),
        "polish_hv_gain": refined["final_hv"] - pre_hv,
        "polish_minus_continuation_final_hv": refined["final_hv"] - baseline["final_hv"],
        "terminal_seconds": right["terminal"]["finished_s"] - right["terminal"]["started_s"],
        "time_outside_budget_s": max(0.0, right["elapsed_s"] - right["budget_s"]),
        "terminal_counts": right["terminal"]["counts"],
        "terminal_operators": calls,
    }


def verify_shared_fork(data: Path, fork: Path, est: Path | None = None) -> dict[str, Any]:
    """Check both tails against the same signed cutoff state and optional EST control."""
    index_file = fork / "result.json"
    index = json.loads(index_file.read_bytes())
    status = json.loads((fork / "status.json").read_bytes())
    assert index["state"] == status["state"] == "complete"
    assert status["result_sha256"] == _sha(index_file)
    snapshot = json.loads((fork / "snapshot.json").read_bytes())
    assert snapshot["schema"] == 1
    encoded = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    snapshot_sha = hashlib.sha256(encoded).hexdigest()
    assert snapshot_sha == index["snapshot_sha256"]
    assert set(index["branch_order"]) == {"continuation", "polished"}
    branches = {}
    for label, checksum in index["branches"].items():
        branch = _load(fork / label)
        assert _sha(fork / label / "result.json") == checksum
        assert branch["fork"]["role"] == label
        assert branch["fork"]["snapshot_sha256"] == snapshot_sha
        assert branch["fork"]["cutoff_s"] == snapshot["cutoff_s"]
        assert branch["fork"]["tail_budget_s"] == snapshot["tail_budget_s"]
        assert branch["fork"]["tail_elapsed_s"] == branch["elapsed_s"] - snapshot["cutoff_s"]
        assert branch["budget_s"] - snapshot["cutoff_s"] == snapshot["tail_budget_s"]
        branches[label] = branch
    left, right = branches["continuation"], branches["polished"]
    prefix = snapshot["prefix"]
    for field in ("counts", "proposal_trace", "library", "search_frame", "initialization"):
        assert right[field] == prefix[field], field
    count = len(prefix["history"])
    assert left["history"][:count] == prefix["history"] == right["history"][:count]
    assert all(h["elapsed_s"] < snapshot["cutoff_s"] for h in prefix["history"])
    before = right["terminal"]["before"]
    assert before["archive"] == prefix["archive"]
    assert snapshot["prefix_elapsed_s"] >= before["cutoff_s"] == snapshot["cutoff_s"]
    pending = snapshot["pending"]
    complete = len(prefix["proposal_trace"]) - int(pending is not None)
    assert left["proposal_trace"][:complete] == prefix["proposal_trace"][:complete]
    if pending is not None:
        trace = prefix["proposal_trace"][-1]
        assert trace["outcome"] == "unfinished"
        child = hashlib.sha256(
            json.dumps(pending["ms"], separators=(",", ":")).encode()
        ).hexdigest()
        assert pending["ms"] in snapshot["seen"] and trace["child"] == child
        replay = left["proposal_trace"][complete]
        assert all(replay[k] == trace[k] for k in ("parent", "child", "operator", "empty"))
    checked = _problem(data, right["manifest"])
    sources, _ = _exact_archive(checked, prefix["archive"])
    for c, raw in zip(sources, snapshot["exact_archive"], strict=True):
        assert raw["schedule"]["starts"] == list(c.schedule.starts)
        assert raw["genotype"]["ms"] == list(c.genotype.ms)
        assert raw["genotype"]["os"] == list(c.genotype.os)
        assert raw["evaluation"]["windows"] == [list(values) for values in c.evaluation.windows]
    pair = verify_terminal_pair(data, fork / "continuation", fork / "polished")
    assert pair["continuation_95pct_hv"] == pair["polished_before_hv"]
    pair["shared_snapshot_sha256"] = snapshot_sha
    pair["shared_prefix_elapsed_s"] = snapshot["prefix_elapsed_s"]
    pair["shared_completed_prefix_proposals"] = complete
    pair["pending_replayed"] = pending is not None
    pair["branch_order"] = index["branch_order"]
    if est is not None:
        control = _load(est)
        assert control["arm"] == "est" and control["terminal_enabled"]
        for field in ("instance", "input_sha256", "index_sha256", "source_commit", "native_sha256"):
            assert control["manifest"][field] == right["manifest"][field]
        for field in ("seed", "budget_s"):
            assert control[field] == right[field]
        for a, b in zip(control["initialization"], right["initialization"], strict=True):
            assert a["ms"] == b["ms"] and a["source"] == b["source"]
        _replay(checked, control)
        group = {"est_polished": control, "rule_polished": right, "rule_continuation": left}
        frame = Frame.fit([(c["flow"], c["bill"]) for r in group.values() for c in r["archive"]])
        cap = pair["common_flow_cap_s"]
        pair["three_arm"] = {
            name: _score(data, result, frame, cap) for name, result in group.items()
        }
        pair["three_arm_frame"] = {
            "ideal": frame.low,
            "span": frame.span,
            "reference": frame.reference,
        }
    return pair


def main() -> None:
    """Write an independent replay for a legacy pairing or a common-state fork."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--continuation", type=Path)
    parser.add_argument("--polished", type=Path)
    parser.add_argument("--fork", type=Path)
    parser.add_argument("--est", type=Path)
    args = parser.parse_args()
    if args.fork:
        if args.continuation or args.polished:
            parser.error("--fork replaces --continuation and --polished")
        result = verify_shared_fork(args.data, args.fork, args.est)
    elif args.continuation and args.polished and not args.est:
        result = verify_terminal_pair(args.data, args.continuation, args.polished)
    else:
        parser.error("Supply --fork or both legacy arm paths")
    dump(args.out, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
