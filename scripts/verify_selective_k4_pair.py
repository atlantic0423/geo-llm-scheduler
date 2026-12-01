"""Recompute the equal-wall EST and selective K4 pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from verify_neural_spatial_pair import _load, _problem, _score
from verify_neural_terminal_pair import _replay

from geo_llm_scheduler.experiments.stress_v2.ledger import dump
from geo_llm_scheduler.neural_timing.curve_union import Frame
from geo_llm_scheduler.neural_timing.spatial_search import (
    K4_BILL_RATIO,
    K4_FLOW_RATIO,
    K4_INTERVAL,
    _competitive_est,
)


def verify_pair(data: Path, baseline: Path, candidate: Path) -> dict[str, Any]:
    """Check the matched initialization, token accounting, exact results, and common metrics."""
    left, right = _load(baseline), _load(candidate)
    assert left["arm"] == "est" and right["arm"] == "selective_k4"
    assert left["terminal_enabled"] and right["terminal_enabled"]
    for key in ("seed", "budget_s", "initialization", "initial_frame"):
        assert left[key] == right[key], key
    for name in (
        "instance",
        "source_commit",
        "input_sha256",
        "index_sha256",
        "native_sha256",
        "mode",
        "jobs",
    ):
        assert left["manifest"][name] == right["manifest"][name], name
    assert not left["manifest"]["source_git_status"] and not right["manifest"]["source_git_status"]
    assert not left.get("k4_events")
    counts = right["counts"]
    events = right["k4_events"]
    assert counts.get("k4_committed", 0) == len(events)
    assert counts.get("archive_attempts_k4", 0) == 3 * len(events)
    assert counts.get("archive_insertions_k4", 0) == sum(e["archive_insertions"] for e in events)
    assert counts.get("k4_started", 0) - len(events) in (0, 1)
    assert counts.get("k4_native_slots", 0) in (4 * len(events), 4 * len(events) + 4)
    assert len(events) <= counts["evaluated_skeletons"] // K4_INTERVAL
    last_index = 0
    cutoff = right["terminal"]["before"]["cutoff_s"]
    pos = 0
    traces = {
        row["child"]: row
        for row in right["proposal_trace"]
        if row["outcome"] in {"retained", "rejected"}
    }
    for ev in events:
        assert ev["skeleton_index"] > len(right["initialization"])
        assert ev["skeleton_index"] >= last_index + K4_INTERVAL
        assert ev["elapsed_s"] < cutoff
        last_index = ev["skeleton_index"]
        assert (traces[ev["fingerprint"]]["outcome"] == "retained") == ev["retained_in_library"]
        history = right["history"]
        while pos < len(history) and history[pos]["elapsed_s"] < ev["elapsed_s"]:
            pos += 1
        front = [tuple(q) for q in history[pos - 1]["front"]] if pos else []
        allowed, incumbent = _competitive_est(front, ev["est_flow"], ev["est_bill"])
        assert allowed and incumbent == ev["incumbent_bill"]
    problem = _problem(data, right["manifest"])
    scores = {}
    operations = {}
    ends = [q for result in (left, right) for q in result["archive"]]
    frame = Frame.fit([(q["flow"], q["bill"]) for q in ends])
    cap = 1.02 * min(x for row in left["initialization"] for x, _ in row["rule_points"])
    for result in (left, right):
        name = result["arm"]
        operations[name] = _replay(problem, result)
        scores[name] = _score(data, result, frame, cap)
        scores[name]["spatial_operator_stats"] = result["operator_stats"]
        scores[name]["terminal_seconds"] = (
            result["terminal"]["finished_s"] - result["terminal"]["started_s"]
        )
        scores[name]["terminal_stop"] = result["terminal"]["stop"]
    a, b = scores["est"], scores["selective_k4"]
    return {
        "state": "verified",
        "instance": right["manifest"]["instance"],
        "input_sha256": right["manifest"]["input_sha256"],
        "source_commit": right["manifest"]["source_commit"],
        "seed": right["seed"],
        "budget_s": right["budget_s"],
        "common_flow_cap_s": cap,
        "evaluation_frame": {"ideal": frame.low, "span": frame.span, "reference": frame.reference},
        "scores": scores,
        "terminal_operators": operations,
        "relative_final_hv_pct": 100 * (b["final_hv"] / a["final_hv"] - 1),
        "relative_mean_hv_pct": 100 * (b["hv_auc_per_second"] / a["hv_auc_per_second"] - 1),
        "relative_flow_cap_bill_pct": 100
        * (b["bill_at_common_flow_cap_cny"] / a["bill_at_common_flow_cap_cny"] - 1),
        "relative_skeleton_throughput_pct": 100
        * (b["evaluated_skeletons"] / a["evaluated_skeletons"] - 1),
        "k4": {
            "spacing": K4_INTERVAL,
            "bill_ratio": K4_BILL_RATIO,
            "flow_ratio": K4_FLOW_RATIO,
            "committed": len(events),
            "started": counts.get("k4_started", 0),
            "gate_checks": counts.get("k4_gate_checks", 0),
            "fraction": len(events) / counts["evaluated_skeletons"],
            "archive_insertions": counts.get("archive_insertions_k4", 0),
            "retained": sum(e["retained_in_library"] for e in events),
        },
    }


def main() -> None:
    """Write an offline audit in a separate path from the original artifacts."""
    parser = argparse.ArgumentParser()
    for name in ("data", "baseline", "candidate", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = verify_pair(args.data, args.baseline, args.candidate)
    dump(args.out, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
