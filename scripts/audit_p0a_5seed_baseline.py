"""Independently audit completed P0a worker outputs and paired trajectories."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from dispatch_p0a_5seed_baseline import Job, sealed
from run_p0a_5seed_baseline import (
    PREFIX,
    case_dir,
    certify,
    load_instance,
    local_front,
    read,
    save,
    verify,
)


def front_changes(
    packed: list[dict[str, Any]],
    cutoff: float,
    since: float = 0.0,
) -> list[tuple[float, int, set[tuple[float, float]]]]:
    """Replay every compressed frontier delta and verify increasing committed clocks."""
    current: set[tuple[float, float]] = set()
    rebuilt = []
    exact = 0
    for event in packed:
        wall = event["wall_s"]
        drops = {(a, b) for a, b in event["drop"]}
        adds = {(a, b) for a, b in event["add"]}
        if not since <= wall < cutoff or not drops <= current or event["exact"] < exact:
            raise ValueError("Invalid frontier delta, clock or cumulative exact counter")
        current = (current - drops) | adds
        if set(local_front(list(current))) != current:
            raise ValueError("Stored geometry is not Pareto-nondominated")
        since, exact = wall, event["exact"]
        rebuilt.append((wall, exact, current))
    return rebuilt


def audit(data: Path, out: Path, *, allow_smoke: bool = False) -> dict[str, Any]:
    """Check all sealed files, exact archive rows, resources and shared prefix identity."""
    verification = verify(data)
    jobs = [Job(**row) for row in read(out / "MATRIX.json")["jobs"]]
    exact_rows, scored = 0, 0
    prefix_data: dict[tuple[str, int], Any] = {}
    for job in sorted(jobs, key=lambda j: j.kind != PREFIX):
        folder = case_dir(out, *job.key)
        if not sealed(folder, job):
            raise ValueError(f"Missing worker seal: {job.key}")
        row = read(folder / ("prefix.json.gz" if job.kind == PREFIX else "result.json.gz"))
        timing = read(folder / "timing.json")
        stats_path = folder / "resources.json"
        if not allow_smoke or stats_path.exists():
            stats = read(stats_path)
            if stats["exit_code"] != 0 or stats["cpu_s"] <= 0 or stats["peak_rss_bytes"] <= 0:
                raise ValueError(f"Invalid worker resource receipt: {job.key}")
        if any(timing[key] < 0 for key in ("compute_elapsed_s", "post_audit_s", "io_dump_s")):
            raise ValueError(f"Invalid split clocks: {job.key}")
        problem = load_instance(data / "dev_30" / (job.case + ".json"))
        n = certify(problem, row["archive"])
        if n != timing["independent_exact_rows"]:
            raise ValueError(f"Exact count mismatch: {job.key}")
        exact_rows += n
        scenario = (job.case, job.seed)
        cutoff = job.budget * 0.95
        previous: list[tuple[float, int, set[tuple[float, float]]]] = []
        if job.kind == PREFIX:
            if row["pending"] is not None:
                raise ValueError(f"Uncommitted prefix materialized: {job.key}")
            path = folder / "committed.pkl.gz"
            if timing["snapshot_sha256"] != read(folder / "complete.json")["totals"][path.name]:
                raise ValueError(f"Prefix seal identity differs: {job.key}")
            events = front_changes(row["history"], cutoff)
            prefix_data[scenario] = (timing["snapshot_sha256"], events)
        elif "snapshot_sha256" in row:
            sealed_prefix, previous = prefix_data[scenario]
            if row["snapshot_sha256"] != sealed_prefix:
                raise ValueError(f"Pure-MS tail forked from a different prefix: {job.key}")
            events = front_changes(row["history"], job.budget, cutoff)
            scored += 1
        else:
            events = front_changes(row["history"], job.budget)
            scored += 1
        final_front = set(local_front([(p["flow"], p["bill"]) for p in row["archive"]]))
        all_events = previous + events
        if final_front != (all_events[-1][2] if all_events else set()):
            raise ValueError(f"Committed anytime geometry differs from final archive: {job.key}")
    if not allow_smoke and (scored, len(prefix_data)) != (450, 150):
        raise ValueError("The formal matrix is incomplete")
    receipt = verification | {
        "verified_workers": len(jobs),
        "scored_arms": scored,
        "shared_prefixes": len(prefix_data),
        "independent_exact_rows": exact_rows,
        "max_abs_error": 0.0,
    }
    save(out / "AUDIT_RECEIPT.json", receipt)
    return receipt


def main() -> None:
    """Audit a materialized campaign."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(audit(args.data, args.out, allow_smoke=args.smoke))


if __name__ == "__main__":
    main()
