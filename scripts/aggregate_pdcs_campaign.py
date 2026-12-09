"""Pair verified PDCS results with a common comparison frame and no certificate labels."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.pdcs.protocol import COMMON_CAPS as CAPS
from research.pdcs.protocol import checked_plan, digest, hv, physical_id, run_key


def load(path: Path) -> Any:
    """Load a campaign manifest or hashed run."""
    return json.loads(path.read_bytes())


def blocks(run: dict, base_flow: float) -> dict:
    """Measure discovery without requiring a withheld witness group or ground truth recall."""
    rows = [r for pulse in run["pulses"] for r in pulse["blocks"]]
    archive_ms = {
        sha256(json.dumps(v["ms"], separators=(",", ":")).encode()).hexdigest()
        for v in run["archive"]
    }
    candidates = [
        (r, [x for x in (r.get("objectives"), r.get("aligned_objectives")) if x is not None])
        for r in rows
        if r["outcome"] == "exact"
    ]
    hits = [
        (r, [x for x in points if x[1] < r["parent_objectives"][1] - 1e-7])
        for r, points in candidates
    ]
    savings = [(r, points) for r, points in hits if points]
    accepted = sum(bool(r.get("admitted") or r.get("aligned_admitted")) for r, _ in candidates)
    within = sum(any(x[0] <= base_flow * 1.05 + 1e-7 for x in pts) for _, pts in savings)
    kept = sum(r["ms_id"] in archive_ms for r, _ in savings)
    return dict(
        block_candidates=len(rows),
        block_exact=len(candidates),
        size_histogram=json.dumps(dict(sorted(Counter(r["size"] for r in rows).items()))),
        blind_saving_hits=len(savings),
        blind_hit_rate=len(savings) / len(candidates) if candidates else None,
        blind_hits_cap_105=within,
        block_admissions=accepted,
        blind_hits_skeleton_survived=kept,
        proxy_deficit_prefixes=sum(r["prefix_deficits"] for r in rows),
        proxy_crossings=sum(r["crossed_proxy_barrier"] for r in rows),
    )


def checked_runs(campaigns: list[Path]) -> list[dict]:
    """Read full validated matrices and require every planned run exactly once."""
    source = None
    plan = None
    parsed = []
    runs: dict[tuple, dict] = {}
    seen_shards: set[int] = set()
    for campaign in campaigns:
        manifest = load(campaign / "CAMPAIGN.json")
        index = manifest.get("shard_index")
        if index is None:
            if len(campaigns) != 1:
                raise ValueError("Multiple campaign directories require a common global shard plan")
        else:
            document = load(campaign / "SHARD_PLAN.json")
            if plan is None:
                plan = checked_plan(document)
            if (
                document["sha256"] != digest(plan)
                or document["plan"] != plan
                or index in seen_shards
                or not 0 <= index < len(plan["shards"])
                or manifest["shards_total"] != len(plan["shards"])
                or plan["source_sha256"] != manifest["source_sha256"]
                or manifest["shard_plan_sha256"] != document["sha256"]
                or plan["shards"][index] != manifest["matrix"]
                or manifest["workers"] != plan["capacities"][index]
            ):
                raise ValueError("Invalid, duplicated or mismatched shard manifest")
            seen_shards.add(index)
        if source is None:
            source = manifest["source_sha256"]
        if source != manifest["source_sha256"]:
            raise ValueError("Mixed campaign source")
        expected = {run_key(v): v for v in manifest["matrix"]}
        if len(expected) != len(manifest["matrix"]):
            raise ValueError("Duplicate planned run")
        paths = {"__".join(map(str, key)) + ".json": key for key in expected}
        if {p.name for p in (campaign / "runs").glob("*.json")} != set(paths):
            raise ValueError(f"Unexpected or missing run file in {campaign}")
        parsed.append((campaign, expected, paths))
    if plan is not None and seen_shards != set(range(len(plan["shards"]))):
        raise ValueError("The full set of planned shards is required")
    for campaign, expected, paths in parsed:
        for name, key in paths.items():
            doc = load(campaign / "runs" / name)
            run = doc["result"]
            if (
                key in runs
                or doc["sha256"] != digest(run)
                or run["config"] != expected[key]
                or run["config"]["source_sha256"] != source
                or run["verification"]["errors"]
                or run["verification"]["late"]
            ):
                raise ValueError(f"Duplicate, unverified or mismatched run {name}")
            runs[key] = run
    return list(runs.values())


def table(campaign: Path | list[Path], *, loaded: list[dict] | None = None) -> list[dict]:
    """Compute paired metrics with base as throughput denominator."""
    available = (
        checked_runs([campaign] if isinstance(campaign, Path) else campaign)
        if loaded is None
        else loaded
    )
    groups = defaultdict(dict)
    for r in available:
        key = run_key(r["config"])
        groups[key[:3]][key[-1]] = r
    rows = []
    for (case, regime, seed), group in sorted(groups.items()):
        reference = group.get("base") or next(iter(group.values()))
        if any(
            r["initial_sha256"] != reference["initial_sha256"]
            or r["physical_frame"] != reference["physical_frame"]
            or r["initial_frame"] != reference["initial_frame"]
            or r["config"]["budget_s"] != reference["config"]["budget_s"]
            for r in group.values()
        ):
            raise ValueError(
                f"Unmatched initialization, frame or budget for {case}, {regime}, {seed}"
            )
        phys = reference["physical_frame"]
        initial = reference["initial_frame"]
        phys_span = [r - v for v, r in zip(phys["ideal"], phys["reference"], strict=True)]
        shared_flow = min(x[0] for x in reference["initial_front"])

        def rate(r):
            upper = r.get("spatial_cutoff_s", r["config"]["budget_s"] * 0.94)
            return r["upper_counts"]["evaluated_skeletons"] / upper

        base_rate = rate(group["base"]) if "base" in group else None
        for arm, r in sorted(group.items()):
            q = [(v["flow"], v["bill"]) for v in r["archive"]]
            cap_bills = {}
            for ratio in CAPS:
                name = f"bill_cap_{ratio:.2f}".replace(".", "")
                cap_bills[name] = min(
                    (b for f, b in q if f <= shared_flow * ratio + 1e-7), default=None
                )
            row = dict(
                case=case,
                regime=regime,
                seed=seed,
                arm=arm,
                budget_s=r["config"]["budget_s"],
                wall_s=r["wall_s"],
                initial_sha256=r["initial_sha256"],
                initialized=r["initialized"],
                initial_s=r["initial_s"],
                shared_initial_min_flow=shared_flow,
                hv_physical=hv(q, phys["ideal"], phys_span, [1.0, 1.0]),
                hv_initial=hv(q, initial["low"], initial["span"], initial["reference"]),
                skeleton_per_s=rate(r),
                throughput_retained=rate(r) / base_rate if base_rate else None,
                pulses=len(r["pulses"]),
                pulse_lp_s=sum(p["lp_seconds"] for p in r["pulses"]),
                pulse_certified=sum(v["dual"] is not None for p in r["pulses"] for v in p["roots"]),
                pulse_primal_admitted=sum(v["admitted"] for p in r["pulses"] for v in p["roots"]),
                t1_batches=(r["terminal"] or {}).get("batches", 0),
                lp_attempted=sum(bool(s["note"].get("solves")) for s in r["slots"]),
                lp_certified=sum(s["cert"] is not None for s in r["slots"]),
                exact_replays=r["verification"]["exact"],
                exact_errors=r["verification"]["errors"],
                late=r["verification"]["late"],
                **cap_bills,
                **blocks(r, shared_flow),
            )
            if "upper_history" in r:
                shadow = r.get("shadow")
                before_t1 = (
                    shadow["joint_before_t1"]
                    if shadow
                    else next(
                        (
                            v["front"]
                            for v in reversed(r["upper_history"])
                            if v["elapsed_s"] < r["spatial_cutoff_s"]
                        ),
                        r["initial_front"],
                    )
                )
                after_t1 = (
                    shadow["joint_after_t1"]
                    if shadow
                    else [(v["flow"], v["bill"]) for v in r["pre_lp"]]
                )
                for label, lo, span, ref in (
                    ("physical", phys["ideal"], phys_span, (1.0, 1.0)),
                    ("initial", initial["low"], initial["span"], initial["reference"]),
                ):
                    seed_hv = hv(r["initial_front"], lo, span, ref)
                    before_hv, after_hv = hv(before_t1, lo, span, ref), hv(after_t1, lo, span, ref)
                    key_lp, key_block = (
                        f"delta_hv_from_{stage}_{label}" for stage in ("pulse_lp", "blocks")
                    )
                    lp_gain = sum(p[key_lp] for p in r["pulses"])
                    block_gain = sum(p[key_block] for p in r["pulses"])
                    row.update(
                        {
                            f"hv_{label}_raw_search_delta_in_union": before_hv
                            - seed_hv
                            - lp_gain
                            - block_gain,
                            f"hv_{label}_pulse_lp_delta": lp_gain,
                            f"hv_{label}_blocks_delta": block_gain,
                            f"hv_{label}_t1_pass1_delta_in_union": after_hv - before_hv,
                            f"hv_{label}_terminal_lp_delta": row[f"hv_{label}"] - after_hv,
                        }
                    )
                row.update(
                    raw_pre_lp_ms=(
                        shadow["raw_pre_lp_ms"]
                        if shadow
                        else len({tuple(v["ms"]) for v in r["pre_lp"]})
                    ),
                    raw_pre_lp_count=len(shadow["raw_pre_lp"] if shadow else r["pre_lp"]),
                    lp_shadow_count=len(shadow["lp_archive"]) if shadow else 0,
                    aligned_shadow_count=len(shadow["aligned_archive"]) if shadow else 0,
                )
            rows.append(row)
    return rows


def pulse_attribution(runs: list[dict]) -> list[dict]:
    """Aggregate by run size, regime, arm and pulse index, using physical witnesses."""
    grouped = defaultdict(list)
    clock_keys = (
        "hv_physical_before",
        "hv_physical_after",
        "hv_initial_before",
        "hv_initial_after",
        "min_bill_before",
        "min_bill_after",
        "front_size_before",
        "front_size_after",
        "delta_hv_from_pulse_lp",
        "delta_hv_from_blocks",
        "inter_pulse_delta_hv",
        "pulse_total_s",
        "delta_hv_from_pulse_lp_initial",
        "delta_hv_from_blocks_initial",
        "inter_pulse_delta_hv_initial",
    )
    split_keys = tuple(
        f"{field}_{when}"
        for field in (
            "raw_archive_size",
            "raw_archive_ms",
            "lp_archive_size",
            "aligned_archive_size",
        )
        for when in ("before", "after_lp", "after")
    )
    for run in runs:
        cfg = run["config"]
        pre, end = (
            {physical_id(v["ms"], v["starts"]) for v in run[k]} for k in ("pre_lp", "archive")
        )
        for i, pulse in enumerate(run["pulses"], 1):
            if "pulse_total_s" not in pulse:
                continue
            assert pulse["pulse_index"] == i
            key = int(cfg["case"].rsplit("_", 1)[1]), cfg["regime"], cfg["arm"], i
            exact = [b for b in pulse["blocks"] if b["outcome"] == "exact"]
            hits = [
                b
                for b in exact
                if any(
                    p[1] < b["parent_objectives"][1] - 1e-7
                    for p in (b.get("objectives"), b.get("aligned_objectives"))
                    if p is not None
                )
            ]
            roots = [r for r in pulse["roots"] if r.get("admitted")]
            ids = {physical_id(r["primal"]["ms"], r["primal"]["starts"]) for r in roots}
            block_ids = set()
            for block in exact:
                block_ids.update(block.get("physical_ids", ()))
                if block.get("aligned_id"):
                    block_ids.add(block["aligned_id"])
            ids.update(block_ids)
            numbers = dict(
                blocks_exact=len(exact),
                blind_hits=len(hits),
                block_admissions=sum(
                    bool(b.get("admitted") or b.get("aligned_admitted")) for b in exact
                ),
                lp_admissions=len(roots),
                candidate_count=len(ids),
                block_witness_count=len(block_ids),
                kept_pre_lp=len(ids & pre),
                kept_final=len(ids & end),
                proposal_truncated=int(pulse["proposal_truncated"]),
                block_deadline=int(pulse.get("block_deadline", False)),
                lp_budget_truncations=int("lp_truncated" in pulse),
                lp_timeouts=sum(
                    r["outcome"] in ("deadline", "solver_timeout") for r in pulse["roots"]
                ),
                repeated_roots=sum(
                    bool(r.get("repeat_root")) or r["outcome"] == "repeated_local_saturation"
                    for r in pulse["roots"]
                ),
            )
            numbers.update(
                {
                    f"blind_hits_cap_{round(cap * 100)}": sum(
                        b["common_cap_bill_hits"][str(round(cap * 100))] for b in exact
                    )
                    for cap in CAPS
                }
            )
            if "parent_attempts" in pulse:
                attempts = pulse["parent_attempts"]
                numbers.update(
                    fallbacks=pulse["fallback_count"],
                    block_parent_attempts=len(attempts),
                    priced_parents=sum(x["priced"] for x in attempts),
                    price_available_parents=sum(x["price_available"] for x in attempts),
                    lp_relay_roots=sum(x["anchor_archive"] == "lp" for x in pulse["roots"]),
                    lp_relay_admitted=sum(x["anchor_archive"] == "lp" for x in roots),
                )
                if cfg.get("version", 0) >= 5:
                    numbers.update(
                        cached_price_parents=sum(x["dual_source"] == "cached" for x in attempts),
                        cached_priced_parents=sum(
                            x["dual_source"] == "cached" and x["priced"] for x in attempts
                        ),
                    )
                numbers.update(
                    {
                        f"parent_{x}_used": int(pulse["parent_corner"] == x)
                        for x in ("cap_105", "cap_125", "cap_150", "bill_min")
                    }
                )
            grouped[key].append((pulse, numbers))
    result = []
    for (size, regime, arm, index), pairs in sorted(grouped.items()):
        pulses, numbers = zip(*pairs, strict=True)
        row = dict(size=size, regime=regime, arm=arm, pulse_index=index, runs=len(pairs))
        keys = (*clock_keys, *split_keys) if "parent_attempts" in pulses[0] else clock_keys
        for k in keys:
            values = [p[k] for p in pulses if p.get(k) is not None]
            row[f"{k}_mean"] = sum(values) / len(values) if values else None
        stars = [p["proxy_k_star"] for p in pulses if p["proxy_k_star"] is not None]
        row.update(
            proxy_k_star_observations=len(stars),
            proxy_k_star_median=median(stars) if stars else None,
        )
        row.update({k: sum(n[k] for n in numbers) for k in numbers[0]})
        row["blind_hit_rate"] = (
            row["blind_hits"] / row["blocks_exact"] if row["blocks_exact"] else None
        )
        for kind in ("pre_lp", "final"):
            row[f"candidate_survival_{kind}"] = (
                row[f"kept_{kind}"] / row["candidate_count"] if row["candidate_count"] else None
            )
        result.append(row)
    return result


def main() -> None:
    """Publish per-instance paired CSV and a compact machine-readable rollup."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    runs = checked_runs(args.campaign)
    rows = table(args.campaign, loaded=runs)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "PAIRED.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pulse_rows = pulse_attribution(runs)
    with (args.out / "PULSE_ATTRIBUTION.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = (
            list(pulse_rows[0]) if pulse_rows else ["size", "regime", "arm", "pulse_index", "runs"]
        )
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(pulse_rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["regime"], r["arm"]].append(r)
    sums = [
        "exact_replays",
        "exact_errors",
        "late",
        "pulses",
        "pulse_certified",
        "pulse_primal_admitted",
        "pulse_lp_s",
        "t1_batches",
        "lp_attempted",
        "lp_certified",
        "block_candidates",
        "block_exact",
        "blind_saving_hits",
        "blind_hits_cap_105",
        "blind_hits_skeleton_survived",
        "block_admissions",
        "proxy_deficit_prefixes",
        "proxy_crossings",
    ]
    totals = {}
    for (regime, arm), rs in sorted(groups.items()):
        throughput = [r["throughput_retained"] for r in rs if r["throughput_retained"] is not None]
        totals[f"{regime}/{arm}"] = dict(
            runs=len(rs),
            median_throughput_retained=median(throughput) if throughput else None,
            median_hv_physical=median(r["hv_physical"] for r in rs),
            median_hv_initial=median(r["hv_initial"] for r in rs),
            **{k: sum(r[k] for r in rs) for k in sums},
        )
    (args.out / "SUMMARY.json").write_text(json.dumps(totals, indent=2) + "\n", encoding="utf-8")
    print(f"Aggregated {len(rows)} verified runs across {len(groups)} regime/arm pairs.")


if __name__ == "__main__":
    main()
