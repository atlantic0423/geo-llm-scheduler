"""Azure 2024 verification design with raw-row provenance and real-time windows."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from math import ceil
from pathlib import Path

from geo_llm_scheduler.domain.models import (
    Job,
    ProblemInstance,
    Profile,
    Region,
    ServingInstance,
    Tariff,
)
from geo_llm_scheduler.io.loaders import load_instance, save_instance

from ..stress_v2.audit import features
from ..stress_v2.ledger import W, digest, dump, witness
from .blind import derive
from .paired import reference

SOURCE = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/"
ASSETS = {
    k: f"AzureLLMInferenceTrace_{v}_1week.csv"
    for k, v in (("Code", "code"), ("Conversation", "conv"))
}
CELLS = ((50, 1), (50, 2), (100, 1), (100, 2), (200, 1), (200, 2))
SPAN = 8 * W
FIELDS = ("TIMESTAMP", "ContextTokens", "GeneratedTokens")
TraceRow = tuple[int, str, float, int, int]
DEPLOY: dict = dict(
    prefill_overhead_s=2.0,
    decode_overhead_s=2.0,
    kv_overhead_s=0.02,
    kv_bytes_per_token=131072,
    bandwidth_Bps=1_000_000_000,
    resident_extra_GB=2.0,
    compute_P=0.70,
    compute_D=0.55,
    effective_VRAM_GB=80.0,
    sample_target=4000,
    prefill_calibration_work_s=5400,
    decode_calibration_work_s=3600,
    prefill_rate_floor=1000,
    decode_rate_floor=35,
    clock="UTC; seconds unchanged",
    execution="serial requests within each phase, fixed microbatch size 1; staged KV buffer",
    throughput_measurement="scenario rates sized using only retained tokens in calibration block",
    tenant="unavailable; service stream is the grouping identifier",
)


def apportion(counts: list[int], n: int) -> list[int]:
    """Allocate one group per nonempty bucket, plus capped weighted largest remainders."""
    quota = [int(v > 0) for v in counts]
    assert sum(quota) <= n <= sum(counts)
    left = n - sum(quota)
    # Saturation is handled before the remainder pass, repeating only if some
    # eligible buckets cannot absorb their current Hamilton share.
    while left:
        eligible = [i for i, c in enumerate(counts) if quota[i] < c]
        denom = sum(counts[i] for i in eligible)
        weighted = {i: left * counts[i] for i in eligible}
        saturated = [i for i in eligible if weighted[i] // denom >= counts[i] - quota[i]]
        if saturated:
            for i in saturated:
                left -= counts[i] - quota[i]
                quota[i] = counts[i]
            continue
        for i in eligible:
            quota[i] += weighted[i] // denom
        missing = n - sum(quota)
        for i in sorted(eligible, key=lambda i: (-(weighted[i] % denom), i))[:missing]:
            quota[i] += 1
        break
    return quota


def _collect(path: Path) -> tuple[float, list[list[TraceRow]], int]:
    blocks: list[list[TraceRow]] = [[] for _ in range(7)]
    with path.open(encoding="utf-8-sig", newline="") as file:
        assert tuple(file.readline().rstrip().split(",")) == FIELDS
        first = file.readline().rstrip().split(",")[0]
        origin = float(ceil(datetime.fromisoformat(first).timestamp() / SPAN) * SPAN)
        file.seek(0)
        file.readline()
        rows = 0
        left = datetime.fromtimestamp(origin, tz=timezone.utc).isoformat(sep=" ")[:19]
        right = datetime.fromtimestamp(origin + 7 * SPAN, tz=timezone.utc).isoformat(sep=" ")[:19]
        for line_no, line in enumerate(file, 2):
            rows += 1
            if not left <= line[:19] < right:
                continue
            stamp, context, generated = line.rstrip().split(",")
            timestamp = datetime.fromisoformat(stamp).timestamp()
            slot = int((timestamp - origin) // SPAN)
            assert 0 <= slot < 7 and int(context) >= 0 and int(generated) >= 0
            blocks[slot].append((line_no, stamp, timestamp, int(context), int(generated)))
    return origin, blocks, rows


def _retained(rows: list[TraceRow], service: str, threshold: int) -> list[TraceRow]:
    selected = [r for r in rows if derive(b"Azure-2024/row-thinning/v1", service, r[0]) < threshold]
    return sorted(selected, key=lambda r: (r[2], r[0]))


def _problem(
    rows: list[TraceRow], start: float, n: int, config: dict
) -> tuple[ProblemInstance, dict]:
    bins: list[list[TraceRow]] = [[] for _ in range(8)]
    for row in rows:
        i = int((row[2] - start) // W)
        assert 0 <= i < 8
        bins[i].append(row)
    quota = apportion([len(v) for v in bins], n)
    jobs: list[Job] = []
    memberships = []
    extra = config["resident_extra_GB"]
    per_token = config["kv_bytes_per_token"]
    for b, each in enumerate(bins):
        k = quota[b]
        for j in range(k):
            group = each[j * len(each) // k : (j + 1) * len(each) // k]
            last = group[-1][2]
            input_tokens = sum(x[3] for x in group)
            output_tokens = sum(x[4] for x in group)
            release = last - start
            name = f"batch{len(jobs):03d}"
            p = Profile(
                config["prefill_overhead_s"] + input_tokens / config["vP"],
                config["compute_P"],
                extra + per_token * max(x[3] for x in group) / 1e9,
            )
            d = Profile(
                config["decode_overhead_s"] + output_tokens / config["vD"],
                config["compute_D"],
                extra + per_token * max(x[3] + x[4] for x in group) / 1e9,
            )
            kv = per_token * input_tokens
            jobs.append(
                Job(name, release, p, d, config["kv_overhead_s"] + kv / config["bandwidth_Bps"])
            )
            memberships.append(
                dict(
                    job=name,
                    bucket=b,
                    release_s=release,
                    input_tokens=input_tokens,
                    generated_tokens=output_tokens,
                    kv_bytes=kv,
                    batch_wait_total_s=sum(last - x[2] for x in group),
                    batch_wait_max_s=last - group[0][2],
                    members=[[x[0], x[1], x[3], x[4], last - x[2]] for x in group],
                )
            )
    assert len(jobs) == n and sum(len(x["members"]) for x in memberships) == len(rows)
    bound = SPAN + 10 * W + sum(x.prefill.duration + x.decode.duration + x.kv_delay for x in jobs)
    regions = []
    machines = []
    for r in range(4):
        cut = (1 + r) * W
        factor = 1 + 0.10 * r
        tariffs = (
            Tariff(0, cut, 1.4 * factor),
            Tariff(cut, cut + 2 * W, 0.50 * factor),
            Tariff(cut + 2 * W, bound, 1.15 * factor),
        )
        regions.append(Region(f"site{r}", tariffs, 0.55 + 0.13 * r))
        for j in range(2):
            machines.append(
                ServingInstance(
                    f"site{r}_server{j}", r, config["effective_VRAM_GB"], 0.10, 1, (0, 1)
                )
            )
    return ProblemInstance(tuple(jobs), tuple(regions), tuple(machines)), dict(
        bucket_counts=[len(v) for v in bins],
        bucket_jobs=quota,
        groups=memberships,
        member_fields=[
            "one_based_CSV_line",
            "TIMESTAMP",
            "ContextTokens",
            "GeneratedTokens",
            "batch_wait_s",
        ],
    )


def generate(root: Path, raw: Path, hashes: dict) -> tuple[dict[str, str], dict, list[Path]]:
    """Freeze 12 inputs sourced from two verified original CSVs."""
    folder = root / "trace_12"
    folder.mkdir()
    proof = folder / "provenance"
    proof.mkdir()
    files: dict[str, str] = {}
    manifest: dict = dict(
        source_doc="https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md",
        license="CC-BY 4.0; cite Stojkovic et al., DynamoLLM, HPCA 2025",
        fixed_rule="first complete UTC 7200s block at/after first invocation; block 0 calibration, 1..6 validation in fixed N/rep order",
        raw_observed=list(FIELDS),
        aggregation_derived=[
            "CSV line",
            "bucket",
            "membership",
            "release_s",
            "token sums",
            "batch_wait_s",
        ],
        deployment_scenario=[
            "throughputs",
            "phase overheads",
            "compute",
            "effective VRAM",
            "KV handoff",
            "machines",
            "tariffs",
        ],
        services={},
        config="trace_deployment.json",
    )
    configs = {}
    init = []
    for service, name in ASSETS.items():
        path = raw / name
        source = hashes[name]
        assert digest(path) == source["sha256"] and path.stat().st_size == source["bytes"]
        zero, blocks, total = _collect(path)
        assert all(blocks)
        threshold = (2**128) * min(len(blocks[0]), DEPLOY["sample_target"]) // len(blocks[0])
        selected = _retained(blocks[0], service, threshold)
        config = dict(
            DEPLOY,
            vP=max(
                DEPLOY["prefill_rate_floor"],
                round(sum(x[3] for x in selected) / DEPLOY["prefill_calibration_work_s"]),
            ),
            vD=max(
                DEPLOY["decode_rate_floor"],
                round(sum(x[4] for x in selected) / DEPLOY["decode_calibration_work_s"]),
            ),
            sampling_accept_below_uint128=threshold,
        )
        configs[service] = config
        cal = dict(
            start_utc=datetime.fromtimestamp(zero, timezone.utc).isoformat(),
            end_utc=datetime.fromtimestamp(zero + SPAN, timezone.utc).isoformat(),
            original_requests=len(blocks[0]),
            retained_requests=len(selected),
            retained_input_tokens=sum(x[3] for x in selected),
            retained_output_tokens=sum(x[4] for x in selected),
        )
        definition = dict(
            raw=source, raw_file="trace_raw/" + name, rows=total, calibration=cal, validation=[]
        )
        all_members = set(x[0] for x in blocks[0])
        for i, (n, rep) in enumerate(CELLS, 1):
            start = zero + SPAN * i
            kept = _retained(blocks[i], service, threshold)
            assert not all_members.intersection(x[0] for x in blocks[i])
            all_members.update(x[0] for x in blocks[i])
            p, membership = _problem(kept, start, n, config)
            filename = f"T{service}_{n}_{rep}"
            dest = folder / f"{filename}.json"
            save_instance(p, dest)
            p = load_instance(dest)
            book = witness(p, *reference(p))
            metrics = features(p, {"observation_s": SPAN}, book)
            bins = Counter(int((x[2] - start) // W) for x in blocks[i])
            info: dict = dict(
                input=dest.relative_to(root).as_posix(),
                sha256=digest(dest),
                start_utc=datetime.fromtimestamp(start, timezone.utc).isoformat(),
                end_utc=datetime.fromtimestamp(start + SPAN, timezone.utc).isoformat(),
                raw_requests=len(blocks[i]),
                raw_bucket_counts=[bins[b] for b in range(8)],
                raw_input_tokens=sum(x[3] for x in blocks[i]),
                raw_output_tokens=sum(x[4] for x in blocks[i]),
                retained_requests=len(kept),
                retained_input_tokens=sum(x[3] for x in kept),
                retained_output_tokens=sum(x[4] for x in kept),
            )
            artifact = proof / f"{filename}.json"
            dump(
                artifact,
                dict(
                    **info,
                    **membership,
                    witness=book,
                    metrics=metrics,
                    phase_over_window_quantiles={
                        s: sorted(getattr(x, s).duration / W for x in p.jobs)[n // 2]
                        for s in ("prefill", "decode")
                    },
                ),
            )
            definition["validation"].append(
                dict(
                    **info,
                    provenance=artifact.relative_to(root).as_posix(),
                    provenance_sha256=digest(artifact),
                )
            )
            files[info["input"]] = info["sha256"]
            init.append(dest)
        manifest["services"][service] = definition
    dump(root / "trace_deployment.json", configs)
    manifest["config_sha256"] = digest(root / "trace_deployment.json")
    return files, manifest, init


def read_acquisition(raw: Path) -> dict:
    """Read the received official CSV hashes and fail on any missing asset."""
    data = json.loads((raw / "acquisition.json").read_bytes())
    assert set(data) == set(ASSETS.values()) and all((raw / x).is_file() for x in data)
    return data
