"""OS-to-T1 witness handoff prototype, isolated from the production terminal."""

from __future__ import annotations

from collections import defaultdict
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from run_order_b_gate2 import B02, OUT, WEIGHT_HASH, _original
from run_order_b_stage_b0 import DEV, HISTORY, archived, publish, sha
from run_order_b_stage_b02 import git, manifest, read, verify

from geo_llm_scheduler.domain.models import Genotype, Schedule
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments.metrics import hypervolume
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.neural_timing.batch import NativeWitnesses
from geo_llm_scheduler.neural_timing.curve_union import local_front
from geo_llm_scheduler.neural_timing.order_b_os import OrderAudit, OrderEngine, Witness
from geo_llm_scheduler.scheduling.resources import est_for, union_length
from geo_llm_scheduler.scheduling.ssgs import decode, refresh_diagnostics
from geo_llm_scheduler.utils.numeric import TOL

WINNERS = (
    (
        "F08_200",
        "v2_ab",
        "0107cd9521f5b6786be7909e06f2d04512bc2ab6e13e38a5528db997496091b6",
        14.301500,
    ),
    (
        "F06_200",
        "v2_intra_b",
        "d31d50a42946aa36406e50809646e086a8b60af274be605cbf35cc3cd905a0cf",
        17.770707,
    ),
)


def _bits(a: Any, b: Any) -> bool:
    return np.array_equal(
        np.asarray(a, dtype=np.float64).view(np.uint64),
        np.asarray(b, dtype=np.float64).view(np.uint64),
    )


def _from_os(engine: OrderEngine, ms: tuple[int, ...], witness: Witness) -> NativeWitnesses:
    p = engine.problem
    g = Genotype(ms, tuple(op // 2 for op in witness.order))
    sched = Schedule(witness.starts)
    score = evaluate(p, g, sched)
    assert score.feasible
    assert score.objectives == (witness.flow, witness.bill)
    ready = [est_for(p, g, sched, o) for o in range(p.operation_count)]
    wait = refresh_diagnostics(p, g, sched)
    assert _bits(wait.starts, sched.starts)
    loads = [[0.0, 0.0, 0.0] for _ in p.instances]
    intervals: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for o, m in enumerate(ms):
        profile = p.profile(o)
        loads[m][0] += profile.duration * profile.compute
        loads[m][1] += profile.duration * profile.vram
        intervals[m].append((sched.starts[o], sched.end(p, o)))
    for m, items in intervals.items():
        loads[m][2] = union_length(items)
    gaps = []
    for windows in score.windows:
        ordered = sorted(windows, reverse=True)
        gaps.append(ordered[0] - (ordered[1] if len(ordered) > 1 else 0.0) if ordered else 0.0)
    payload = {
        "frontier": [
            {
                "order": witness.order,
                "starts": sched.starts,
                "flow": score.flow,
                "bill": score.bill,
                "horizon": sched.horizon(p),
                "tou": score.tou,
                "demand": score.demand,
                "windows": score.windows,
                "origin": "os_handoff",
            }
        ],
        "ready": ready,
        "resource_wait": wait.resource_wait,
        "machine_load": loads,
        "peak_gap": gaps,
    }
    return NativeWitnesses(p, g, payload, engine._static)


def _native_errors(batch: dict[str, Any], slot: int, cand: Any, p: Any) -> dict[str, float]:
    ev = cand.evaluation
    expected = {
        "flows": ev.flow,
        "bills": ev.bill,
        "tous": ev.tou,
        "horizons": cand.schedule.horizon(p),
    }
    errors = {key: abs(float(batch[key][slot]) - value) for key, value in expected.items()}
    errors["demands"] = max(
        abs(float(a) - b) for a, b in zip(batch["demands"][slot], ev.demand, strict=True)
    )
    assert all(
        value <= (TOL.time if k in ("flows", "horizons") else TOL.cost)
        for k, value in errors.items()
    ), errors
    return errors


def _expand(
    engine: OrderEngine,
    group: NativeWitnesses,
    model: Any,
    cap: int,
    *,
    preserve_order: bool = False,
) -> dict[str, Any]:
    from geo_llm_scheduler.neural_timing.run2 import infer

    torch = import_module("torch")
    device = torch.device("cpu")
    begin = perf_counter()
    batch = infer(model, engine, group, device, cap)
    policy_ms = (perf_counter() - begin) * 1000
    assert len(batch["feasible"]) == 20 and bool(batch["feasible"].all())
    assert group.fastest is not None
    raw_zero_matches = _bits(batch["starts"][0], group.fastest["starts"])
    raw_order_matches = tuple(batch["commit_orders"][0]) == tuple(group.fastest["order"])
    pin_ms = 0.0
    if preserve_order and (not raw_zero_matches or not raw_order_matches or batch["fell_back"][0]):
        # Absolute zero anchors preserve timing but may change the serial order for ties.
        begin = perf_counter()
        pinned = engine.expand(group, np.zeros((1, len(group.genotype.ms))), endpoint=True)
        pin_ms = (perf_counter() - begin) * 1000
        for key in (
            "starts",
            "commit_orders",
            "flows",
            "bills",
            "tous",
            "demands",
            "horizons",
            "fell_back",
            "feasible",
        ):
            batch[key][0] = pinned[key][0]
    if preserve_order:
        assert not batch["fell_back"][0] and _bits(batch["starts"][0], group.fastest["starts"])
        assert tuple(batch["commit_orders"][0]) == tuple(group.fastest["order"])
    rows: list[dict[str, Any]] = []
    start = perf_counter()
    for slot in range(20):
        cand = engine.certify_row(group, batch, slot, diagnostics=False, serial_order=True)
        ev = cand.evaluation
        rows.append(
            {
                "slot": slot,
                "starts": cand.schedule.starts,
                "flow": ev.flow,
                "bill": ev.bill,
                "tou": ev.tou,
                "demand": ev.demand,
                "horizon": cand.schedule.horizon(engine.problem),
                "order": [int(o) for o in batch["commit_orders"][slot]],
                "fallback": bool(batch["fell_back"][slot]),
                "moves": int(batch["nonzero_moves"][slot]),
                "native_error": _native_errors(batch, slot, cand, engine.problem),
            }
        )
    return {
        "rows": rows,
        "raw_zero_starts_bitwise": raw_zero_matches,
        "raw_zero_order_matches": raw_order_matches,
        "policy_ms": policy_ms,
        "endpoint_pin_ms": pin_ms,
        "exact_ms": (perf_counter() - start) * 1000,
        "native_max_abs_error": max(e for row in rows for e in row["native_error"].values()),
    }


def _points(rows: list[dict[str, Any]]) -> list[tuple[float, float]]:
    return [(row["flow"], row["bill"]) for row in rows]


def _compare(
    base: list[tuple[float, float]],
    expansions: dict[str, list[tuple[float, float]]],
    cap: float,
    ideal: list[float],
    upper: list[float],
) -> dict[str, Any]:
    def score(rows: list[tuple[float, float]]) -> dict[str, Any]:
        efficient = local_front(rows)
        norm = [
            ((f - ideal[0]) / (upper[0] - ideal[0]), (b - ideal[1]) / (upper[1] - ideal[1]))
            for f, b in efficient
        ]
        reference = (1.1, 1.1)
        hv_points = [(f, b) for f, b in norm if f <= reference[0] and b <= reference[1]]
        return {
            "hv": hypervolume(hv_points, reference),
            "bill_1_05": min((b for f, b in efficient if f <= cap + TOL.time), default=None),
            "frontier": efficient,
            "outside_hv_reference": len(norm) - len(hv_points),
        }

    baseline = score(base)
    result = {arm: score([*base, *points]) for arm, points in expansions.items()}
    for arm in result.values():
        arm["delta_hv_vs_common"] = arm["hv"] - baseline["hv"]
        arm["delta_hv_vs_parallel"] = arm["hv"] - result["parallel"]["hv"]
        x, y = result["parallel"]["bill_1_05"], arm["bill_1_05"]
        arm["saving_vs_parallel"] = None if x is None or y is None else x - y
    return {
        "common": baseline,
        "arms": result,
        "ideal": ideal,
        "upper": upper,
        "reference_normalized": [1.1, 1.1],
    }


def run(model: Any, moves: int) -> None:
    """Certify both frozen witnesses, compare K20 arms, and publish their exact rows."""
    assert moves == 8, moves
    index = manifest(B02)
    old = read(B02 / "RUN_IDENTITY.json")
    historical = read(HISTORY / "DEV30_RESULTS.json")
    historical_cases = historical["cases"]
    audit_rows = []
    for name, origin, ms_hash, expected in WINNERS:
        entry = f"cells/{name}/{ms_hash}_1.05.json"
        sealed = verify(B02, index, [entry])
        problem_path = DEV / f"{name}.json"
        assert sha(problem_path) == old["inputs"][name]
        cell = read(B02 / entry)
        assert any(row["source"] == origin for row in cell["sources"])
        selected = cell["prefixes"]["1024"]["winner"]
        assert round(selected["bill"], 6) == expected
        witness = Witness(
            **{
                **selected,
                **{key: tuple(selected[key]) for key in ("order", "starts", "demand")},
            }
        )
        ms = tuple(cell["ms"])
        engine = OrderEngine(load_instance(problem_path))
        audit = OrderAudit()
        checked = audit.certify(engine, ms, witness)
        assert _bits(checked.starts, witness.starts) and checked == witness
        genotype = Genotype(ms, tuple(op // 2 for op in witness.order))
        assert _bits(decode(engine.problem, genotype).starts, witness.starts)

        begin = perf_counter()
        os_group = _from_os(engine, ms, checked)
        handoff_ms = (perf_counter() - begin) * 1000
        begin = perf_counter()
        est_group = engine.extract_est_features(ms)
        reset_ms = (perf_counter() - begin) * 1000
        assert est_group.fastest is not None and os_group.fastest is not None
        # Use equivalent Python features once on the EST origin to check the mapping.
        est_ref = audit.certify(engine, ms, _original(est_group))
        rebuilt = _from_os(engine, ms, est_ref)
        feature_error = {
            key: float(np.max(np.abs(np.asarray(est_group.payload[key]) - rebuilt.payload[key])))
            for key in ("ready", "resource_wait", "machine_load", "peak_gap")
        }
        assert all(e <= TOL.time for e in feature_error.values()), feature_error
        # Warm one identical policy path before timing both arms.
        _expand(engine, est_group, model, moves)
        serial = _expand(engine, os_group, model, moves, preserve_order=True)
        reset = _expand(engine, est_group, model, moves)
        zero = serial["rows"][0]
        os_point = (witness.flow, witness.bill)
        zero_matches = _bits(zero["starts"], witness.starts)
        zero_order_matches = tuple(zero["order"]) == witness.order
        zero_delta = [zero["flow"] - witness.flow, zero["bill"] - witness.bill]
        assert zero_matches and zero_order_matches and zero_delta == [0.0, 0.0]
        assert reset["rows"][0]["starts"] != witness.starts
        pre = _points(est_group.payload["frontier"])
        reset_points = _points(reset["rows"])
        serial_points = _points(serial["rows"])
        expansions = {
            "os_only": [os_point],
            "wrong_reset": reset_points,
            "parallel": [os_point, *reset_points],
            "serial": serial_points,
        }
        upper = [max(v) for v in zip(*local_front([*pre, *reset_points, *serial_points]))]
        lower = [min(v) for v in zip(*local_front([*pre, *reset_points, *serial_points]))]
        upper = [max(hi, lo + 1e-9) for hi, lo in zip(upper, lower, strict=True)]
        backing = _points(archived(name, "v2"))
        frame = historical_cases[name]["physical_reference"]
        historical_comparison = _compare(
            backing, expansions, cell["cap"], frame["ideal"], frame["nadir"]
        )
        audit_rows.append(
            {
                "case": name,
                "source": origin,
                "frozen_prefix": 1024,
                "input_sha256": sha(problem_path),
                "witness_sha256": sealed[entry],
                "ms": ms,
                "witness": selected,
                "historical_1_05_cap": cell["cap"],
                "est": est_group.fastest,
                "slot0_bitwise_starts": zero_matches,
                "slot0_original_order": zero_order_matches,
                "slot0_exact_flow_bill_delta": zero_delta,
                "frozen_os_audit": vars(audit),
                "est_feature_reference_error": feature_error,
                "serial_feature_ms": handoff_ms,
                "reset_feature_ms": reset_ms,
                "serial_k20": serial,
                "reset_k20": reset,
                "local_comparison": _compare(pre, expansions, cell["cap"], lower, upper),
                "historical_comparison": historical_comparison,
            }
        )
        print(
            name,
            "slot0",
            zero_matches,
            "local",
            {
                arm: (value["bill_1_05"], value["hv"])
                for arm, value in audit_rows[-1]["local_comparison"]["arms"].items()
            },
            flush=True,
        )
    publish(
        OUT / "OS_T1_HANDOFF.json",
        {
            "status": "complete",
            "weights_sha256": WEIGHT_HASH,
            "moves": moves,
            "K": 20,
            "historical_frame_sha256": sha(HISTORY / "DEV30_RESULTS.json"),
            "source_sha256": sha(Path(__file__)),
            "source_commit": git("rev-parse", "HEAD"),
            "rows": audit_rows,
        },
    )
