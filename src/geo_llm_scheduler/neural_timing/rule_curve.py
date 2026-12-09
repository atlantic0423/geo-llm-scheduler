"""Pure-rule K-curve, with analytic prescreen and one physical evaluation batch."""

from __future__ import annotations

from typing import Any

import numpy as np

from geo_llm_scheduler.neural_timing.actions import FLOW_WEIGHTS, AnchorCatalogue, catalogue
from geo_llm_scheduler.neural_timing.batch import BatchEngine, NativeWitnesses


def _marginals(group: NativeWitnesses, options: AnchorCatalogue) -> tuple[np.ndarray, np.ndarray]:
    best = group.fastest
    assert best is not None
    p = group.problem
    old = np.asarray(best["starts"])
    times = np.maximum(0.0, options.starts)
    n = len(old)
    duration = np.array([p.profile(o).duration for o in range(n)])
    ms = np.array(group.genotype.ms)
    delta_time = times - old[:, None]
    new_end = times + duration[:, None]
    delta_flow = delta_time.copy()
    # Prefill motion first consumes the existing inter-stage idle slack.
    ready = np.asarray(group.payload["ready"])
    slack = np.maximum(0.0, old[1::2] - ready[1::2])
    delta_flow[0::2] = np.maximum(0.0, delta_time[0::2] - slack[:, None])
    delta_bill = np.zeros_like(times)
    for m, machine in enumerate(p.instances):
        os = np.flatnonzero(ms == m)
        if not len(os):
            continue
        region = p.regions[machine.region]
        windows = np.asarray(best["windows"][machine.region])
        tariffs = region.tariffs

        def tariff_energy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            a, b = np.broadcast_arrays(a, b)
            result = np.zeros_like(a)
            for t in tariffs:
                if t.start > b.max():
                    break
                result += t.price * np.maximum(0.0, np.minimum(t.end, b) - np.maximum(t.start, a))
            return result

        a, b = times[os], new_end[os]
        old_a, old_b = old[os, None], (old + duration)[os, None]
        # Approximate marginal work by subtracting strongest same-machine
        # overlap. Capacity is handled by the real continuous decoder.
        use = old[os]
        stop = use + duration[os]
        other = np.arange(len(os))[:, None] != np.arange(len(os))[None, :]
        old_overlap = np.max(
            np.maximum(0.0, np.minimum(old_b, stop) - np.maximum(old_a, use)) * other, axis=1
        )
        new_overlap = np.max(
            np.maximum(0.0, np.minimum(b[:, :, None], stop) - np.maximum(a[:, :, None], use))
            * other[:, None, :],
            axis=2,
        )
        old_frac = 1 - old_overlap[:, None] / duration[os, None]
        new_frac = 1 - new_overlap / duration[os, None]
        kw = machine.active_kw - machine.idle_kw
        cost = (tariff_energy(a, b) * new_frac - tariff_energy(old_a, old_b) * old_frac) * kw / 3600
        if len(windows) and region.demand_rate:
            peak = float(windows.max())
            # Use all real peak windows and any attainable extension windows.
            relevant = np.flatnonzero(windows >= peak * 0.85)
            lo = relevant * 900.0
            hi = lo + 900.0
            before = (
                np.maximum(
                    0.0, np.minimum(old_b[:, :, None], hi) - np.maximum(old_a[:, :, None], lo)
                )
                * old_frac[:, :, None]
            )
            after = (
                np.maximum(0.0, np.minimum(b[:, :, None], hi) - np.maximum(a[:, :, None], lo))
                * new_frac[:, :, None]
            )
            change = (after - before) * kw / 900
            altered = (windows[relevant] + change).max(axis=-1)
            remaining = np.delete(windows, relevant)
            other_peak = remaining.max() if len(remaining) else 0
            spill = np.maximum(0, b - max(best["horizon"], len(windows) * 900)) * kw / 900
            cost += (np.maximum(np.maximum(altered, other_peak), spill) - peak) * region.demand_rate
        idle = sum(x.idle_kw for x in p.instances)
        median_price = np.median([t.price for t in tariffs])
        cost += np.maximum(0.0, b - best["horizon"]) * idle * median_price / 3600
        delta_bill[os] = cost
    return delta_flow, delta_bill


def rule_actions(
    group: NativeWitnesses,
    weights: np.ndarray = FLOW_WEIGHTS,
    *,
    cap: int = 13,
) -> np.ndarray:
    """Return reproducible rule anchor IDs for each preference on an EST witness."""
    best = group.fastest
    if best is None:
        raise ValueError("Cannot expand a rejected skeleton")
    options = catalogue(group)
    f, b = _marginals(group, options)
    f = f / max(1.0, best["flow"])
    b = b / max(1e-9, best["bill"])
    # Preserve the same physical EST skeleton phenotype for all untouched
    # operations. Offset zero alone can regenerate a different queue order.
    chosen = np.zeros((len(weights), len(best["starts"])), dtype=np.int64)
    operations = np.arange(group.problem.operation_count)
    # Eight proposals: zero, the six anchor families, a mixed group.
    for slot, weight in enumerate(weights):
        if weight == 1:
            continue
        score = weight * f + (1 - weight) * b
        score[~options.valid] = np.inf
        max_ops = min(cap, max(1, round((1 - weight) * min(12, len(operations) // 6)) + 1))
        candidates = [(0.0, np.array([], dtype=int), np.array([], dtype=int))]
        for family in range(1, options.starts.shape[1] + 1):
            choices = (
                np.argmin(score[:, 1:], axis=1) + 1
                if family == options.starts.shape[1]
                else (np.full(len(operations), family))
            )
            rank = score[operations, choices]
            # Frozen stable low-cost order and a capped number of touched operations.
            inds = np.argsort(rank, kind="stable")[:max_ops]
            inds = inds[rank[inds] < 0]
            flow_cost = np.maximum(0, f[inds, choices[inds]])
            limit = 0.005 + 0.015 * (1 - weight)
            inds = inds[np.cumsum(flow_cost) <= limit]
            if len(inds):
                candidates.append((float(rank[inds].sum()), inds, choices[inds]))
        _, inds, cols = min(candidates, key=lambda c: c[0])
        chosen[slot, inds] = cols
    return chosen


def rule_curve(
    engine: BatchEngine,
    group: NativeWitnesses,
    *,
    workers: int = 1,
    verify: str = "none",
    weights: np.ndarray = FLOW_WEIGHTS,
) -> dict[str, Any]:
    """Evaluate the selected preference slots, starting with the frozen EST endpoint."""
    if weights.ndim != 1 or len(weights) == 0 or weights[0] != 1.0:
        raise ValueError("Rule weights must start with the EST endpoint")
    best = group.fastest
    assert best is not None
    options = catalogue(group)
    ids = rule_actions(group, weights)
    chosen = np.where(
        ids == 0, np.asarray(best["starts"]), options.starts[np.arange(ids.shape[1]), ids]
    )
    result = engine.expand(
        group, np.zeros_like(chosen), anchors=chosen, endpoint=True, workers=workers, verify=verify
    )
    return result


def packing_seconds(group: NativeWitnesses, starts: np.ndarray) -> float:
    """Return overlapped machine work seconds, counting a machine busy interval once."""
    p = group.problem
    ms = np.asarray(group.genotype.ms)
    durations = np.array([p.profile(o).duration for o in range(len(ms))])
    busy = 0.0
    for machine in range(len(p.instances)):
        os = np.flatnonzero(ms == machine)
        ends = starts[os] + durations[os]
        last = 0.0
        for local in np.argsort(starts[os], kind="stable"):
            busy += max(0.0, ends[local] - max(last, starts[os[local]]))
            last = max(last, ends[local])
    return float(durations.sum() - busy)
