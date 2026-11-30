"""Physical continuous-time anchor support shared by the policy and rule arm."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geo_llm_scheduler.neural_timing.batch import NativeWitnesses

K = 20
ANCHOR_COUNT = 7
FLOW_WEIGHTS = np.array([1.0, *np.linspace(18 / 19, 0, 19)], dtype=np.float64)
FLOW_WEIGHTS.flags.writeable = False


@dataclass(frozen=True)
class AnchorCatalogue:
    """Absolute start anchors, validity and residual range per operation."""

    starts: np.ndarray
    valid: np.ndarray
    residual_cap: np.ndarray


def catalogue(group: NativeWitnesses) -> AnchorCatalogue:
    """Build the deterministic v8 physical action support around the fastest EST."""
    best = group.fastest
    if best is None or not group.payload["ready"]:
        raise ValueError("Anchor support requires a feasible EST feature view")
    p = group.problem
    n = p.operation_count
    starts = np.array(best["starts"])
    ready = np.array(group.payload["ready"])
    ms = np.array(group.genotype.ms)
    duration = np.array([p.profile(o).duration for o in range(n)])
    compute = np.array([p.profile(o).compute for o in range(n)])
    vram = np.array([p.profile(o).vram for o in range(n)])
    bounds = min(t.tariffs[-1].end for t in p.regions)
    bound = min(bounds, best["horizon"] + 1800)
    values = np.full((n, ANCHOR_COUNT), -1.0)
    valid = np.zeros_like(values, dtype=bool)
    valid[:, 0] = True
    # 1/2 bracket a downward TOU change, 3 aligns same-machine work,
    # 4 steps off the high window, 5 locally balances consecutive windows,
    # 6 moves to the nearest feasible earlier bill window without changing MS.
    for region, region_data in enumerate(p.regions):
        selected = np.flatnonzero([p.instances[m].region == region for m in ms])
        if not selected.size:
            continue
        drops = np.array(
            [
                b.start
                for a, b in zip(region_data.tariffs, region_data.tariffs[1:])
                if b.price < a.price
            ]
        )
        if len(drops):
            index = np.searchsorted(drops, starts[selected], side="right")
            coming = index < len(drops)
            os = selected[coming]
            at = drops[index[coming]]
            values[os, 1] = at
            values[os, 2] = at - duration[os]
        windows = np.asarray(best["windows"][region])
        if len(windows):
            peak = int(windows.argmax())
            # Both fixed-window period and the individual operation are continuous.
            next_window = (peak + 1) * 900.0
            on_peak = (starts[selected] < next_window) & (
                starts[selected] + duration[selected] > peak * 900.0
            )
            os = selected[on_peak]
            values[os, 4] = next_window
            next_power = windows[peak + 1] if peak + 1 < len(windows) else 0.0
            power = np.array(
                [p.instances[ms[o]].active_kw - p.instances[ms[o]].idle_kw for o in os]
            )
            previous_overlap = np.maximum(
                0.0,
                np.minimum(starts[os] + duration[os], next_window)
                - np.maximum(starts[os], peak * 900.0),
            )
            shift = np.minimum(
                duration[os],
                np.divide(
                    (windows[peak] - next_power) * 450.0,
                    power,
                    out=np.zeros_like(power),
                    where=power > 0,
                ),
            )
            values[os, 5] = next_window - np.clip(previous_overlap - shift, 0, duration[os])
            values[os, 6] = np.floor(starts[os] / 900.0) * 900.0 - duration[os]
    for m, machine in enumerate(p.instances):
        os = np.flatnonzero(ms == m)
        if len(os) < 2:
            continue
        overlaps = (compute[os, None] + compute[os] <= 1) & (
            vram[os, None] + vram[os] <= machine.vram
        )
        np.fill_diagonal(overlaps, False)
        t = starts[os]
        eligible = overlaps & (t[None, :] >= ready[os, None]) & (t[None, :] != t[:, None])
        dist = np.where(eligible, np.abs(t[None, :] - t[:, None]), np.inf)
        ids = dist.argmin(axis=1)
        ok = np.isfinite(dist[np.arange(len(os)), ids])
        values[os[ok], 3] = t[ids[ok]]
    proposed = values[:, 1:]
    valid[:, 1:] = (
        (proposed >= ready[:, None])
        & (proposed + duration[:, None] <= bound)
        & (np.abs(proposed - starts[:, None]) > 1e-9)
    )
    values[~valid] = -1
    cap = np.maximum(0.0, np.minimum(60.0, bound - values - duration[:, None]))
    cap[~valid] = 0.0
    cap[:, 0] = 0.0
    return AnchorCatalogue(values, valid, cap)
