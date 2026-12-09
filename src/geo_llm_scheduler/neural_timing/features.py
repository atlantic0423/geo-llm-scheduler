"""Masked v8 input tensors built from one native EST view per spatial skeleton."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

from geo_llm_scheduler.neural_timing.actions import AnchorCatalogue, catalogue
from geo_llm_scheduler.neural_timing.batch import NativeWitnesses

TensorMap = dict[str, torch.Tensor]
FEATURE_DIMS = {"ops": 20, "machines": 10, "regions": 8, "tariffs": 9, "windows": 8}


def _one(group: NativeWitnesses) -> tuple[dict[str, np.ndarray], AnchorCatalogue]:
    best = group.fastest
    if best is None:
        raise ValueError("No feasible feature source")
    p = group.problem
    starts = np.asarray(best["starts"])
    ready = np.asarray(group.payload["ready"])
    wait = np.asarray(group.payload["resource_wait"])
    horizon = float(best["horizon"])
    scale = max(900.0, horizon, max(j.release for j in p.jobs))
    coverage = min(r.tariffs[-1].end for r in p.regions)
    num_win = max(1, math.ceil(min(coverage, horizon + 1800) / 900))
    max_segments = max(len(r.tariffs) for r in p.regions)
    ms = np.asarray(group.genotype.ms, dtype=np.int64)
    home = group.static["home"]
    on_region = home[ms]
    tariff = np.zeros((len(p.regions), max_segments, FEATURE_DIMS["tariffs"]))
    windows = np.zeros((len(p.regions), num_win, FEATURE_DIMS["windows"]))
    tariff_mask = np.zeros(tariff.shape[:2], dtype=bool)
    window_mask = np.zeros(windows.shape[:2], dtype=bool)
    regions = []
    prices = np.zeros(len(starts))
    next_edge = np.zeros(len(starts))
    for i, r in enumerate(p.regions):
        positive = [x.price for x in r.tariffs if x.price > 0]
        level = float(np.median(positive)) if positive else 1.0
        ts = np.array([x.end for x in r.tariffs])
        pm = np.array([x.price for x in r.tariffs])
        for k, t in enumerate(r.tariffs):
            tariff[i, k] = (
                t.start / scale,
                t.end / scale,
                (t.end - t.start) / scale,
                (t.start % 900) / 900,
                (t.end % 900) / 900,
                (t.end - t.start) / 900,
                t.price,
                t.price / level,
                (t.price - pm[k - 1]) / level if k else 0.0,
            )
        tariff_mask[i, : len(r.tariffs)] = True
        ids = np.flatnonzero(on_region == i)
        bands = np.minimum(np.searchsorted(ts, starts[ids], side="right"), len(ts) - 1)
        prices[ids] = pm[bands]
        next_edge[ids] = ts[bands] - starts[ids]
        kw = np.asarray(best["windows"][i])
        high = float(kw.max()) if len(kw) else 0.0
        gap = group.payload["peak_gap"][i]
        local = [m for m in p.instances if m.region == i]
        region_idle = sum(m.idle_kw for m in local)
        region_active = sum(m.active_kw for m in local)
        for w in range(num_win):
            a = w * 900.0
            if a >= coverage:
                break
            b = min(a + 900, coverage)
            power = kw[w] if w < len(kw) else 0.0
            windows[i, w] = (
                a / scale,
                b / scale,
                w,
                power,
                high - power,
                high - gap - power,
                region_idle,
                (b - a) / 900,
            )
            window_mask[i, w] = True
        regions.append(
            (r.demand_rate, region_idle, region_active, high, gap, level, len(local), len(ids))
        )
    static_machine = group.static["machine"]
    load = np.asarray(group.payload["machine_load"])
    vram, idle, active = static_machine[:, :3].T
    machines = np.column_stack(
        (
            static_machine,
            load[:, 0] / scale,
            load[:, 1] / (scale * vram),
            load[:, 2] / scale,
            np.full(len(vram), horizon / scale),
            active - idle,
        )
    )
    options = catalogue(group)
    duration, compute, memory = group.static["operations"].T
    release, kv = (np.repeat(group.static[k], 2) for k in ("release", "kv"))
    split = np.repeat(ms[0::2] != ms[1::2], 2)
    ops = np.column_stack(
        (
            np.arange(len(starts)) % 2,
            release / scale,
            duration / scale,
            compute,
            memory / vram[ms],
            split,
            kv / scale,
            starts / scale,
            ready / scale,
            wait / scale,
            (starts % 900) / 900,
            starts / 900,
            duration / 900,
            kv / 900,
            memory,
            prices,
            next_edge / 900,
            np.maximum(0, starts - ready - wait) / scale,
            active[ms],
            options.valid.sum(axis=1) / options.valid.shape[1],
        )
    )
    anchor_feat = np.stack(
        (
            np.where(options.valid, (options.starts - starts[:, None]) / scale, 0),
            options.residual_cap / 900,
        ),
        axis=-1,
    )
    anchor_feat[:, 0] = 0
    return {
        "ops": np.asarray(ops),
        "machines": np.asarray(machines),
        "regions": np.asarray(regions),
        "tariffs": tariff,
        "windows": windows,
        "tariff_mask": tariff_mask,
        "window_mask": window_mask,
        "ms": ms,
        "home": home,
        "anchor_features": anchor_feat,
        "anchor_mask": options.valid,
    }, options


def collate_features(groups: Sequence[NativeWitnesses]) -> tuple[TensorMap, list[AnchorCatalogue]]:
    """Pad topologies and sequences by masks within one operation-count bucket."""
    if not groups or len({g.problem.operation_count for g in groups}) != 1:
        raise ValueError("Use a nonempty single-size feature batch")
    values, options = zip(*(_one(g) for g in groups), strict=True)
    output = {}
    for key in values[0]:
        dims = tuple(max(row[key].shape[i] for row in values) for i in range(values[0][key].ndim))
        dtype = values[0][key].dtype
        padded = np.zeros((len(values), *dims), dtype=dtype)
        for i, row in enumerate(values):
            shape = tuple(slice(0, d) for d in row[key].shape)
            padded[i][shape] = row[key]
        tensor = torch.from_numpy(padded)
        output[key] = tensor.float() if torch.is_floating_point(tensor) else tensor
    for name in ("ops", "machines", "regions"):
        output[f"{name}_mask"] = (
            torch.arange(output[name].shape[1])[None, :]
            < torch.tensor([len(row[name]) for row in values])[:, None]
        )
    return output, list(options)
