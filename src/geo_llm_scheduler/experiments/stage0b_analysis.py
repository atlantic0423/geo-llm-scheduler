"""Prespecified clustered analysis for complete Stage 0B-v2 paired blocks."""

from itertools import combinations, product
from math import comb, isfinite
from statistics import mean
from typing import Any

import numpy as np

from geo_llm_scheduler.experiments.stage0b_catalog import STAGE0B_TEMPLATES, destroy_count

ARMS = tuple(STAGE0B_TEMPLATES)
STATE_COLUMNS = ("stagnation", "gap", "tou_fraction", "admission_rate")


def _contrasts(jobs: int) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for arm, spec in STAGE0B_TEMPLATES.items():
        rows.append(
            [
                spec.mutation_probability,
                {6: -1, 3: 0, 1: 1}[spec.ls_width],
                {"load_proxy": -1, "random_legal_path": 0, "tou_proxy": 1}[
                    spec.cross_region_mutation
                ],
                spec.replacement_cap,
                spec.neighborhood,
                destroy_count(arm, 200) - 4,
            ]
        )
    raw = np.array(rows, dtype=float)
    center, scale = raw.mean(axis=0), raw.std(axis=0)
    _, r = np.linalg.qr((raw - center) / scale)
    r = np.sign(np.diag(r))[:, None] * r
    raw[:, -1] = [destroy_count(arm, jobs) - 4 for arm in ARMS]
    z = (raw - center) / scale
    return np.linalg.solve(r.T, z.T).T * np.sqrt(len(ARMS)), z[:, :4]


def _groups(values: np.ndarray, labels: list[str]) -> dict[str, float]:
    return {
        label: float(np.mean(values[np.array(labels) == label])) for label in sorted(set(labels))
    }


def _leave_family(values: np.ndarray, families: list[str]) -> dict[str, float]:
    return {f: float(np.mean(values[np.array(families) != f])) for f in sorted(set(families))}


def _fit(x: np.ndarray, y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    train = x.reshape(-1, x.shape[-1])
    return pred @ np.linalg.solve(train.T @ train + np.eye(train.shape[-1]), train.T @ y.ravel())


def _prediction(y: np.ndarray, states: np.ndarray, families: list[str], sizes: list[str]) -> dict:
    q = np.stack([_contrasts(int(size[1:]))[0] for size in sizes])
    _, original = _contrasts(200)
    control = ARMS.index("M1")
    q = q - q[:, control : control + 1]
    original = original - original[control]
    p = states[..., :1]
    base = np.broadcast_to(q[:, None, None, :, :], (*p.shape[:-1], *q.shape[-2:]))
    time = base * (2 * p[..., None] - 1)
    lean = np.concatenate((base, time), axis=-1)
    methods = ("M1", "fixed", "size", "clock", "size_clock", "nested_clock", "state")
    by_method = {m: np.zeros(y.shape[:-1]) for m in methods}
    selected = {m: np.full(y.shape[:-1], control, dtype=int) for m in methods}
    family_arr, size_arr = np.array(families), np.array(sizes)
    for f in sorted(set(families)):
        test = family_arr == f
        train = ~test
        state = states[..., 1:]
        mu, std = state[train].mean(axis=(0, 1, 2)), state[train].std(axis=(0, 1, 2))
        centered = (state - mu) / np.where(std > 1e-12, std, 1.0)
        rich = np.concatenate((lean, centered[..., None, :] * original), axis=-1)
        selected["nested_clock"][test] = _fit(lean[train], y[train], lean[test]).argmax(axis=-1)
        selected["state"][test] = _fit(rich[train], y[train], rich[test]).argmax(axis=-1)
        selected["fixed"][test] = y[train].mean(axis=(0, 1, 2)).argmax()
        selected["clock"][test] = y[train].mean(axis=(0, 1)).argmax(axis=-1)
        for n in sorted(set(sizes)):
            selected["size"][test & (size_arr == n)] = (
                y[train & (size_arr == n)].mean(axis=(0, 1, 2)).argmax()
            )
            selected["size_clock"][test & (size_arr == n)] = (
                y[train & (size_arr == n)].mean(axis=(0, 1)).argmax(axis=-1)
            )
    for m in methods:
        by_method[m] = np.take_along_axis(y, selected[m][..., None], axis=-1)[..., 0]
    paired = {m: (by_method["state"] - by_method[m]).mean(axis=(1, 2)) for m in methods[:-1]}
    direct = paired["size_clock"]
    families_gain = _groups(direct, families)
    sensitivity = {m: _leave_family(v, families) for m, v in paired.items()}
    passed = (
        all(np.mean(v) >= 0.005 for v in paired.values())
        and np.count_nonzero(direct > 0) >= 16
        and sum(v > 0 for v in families_gain.values()) >= 5
        and all(v > 0 for subset in sensitivity.values() for v in subset.values())
    )
    return {
        "passed": bool(passed),
        "mean_delta": {m: float(np.mean(v)) for m, v in by_method.items()},
        "state_minus": {m: v.tolist() for m, v in paired.items()},
        "size_clock_family": families_gain,
        "leave_family": sensitivity,
        "selected": {m: np.array(ARMS)[a].tolist() for m, a in selected.items()},
    }


def analyze_probes(rows: list[dict[str, Any]]) -> dict:
    """Evaluate the complete sealed panel without refitting thresholds."""
    instances = sorted({row["instance"] for row in rows})
    families = [i.split("_")[2] for i in instances]
    sizes = [i.split("_")[1] for i in instances]
    indexed = {(r["instance"], r["seed"], r["pct"], r["arm"]): r for r in rows}
    if (
        len(instances) != 24
        or len(set(families)) != 8
        or len(indexed) != len(rows)
        or len(rows) != 768
    ):
        raise ValueError("Incomplete or duplicate probe matrix")
    y, near = np.zeros((24, 2, 2, 8)), np.zeros((24, 2, 2, 8))
    states = np.zeros((24, 2, 2, 5))
    for j, i in enumerate(instances):
        for r, seed in enumerate((42101, 42102)):
            for t, pct in enumerate((20, 68)):
                group = [indexed[i, seed, pct, a] for a in ARMS]
                base = group[ARMS.index("M1")]
                if any(
                    row["suffix_seed"] != base["suffix_seed"]
                    or row["state"] != base["state"]
                    or row["checkpoint_sha256"] != base["checkpoint_sha256"]
                    or row["external_scale"] != base["external_scale"]
                    for row in group
                ):
                    raise ValueError(f"Unpaired probe block: {i}, {seed}, {pct}")
                states[j, r, t] = [base["state"][k] for k in ("progress", *STATE_COLUMNS)]
                for k, arm in enumerate(group):
                    for key, target in (("normalized_score", y), ("window_score", near)):
                        control = base[key]
                        if not isfinite(control) or control <= 1e-8 or not isfinite(arm[key]):
                            raise ValueError("Invalid common score or M1 denominator")
                        target[j, r, t, k] = (arm[key] - control) / control
    if not np.isfinite(states).all():
        raise ValueError("Invalid predecision state")
    d = y[..., ARMS.index("M2")] - y[..., ARMS.index("M7")]
    reversed_mask = np.asarray(((d[..., 0] >= 0.005) & (d[..., 1] <= -0.005)).all(axis=1))
    interaction = (d[..., 0] - d[..., 1]).mean(axis=1)
    family_i = _groups(interaction, families)
    used = int(np.count_nonzero(interaction))
    positive = int(np.count_nonzero(interaction > 0))
    sign_p = sum(comb(used, n) for n in range(positive, used + 1)) / 2**used
    fm = np.array(list(family_i.values()))
    family_p = mean(
        bool(float(np.dot(fm, signs)) >= fm.sum() - 1e-12)
        for signs in product((-1, 1), repeat=len(fm))
    )
    coverage = sorted({n for n, ok in zip(sizes, reversed_mask) if ok})
    phase = (
        np.count_nonzero(reversed_mask) >= 14
        and len(coverage) == 3
        and sum(x > 0 for x in family_i.values()) >= 5
        and interaction.mean() >= 0.01
        and sign_p < 0.05
    )
    oracle = np.zeros((24, 2, 2))
    for r in range(2):
        fit, test = y[:, 1 - r], y[:, r]
        best_phase = fit.argmax(axis=-1)
        best_fixed = fit.mean(axis=1).argmax(axis=-1)
        oracle[:, r] = (
            np.take_along_axis(test, best_phase[..., None], axis=-1)[..., 0]
            - (np.take_along_axis(test, best_fixed[:, None, None], axis=-1)[..., 0])
        )
    g = oracle.mean(axis=(1, 2))
    g_family = _groups(g, families)
    predictions = _prediction(y, states, families, sizes)
    comparisons: dict[str, Any] = {}
    for a, b in combinations(range(len(ARMS)), 2):
        pair = y[..., a] - y[..., b]
        by_i = (pair[..., 0] - pair[..., 1]).mean(axis=1)
        comparisons[f"{ARMS[a]}~{ARMS[b]}"] = {
            "early": float(pair[..., 0].mean()),
            "late": float(pair[..., 1].mean()),
            "interaction": float(by_i.mean()),
            "size": _groups(by_i, sizes),
            "family": _groups(by_i, families),
            "dual_seed_reversal": int(
                np.count_nonzero(((pair[..., 0] >= 0.005) & (pair[..., 1] <= -0.005)).all(axis=1))
            ),
        }
    gates = {
        "complete": True,
        "phase": bool(phase),
        "oracle": bool(
            g.mean() >= 0.01
            and np.count_nonzero(g > 0) >= 18
            and sum(x > 0 for x in g_family.values()) >= 6
        ),
        "state": bool(predictions["passed"]),
    }
    return {
        "gates": gates,
        "go": all(gates.values()),
        "instances": instances,
        "arms": ARMS,
        "reversal": {i: bool(ok) for i, ok in zip(instances, reversed_mask)},
        "interaction": interaction.tolist(),
        "phase_by_size": _groups(interaction, sizes),
        "phase_by_family": family_i,
        "sign_p": sign_p,
        "family_flip_p": family_p,
        "reversal_sizes": coverage,
        "primary_d": d.tolist(),
        "terminal_delta": y.tolist(),
        "window_delta": near.tolist(),
        "comparisons": comparisons,
        "escape_vs_tou": {
            key: -comparisons["M4~M5"][key] for key in ("early", "late", "interaction")
        },
        "oracle": {
            "mean": float(g.mean()),
            "by_instance": g.tolist(),
            "by_family": g_family,
            "by_size": _groups(g, sizes),
            "leave_family": _leave_family(g, families),
            "optimistic": float(
                (y.max(axis=-1).mean(axis=-1) - y.mean(axis=2).max(axis=-1)).mean()
            ),
        },
        "lofo": predictions,
    }
