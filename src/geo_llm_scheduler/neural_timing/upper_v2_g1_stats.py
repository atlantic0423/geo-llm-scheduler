"""Cross-replica inference and strictly source-held-out G1 residual ranking."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from random import Random
from statistics import mean, median
from typing import Any

import numpy as np
import torch

from geo_llm_scheduler.neural_timing.data import derive
from geo_llm_scheduler.neural_timing.upper_v2_features import MenuFeatures
from geo_llm_scheduler.neural_timing.upper_v2_g1 import HORIZONS, PHASES, future_seed, stage_draws
from geo_llm_scheduler.neural_timing.upper_v2_g1_data import ARMS, SEED, SIZES
from geo_llm_scheduler.neural_timing.upper_v2_policy import PurePriorA, ResidualRLPolicy


@dataclass(frozen=True)
class ReplicateScores:
    """One snapshot's two paired replica tables at a fixed horizon."""

    first: tuple[float, ...]
    second: tuple[float, ...]
    reference: int

    def winners(self) -> tuple[int, int]:
        """Select each replica's best option, breaking ties by menu order."""
        return tuple_argmax(self.first), tuple_argmax(self.second)

    def oracle(self) -> float:
        """Choose in each replica and evaluate its reference margin in the other."""
        a, b = self.winners()
        return (
            (self.second[a] - self.second[self.reference])
            + (self.first[b] - self.first[self.reference])
        ) / 2

    def advantage(self, action: int) -> float:
        """Evaluate a pre-decision action against the shared reference in both futures."""
        r = self.reference
        return ((self.first[action] - self.first[r]) + (self.second[action] - self.second[r])) / 2

    def targets(self) -> tuple[float, ...]:
        """Give within-training-fold mean paired labels for all legal options."""
        return tuple(self.advantage(i) for i in range(len(self.first)))


def tuple_argmax(values: Sequence[float]) -> int:
    """Return the first physical option attaining the maximum score."""
    return max(range(len(values)), key=values.__getitem__)


def score_table(stage: dict[str, Any], horizon: int) -> ReplicateScores:
    """Read the paired physical option utilities for a declared horizon."""
    first, second = (
        tuple(b["horizons"][str(horizon)]["U"] for b in r["branches"]) for r in stage["replicas"]
    )
    return ReplicateScores(first, second, stage["reference"])


def _common(stage: dict[str, Any], horizon: int, actions: tuple[int, int]) -> float:
    return mean(
        data["U_common_exact"] - data["ref_U_common_exact"]
        for replica, action in zip(stage["replicas"], actions, strict=True)
        for data in [replica["branches"][action]["horizons"][str(horizon)]]
    )


def decode_features(stage: dict[str, Any]) -> MenuFeatures | None:
    """Deserialize finite, read-only search-time inputs for a frozen menu."""
    source = stage["features"]
    if source is None:
        if not stage["singleton"] or stage["menu"][0]["child"] is not None:
            raise ValueError("Physical options require stored feature tensors")
        return None
    arrays = [
        np.asarray(source[key], dtype=np.float64)
        for key in ("global_vector", "regions", "parents", "options", "contrast_weights")
    ]
    for field in arrays:
        if not np.isfinite(field).all():
            raise ValueError("Nonfinite archived features")
        field.flags.writeable = False
    global_vector, regions, parents, options, contrast = arrays
    feats = MenuFeatures(
        global_vector, regions, parents, options, contrast, tuple(source["option_parents"])
    )
    expected = len(stage["menu"])
    if (
        feats.global_vector.shape != (18,)
        or feats.regions.ndim != 3
        or feats.regions.shape[-1] != 9
        or feats.parents.shape != (len(feats.regions), 10)
        or feats.options.shape != (expected, 14)
        or feats.contrast_weights.shape != (expected, feats.regions.shape[1])
        or len(feats.option_parents) != expected
        or not all(0 <= p < len(feats.regions) for p in feats.option_parents)
    ):
        raise ValueError("Invalid persisted upper-v2 feature dimensions")
    if not np.allclose(
        PurePriorA().logits(feats).numpy(), stage["prior_logits"], rtol=0, atol=1e-12
    ):
        raise ValueError("Archived inputs no longer reproduce the frozen prior logits")
    return feats


@dataclass(frozen=True)
class Example:
    """Paired training labels and pre-decision features from a single source stage."""

    source: str
    fold: int
    stage: int
    inputs: MenuFeatures | None
    scores: ReplicateScores
    prior: tuple[float, ...] | None = None


def _model_logits(
    model: ResidualRLPolicy, inputs: MenuFeatures, prior: tuple[float, ...] | None
) -> torch.Tensor:
    logits = model.logits(inputs)
    if prior is not None:
        # Preserve exported logits if vectorized tanh differs by last-bit rounding on the analyzer.
        frozen = torch.tensor(prior, dtype=torch.float64, device=logits.device)
        logits = logits + (frozen - PurePriorA().logits(inputs).to(logits.device))
    return logits


def fit_ranker(examples: Sequence[Example], fold: int, epochs: int = 10) -> ResidualRLPolicy:
    """Train a source-isolated listwise residual model without global RNG draws."""
    if not 1 <= epochs <= 10:
        raise ValueError("OOF ranker runs one to ten fixed epochs")
    model = ResidualRLPolicy(derive(SEED, "g1-ranker", fold))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    training = [
        (example.inputs, example.scores.targets(), example.prior)
        for example in examples
        if example.fold != fold and example.inputs is not None and len(example.scores.first) > 1
    ]
    deltas = [
        abs(a - b)
        for _, labels, _ in training
        for i, a in enumerate(labels)
        for b in labels[i + 1 :]
        if a != b
    ]
    temperature = max(1e-3, median(deltas)) if deltas else 1.0
    order = list(range(len(training)))
    for epoch in range(epochs):
        Random(derive(SEED, "g1-ranker-order", fold, epoch)).shuffle(order)
        for idx in order:
            feats, labels, prior = training[idx]
            assert feats is not None
            logits = _model_logits(model, feats, prior)
            centered = torch.tensor(labels, dtype=torch.float64) - max(labels)
            target = torch.softmax(centered / temperature, dim=0)
            loss = -(target * torch.log_softmax(logits, dim=0)).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model


def oof_actions(examples: Sequence[Example], epochs: int = 10) -> dict[tuple[str, int], int]:
    """Score each held-out source with a model fitted only to the other source groups."""
    homes: dict[str, int] = {}
    for item in examples:
        if item.fold not in range(5) or homes.setdefault(item.source, item.fold) != item.fold:
            raise ValueError("Source spilled across frozen OOF folds")
    if set(homes.values()) != set(range(5)):
        raise ValueError("OOF requires nonempty evidence in all five source folds")
    actions = {}
    for fold in range(5):
        model = fit_ranker(examples, fold, epochs)
        with torch.no_grad():
            for ex in examples:
                if ex.fold == fold:
                    key = ex.source, ex.stage
                    if key in actions:
                        raise ValueError("Repeated nominal source stage")
                    actions[key] = (
                        int(_model_logits(model, ex.inputs, ex.prior).argmax())
                        if ex.inputs is not None
                        else 0
                    )
    return actions


def source_bootstrap(rows: Sequence[dict[str, Any]], draws: int = 10_000) -> dict[str, Any]:
    """Paired, size-stratified percentile intervals on independent source means."""
    by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_size[row["jobs"]].append(row)
    rng = np.random.default_rng(SEED)
    metrics = ("oracle", "ranker")
    samples = np.zeros((draws, len(metrics)), dtype=np.float64)
    for size, group in sorted(by_size.items()):
        values = np.asarray([[r[k] for k in metrics] for r in group])
        picks = rng.integers(0, len(group), (draws, len(group)))
        samples += values[picks].sum(axis=1)
    samples /= len(rows)
    return {
        key: dict(
            mean=mean(r[key] for r in rows),
            ci95=[float(x) for x in np.quantile(samples[:, i], (0.025, 0.975))],
        )
        for i, key in enumerate(metrics)
    }


def gate(oracle: float, lower: float, sizes: Sequence[float], ranker: float) -> str:
    """Apply the frozen G1 stop rules in priority order."""
    if oracle < 0.005 or lower <= 0 or sum(v > 0 for v in sizes) < 2:
        return "oracle_insufficient"
    if ranker < 0.25 * oracle:
        return "ranker_insufficient"
    return "pass"


def _validate_stage(stage: dict[str, Any], source: str) -> None:
    prior = stage["prior_logits"]
    if (
        not 1 <= len(prior) <= 8
        or len(stage["menu"]) != len(prior)
        or not all(map(math.isfinite, prior))
    ):
        raise ValueError("Invalid frozen G1 menu or logits")
    k = len(prior)
    children = [None if o["child"] is None else tuple(o["child"]) for o in stage["menu"]]
    if (
        len(set(children)) != k
        or (None in children and k > 1)
        or stage["singleton"] != (k == 1)
        or stage["reference"] != tuple_argmax(prior)
        or len(stage["replicas"]) != 2
    ):
        raise ValueError("Frozen menu/reference/replica contract violated")
    for index, replica in enumerate(stage["replicas"], 1):
        if (
            replica["seed"] != future_seed(source, stage["stage"], index)
            or len(replica["branches"]) != k
        ):
            raise ValueError("Incompatible future replica tape")
        for branch in replica["branches"]:
            if set(branch["horizons"]) != {str(v) for v in HORIZONS}:
                raise ValueError("Incomplete branch horizon evidence")
            for horizon in HORIZONS:
                row = branch["horizons"][str(horizon)]
                if (
                    not 0 <= row["realized_draws"] <= horizon
                    or (row["realized_draws"] < horizon and branch["stop"] != "no_moves")
                    or not all(
                        math.isfinite(row[f])
                        for f in (
                            "H",
                            "Q",
                            "U",
                            "U_common_exact",
                            "ref_U_common_exact",
                            "elapsed_s",
                        )
                    )
                    or not math.isclose(row["H"] + 0.25 * row["Q"], row["U"], abs_tol=1e-12)
                    or not 0 <= row["common_exact"] <= row["exact_delta"]
                    or row["work_windows_delta"] < 0
                ):
                    raise ValueError("Invalid committed branch horizon")


def analyze_sources(results: Sequence[dict[str, Any]], *, smoke: bool) -> dict[str, Any]:
    """Compute stage effects, paired source-level statistics and the G1 disposition."""
    if not smoke and len(results) != 60:
        raise ValueError("Formal G1 requires all sixty frozen sources")
    seen = set()
    examples = []
    for row in results:
        source = row["source"]
        if source["opaque"] in seen:
            raise ValueError("Duplicate G1 source")
        seen.add(source["opaque"])
        stages = row["stages"]
        if tuple(s["stage"] for s in stages) != PHASES or tuple(
            s["draw"] for s in stages
        ) != stage_draws(row["live_completed_draws"]):
            raise ValueError("Incomplete or unaligned source stages")
        prior_draw = -1
        for stage in stages:
            if bool(stage["duplicate_stage"]) != (stage["draw"] == prior_draw):
                raise ValueError("Incorrect duplicate-stage flag")
            prior_draw = stage["draw"]
            _validate_stage(stage, source["opaque"])
            examples.append(
                Example(
                    source["opaque"],
                    source["fold"],
                    stage["stage"],
                    decode_features(stage),
                    score_table(stage, 512),
                    tuple(stage["prior_logits"]),
                )
            )
    actions = oof_actions(examples)
    by_source = []
    for row in results:
        source = row["source"]
        phase_rows = []
        for stage in row["stages"]:
            action = actions[source["opaque"], stage["stage"]]
            effect = dict(
                stage=stage["stage"],
                draw=stage["draw"],
                stage_frac=stage["stage"] / 100.0,
                actual_frac=stage["draw"] / max(1, row["live_completed_draws"]),
                singleton=stage["singleton"],
                duplicate=stage["duplicate_stage"],
                ranker_action=action,
            )
            for horizon in HORIZONS:
                paired = score_table(stage, horizon)
                one, two = paired.winners()
                effect[str(horizon)] = dict(
                    oracle=paired.oracle(),
                    ranker=paired.advantage(action),
                    oracle_common_exact=_common(stage, horizon, (two, one)),
                    ranker_common_exact=_common(stage, horizon, (action, action)),
                )
            phase_rows.append(effect)
        record = dict(source)
        for horizon in HORIZONS:
            for metric in ("oracle", "ranker", "oracle_common_exact", "ranker_common_exact"):
                key = metric if horizon == 512 else f"{metric}_128"
                record[key] = mean(r[str(horizon)][metric] for r in phase_rows)
        record.update(
            stages=phase_rows,
            singleton_rate=mean(r["singleton"] for r in phase_rows),
            duplicate_stage_rate=mean(r["duplicate"] for r in phase_rows),
        )
        by_source.append(record)

    def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
        return {
            key: mean(r[key] for r in rows)
            for key in (
                "oracle",
                "ranker",
                "oracle_128",
                "ranker_128",
                "oracle_common_exact",
                "ranker_common_exact",
                "oracle_common_exact_128",
                "ranker_common_exact_128",
                "singleton_rate",
                "duplicate_stage_rate",
            )
        }

    per_size = {
        str(n): summarize([r for r in by_source if r["jobs"] == n])
        for n in SIZES
        if any(r["jobs"] == n for r in by_source)
    }
    per_arm = {
        k: summarize([r for r in by_source if r["arm"] == k])
        for k in ARMS
        if any(r["arm"] == k for r in by_source)
    }
    overall = summarize(by_source)
    ci = source_bootstrap(by_source)
    decision = gate(
        overall["oracle"],
        ci["oracle"]["ci95"][0],
        [r["oracle"] for r in per_size.values()],
        overall["ranker"],
    )
    return dict(
        sources=len(by_source),
        smoke=smoke,
        gate="smoke_only" if smoke else decision,
        threshold_diagnostic=decision,
        overall=overall,
        bootstrap=ci,
        resamples=10_000,
        per_size=per_size,
        per_arm=per_arm,
        source_effects=by_source,
        capture_ratio=overall["ranker"] / overall["oracle"] if overall["oracle"] > 0 else None,
    )
