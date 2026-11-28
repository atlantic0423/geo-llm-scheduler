"""Prespecified Step 1 summaries with across-repair folds and grouped inference."""

from collections import defaultdict
from itertools import product
from statistics import mean, median, quantiles
from typing import Any

from geo_llm_scheduler.utils.rng import RNGManager


def _group(instance: str) -> tuple[str, str]:
    return tuple(instance.split("_")[-2:])  # type: ignore[return-value]


def _holm(p: list[float]) -> list[float]:
    ordered = sorted(range(len(p)), key=p.__getitem__)
    adjusted = [1.0] * len(p)
    previous = 0.0
    for i, j in enumerate(ordered):
        previous = min(1.0, max(previous, (len(p) - i) * p[j]))
        adjusted[j] = previous
    return adjusted


def _interval(values: list[float]) -> tuple[float, float, float]:
    if len(values) < 2:
        return 0.0, 0.0, 1.0
    rng = RNGManager(18037).stream("cluster-bootstrap")
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(4096))
    observed = mean(values)
    permutations = list(product((-1, 1), repeat=len(values)))
    p = sum(
        mean(v * s for v, s in zip(values, signs, strict=True)) >= observed - 1e-14
        for signs in permutations
    ) / len(permutations)
    return draws[102], draws[-103], p


def analyze(baselines: list[dict[str, Any]], replays: list[dict[str, Any]]) -> dict[str, Any]:
    """Generate complete paired baseline, replay and Go/No-Go summaries."""
    by_block: dict[tuple[str, int], dict[str, Any]] = defaultdict(dict)
    for row in baselines:
        by_block[row["instance"], row["seed"]][row["arm"]] = row
    paired = []
    for (instance, seed), arms in sorted(by_block.items()):
        if set(arms) != {"DEFAULT", "FULL_M1", "FULL_M7"}:
            raise ValueError(f"Incomplete baseline pairing: {instance}/{seed}")
        anchor = arms["DEFAULT"]["hv"]
        row = {
            "instance": instance,
            "seed": seed,
            "hv": {a: r["hv"] for a, r in arms.items()},
            "relative_default_pct": {
                a: 100 * (r["hv"] / anchor - 1) if anchor > 0 else None for a, r in arms.items()
            },
            "initialization_fingerprint": arms["DEFAULT"]["evidence"]["initialization_fingerprint"],
            "elapsed": {a: r["elapsed"] for a, r in arms.items()},
        }
        if any(
            r["evidence"]["initialization_fingerprint"] != row["initialization_fingerprint"]
            for r in arms.values()
        ):
            raise ValueError(f"Initialization mismatch: {instance}/{seed}")
        paired.append(row)
    ranking = []
    if paired:
        for size in ("all", "n050", "n100", "n200"):
            keep = [r for r in paired if size == "all" or size in r["instance"]]
            for arm in ("DEFAULT", "FULL_M1", "FULL_M7"):
                v = [
                    r["relative_default_pct"][arm]
                    for r in keep
                    if r["relative_default_pct"][arm] is not None
                ]
                if v:
                    ranking.append(
                        {
                            "size": size,
                            "arm": arm,
                            "n": len(v),
                            "median": median(v),
                            "mean": mean(v),
                            "worst": min(v),
                            "wins": sum(x > 0 for x in v),
                        }
                    )
    verdict = []
    latency = []
    for arm in ("DEFAULT", "FULL_M1"):
        rows = [r for r in replays if r["arm"] == arm]
        blocked: dict[tuple[str, int, tuple], list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            blocked[r["instance"], r["seed"], tuple(r["cell"])].append(r)
        for k, items in blocked.items():
            if {(r["action"], r["repeat"]) for r in items} != {
                (a, j) for a in ("F", "C", "D", "F_BOUNDED") for j in range(4)
            } or len(items) != 16:
                raise ValueError(f"Incomplete four-root replay: {k}")
        features = [r["feature_ms"] for r in rows if r["action"] == "F" and r["repeat"] == 0]
        if features:
            latency.append(
                {
                    "arm": arm,
                    "feature_p95_ms": quantiles(features, n=100)[94]
                    if len(features) > 1
                    else features[0],
                }
            )
        arm_records: list[dict[str, Any]] = []
        for action, feature, value in (("C", "waiting", "delta_g"), ("D", "packable", "delta_h")):
            if not blocked:
                continue
            groups = sorted({_group(k[0]) for k in blocked})
            rates: dict[tuple[str, str], list[float]] = defaultdict(list)
            positives: dict[tuple[str, str], list[float]] = defaultdict(list)
            seed_rates: dict[int, list[float]] = defaultdict(list)
            f_rates: list[float] = []
            selected: set[str] = set()
            labels: list[dict[str, Any]] = []
            for held in groups:
                training = [b for k, b in blocked.items() if _group(k[0]) != held]
                if not training:
                    continue
                sample = sorted(b[0]["features"][feature] for b in training)
                threshold = sample[(len(sample) - 1) * 3 // 4]
                for k, items in blocked.items():
                    if (
                        _group(k[0]) != held
                        or items[0]["features"][feature] < threshold
                        or items[0]["features"][feature] <= 0
                    ):
                        continue
                    selected.add(k[0])
                    for learn in ({0, 1}, {2, 3}):

                        def rate(treatment: str, train: bool, value: str = value) -> float:
                            used = [
                                r
                                for r in items
                                if r["action"] == treatment and (r["repeat"] in learn) == train
                            ]
                            return sum(r[value] for r in used) / max(
                                1e-9, sum(r["total_ms"] / 1000 for r in used)
                            )

                        label = action if rate(action, True) > rate("F", True) else "F"
                        held_out = [r for r in items if r["repeat"] not in learn]
                        gain = rate(action, False) - rate("F", False)
                        gain_f = rate("F", False)
                        f_rates.append(gain_f)
                        rates[held].append(gain)
                        seed_rates[k[1]].append(gain)
                        pos = "positive" if action == "C" else "cost_positive"
                        positives[held].append(
                            mean(int(r[pos]) for r in held_out if r["action"] == action)
                            - mean(int(r[pos]) for r in held_out if r["action"] == "F")
                        )
                        labels.append(
                            {
                                "instance": k[0],
                                "seed": k[1],
                                "cell": k[2],
                                "learn": sorted(learn),
                                "label": label,
                                "blind_advantage": gain if label == action else 0.0,
                            }
                        )
            v = [mean(x) for x in rates.values()]
            low, high, p = _interval(v)
            gain = mean(v) if v else 0.0
            base = mean(f_rates) if f_rates else 0.0
            floor = max(1e-8, 0.1 * median([abs(x) for x in f_rates])) if f_rates else 1e-8
            positive = mean(mean(x) for x in positives.values()) if positives else 0.0
            costs = {}
            for target in ("F", action, "F_BOUNDED"):
                subset = [r for r in rows if r["action"] == target and "n200" in r["instance"]]
                if subset:
                    costs[target] = {
                        "median_ms": median(r["total_ms"] for r in subset),
                        "fallback": mean(r["fallback"] is not None for r in subset),
                        "fresh_per_s": 1000
                        * sum(r["fresh_ssgs"] for r in subset)
                        / max(1e-9, sum(r["total_ms"] for r in subset)),
                    }
            stable = len(seed_rates) == 2 and all(mean(x) > 0 for x in seed_rates.values())
            arm_records.append(
                {
                    "arm": arm,
                    "action": action,
                    "n_instances": len(selected),
                    "groups": len(v),
                    "advantage_per_second": gain,
                    "anchor_per_second": base,
                    "minimum_advantage": (0.10 * base if base > 1e-8 else floor),
                    "ci": [low, high],
                    "p": p,
                    "positive_change_pp": 100 * positive,
                    "cross_seed_positive": stable,
                    "n200": costs,
                    "cross_fitted_labels": labels,
                    "effect_gate": len(selected) >= 8
                    and stable
                    and low > 0
                    and positive >= 0.05
                    and gain >= (0.10 * base if base > 1e-8 else floor),
                }
            )
        for decision, p in zip(arm_records, _holm([r["p"] for r in arm_records]), strict=True):
            decision["holm_p"] = p
            decision["go_to_throughput_test"] = decision["effect_gate"] and p < 0.05
        verdict.extend(arm_records)
    return {
        "step1a_pairs": paired,
        "step1a_summary": ranking,
        "step1b_mother_rows": len(replays),
        "step1b_latency": latency,
        "step1b_gates": verdict,
    }
