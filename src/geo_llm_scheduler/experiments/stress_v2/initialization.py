"""Isolated initialization harness. Never collects front metrics or executes evolution."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import Candidate, Schedule
from geo_llm_scheduler.engine.evaluation import EvaluationGateway
from geo_llm_scheduler.experiments import (
    comparison13,
    ext_hybrid,
    initial_bill_benchmark,
    initial_bill_mixture,
    s4_moead,
    trans_pslgp,
    trans_runner,
)
from geo_llm_scheduler.experiments.trans_common import SearchContext
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.utils.rng import RNGManager

from .dev import SEEDS
from .ledger import digest, dump
from .moves import reconcile

ARMS = ("BILL4", *ext_hybrid.ARMS, *trans_runner.NATIVE)


class _Initialized(Exception):
    pass


def _one(root: Path, key: str, arm: str, seed: int) -> dict:
    path = root / "dev_30" / f"{key}.json"
    input_sha = digest(path)
    p = load_instance(path)
    n = len(p.jobs)
    budget = 12 * n
    counts: Counter[str] = Counter()
    members: list[Candidate] = []
    evidence: dict = {}
    raw_keys: set[bytes] = set()
    start = perf_counter()
    with ExitStack() as cm:

        def count(module, name, label):
            original = getattr(module, name)

            def counted(*args, **kwargs):
                counts[label] += 1
                return original(*args, **kwargs)

            cm.enter_context(patch.object(module, name, counted))

        if arm == "BILL4" or arm in ext_hybrid.ARMS:
            config = (
                s4_moead.arm_config("GS4_GUIDED_RAND_SWITCH_D4", seed, budget)
                if arm == "BILL4"
                else ext_hybrid.arm_config(arm, seed, budget)
            )
            gateway = EvaluationGateway(
                p, Archive(), config.exact_evaluation_cap, config.decode_cache_size
            )
            count(initial_bill_benchmark, "generate", "parent_draws")
            count(
                initial_bill_mixture if arm == "BILL4" else ext_hybrid,
                "guided_genotype",
                "guided_draws",
            )
            init = (
                comparison13.initialization_factory(p, config, 4, seed + 100000, evidence)
                if arm == "BILL4"
                else ext_hybrid.hybrid_initializer(p, config, evidence)
            )
            members = init(gateway, RNGManager(seed))
            elapsed = perf_counter() - start
            raw = 100
            trials = 40 if arm == "BILL4" else 1
            random_draws = evidence.get("random_draw_attempts", 0)
            retries = (
                counts["parent_draws"]
                - 100
                + counts["guided_draws"]
                - trials
                + (random_draws - 79 if arm != "BILL4" else 0)
            )
            unique = len({m.genotype for m in members})
            assert unique == len(members) == 100
            unit = "MS_OS"
        else:
            ctx = SearchContext(p, seed, budget, wait_genes=True, max_generations=0)
            populations = 2 if arm in ("CMOEA_AOP_PD", "CMOFLCS_PD") else 1
            original_init = ctx.initialize

            def capture(size):
                batch = original_init(size)
                raw_keys.update(x.genes.tobytes() for x in batch)
                members.extend(x.candidate for x in batch)
                if len(members) == populations * size:
                    raise _Initialized
                return batch

            if arm != "PSLGP_H_PD":
                cm.enter_context(patch.object(ctx, "initialize", capture))
                try:
                    trans_runner.NATIVE[arm](ctx, 100)
                except _Initialized:
                    pass
                elapsed = perf_counter() - start
                raw = len(members)
                trials = 0
                retries = 0
                assert raw == populations * 100
                unique = len({m.genotype for m in members})
                unit = "MS_OS (native draws without duplicate rejection)"
            else:
                # This port initializes policies; their scheduling/evaluation loop is generation 1.
                # Observe actual policy factory draws, stop at the native zero-generation boundary.
                trees = []
                tree = trans_pslgp.random_tree

                def collect(*args, **kwargs):
                    result = tree(*args, **kwargs)
                    trees.append(result)
                    return result

                cm.enter_context(patch.object(trans_pslgp, "random_tree", collect))
                ctx.gateway.candidate_sink = members.append
                trans_pslgp.run_pslgp(ctx, 1000)
                elapsed = perf_counter() - start
                assert len(trees) == 2000
                policies = list(zip(trees[::2], trees[1::2], strict=True))
                unique = len(set(policies))
                raw = 1000
                trials = 0
                retries = 0
                unit = "two_tree_policy"
                # A single constructed policy, outside the measured initialization time.
                import numpy as np

                trans_pslgp.Dispatcher(ctx).dispatch(policies[0], np.array([0.5, 0.5]))
        assert members and all(m.evaluation.feasible for m in members)
        # Delay the last Decode by one second. No later work can overlap its
        # extension. This exercises the real horizon and idle/demand caches.
        sample = members[0]
        timing = sample.schedule
        last = max(range(1, p.operation_count, 2), key=lambda o: timing.end(p, o))
        shifted = list(timing.starts)
        shifted[last] += 1.0
        change = reconcile(p, sample.genotype, timing, sample.genotype, Schedule(tuple(shifted)))
    return dict(
        status="PASS" if elapsed <= budget / 4 else "FAIL_TIME",
        algorithm=arm,
        key=key,
        seed=seed,
        input_sha256=input_sha,
        harness_sha256=digest(Path(__file__)),
        budget=budget,
        elapsed=elapsed,
        fraction=elapsed / budget,
        original=raw,
        trials=trials,
        retries=retries,
        unique=unique,
        representation=unit,
        counts=dict(counts),
        checked_schedules=len(members),
        native_unique=len(raw_keys) if raw_keys else unique,
        duplicate_members=(raw - unique) if arm == "PSLGP_H_PD" else len(members) - unique,
        delta_operation=last,
        single_step_errors=change["max_abs_errors"],
    )


def _dispatch(root: Path, key: str, arm: str, seed: int) -> None:
    receipt = root / "g3_runs" / f"{key}__{arm}__{seed}.json"
    if receipt.is_file():
        saved = json.loads(receipt.read_bytes())
        if saved.get("input_sha256") == digest(root / "dev_30" / f"{key}.json") and saved.get(
            "harness_sha256"
        ) == digest(Path(__file__)):
            return
        prior = (
            root
            / "g3_calibration_runs"
            / saved.get("harness_sha256", "initial-pass")
            / saved.get("input_sha256", "unidentified")
        )
        prior.mkdir(exist_ok=True, parents=True)
        archived = prior / receipt.name
        if archived.exists():
            raise ValueError(f"Duplicate stale receipt: {receipt}")
        receipt.replace(archived)
    cap = int(key.split("_")[1]) * 3
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    cmd = [
        sys.executable,
        "-m",
        __name__
        if __name__ != "__main__"
        else "geo_llm_scheduler.experiments.stress_v2.initialization",
        str(root),
        key,
        arm,
        str(seed),
    ]
    tick = perf_counter()
    try:
        run = subprocess.run(cmd, timeout=cap + 8, capture_output=True, text=True, env=env)
    except subprocess.TimeoutExpired:
        dump(
            receipt,
            dict(
                status="TIMEOUT",
                key=key,
                algorithm=arm,
                seed=seed,
                cap=cap,
                process_wall=perf_counter() - tick,
            ),
        )
        return
    if run.returncode or not receipt.exists():
        dump(
            receipt,
            dict(status="ERROR", key=key, algorithm=arm, seed=seed, error=run.stderr[-3500:]),
        )


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("key", nargs="?")
    parser.add_argument("arm", nargs="?")
    parser.add_argument("seed", nargs="?", type=int)
    parser.add_argument("--workers", type=int, default=5)
    a = parser.parse_args()
    if a.key:
        import threading

        cap = int(a.key.split("_")[1]) * 3
        path = a.root / "g3_runs" / f"{a.key}__{a.arm}__{a.seed}.json"

        def timeout():
            dump(path, dict(status="TIMEOUT", key=a.key, algorithm=a.arm, seed=a.seed, cap=cap))
            os._exit(0)

        timer = threading.Timer(cap, timeout)
        timer.daemon = True
        timer.start()
        result = _one(a.root, a.key, a.arm, a.seed)
        timer.cancel()
        dump(path, result)
    else:
        paths = sorted((a.root / "dev_30").glob("F*.json"))
        if len(paths) != 30:
            raise ValueError("Require complete Dev grid")
        with ThreadPoolExecutor(a.workers) as pool:
            jobs = [
                pool.submit(_dispatch, a.root, p.stem, arm, seed)
                for seed in SEEDS
                for p in paths
                for arm in ARMS
            ]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    _main()
