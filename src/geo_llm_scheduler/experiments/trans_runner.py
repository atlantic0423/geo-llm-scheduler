"""Run one S4 arm, Transactions adaptation or historical enhanced baseline."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from geo_llm_scheduler.engine.evaluation import EvaluationGateway
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments import ext_hybrid, s4_ablation, s4_c4, s4_decouple, s4_moead
from geo_llm_scheduler.experiments.gs4_i05_shadow_lp import (
    DEFAULT_V2_ARM,
    DEFAULT_V3_ARM,
    GS4_BASE_ARM,
    NPGLS_DEFAULT_LSV2_CONFIG,
    NPGLS_DEFAULT_MOEAD_OPTIONS,
    run_combined_with_front,
    tail_budgets,
)
from geo_llm_scheduler.experiments.r1_observation import RegionalObserver
from geo_llm_scheduler.experiments.trans_cmoeaaop import run_cmoeaaop
from geo_llm_scheduler.experiments.trans_cmoeacd import run_cmoeacd
from geo_llm_scheduler.experiments.trans_cmoflcs import run_cmoflcs
from geo_llm_scheduler.experiments.trans_common import Individual, SearchContext
from geo_llm_scheduler.experiments.trans_pslgp import run_pslgp
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.lsv2.qlearning import QLearningSearch
from geo_llm_scheduler.lsv2.search import LSV2Search

NATIVE: dict[str, Callable[[SearchContext, int], list[Individual]]] = {
    "CMOEA_CD_PD": run_cmoeacd,
    "CMOEA_AOP_PD": run_cmoeaaop,
    "CMOFLCS_PD": run_cmoflcs,
    "PSLGP_H_PD": run_pslgp,
}
ALGORITHMS = (*s4_ablation.ARMS, *NATIVE, *ext_hybrid.ARMS)


def digest(path: Path) -> str:
    """SHA256 a local input or artifact without depending on modification timestamps."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: object) -> None:
    """Atomically persist finite JSON; NaN/Infinity never masquerade as valid evidence."""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    temp.replace(path)


def source_record() -> dict:
    """Record Git identity and all package-file hashes, including uncommitted development."""
    root = Path(__file__).resolve().parents[3]
    git: dict = {}
    for name, command in (
        ("commit", ["rev-parse", "HEAD"]),
        ("branch", ["branch", "--show-current"]),
        ("status", ["status", "--porcelain"]),
    ):
        result = subprocess.run(
            ["git", "-C", str(root), *command], capture_output=True, text=True, check=False
        )
        git[name] = result.stdout.strip() if result.returncode == 0 else "unavailable"
    git["files"] = {
        str(p.relative_to(root)).replace("\\", "/"): digest(p)
        for p in sorted((root / "src").rglob("*.py"))
    }
    return git


def run_case(
    algorithm: str,
    instance: Path,
    output: Path,
    *,
    seed: int = 16901,
    seconds: float | None = None,
    calibration: dict | None = None,
    population_size: int | None = None,
    max_generations: int | None = None,
    wait_genes: bool = True,
    campaign_output: bool = False,
    regional_observation: bool = False,
) -> dict:
    """Run a single non-overwriting case, persist exact schedules and independent audit.

    Calibration is mandatory for S4: the runner never invents reward/state scales.
    Native population defaults are retained (100; PSLGP 1000). Size overrides
    and generation limits are explicitly labeled engineering checks.
    """
    extra = {
        **{a: s4_c4 for a in s4_c4.EXTRA_ARMS},
        **{a: s4_decouple for a in s4_decouple.EXTRA_ARMS},
        **{a: s4_moead for a in s4_moead.EXTRA_ARMS},
    }
    if (
        algorithm not in ALGORITHMS
        and algorithm not in extra
        and algorithm not in (DEFAULT_V2_ARM, DEFAULT_V3_ARM)
    ):
        raise ValueError("Unknown algorithm")
    s4_study = extra.get(algorithm, s4_ablation)
    problem = load_instance(instance)
    budget = seconds if seconds is not None else s4_ablation.BUDGETS[len(problem.jobs)]
    if budget <= 0 or not float("-inf") < budget < float("inf"):
        raise ValueError("Finite positive budget required")
    if regional_observation and algorithm != "GS4_GUIDED_RAND_SWITCH_D4":
        raise ValueError("Regional observation is frozen to the GS4 working version")
    regional = RegionalObserver(budget, seed) if regional_observation else None
    mixers: list = []
    allocators: list = []
    if (algorithm in s4_ablation.ARMS or algorithm in extra or algorithm == DEFAULT_V2_ARM) and (
        calibration is None or not {"rho", "h", "w_cutoff"} <= calibration.keys()
    ):
        raise ValueError("Supply an explicit frozen S4 calibration record")
    if algorithm not in NATIVE and population_size is not None:
        raise ValueError("S4 and enhanced baselines retain their population of 100")
    output.mkdir(parents=True, exist_ok=False)
    record: dict = {
        "protocol": "s4-trans-python/v1",
        "algorithm": algorithm,
        "seed": seed,
        "instance": instance.name,
        "instance_sha256": digest(instance),
        "jobs": len(problem.jobs),
        "seconds_including_initialization": budget,
        "calibration": None if algorithm == DEFAULT_V3_ARM else calibration,
        "population": population_size or (1000 if algorithm == "PSLGP_H_PD" else 100),
        "max_generations": max_generations,
        "engineering_override": population_size is not None or max_generations is not None,
        "representation": "two_tree_dispatch"
        if algorithm == "PSLGP_H_PD"
        else f"{'4N' if wait_genes else '3N'}_keys"
        if algorithm in NATIVE
        else "enhanced_hybrid_MS_OS"
        if algorithm in ext_hybrid.ARMS
        else "GS4_I05_npgls_shadow_lp_MS_OS_timing"
        if algorithm == DEFAULT_V3_ARM
        else "GS4_I05_shadow_lp_MS_OS_timing"
        if algorithm == DEFAULT_V2_ARM
        else "S4_MS_OS_timing",
        "archive_policy": "all_complete_feasible_exact_candidates; passive for native ports",
        "source": source_record(),
    }
    write_json(output / "config.json", record)
    write_json(output / "status.json", {"status": "running"})
    last_beat: float | None = None
    started = perf_counter()

    def report(gw: EvaluationGateway) -> None:
        nonlocal last_beat
        now = perf_counter()
        if last_beat is not None and now - last_beat < 30:
            return
        last_beat = now
        data = dict(
            elapsed=now - started,
            exact=gw.counts["exact"],
            front=[c.evaluation.objectives for c in gw.archive.members],
        )
        write_json(output / "heartbeat.json", data)
        with (output / "checkpoints.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(data, allow_nan=False) + "\n")

    def observe(event: str, data: dict) -> None:
        if regional is not None:
            regional(event, data)
        if "gateway" in data:
            report(data["gateway"])

    def artifact(name: str, data: object) -> None:
        if not campaign_output:
            write_json(output / (name + ".json"), data)
            return
        target = output / (name + ".json.gz")
        temporary = target.with_suffix(".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=1) as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        temporary.replace(target)

    try:
        evidence: dict = {}
        extra_audit: list = []
        if algorithm in (DEFAULT_V2_ARM, DEFAULT_V3_ARM):
            raw_budget, p1_budget, lp_budget = tail_budgets(budget, True)
            cfg = s4_moead.arm_config(GS4_BASE_ARM, seed, raw_budget)
            if max_generations is not None:
                cfg = replace(cfg, generations=max_generations)
            if algorithm == DEFAULT_V3_ARM:
                guided_opt = s4_moead.guided_options(GS4_BASE_ARM)
                assert guided_opt is not None
                algo_cfg = {
                    "protocol": "gs4-i05-npgls-shadow-lp/v1",
                    "arm": DEFAULT_V3_ARM,
                    "engine": asdict(cfg),
                    "initialization": "bill4",
                    "guided": guided_opt.record(),
                    "local_search": {
                        "engine": "npgls",
                        "seed_mode": NPGLS_DEFAULT_MOEAD_OPTIONS.seed_mode,
                        "mode": NPGLS_DEFAULT_MOEAD_OPTIONS.npgls_mode,
                        "q_learning": False,
                        "destroy_repair_in_ls": False,
                        "offline_weights": False,
                        "calibration_required": False,
                        "use_gls": NPGLS_DEFAULT_MOEAD_OPTIONS.npgls_use_gls,
                        "steps": NPGLS_DEFAULT_MOEAD_OPTIONS.npgls_steps,
                        "focus_jobs": NPGLS_DEFAULT_MOEAD_OPTIONS.npgls_focus_jobs,
                        "eval_budget": NPGLS_DEFAULT_MOEAD_OPTIONS.npgls_eval_budget,
                        "skip_cached": NPGLS_DEFAULT_MOEAD_OPTIONS.npgls_skip_cached,
                        "focus_temperature": NPGLS_DEFAULT_MOEAD_OPTIONS.npgls_focus_temperature,
                        "move_temperature": NPGLS_DEFAULT_MOEAD_OPTIONS.npgls_move_temperature,
                        "stratified_eval": NPGLS_DEFAULT_MOEAD_OPTIONS.npgls_stratified_eval,
                        "max_consec_plateau": NPGLS_DEFAULT_MOEAD_OPTIONS.npgls_max_consec_plateau,
                        "lp_dual_gain": NPGLS_DEFAULT_MOEAD_OPTIONS.npgls_lp_dual_gain,
                        "online_adapt": NPGLS_DEFAULT_MOEAD_OPTIONS.npgls_online_adapt,
                        "isolate_i05_bucket": NPGLS_DEFAULT_MOEAD_OPTIONS.isolate_i05_bucket,
                        "share_mode": NPGLS_DEFAULT_MOEAD_OPTIONS.share_mode,
                        "share_bounds": list(NPGLS_DEFAULT_MOEAD_OPTIONS.share_bounds),
                        "share_exponent": NPGLS_DEFAULT_MOEAD_OPTIONS.share_exponent,
                        "tau_seconds": NPGLS_DEFAULT_MOEAD_OPTIONS.tau_seconds,
                        "terminal_ops": list(NPGLS_DEFAULT_MOEAD_OPTIONS.terminal_ops),
                        "lsv2_terminal": asdict(NPGLS_DEFAULT_LSV2_CONFIG),
                    },
                }
            else:
                assert calibration is not None
                algo_cfg = s4_moead.configuration_record(GS4_BASE_ARM, cfg, calibration)
                algo_cfg.update(
                    {
                        "protocol": "gs4-i05-shadow-lp/v1",
                        "arm": DEFAULT_V2_ARM,
                        "base_arm": GS4_BASE_ARM,
                    }
                )
            algo_cfg.update(
                {
                    "budgets": {
                        "inclusive_seconds": budget,
                        "raw_seconds": raw_budget,
                        "p1_seconds": p1_budget,
                        "terminal_lp_seconds": lp_budget,
                    },
                    "i05": {
                        "mode": "AB_tightB",
                        "group_coexist": True,
                        "group_min_share": 0.20,
                        "group_max_share": 0.65,
                        "group_budget_soft_cap": 0.08,
                        "group_budget_hard_cap": 0.14,
                    },
                    "shadow_lp": {
                        "pulse_arm": "early_lp_only",
                        "early_milestones": [0.35, 0.70],
                        "terminal_lp_slots": 8,
                    },
                }
            )
            write_json(output / "algorithm_config.json", algo_cfg)
            capture: dict = {}
            ledger, raw, p1, lp, tail, front = run_combined_with_front(
                problem,
                algorithm,
                seed,
                budget,
                None if algorithm == DEFAULT_V3_ARM else calibration,
                max_generations=max_generations,
                progress_sink=report if campaign_output else None,
                capture=capture,
            )
            evidence = capture["initialization"]
            write_json(output / "initialization.json", evidence)
            if algorithm == DEFAULT_V2_ARM:
                write_json(output / "q_table.json", capture["q_table"])
            artifact("local_search", capture["local_search"])
            artifact(
                "shadow_lp",
                {
                    "ledger": ledger,
                    "buckets": {
                        "raw": [asdict(c) for c in raw],
                        "p1": [asdict(c) for c in p1],
                        "lp": [asdict(c) for c in lp],
                        "tail": [asdict(c) for c in tail],
                    },
                },
            )
            archive_members = front
            population = capture["population"]
            trace = capture["trace"]
            elapsed = ledger["elapsed_s"]
            counts = capture["counts"]
            component_seconds = capture["component_seconds"]
            extra_audit = [*raw, *p1, *lp, *tail]
        elif algorithm in s4_ablation.ARMS or algorithm in extra:
            cfg = s4_study.arm_config(algorithm, seed, budget)
            if max_generations is not None:
                cfg = replace(cfg, generations=max_generations)
            assert calibration is not None
            write_json(
                output / "algorithm_config.json",
                s4_study.configuration_record(algorithm, cfg, calibration),
            )
            searches: list[LSV2Search] = []
            r1_kwargs: dict = (
                {"r1_sink": mixers.append} if algorithm in ("R1A_GS4", "R1P_GS4") else {}
            )
            if algorithm in ("A1_GAP_GS4", "A0_SHUF_GS4"):
                r1_kwargs["gap_sink"] = allocators.append
            result = s4_study.run_arm(
                problem,
                algorithm,
                cfg,
                calibration,
                evidence,
                search_sink=searches.append,
                observer=observe if (campaign_output or regional is not None) else None,
                **r1_kwargs,
            )
            gateway, population, trace, elapsed = (
                result.gateway,
                result.population,
                result.trace,
                result.elapsed,
            )
            archive_members = gateway.archive.members
            counts = dict(gateway.counts)
            component_seconds = dict(gateway.seconds)
            write_json(output / "initialization.json", evidence)
            search = searches[0]
            write_json(
                output / "q_table.json",
                asdict(search.table) if isinstance(search, QLearningSearch) else None,
            )
            artifact(
                "local_search",
                {
                    "steps": search.steps,
                    "polish": search.polish_steps,
                    **(
                        {"moead": search.moead_summary()}
                        if hasattr(search, "moead_summary")
                        else {}
                    ),
                },
            )
        elif algorithm in ext_hybrid.ARMS:
            cfg = ext_hybrid.arm_config(algorithm, seed, budget)
            if max_generations is not None:
                cfg = replace(cfg, generations=max_generations)
            write_json(output / "algorithm_config.json", asdict(cfg))
            result = ext_hybrid.run_arm(
                problem, cfg, algorithm, evidence, observer=observe if campaign_output else None
            )
            gateway, population, trace, elapsed = (
                result.gateway,
                result.population,
                result.trace,
                result.elapsed,
            )
            archive_members = gateway.archive.members
            counts = dict(gateway.counts)
            component_seconds = dict(gateway.seconds)
            write_json(output / "initialization.json", evidence)
        else:
            ctx = SearchContext(
                problem, seed, budget, wait_genes=wait_genes, max_generations=max_generations
            )
            if campaign_output:
                ctx.gateway.candidate_sink = lambda _: report(ctx.gateway)
            returned = NATIVE[algorithm](ctx, int(record["population"]))
            elapsed = perf_counter() - ctx.started
            gateway, population, trace = ctx.gateway, [x.candidate for x in returned], ctx.trace
            archive_members = gateway.archive.members
            counts = dict(gateway.counts)
            component_seconds = dict(gateway.seconds)
            evidence = {"adapter_queries": ctx.evaluations, "generations": ctx.generations}
        # Independent audit after the budget; no additional candidate search or selection.
        audited_ids: set[int] = set()
        for candidate in archive_members + population + extra_audit:
            if id(candidate) in audited_ids:
                continue
            audited_ids.add(id(candidate))
            checked = evaluate(problem, candidate.genotype, candidate.schedule)
            if not checked.feasible or checked != candidate.evaluation:
                raise AssertionError("Independent exact audit failed")
        artifact("archive", [asdict(c) for c in archive_members])
        artifact("native_population", [asdict(c) for c in population])
        artifact("trace", trace)
        if mixers:
            artifact("r1_online", mixers[0].record())
        if allocators:
            artifact("gap_allocation", allocators[0].record())
        if regional is not None:
            artifact(
                "regional_observation",
                {
                    **regional.record(),
                    "engine_observer_seconds": result.observer_seconds,
                },
            )
        summary = {
            "status": "complete",
            "algorithm": algorithm,
            "seed": seed,
            "elapsed_seconds": elapsed,
            "budget_seconds": budget,
            "overrun_seconds": max(0.0, elapsed - budget),
            "archive_size": len(archive_members),
            "population_size": len(population),
            "counts": counts,
            "component_seconds": component_seconds,
            "independent_exact_audit": "passed",
            "run_evidence": evidence,
        }
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"status": "complete"})
        write_json(
            output / "manifest.json",
            [
                {"path": p.name, "bytes": p.stat().st_size, "sha256": digest(p)}
                for p in sorted(output.iterdir())
                if p.is_file()
            ],
        )
        return summary
    except Exception as exc:
        write_json(output / "status.json", {"status": "failed", "error": repr(exc)})
        raise


def main() -> None:
    """Parse one experiment task; never launch an implicit matrix or server workload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--algorithm", required=True, choices=(*ALGORITHMS, DEFAULT_V2_ARM, DEFAULT_V3_ARM)
    )
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=16901)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--calibration-key")
    parser.add_argument("--population", type=int)
    parser.add_argument("--max-generations", type=int)
    parser.add_argument("--earliest-only", action="store_true")
    args = parser.parse_args()
    calibration = (
        json.loads(args.calibration.read_text(encoding="utf-8")) if args.calibration else None
    )
    if args.calibration_key:
        if calibration is None:
            parser.error("--calibration-key requires --calibration")
        calibration = calibration[args.calibration_key]
    summary = run_case(
        args.algorithm,
        args.instance,
        args.output,
        seed=args.seed,
        seconds=args.seconds,
        calibration=calibration,
        population_size=args.population,
        max_generations=args.max_generations,
        wait_genes=not args.earliest_only,
    )
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
