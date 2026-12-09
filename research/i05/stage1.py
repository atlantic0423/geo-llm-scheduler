"""Public-only Stage 1 root generation and five-arm paired replay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

from geo_llm_scheduler.archive.pareto import Archive
from geo_llm_scheduler.domain.models import (
    Candidate,
    Genotype,
    PowerModel,
    ProblemInstance,
    Schedule,
)
from geo_llm_scheduler.engine.evaluation import EvaluationGateway
from geo_llm_scheduler.evaluation.exact import evaluate
from geo_llm_scheduler.experiments import s4_moead
from geo_llm_scheduler.experiments.gs4_i05_shadow_lp import GS4_BASE_ARM as GS4
from geo_llm_scheduler.experiments.trans_runner import digest, write_json
from geo_llm_scheduler.io.loaders import load_instance
from geo_llm_scheduler.lsv2.destroy_repair import TargetedDestroyRepair
from geo_llm_scheduler.lsv2.guided_variation import GuidedVariation, preference
from geo_llm_scheduler.lsv2.residual_circuit import (
    Frame,
    Group,
    RootIndex,
    Route,
    _build,
    _move_key,
    _place,
    generate,
    materialize,
)
from geo_llm_scheduler.scheduling.ssgs import decode
from geo_llm_scheduler.utils.numeric import TOL, less
from geo_llm_scheduler.utils.rng import RNGManager
from research.i05.resources import bind_worker, check_workers, output_lock

BUDGET = {50: 600, 100: 1200, 200: 2400}
POWER = (0.35, 1.0, 0.35)
SMOKE = {"F10_100": "bill", "F02_100": "tight", "F05_100": "tight"}
PRIMARY = (2, 3, 4, 5, 6, 9, 10)
ARMS = ("G4", "R", "G", "A", "AB")
TIGHT_CONTROL = "AB_tightB"
ROOT = Path(__file__).resolve().parents[2]
BASE = "e2b1df98d06cb23f30b5e2b66b53c50183b754fd"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _public(dev: Path, folder: str, case: str) -> Path:
    path = (dev / folder / f"{case}.json").resolve()
    if dev.resolve() not in path.parents or any("frozen" in part.lower() for part in path.parts):
        raise ValueError("Public development inputs only")
    if digest(path) != _read(dev / "manifest.json")["inputs"][f"{folder}/{case}.json"]:
        raise ValueError(f"Public input SHA mismatch: {path.name}")
    return path


def _problem(dev: Path, case: str, folder: str = "dev_30") -> ProblemInstance:
    return replace(load_instance(_public(dev, folder, case)), power_model=PowerModel(*POWER))


def _calibration(cal: Path, case: str) -> tuple[str, Path, dict]:
    key = _read(cal / "DEV30_RESULTS.json")["cases"][case]["calibration"]
    path = cal / "assets" / f"calibration_{case.split('_')[1]}.json"
    return key, path, _read(path)[key]


def _row(c: Candidate) -> dict:
    return dict(
        ms=c.genotype.ms,
        os=c.genotype.os,
        starts=c.schedule.starts,
        flow=c.evaluation.flow,
        bill=c.evaluation.bill,
        tou=c.evaluation.tou,
        demand=c.evaluation.demand,
        origin=c.origin,
    )


def _candidate(problem: ProblemInstance, row: dict, structural: bool = True) -> Candidate:
    genotype = Genotype(tuple(row["ms"]), tuple(row["os"]))
    schedule = decode(problem, genotype) if structural else Schedule(tuple(row["starts"]))
    actual = evaluate(problem, genotype, schedule)
    if (
        schedule.starts != tuple(row["starts"])
        or not actual.feasible
        or actual.objectives != (row["flow"], row["bill"])
    ):
        raise ValueError("Stored witness failed independent exact replay")
    if "tou" in row and (actual.tou != row["tou"] or actual.demand != tuple(row["demand"])):
        raise ValueError("Stored bill decomposition changed")
    return Candidate(genotype, schedule, actual, row["origin"])


def _sha_json(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _source() -> dict:
    paths = sorted(
        p for base in ("src", "research/i05", "research/pdcs") for p in (ROOT / base).rglob("*.py")
    )
    paths.extend(sorted((ROOT / "research/i05").glob("*.sh")))
    return {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in paths}


def _snapshot(
    dev: Path, cal: Path, case: str, seed: int, path: Path, reuse_path: Path | None = None
) -> dict:
    problem = _problem(dev, case)
    key, calpath, calibration = _calibration(cal, case)
    target = 0.35 * BUDGET[len(problem.jobs)]
    match = dict(
        case=case,
        seed=seed,
        target_s=target,
        power_model=list(POWER),
        input_sha256=digest(_public(dev, "dev_30", case)),
        calibration_key=key,
        calibration_sha256=digest(calpath),
        base_commit=BASE,
    )
    for previous in (path, reuse_path):
        if previous is not None and previous.is_file():
            prior = _read(previous)
            if all(prior.get(k) == v for k, v in match.items()) and (
                target - 2.5 <= prior["elapsed_s"] <= target
                or prior.get("initialization_overrun") is True
            ):
                for row in prior["raw"]:
                    _candidate(problem, row)
                if previous != path:
                    write_json(path, prior)
                return prior

    class PrefixFinished(Exception):
        pass

    stamp = 0.0
    raw: list[Candidate] = []
    start = perf_counter()

    def observer(event: str, data: dict) -> None:
        nonlocal stamp
        if event not in ("initialization", "before_offspring", "offspring"):
            return
        now = float(data["elapsed"])
        if event == "initialization" or target - 2.5 <= now < target:
            raw[:] = list(data["gateway"].archive.members)
            stamp = now
        if now >= target:
            raise PrefixFinished

    try:
        s4_moead.run_arm(
            problem,
            GS4,
            s4_moead.arm_config(GS4, seed, target / 0.35),
            calibration,
            {},
            observer=observer,
        )
    except PrefixFinished:
        pass
    if not raw or stamp < target - 2.5:
        raise RuntimeError(f"{case} has no stable prefix at its frozen boundary")
    result = dict(
        match,
        elapsed_s=stamp,
        wall_s=perf_counter() - start,
        raw=[_row(c) for c in raw],
        initialization_overrun=stamp >= target,
    )
    write_json(path, result)
    return result


def _roots(
    problem: ProblemInstance, raw: list[dict]
) -> tuple[list[Candidate], float, tuple, tuple]:
    members = [_candidate(problem, row) for row in raw]
    ideal = tuple(min(c.evaluation.objectives[i] for c in members) for i in (0, 1))
    top = tuple(max(c.evaluation.objectives[i] for c in members) for i in (0, 1))
    result: list[Candidate] = []

    def key(c: Candidate) -> tuple:
        return c.evaluation.bill, c.evaluation.flow, c.genotype.ms, c.genotype.os

    ordered = (
        sorted(members, key=lambda c: (c.evaluation.flow, key(c))),
        sorted(
            members,
            key=lambda c: (
                sum(
                    ((c.evaluation.objectives[i] - ideal[i]) / max(top[i] - ideal[i], 1e-9) - 0.5)
                    ** 2
                    for i in (0, 1)
                ),
                key(c),
            ),
        ),
        sorted(members, key=lambda c: (c.evaluation.flow > 1.25 * ideal[0], key(c))),
    )
    for priority in ordered:
        root = next((c for c in priority if all(c.genotype != x.genotype for x in result)), None)
        if root is not None:
            result.append(root)
    return result, ideal[0], ideal, top


def _alternative(
    idx: RootIndex,
    frame: Frame,
    rng: RNGManager,
    match: list[Group],
    random_mode: bool,
    stop: float,
) -> list[Group]:
    graph = _build(idx, rng, stop, perf_counter)
    choices = rng.stream("I05:seed")
    out = []
    specs = [(len(g.moves), g.mode, idx.region[g.moves[0].p]) for g in match[:8]]
    if not specs:
        target = min(graph.sinks, key=lambda r: min(idx.tariff_price[r]), default=None)
        if target is None:
            return []
        sizes = (2, 3, 4, 6) if frame.tight else (2, 4, 6, 8, 12, 16)
        specs = [(k, "B", target) for k in sizes]
    for k, mode, r in specs:
        if perf_counter() >= stop:
            break
        # Match morphology, region and size. Jobs and paths are sampled
        # without looking at any result or static bill of the matched group.
        if mode == "A" and random_mode:
            starts = list(graph.arcs)
            choices.shuffle(starts)
            for start in starts[:16]:
                path = []
                vertex = start
                for i in range(k):
                    edges = [
                        e
                        for e in graph.arcs.get(vertex, ())
                        if (
                            e.target == start
                            if i == k - 1
                            else e.target not in {start, *(x.job for x in path)}
                        )
                    ]
                    if not edges:
                        break
                    picked = choices.choice(edges)
                    path.append(picked)
                    vertex = picked.target
                if len(path) == k:
                    d = idx.delta(tuple(path))
                    if d.feasible:
                        out.append(Group("A", tuple(path), d, 0.0))
                        break
            continue
        edges = list(graph.sinks.get(r, ()))
        if random_mode:
            choices.shuffle(edges)
        else:
            edges.sort(key=lambda e: (-e.primary.hint, e.job))
        moves = []
        removed: set[int] = set()
        extras: dict = defaultdict(list)
        for offer in edges:
            edge = choices.choice(offer.paths) if random_mode else offer.primary
            if perf_counter() >= stop or len(moves) == k:
                break
            o = 2 * edge.job
            move = _place(
                idx,
                edge.job,
                edge.p,
                edge.d,
                r,
                edge.sp,
                edge.sd,
                removed | {o, o + 1},
                extras,
                idx.limit,
            )
            if move is not None:
                moves.append(move)
                removed.update((o, o + 1))
                extras[move.p].append((o, move.sp, move.sp + idx.duration[o]))
                extras[move.d].append((o + 1, move.sd, move.sd + idx.duration[o + 1]))
        if len(moves) == k:
            d = idx.delta(tuple(moves))
            if d.feasible:
                out.append(Group("B", tuple(moves), d, 0.0))
    return out


def _arm(
    problem: ProblemInstance,
    root: Candidate,
    frame: Frame,
    arm: str,
    seed: int,
    wall: float,
    plan: list[Group],
    profile: list[dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    started = perf_counter()
    stop = started + wall
    gateway = EvaluationGateway(problem, Archive(), exact_cap=8)
    streams = RNGManager(seed)
    cfg = s4_moead.arm_config(GS4, seed, 1200)
    opt = s4_moead.guided_options(GS4)
    assert opt is not None
    guided = GuidedVariation(cfg, opt)
    idx = None
    rows: list[dict] = []
    audits: list[dict] = []
    certs: list[dict] = []
    seen = {root.genotype}
    failed_brackets: set[tuple[tuple[int, int, int], ...]] = set()
    generation_calls = 0
    while len(rows) < 8 and perf_counter() < stop and generation_calls < 16:
        generation_calls += 1
        if arm == "G4":
            mode_name = guided.mode_for(
                preference(int(frame.weight[1] * 99), 100), streams.stream("F3:destroy")
            )
            operator = TargetedDestroyRepair(
                mode=mode_name,
                weight=(0.5, 0.5),
                scale=(
                    max(frame.top[0] - frame.ideal[0], 1e-9),
                    max(frame.top[1] - frame.ideal[1], 1e-9),
                ),
                record_timetable=True,
                destroy_ratio=4 / len(problem.jobs),
            )
            try:
                batch = operator.propose(problem, root, 1, cfg, streams.stream("F3:destroy"))
            except ValueError as exc:
                if "reinsertion" not in str(exc).lower():
                    raise
                continue
            if not batch.proposals:
                continue
            diagnostic = batch.instrumentation["timetable"][0]
            drafts = [
                (
                    None,
                    batch.proposals[0].genotype,
                    diagnostic["flow"] - root.evaluation.flow,
                    diagnostic["bill"] - root.evaluation.bill,
                )
            ]
        else:
            tick = perf_counter()
            cold = idx is None
            if idx is None:
                idx = RootIndex(problem, root)
            index_seconds = perf_counter() - tick
            if arm in ("A", "AB", TIGHT_CONTROL):
                route: Route = (
                    "A" if arm == "A" else ("AB_tightB" if arm == TIGHT_CONTROL else "AB")
                )
                batch2 = generate(idx, frame, streams, mode=route, deadline=stop)
                chosen = batch2.groups
                certs.extend(batch2.certificates)
                for group in batch2.audit:
                    if len(audits) >= 4:
                        break
                    audits.append(dict(group=group, genotype=materialize(idx, group)))
                timing = dict(batch2.times)
                timing["index"] = index_seconds
                timing["complete_call"] = perf_counter() - tick
                timing.update(cold=cold, arm=arm, groups=len(chosen), **batch2.counts)
                profile.append(timing)
            else:
                chosen = _alternative(idx, frame, streams, plan, arm == "R", stop)
            drafts = [(g, None, g.delta.flow, g.delta.bill) for g in chosen]
            if not drafts and arm in ("R", "G"):
                break
        for group, genotype, flow, bill in drafts:
            if perf_counter() >= stop or len(rows) >= 8:
                break
            prefix: tuple[tuple[int, int, int], ...] = ()
            if group is not None:
                prefix = _move_key(group.moves[: group.k_star])
                if group.bracket and prefix not in failed_brackets:
                    continue
                t = perf_counter()
                assert idx is not None
                genotype = materialize(idx, group)
                if arm in ("A", "AB", TIGHT_CONTROL):
                    profile[-1]["os"] = profile[-1].get("os", 0.0) + perf_counter() - t
                    profile[-1]["complete_call"] += perf_counter() - t
            assert genotype is not None
            if genotype in seen or perf_counter() >= stop:
                continue
            seen.add(genotype)
            candidate = gateway.evaluate(genotype)
            e = candidate.evaluation
            t = perf_counter() - started
            within = t < wall
            actual_bill = e.bill - root.evaluation.bill
            cap_hit = e.feasible and (frame.cap is None or e.flow <= frame.cap)
            recovery = (
                group is not None
                and group.track == "recovery"
                and within
                and e.feasible
                and not cap_hit
                and less(e.flow, root.evaluation.flow, TOL.time)
            )
            static_growth = (
                group.delta.peaks[group.moves[0].target] - idx.peaks[group.moves[0].target]
                if group is not None and group.mode == "B" and idx is not None and group.delta.peaks
                else None
            )
            if (
                group is not None
                and group.k_star
                and not group.bracket
                and (not cap_hit or actual_bill > -0.02)
            ):
                failed_brackets.add(prefix)
            rows.append(
                dict(
                    arm=arm,
                    mode=group.mode if group else "G4",
                    k=len(group.moves)
                    if group
                    else sum(
                        genotype.ms[2 * j : 2 * j + 2] != root.genotype.ms[2 * j : 2 * j + 2]
                        for j in range(len(problem.jobs))
                    ),
                    k_star=group.k_star if group else None,
                    bracket=group.bracket if group else 0,
                    elapsed_s=t,
                    within=within,
                    logical=len(rows) + 1,
                    feasible=e.feasible,
                    cap_hit=cap_hit,
                    proposal_track=group.track if group is not None else "direct",
                    recovery=recovery,
                    tight_b=bool(group is not None and group.tight_b),
                    static_target_peak_delta=static_growth,
                    pred_flow=flow,
                    pred_bill=bill,
                    delta_flow=e.flow - root.evaluation.flow if e.feasible else None,
                    delta_bill=actual_bill if e.feasible else None,
                    flow=e.flow if e.feasible else None,
                    bill=e.bill if e.feasible else None,
                    delta_tou=e.tou - root.evaluation.tou if e.feasible else None,
                    delta_demand=sum(e.demand) - sum(root.evaluation.demand)
                    if e.feasible
                    else None,
                    genotype_sha256=_sha_json([genotype.ms, genotype.os]),
                )
            )
        if arm in ("R", "G"):
            break
    audited = []
    for entry in audits:
        genotype = entry["genotype"]
        group = entry["group"]
        e = evaluate(problem, genotype, decode(problem, genotype))
        audited.append(
            dict(
                reason="proxy",
                mode=group.mode,
                k=len(group.moves),
                pred_bill=group.delta.bill,
                delta_bill=e.bill - root.evaluation.bill if e.feasible else None,
            )
        )
    return rows, audited, certs


def _unit(
    dev: Path, case: str, seed: int, snapshot: dict, roles: tuple[str, ...], wall: float
) -> dict:
    problem = _problem(dev, case)
    roots, ref, ideal, top = _roots(problem, snapshot["raw"])
    rows, audits, timings, certificates, paired = [], [], [], [], []
    for i, root in enumerate(roots):
        for role in roles:
            frame = Frame(
                (0.9, 0.1) if role == "tight" else (0.0, 1.0),
                ideal,
                top,
                1.05 * ref if role == "tight" else None,
                role == "tight",
                ref,
            )
            context = dict(
                case=case,
                seed=seed,
                root=i,
                role=role,
                root_flow=root.evaluation.flow,
                root_bill=root.evaluation.bill,
                cap=frame.cap,
                ref_flow=ref,
                root_sha256=_sha_json(_row(root)),
                budget_s=wall,
            )
            plan_rng = RNGManager(seed + i)
            plan_started = perf_counter()
            plan = generate(
                RootIndex(problem, root), frame, plan_rng, deadline=perf_counter() + wall
            ).groups
            # Static matched-scale preparation is shared by all arms; no exact
            # labels are available here. Primary data retain the common cost.
            context["plan_count"] = len(plan)
            context["common_plan_seconds"] = perf_counter() - plan_started
            arm_lists = {}
            arms = (*ARMS, TIGHT_CONTROL) if role == "tight" else ARMS
            for arm in arms:
                profile: list[dict] = []
                events, prune, cert = _arm(problem, root, frame, arm, seed + i, wall, plan, profile)
                arm_lists[arm] = events
                rows.extend(dict(context, **e) for e in events)
                timings.extend(dict(context, **t) for t in profile)
                audits.extend(dict(context, arm=arm, **a) for a in prune)
                certificates.extend(dict(context, arm=arm, **c) for c in cert)
            # Keep the five registered arms' matched-work denominator fixed.
            work = min(sum(r["within"] for r in arm_lists[arm]) for arm in ARMS)
            control_work = (
                min(work, sum(r["within"] for r in arm_lists[TIGHT_CONTROL]))
                if TIGHT_CONTROL in arm_lists
                else None
            )
            for arm, events in arm_lists.items():
                valid = [r for r in events if r["within"] and r["cap_hit"]]
                base = (
                    root.evaluation.bill
                    if frame.cap is None or root.evaluation.flow <= frame.cap
                    else None
                )
                best = min(valid, key=lambda r: r["bill"], default=None)
                recovery = [r for r in events if r["recovery"]]
                local_work = control_work if arm == TIGHT_CONTROL else work
                assert local_work is not None
                eligible = [r for r in valid if r["logical"] <= local_work]
                bills = ([base] if base is not None else []) + [r["bill"] for r in valid]
                work_bills = ([base] if base is not None else []) + [r["bill"] for r in eligible]
                paired.append(
                    dict(
                        context,
                        arm=arm,
                        exact=len(events),
                        in_time=sum(r["within"] for r in events),
                        joint_work=local_work,
                        tight_control_work=control_work,
                        recovery_exact=sum(
                            r["within"] and r["proposal_track"] == "recovery" for r in events
                        ),
                        recovery_hits=len(recovery),
                        best_recovery_flow=min((r["flow"] for r in recovery), default=None),
                        tight_b_exact=sum(r["within"] and r["tight_b"] for r in events),
                        tight_b_cap_hits=sum(r["tight_b"] for r in valid),
                        reachable=bool(bills),
                        best_bill=min(bills, default=None),
                        matched_bill=min(work_bills, default=None),
                        best_new_bill=best["bill"] if best else None,
                        best_new_k=best["k"] if best else None,
                        k_star=best["k_star"] if best else None,
                        best_new_mode=best["mode"] if best else None,
                        best_new_flow=best["flow"] if best else None,
                    )
                )
    return dict(
        candidates=rows,
        paired_results=paired,
        timing=timings,
        prune_audit=audits,
        certificates=certificates,
        root_count=len(roots),
        case=case,
        seed=seed,
    )


def _csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _quantile(values: list[float], fraction: float) -> float | None:
    return (
        sorted(values)[min(len(values) - 1, math.ceil(fraction * len(values)) - 1)]
        if values
        else None
    )


def _mechanism(rows: list[dict], full: bool) -> dict:
    main = [r for r in rows if r["seed"] == 29101 and r["budget_s"] == 0.5 and r["arm"] in ARMS]
    by = {(r["case"], r["root"], r["role"], r["arm"]): r for r in main}
    trips = sorted({k[:3] for k in by})
    family_results: dict[str, list[dict]] = defaultdict(list)
    f10_wins = {"R": 0, "G": 0}
    f10_extra = set()
    for trip in trips:
        case, _, role = trip
        ab = by[(*trip, "AB")]
        refs = [by[(*trip, label)] for label in ("R", "G")]
        best = ab["best_bill"]
        savings = {
            r["arm"]: (
                r["best_bill"] - best if best is not None and r["best_bill"] is not None else None
            )
            for r in refs
        }
        if case == "F10_100" and role == "bill":
            for label, difference in savings.items():
                f10_wins[label] += difference is not None and difference >= 0.02
        if (
            case in {"F10_50", "F10_200"}
            and role == "bill"
            and ab["best_new_bill"] is not None
            and (ab["best_new_k"] >= 2 and ab["root_bill"] - ab["best_new_bill"] >= 0.10)
        ):
            f10_extra.add(case)
        family = case[:3]
        requested = "tight" if family in {"F02", "F03", "F04"} else "bill"
        if family in {"F02", "F03", "F04", "F05", "F06", "F09"} and role == requested:
            family_results[family].append(dict(savings, mode=ab["best_new_mode"]))
    passed = {}
    for family, pairs in family_results.items():
        usable = [r for r in pairs if r["R"] is not None and r["G"] is not None]
        if len(usable) * 2 < len(pairs) or not usable:
            continue
        r_m = median(r["R"] for r in usable)
        g_m = median(r["G"] for r in usable)
        if min(r_m, g_m) >= 0.02:
            wins = [r["mode"] for r in usable if min(r["R"], r["G"]) >= 0.02]
            passed[family] = dict(delta_r=r_m, delta_g=g_m, modes=wins)
    tight = [t for t in trips if t[-1] == "tight"]
    paired = [(by[(*t, "AB")], by[(*t, "G4")]) for t in tight]
    count_ab = sum(a["reachable"] for a, _ in paired)
    count_g4 = sum(b["reachable"] for _, b in paired)
    bill_tight = [
        a["best_bill"] - b["best_bill"] for a, b in paired if a["reachable"] and b["reachable"]
    ]
    tight_delta = median(bill_tight) if bill_tight else None
    return dict(
        complete_main_matrix=full and len(main) >= 630,
        f10_wins=f10_wins,
        f10_other_sizes=sorted(f10_extra),
        passed_non_f10=passed,
        tight=dict(ab=count_ab, g4=count_g4, units=len(tight), median_bill_delta=tight_delta),
        total_exact_ab=sum(r["in_time"] for r in main if r["arm"] == "AB"),
        total_exact_g4=sum(r["in_time"] for r in main if r["arm"] == "G4"),
    )


def _summary(results: list[dict], out: Path, mode: str, contract: dict | None = None) -> dict:
    aggregate = {
        k: [row for v in results for row in v[k]]
        for k in ("candidates", "paired_results", "timing", "prune_audit", "certificates")
    }
    for key in ("candidates", "paired_results", "prune_audit"):
        _csv(out / (key + ".csv"), aggregate[key])
    write_json(out / "certificates.json", aggregate["certificates"])
    timing = {}
    for size in (50, 100, 200):
        sample = [t for t in aggregate["timing"] if t["case"].endswith(f"_{size}") and t["cold"]]
        timing[str(size)] = dict(
            samples=len(sample),
            metrics={
                key: dict(p50_ms=_quantile(vals, 0.5), p95_ms=_quantile(vals, 0.95))
                for key in ("index", "build", "closed", "open", "os", "generation", "complete_call")
                if (vals := [1000 * t[key] for t in sample if key in t])
            },
        )
    write_json(out / "timing.json", dict(raw=aggregate["timing"], cold=timing))
    pairs = [
        r
        for r in aggregate["candidates"]
        if r["arm"] in ("A", "AB") and r["within"] and r["delta_bill"] is not None
    ]
    from scipy.stats import spearmanr

    corr = (
        float(
            spearmanr([r["pred_bill"] for r in pairs], [r["delta_bill"] for r in pairs]).statistic
        )
        if len(pairs) > 2
        else math.nan
    )
    f10 = [
        r
        for r in aggregate["paired_results"]
        if r["arm"] == "AB"
        and r["case"] == "F10_100"
        and r["role"] == "bill"
        and r["seed"] == 29101
        and r["budget_s"] == 0.5
    ]
    hits = sum(
        r["best_new_k"] is not None
        and r["best_new_k"] >= 2
        and r["root_bill"] - r["best_new_bill"] >= 0.10
        for r in f10
    )
    report = dict(
        mode=mode,
        f10_hits=hits,
        f10_roots=f10,
        pairs=len(pairs),
        spearman=corr if math.isfinite(corr) else None,
        sign_agreement=(
            sum((r["pred_bill"] < 0) == (r["delta_bill"] < 0) for r in pairs) / len(pairs)
            if pairs
            else None
        ),
        cold=timing,
    )
    mechanism = _mechanism(aggregate["paired_results"], mode == "full21")
    report["checks"] = mechanism
    size200 = timing["200"]["metrics"].get("complete_call", {}).get("p95_ms")
    samples_200 = [
        t
        for t in aggregate["timing"]
        if t["case"].endswith("_200") and t["cold"] and t["arm"] == "AB"
    ]
    opportunity = [t for t in samples_200 if t.get("templates", 0) >= 8]
    yield_rate = (
        sum(t["groups"] >= 8 for t in opportunity) / len(opportunity) if opportunity else 0.0
    )
    report["python_speed_verdict"] = (
        "PASS"
        if size200 is not None and size200 <= 5 and len(samples_200) >= 30 and yield_rate >= 0.5
        else "OVER_5_MS"
        if size200 is not None and size200 > 5
        else "INSUFFICIENT_SAMPLE_OR_YIELD"
    )
    report["cold_group_yield"] = yield_rate
    family_modes = {
        m
        for x in mechanism["passed_non_f10"].values()
        for m in ("A", "B")
        if x["modes"].count(m) > len(x["modes"]) / 2
    }
    tight = mechanism["tight"]
    qualified = (
        hits >= 2
        and bool(mechanism["f10_other_sizes"])
        and min(mechanism["f10_wins"].values()) >= 2
        and len(mechanism["passed_non_f10"]) >= 3
        and family_modes == {"A", "B"}
        and tight["units"] > 0
        and tight["g4"] - tight["ab"] <= 0.05 * tight["units"]
        and tight["median_bill_delta"] is not None
        and tight["median_bill_delta"] <= 0.02
    )
    if not mechanism["complete_main_matrix"]:
        report["mechanism_verdict"] = "PRELIMINARY" if mode == "smoke3" else "MERGE_SHARDS"
    elif qualified:
        report["mechanism_verdict"] = "GO_MECHANISM"
    elif hits == 0 and len(mechanism["passed_non_f10"]) <= 1:
        report["mechanism_verdict"] = "STOP"
    else:
        report["mechanism_verdict"] = "REVISE"
    report["correctness"] = (
        "PASS"
        if contract
        and len(contract.get("cases", [])) == 28
        and (contract.get("false_prunes") == 0 and contract.get("timings", 0) > 0)
        else "NO_CONTRACT_RECEIPT"
    )
    report["matched_budget_throughput_ratio"] = (
        mechanism["total_exact_ab"] / mechanism["total_exact_g4"]
        if mechanism["total_exact_g4"]
        else None
    )
    if report["mechanism_verdict"] == "GO_MECHANISM":
        speed = (
            report["python_speed_verdict"] == "PASS"
            and report["matched_budget_throughput_ratio"] is not None
            and (report["matched_budget_throughput_ratio"] >= 0.95)
        )
        report["overall"] = (
            "GO" if report["correctness"] == "PASS" and speed else "REVISE_ENGINEERING"
        )
    else:
        report["overall"] = report["mechanism_verdict"]
    write_json(out / "STAGE1_VERDICT.json", report)
    return report


def _job(spec: tuple) -> dict:
    dev, cal, out, reuse, case, seed, roles, wall, cpu = spec
    bind_worker(cpu)
    key = f"{case}-{seed}-{wall}"
    target = out / "units" / (key + ".json")
    if target.is_file():
        result = _read(target)
        stored = result.pop("sha256")
        if stored != _sha_json(result):
            raise ValueError(f"Resume unit SHA mismatch: {key}")
        return result
    reuse_file = reuse / f"prefix_{case}.json" if reuse and seed == 29101 else None
    snapshot = _snapshot(dev, cal, case, seed, out / "prefix" / f"{case}-{seed}.json", reuse_file)
    result = _unit(dev, case, seed, snapshot, roles, wall)
    write_json(target, dict(result, sha256=_sha_json(result)))
    return result


def main() -> None:
    """Run or resume the public fixed-root experiment and write machine-readable receipts."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--cal", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reuse-prefix", type=Path)
    p.add_argument("--mode", choices=("smoke3", "full21"), required=True)
    p.add_argument("--include-secondary", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--shard", type=int, choices=(0, 1))
    p.add_argument("--time-200", action="store_true")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--contract-receipt", type=Path)
    p.add_argument("--cpus", type=int, nargs="+")
    args = p.parse_args()
    pins = check_workers(args.workers, args.cpus)
    if args.mode == "smoke3":
        matrix = [(c, 29101, (r,), 0.5) for c, r in SMOKE.items()]
    else:
        families = range(1, 11) if args.include_secondary else PRIMARY
        matrix = [
            (f"F{f:02}_{n}", seed, ("tight", "bill"), wall)
            for f in families
            for n in BUDGET
            for seed in (29101, 29102)
            for wall in ((0.5, 2.0) if n == 200 and seed == 29101 else (0.5,))
        ]
    if args.shard is not None:
        matrix = [spec for spec in matrix if (int(spec[0][1:3]) % 2) == args.shard]
    spec = dict(
        matrix=matrix,
        source=_source(),
        power=POWER,
        mode=args.mode,
        inputs={c: digest(_public(args.dev, "dev_30", c)) for c, _, _, _ in matrix},
        calibration={c: digest(_calibration(args.cal, c)[1]) for c, _, _, _ in matrix},
    )
    manifest = dict(spec, config_sha256=_sha_json(spec))
    stored = args.output / "manifest.json"
    if stored.exists() and _read(stored)["config_sha256"] != manifest["config_sha256"]:
        raise ValueError("Incompatible source, input or plan for resume")
    if args.preflight:
        print(
            json.dumps(
                dict(
                    config_sha256=manifest["config_sha256"],
                    units=len(matrix),
                    cpus=pins,
                    inputs=spec["inputs"],
                )
            )
        )
        return
    for folder in ("units", "prefix"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    with output_lock(args.output / "campaign.lock"):
        write_json(stored, manifest)
        assignments: dict[tuple[str, int], int] = {}
        queue = []
        for row in matrix:
            key = row[0], row[1]
            slot = assignments.setdefault(key, len(assignments) % len(pins))
            queue.append(
                (slot, (args.dev, args.cal, args.output, args.reuse_prefix, *row, pins[slot]))
            )
        if args.workers == 1:
            results = [_job(row) for _, row in queue]
        else:
            pools = [ProcessPoolExecutor(max_workers=1) for _ in pins]
            try:
                futures = [pools[slot].submit(_job, row) for slot, row in queue]
                results = [f.result() for f in futures]
            finally:
                for pool in pools:
                    pool.shutdown()
        if args.time_200 or args.mode == "full21":
            candidates_200 = sorted(c for c in spec["inputs"] if c.endswith("_200"))
            case = "F02_200" if args.mode == "smoke3" else candidates_200[0]
            file = args.reuse_prefix / f"prefix_{case}.json" if args.reuse_prefix else None
            snapshot = _snapshot(
                args.dev, args.cal, case, 29101, args.output / "prefix" / f"{case}-29101.json", file
            )
            problem = _problem(args.dev, case)
            observations = []
            pool = []
            keys = set()
            for row in snapshot["raw"]:
                key = tuple(row["ms"]), tuple(row["os"])
                if key in keys:
                    continue
                keys.add(key)
                pool.append(_candidate(problem, row))
                if len(pool) == 30:
                    break
            for root in pool:
                tick = perf_counter()
                index = RootIndex(problem, root)
                root_time = perf_counter() - tick
                batch = generate(
                    index,
                    Frame((0.0, 1.0), (0.0, 0.0), root.evaluation.objectives),
                    RNGManager(29101),
                )
                os_tick = perf_counter()
                for group in batch.groups[:2]:
                    materialize(index, group)
                os_seconds = perf_counter() - os_tick
                observations.append(
                    dict(
                        case=case,
                        arm="AB",
                        cold=True,
                        index=root_time,
                        os=os_seconds,
                        templates=batch.counts.get("templates", 0),
                        complete_call=perf_counter() - tick,
                        groups=len(batch.groups),
                        **batch.times,
                    )
                )
            results.append(
                dict(
                    candidates=[],
                    paired_results=[],
                    prune_audit=[],
                    certificates=[],
                    timing=observations,
                )
            )
        contract = _read(args.contract_receipt) if args.contract_receipt is not None else None
        report = _summary(results, args.output, args.mode, contract)
        paths = sorted(
            x
            for x in args.output.rglob("*")
            if x.is_file() and x.name != "SHA256SUMS" and x.suffix != ".lock"
        )
        (args.output / "SHA256SUMS").write_text(
            "".join(f"{digest(x)}  {x.relative_to(args.output).as_posix()}\n" for x in paths),
            encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
