"""Exact admission of the second already-exported native EST witness."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Literal

from geo_llm_scheduler.archive.pareto import Archive, dominates
from geo_llm_scheduler.domain.models import Candidate
from geo_llm_scheduler.neural_timing.batch import BatchEngine, NativeWitnesses
from geo_llm_scheduler.neural_timing.curve_union import Point
from geo_llm_scheduler.scheduling.ssgs import decode
from geo_llm_scheduler.utils.numeric import TOL, close, identity, less

SecondESTMode = Literal["off", "archive", "tight_lib", "lib"]
EST2_EPS = (10 * TOL.time, 10 * TOL.cost)
EST2_AUDIT_INTERVAL = 32


@dataclass(frozen=True)
class SecondEST:
    """A second witness and the native context that owns its MS."""

    group: NativeWitnesses
    starts: tuple[float, ...]
    order: tuple[int, ...]
    objectives: Point
    origin: str
    tou: float
    demand: tuple[float, ...]

    @classmethod
    def extract(cls, group: NativeWitnesses) -> SecondEST | None:
        """Reuse the native export without constructing or charging another schedule."""
        rows = group.payload["frontier"]
        if len(rows) < 2:
            return None
        row = rows[1]
        if row["origin"] not in ("zero_target", "short_remaining"):
            raise AssertionError("Unexpected second EST origin")
        return cls(
            group,
            tuple(row["starts"]),
            tuple(row["order"]),
            (row["flow"], row["bill"]),
            row["origin"],
            row["tou"],
            tuple(row["demand"]),
        )

    def certify(self, engine: BatchEngine, *, replay: bool = False) -> Candidate:
        """Independently score exact starts and optionally check short-remaining OS replay."""
        raw = dict(
            starts=[self.starts], commit_orders=[self.order], feasible=[True], fell_back=[False]
        )
        row = engine.certify_row(self.group, raw, 0, diagnostics=False, serial_order=True)
        e = row.evaluation
        if not all(
            close(a, b, tol)
            for a, b, tol in (
                (e.flow, self.objectives[0], TOL.time),
                (e.bill, self.objectives[1], TOL.cost),
                (e.tou, self.tou, TOL.cost),
                *((a, b, TOL.cost) for a, b in zip(e.demand, self.demand, strict=True)),
            )
        ):
            raise AssertionError("Second EST differs from independent exact")
        if replay and self.origin == "short_remaining":
            actual = decode(self.group.problem, row.genotype).starts
            if actual != self.starts:
                raise AssertionError("Short-remaining EST does not replay through SSGS")
        return replace(row, origin=f"est2:{self.origin}")


@dataclass
class SecondESTScreen:
    """Optional screening with a caller-proven uniform bound and periodic exact audits."""

    eligible: int = 0
    audits: int = 0
    skipped: int = 0
    enabled: bool = False

    def decision(
        self, members: Iterable[Candidate], native: Point
    ) -> Literal["exact", "skip", "audit"]:
        """Choose a shortcut only when both axes remain strictly worse at the bound."""
        if not self.enabled or not any(
            less(c.evaluation.flow, native[0] - EST2_EPS[0], TOL.time)
            and less(c.evaluation.bill, native[1] - EST2_EPS[1], TOL.cost)
            for c in members
        ):
            return "exact"
        self.eligible += 1
        if self.eligible % EST2_AUDIT_INTERVAL == 0:
            self.audits += 1
            return "audit"
        self.skipped += 1
        return "skip"

    def audit(self, archive: Archive, candidate: Candidate, native: Point) -> None:
        """Disable screening and fail the run upon a bound violation or archive mismatch."""
        if any(
            abs(a - b) > eps
            for a, b, eps in zip(candidate.evaluation.objectives, native, EST2_EPS, strict=True)
        ) or not any(
            dominates(member, candidate) or identity(member) == identity(candidate)
            for member in archive.members
        ):
            self.enabled = False
            raise AssertionError("Second EST screen audit failed; use full certification")


def admit_second_est(
    row: SecondEST,
    engine: BatchEngine,
    archive: Archive,
    counts: Counter[str],
    screen: SecondESTScreen | None,
    *,
    library: bool,
) -> tuple[Candidate | None, bool, bool]:
    """Score one witness, consider it for the staged archive and return library eligibility."""
    counts["est2_rows_work"] += 1
    decision = "exact" if screen is None else screen.decision(archive.members, row.objectives)
    if decision == "skip":
        counts["est2_screen_skipped"] += 1
        archive.attempts += 1
        return None, False, False
    counts["python_exact_checks"] += 1
    counts["est2_exact_work"] += 1
    candidate = row.certify(engine)
    if decision == "audit":
        assert screen is not None
        counts["est2_screen_audits"] += 1
        screen.audit(archive, candidate, row.objectives)
    eligible = library and not any(dominates(member, candidate) for member in archive.members)
    return candidate, eligible, archive.consider(candidate)
