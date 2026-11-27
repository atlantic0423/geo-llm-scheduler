"""Low-frequency measurements for the scripted outer-action experiment."""

from dataclasses import dataclass
from math import atan2, pi
from typing import Any

from geo_llm_scheduler.domain.models import Candidate, ProblemInstance
from geo_llm_scheduler.engine.evaluation import EvaluationGateway
from geo_llm_scheduler.lsv2.frontier import FrozenFrame
from geo_llm_scheduler.lsv2.guided_variation import GuidedVariation
from geo_llm_scheduler.lsv2.search import LSV2Search


@dataclass
class WindowMeasurements:
    """Accumulate feasible-candidate and completed-slot counters."""

    start: float = 0.0
    candidates: int = 0
    demand: float = 0.0
    bill: float = 0.0
    pressure: float = 0.0
    birth_replaced: int = 0
    latest_improvement: float = 0.0

    def candidate(self, item: Candidate, problem: ProblemInstance) -> None:
        """Observe a feasible candidate and one deterministically chosen operation."""
        if not item.evaluation.feasible:
            return
        operation = self.candidates % problem.operation_count
        profile = problem.profile(operation)
        machine = item.genotype.ms[operation]
        capacity = problem.instances[machine].vram
        self.pressure += max(profile.compute, profile.vram / capacity if capacity else 0.0)
        demand = sum(item.evaluation.demand)
        self.demand += demand
        self.bill += demand + item.evaluation.tou
        self.candidates += 1

    def slot(self, data: dict[str, Any]) -> None:
        """Track actual birth replacements and the most recent scalar improvement."""
        row = data["row"]
        self.birth_replaced += row["replaced"]
        if data["stagnation"][row["subproblem"]] == 0:
            self.latest_improvement = data["elapsed"]

    def read(self, gateway: EvaluationGateway, search: LSV2Search) -> dict[str, Any]:
        """Return additive diagnostics without walking the archive."""
        guided: GuidedVariation = getattr(search, "guided")
        names = (
            "attempts",
            "successes",
            "fallback_no_reinsertion",
            "fallback_no_proposal",
            "seconds",
            "fallback_seconds",
            "destroyed_jobs",
        )
        return {
            "candidates": self.candidates,
            "demand": self.demand,
            "bill": self.bill,
            "pressure_sum": self.pressure,
            "birth_replaced": self.birth_replaced,
            "archive_attempts": gateway.archive.attempts,
            "archive_insertions": gateway.archive.insertions,
            "ls_steps": search.counts.get("steps", 0),
            "ls_trajectories": search.trajectories,
            "ls_replaced": search.counts.get("reflow_replaced", 0),
            "ls_seconds": search.ls_seconds,
            "exact": gateway.counts["exact"],
            **{
                f"guided_{name}": sum(getattr(c, name) for c in guided.cells.values())
                for name in names
            },
        }


def features(
    points: list[tuple[float, float]],
    frame: FrozenFrame,
    elapsed: float,
    budget: float,
    totals: dict[str, Any],
    latest_improvement: float,
) -> dict[str, Any]:
    """Compute the four prespecified state interactions plus diagnostic resource pressure."""
    buckets = [False] * 16
    for point in points:
        x, y = (max(0.0, q) for q in frame.normalize(point))
        index = 8 if x == y == 0 else min(15, int(32 * atan2(y, x) / pi))
        buckets[index] = True
    gap = run = 0
    for present in buckets:
        run = 0 if present else run + 1
        gap = max(gap, run)
    attempts = totals["archive_attempts"]
    return {
        "progress": elapsed / budget,
        "stagnation": min(1.0, max(0.0, elapsed - latest_improvement) / (0.1 * budget)),
        "gap": gap / 16,
        "tou_fraction": 1 - totals["demand"] / totals["bill"] if totals["bill"] else 0.0,
        "admission_rate": totals["archive_insertions"] / attempts if attempts else 0.0,
        "demand_fraction": totals["demand"] / totals["bill"] if totals["bill"] else 0.0,
        "resource_pressure": totals["pressure_sum"] / max(1, totals["candidates"]),
        "no_bill": not totals["bill"],
        "no_attempts": not attempts,
    }
