"""Source-aware Stage B0 statistics and independent promotion verdicts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Any

from geo_llm_scheduler.neural_timing.order_b_os import L1


@dataclass(frozen=True)
class Cell:
    """One frozen case, assignment and hard Flow cap."""

    case: str
    source: str
    cap_ratio: float
    l0: float | None
    l1: Mapping[str, float | None]
    milliseconds: Mapping[str, float]
    early: float | None
    full: float | None

    @property
    def family(self) -> str:
        """Return the family used for held-out rule selection."""
        return self.case.split("_")[0]


def _positive(row: Cell, bill: float | None) -> bool:
    return row.l0 is not None and bill is not None and row.l0 - bill >= max(0.01, 0.002 * row.l0)


def _saving(base: float | None, candidate: float | None) -> float:
    if base is None or candidate is None:
        return 0.0
    return base - candidate


def _choose(cells: Sequence[Cell]) -> str:
    if not cells:
        raise ValueError("Rule selection requires at least one discovery cell")
    return max(
        L1,
        key=lambda name: (
            sum(c.l1[name] is not None for c in cells),
            median(_saving(c.l0, c.l1[name]) for c in cells),
            -median(c.milliseconds[name] for c in cells),
            -L1.index(name),
        ),
    )


def _coverage(
    positive: Sequence[Cell],
    rescue: Sequence[Cell],
    picks: Mapping[str, str],
    *,
    portfolio: bool = False,
    fallback: bool = False,
) -> dict[str, Any]:
    def bill(c: Cell) -> float | None:
        b = (
            min((b for b in c.l1.values() if b is not None), default=None)
            if portfolio
            else c.l1[picks[c.family]]
        )
        if fallback and c.l0 is not None:
            return c.l0 if b is None else min(b, c.l0)
        return b

    ratios = []
    missing = 0
    for c in positive:
        assert c.l0 is not None and c.full is not None
        chosen = bill(c)
        missing += int(chosen is None)
        ratios.append(_saving(c.l0, chosen) / (c.l0 - c.full))
    return dict(
        saving_coverage=median(ratios) if positive else None,
        feasibility_coverage=sum(bill(c) is not None for c in rescue) / len(rescue)
        if rescue
        else None,
        n_pos=len(positive),
        n_rescue=len(rescue),
        l1_infeasible_on_P_count=missing,
    )


def summarize(
    cells: Sequence[Cell], references: Mapping[str, tuple[float, float]]
) -> dict[str, Any]:
    """Select single LOFO rules and apply the distinct OS and skeleton supply gates."""
    primary = [c for c in cells if c.source in ("v2_frozen", "static_balanced")]
    families = sorted({c.family for c in primary})
    discovery = [c for c in primary if c.cap_ratio == 1.05]
    if len(families) < 2 or not discovery:
        raise ValueError("The rule gate needs multiple families at the calibration cap")
    picks = {f: _choose([c for c in discovery if c.family != f]) for f in families}
    single = _choose(discovery)
    positive = [c for c in primary if _positive(c, c.full)]
    rescue = [c for c in primary if c.l0 is None and c.full is not None]
    lofo = _coverage(positive, rescue, picks)
    global_ = _coverage(positive, rescue, dict.fromkeys(families, single))
    portfolio = _coverage(positive, rescue, picks, portfolio=True)
    fallback = _coverage(positive, rescue, picks, fallback=True)
    rescue_recall = sum(c.early is not None for c in rescue) / len(rescue) if rescue else None
    pos_recall = sum(_positive(c, c.early) for c in positive) / len(positive) if positive else None
    tail = None
    if positive:
        tails = []
        for c in positive:
            assert c.l0 is not None and c.full is not None
            tails.append(
                1.0
                if c.early is None
                else (c.early - c.full) / max(0.01, 0.002 * c.l0, c.l0 - c.full)
            )
        tail = median(tails)
        assert pos_recall is not None
        converged = tail <= 0.15 and pos_recall >= 0.90
        convergence = "SAVING_CONVERGED" if converged else "SAVING_UNCONVERGED"
    elif rescue_recall is not None:
        converged = rescue_recall >= 0.90
        convergence = "RESCUE_CONVERGED" if converged else "RESCUE_UNCONVERGED"
    else:
        converged = False
        convergence = "NA"
    values = [v for v in (lofo["saving_coverage"], lofo["feasibility_coverage"]) if v is not None]
    residual = []
    residual_over_threshold = []
    for c in positive:
        assert c.l0 is not None and c.full is not None
        gap = c.l0 - c.full - _saving(c.l0, c.l1[picks[c.family]])
        residual.append(gap)
        residual_over_threshold.append(gap - max(0.02, 0.005 * c.l0))
    if not values:
        verdict = "NO_OS_HEADROOM"
    elif not converged:
        verdict = "BUDGET_UNCONVERGED"
    elif min(values) >= 0.85:
        verdict = "RULES_SUFFICIENT"
    elif len({c.family for c in positive}) >= 3 and (
        median(residual_over_threshold) >= 0 or lofo["saving_coverage"] < 0.75
    ):
        verdict = "NEURAL_OS_CANDIDATE"
    else:
        verdict = "MIXED_OS_SIGNAL"
    portfolio_values = [
        v
        for v in (portfolio["saving_coverage"], portfolio["feasibility_coverage"])
        if v is not None
    ]
    supply = {}
    for case, (v2, default) in references.items():
        strongest = {}
        for source in ("v2_frozen", "static_balanced"):
            eligible = [
                b
                for c in primary
                if c.case == case and c.source == source and c.cap_ratio == 1.05
                for b in (c.l0, c.full, *c.l1.values())
                if b is not None
            ]
            strongest[source] = min(eligible, default=None)
        v = strongest["v2_frozen"]
        s = strongest["static_balanced"]
        v_gain = max(0.0, v2 - v) if v is not None else 0.0
        s_gain = max(0.0, v2 - s) if s is not None else 0.0
        gap = v2 - default
        supply[case] = dict(
            v2_ref=v2,
            default_ref=default,
            gap=gap,
            v2_best=v,
            static_best=s,
            v2_gain=v_gain,
            static_gain=s_gain,
            passed=s is not None
            and v_gain < max(0.02, 0.20 * gap)
            and s_gain >= max(0.05, 0.50 * gap),
        )
    supply_count = sum(bool(row["passed"]) for row in supply.values())
    return dict(
        OS_VERDICT=verdict,
        SKELETON_SUPPLY_VERDICT=(
            "TRIGGER_B1B_SUPPLY"
            if supply_count == 2
            else "PARTIAL_ONLINE_SIGNAL"
            if supply_count == 1
            else "NO_B1B_SUPPLY"
        ),
        supply=supply,
        lofo=lofo,
        portfolio=portfolio,
        fallback=fallback,
        L1_single_lofo=picks,
        L1_single_global=single,
        convergence=convergence,
        positive_recall=pos_recall,
        rescue_recall=rescue_recall,
        median_tail=tail,
        n_positive_families=len({c.family for c in positive}),
        median_l2_over_l1=median(residual) if residual else None,
        median_l2_over_l1_minus_threshold=median(residual_over_threshold) if residual else None,
        **{"global": global_},
        multi_rule_switch_first=bool(portfolio_values)
        and min(portfolio_values) >= 0.85
        and bool(values)
        and min(values) < 0.85,
    )
