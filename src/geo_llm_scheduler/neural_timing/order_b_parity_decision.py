"""Frozen Stage B0.2 closure, convergence and paired attribution decisions."""

from dataclasses import dataclass
from typing import Literal

from geo_llm_scheduler.utils.numeric import TOL

Source = Literal["static_a_only", "static_ab", "v2_intra_b", "v2_a_only", "v2_ab"]
MAIN_CASES = ("F08_100", "F08_200")
CONTROLS: dict[str, str] = {
    "static_ab": "static_a_only",
    "v2_ab": "v2_a_only",
    "v2_intra_b": "v2_frozen",
}


@dataclass(frozen=True)
class Bills:
    """Certified source result at one cap, or absent witnesses as None."""

    early: float | None
    full: float | None
    lofo: float | None
    portfolio: float | None

    @property
    def portfolio_rescue(self) -> bool:
        """Whether search found a witness that all rule starts missed."""
        return self.full is not None and self.portfolio is None


@dataclass(frozen=True)
class ClosedGap:
    """One case's historical archive comparison and convergence flag."""

    closure: float | None
    capture_lofo: float | None
    capture_port: float | None
    resid_lofo: float | None
    resid_port: float | None
    tail_fraction: float | None
    converged: bool

    @property
    def passes(self) -> bool:
        """The early-warning research gate requires half the historical gap."""
        return self.closure is not None and self.closure >= 0.50


def progress(bills: Bills, history: float | None, default: float | None) -> ClosedGap:
    """Evaluate the cap-specific ratios without replacing unavailable evidence by zero."""
    net = None if history is None or bills.full is None else history - bills.full
    gap = None if history is None or default is None else history - default
    closure = net / gap if net is not None and gap is not None and gap > TOL.cost else None

    def capture(rule: float | None) -> float | None:
        return (
            (history - rule) / net
            if (history is not None and rule is not None and net is not None and net > TOL.cost)
            else None
        )

    resid_lofo = (
        bills.lofo - bills.full if bills.lofo is not None and bills.full is not None else None
    )
    resid_port = (
        bills.portfolio - bills.full
        if bills.portfolio is not None and bills.full is not None
        else None
    )
    tail = (
        (bills.early - bills.full) / net
        if bills.early is not None and bills.full is not None and net is not None and net > TOL.cost
        else None
    )
    converged = (
        tail is not None
        and tail <= 0.15
        and bills.early is not None
        and history is not None
        and gap is not None
        and gap > TOL.cost
        and (history - bills.early) / gap >= 0.50
    )
    return ClosedGap(
        closure,
        capture(bills.lofo),
        capture(bills.portfolio),
        resid_lofo,
        resid_port,
        tail,
        converged,
    )


@dataclass(frozen=True)
class PairedGain:
    """Comparison for the repaired member and the same seed or frozen role."""

    bill_delta: float | None
    bill_rescue: bool
    bill_noninferior: bool
    bill_passes: bool
    delta_unlock: float | None
    unique_unlock_rescue: bool
    unlock_noninferior: bool
    unlock_passes: bool


def paired_gain(bills: Bills, control: Bills, gap: float) -> PairedGain:
    """Apply the paired bill and search-gain tests with explicit missing-witness states."""
    if bills.full is None:
        return PairedGain(None, False, False, False, None, False, False, False)
    bill_rescue = control.full is None
    delta = None if control.full is None else control.full - bills.full
    # A control search rescue at the same or a lower bill is equivalent or better.
    unique_rescue = bills.portfolio_rescue and (
        control.full is None or bills.full < control.full - TOL.cost
    )
    numeric = None
    if bills.portfolio is not None and control.portfolio is not None and control.full is not None:
        numeric = (bills.portfolio - bills.full) - (control.portfolio - control.full)
    neutral_rescue = bills.portfolio_rescue and control.portfolio_rescue and not unique_rescue
    # A tie holds when both methods needed search to become feasible and attain the same bill.
    same_rescue = (
        neutral_rescue and control.full is not None and abs(bills.full - control.full) <= TOL.cost
    )
    return PairedGain(
        delta,
        bill_rescue,
        bill_rescue or (delta is not None and delta >= -TOL.cost),
        bill_rescue or (delta is not None and delta >= max(0.02, 0.20 * gap) - TOL.cost),
        numeric,
        unique_rescue,
        unique_rescue or same_rescue or (numeric is not None and numeric >= -TOL.cost),
        unique_rescue or (numeric is not None and numeric >= 0.02 - TOL.cost),
    )


@dataclass(frozen=True)
class Decision:
    """Ordered primary verdict, qualifying sources and every passing source's diagnostics."""

    verdict: str
    sources: tuple[str, ...]
    single_case: dict[str, tuple[str, ...]]
    reasons: dict[str, tuple[str, ...]]


def decide(
    source_metrics: dict[str, dict[str, ClosedGap]],
    pairs: dict[str, dict[str, PairedGain]],
) -> Decision:
    """Apply the four mutually exclusive Stage B0.2 outcomes in priority order."""
    passed = {
        source: tuple(case for case in MAIN_CASES if by_case[case].passes)
        for source, by_case in source_metrics.items()
    }
    main = tuple(source for source, cases in passed.items() if len(cases) == len(MAIN_CASES))
    single: dict[str, tuple[str, ...]] = {
        source: cases for source, cases in passed.items() if len(cases) == 1
    }
    if not main:
        return Decision("PARITY_WALL_UNBROKEN", (), single, {})
    suffices = tuple(
        source
        for source in main
        if all(
            m.capture_lofo is not None and m.capture_lofo >= 0.80
            for m in source_metrics[source].values()
        )
    )
    if suffices:
        return Decision("PARITY_PLUS_RULES_SUFFICE", suffices, single, {})

    reasons: dict[str, tuple[str, ...]] = {}
    for source in main:
        metrics = [source_metrics[source][case] for case in MAIN_CASES]
        pair = [pairs[source][case] for case in MAIN_CASES] if source in pairs else []
        failed: list[str] = []
        if not all(m.converged for m in metrics):
            failed.append("CONVERGENCE_NOT_MET")
        if source not in CONTROLS:
            failed.append("ATTRIBUTION_REGION_ONLY")
        else:
            if (
                not pair
                or not all(m.bill_noninferior for m in pair)
                or not any(m.bill_passes for m in pair)
            ):
                failed.append("ATTRIBUTION_SPLIT_BILL_GATE_NOT_MET")
            if (
                not pair
                or not all(m.unlock_noninferior for m in pair)
                or not any(m.unlock_passes for m in pair)
            ):
                failed.append("ATTRIBUTION_EXISTING_OS_NOT_SPLIT_UNLOCKED")
        if any(m.capture_lofo is not None and m.capture_lofo >= 0.80 for m in metrics):
            failed.append("MIXED_RULE_CAPTURE")
        if not any(m.resid_lofo is None or m.resid_lofo >= 0.05 for m in metrics):
            failed.append("RESIDUAL_TOO_SMALL")
        if not any(
            m.resid_port is None
            or (m.resid_port >= 0.05 and m.capture_port is not None and m.capture_port < 0.80)
            for m in metrics
        ):
            if any(m.resid_lofo is None or m.resid_lofo >= 0.05 for m in metrics):
                failed.append("PORTFOLIO_SUFFICES_RULE_SELECTION")
            elif "RESIDUAL_TOO_SMALL" not in failed:
                failed.append("RESIDUAL_TOO_SMALL")
        reasons[source] = tuple(failed)
    unlocked = tuple(source for source, failure in reasons.items() if not failure)
    if unlocked:
        return Decision("PARITY_UNLOCKS_NEURAL_OS", unlocked, single, reasons)
    return Decision("INCONCLUSIVE", (), single, reasons)
