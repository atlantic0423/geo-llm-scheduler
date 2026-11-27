"""Online experience-driven adaptive controllers for GS4 routing probability and N7 LS time share.

Replaces hand-crafted rate-ratio power formulas with two principled, cost-aware online
controllers plus a matched shuffled-memory causal control:

* ``mem_knn``: cost-aware online k-NN episodic case retrieval over a compact normalized
  search state vector (budget progress, stagnation, Archive entry rate, log cost ratio,
  front gap tension, plus optional N7 LS share in joint sequential mode). Computes
  similarity- and freshness-weighted HV-per-second rates and standard errors per arm,
  mapping the posterior superiority probability ``Phi(z)`` linearly into ``[lo, hi]``.
* ``mem_shuffled``: causal control with the exact same case buffers, state extraction,
  distance computation loop (matched CPU overhead), freshness weighting and mapping, but
  drawing ``k`` historical cases uniformly at random via an explicit RNG stream instead
  of selecting the ``k`` nearest states.
* ``ctx_ts``: cost-aware discounted Bayesian linear Thompson Sampling (Discounted LinTS)
  on the same context vector, solved via exact pure-Python Cholesky factorization on
  time-weighted HV-per-second observations, mapping empirical posterior win fraction
  linearly into ``[lo, hi]``.

All randomness comes from caller-supplied :class:`random.Random` streams; no global RNG
state is touched. Controller CPU overhead is explicitly measured via a private clock.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from random import Random
from time import perf_counter
from typing import Any

EXPERIENCE_MODES = ("mem_knn", "mem_shuffled", "ctx_ts")
_EPS = 1e-12


@dataclass(frozen=True)
class ExperienceConfig:
    """Configuration for an online two-arm experience controller outputting ``u in [lo, hi]``."""

    mode: str = "mem_knn"
    lo: float = 0.02
    hi: float = 0.20
    warmup_value: float = 0.02
    warmup_seconds: float = 5.0
    k_neighbors: int = 16
    max_cases_per_arm: int = 256
    sigma: float = 0.35
    tau_seconds: float = 300.0
    refresh_seconds: float = 1.0
    window_seconds: float = 1.0
    window_slots: int = 25
    ts_samples: int = 16
    prior_lambda: float = 1.0
    stagnation_tau: float = 60.0
    cost_scale_cap: float = 50.0
    condition_on_share: bool = False

    def __post_init__(self) -> None:
        if self.mode not in EXPERIENCE_MODES:
            raise ValueError(f"Unknown experience controller mode: {self.mode!r}")
        if not (0.0 <= self.lo < self.hi <= 1.0):
            raise ValueError("Bounds must satisfy 0 <= lo < hi <= 1")
        if not (self.lo <= self.warmup_value <= self.hi):
            raise ValueError("warmup_value must lie within [lo, hi]")
        if self.warmup_seconds < 0.0:
            raise ValueError("warmup_seconds must be non-negative")
        if type(self.k_neighbors) is not int or self.k_neighbors < 1:
            raise ValueError("k_neighbors must be a positive integer")
        if type(self.max_cases_per_arm) is not int or self.max_cases_per_arm < self.k_neighbors:
            raise ValueError("max_cases_per_arm must be an integer >= k_neighbors")
        if self.sigma <= 0.0 or self.tau_seconds <= 0.0 or self.stagnation_tau <= 0.0:
            raise ValueError("Kernel bandwidth and decay constants must be positive")
        if self.refresh_seconds < 0.0 or self.window_seconds < 0.0:
            raise ValueError("refresh_seconds and window_seconds must be non-negative")
        if type(self.window_slots) is not int or self.window_slots < 1:
            raise ValueError("window_slots must be a positive integer")
        if type(self.ts_samples) is not int or self.ts_samples < 1:
            raise ValueError("ts_samples must be a positive integer")
        if self.prior_lambda <= 0.0 or self.cost_scale_cap <= 1.0:
            raise ValueError("prior_lambda must be positive and cost_scale_cap > 1")


@dataclass(frozen=True, slots=True)
class Case:
    """One recorded episodic experience entry for an arm."""

    state: tuple[float, ...]
    seconds: float
    gain: float
    timestamp: float


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, value))


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _sq_dist(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum((x - y) * (x - y) for x, y in zip(a, b, strict=True))


def _cholesky(matrix: list[list[float]]) -> list[list[float]]:
    """Lower-triangular Cholesky factor ``L`` of symmetric positive-definite ``matrix``."""
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            acc = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                lower[i][j] = math.sqrt(max(acc, 1e-12))
            else:
                lower[i][j] = acc / lower[j][j]
    return lower


def _solve_cholesky(lower: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve ``(L L^T) x = rhs`` via forward and backward substitution."""
    n = len(rhs)
    y = [0.0] * n
    for i in range(n):
        y[i] = (rhs[i] - sum(lower[i][k] * y[k] for k in range(i))) / lower[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(lower[k][i] * x[k] for k in range(i + 1, n))) / lower[i][i]
    return x


def _solve_lower(lower: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve ``L y = rhs``."""
    n = len(rhs)
    y = [0.0] * n
    for i in range(n):
        y[i] = (rhs[i] - sum(lower[i][k] * y[k] for k in range(i))) / lower[i][i]
    return y


class _RunningRateScale:
    """Dimensionless online positive rate scale (decayed EMA of observed positive rates)."""

    def __init__(self) -> None:
        self._ema = 0.0
        self._count = 0

    def observe(self, rate: float) -> None:
        if rate > 0.0 and math.isfinite(rate):
            self._count += 1
            alpha = 1.0 / min(self._count, 20)
            self._ema = rate if self._count == 1 else (1.0 - alpha) * self._ema + alpha * rate

    def current(self) -> float:
        return self._ema if self._ema > 1e-15 else 1.0


class SearchStateTracker:
    """Maintains lightweight online search-progress statistics for state feature extraction."""

    def __init__(
        self,
        budget_seconds: float | None,
        *,
        stagnation_tau: float = 60.0,
        entry_tau: float = 60.0,
        cost_scale_cap: float = 50.0,
        front_gap_probe: Callable[[], float] | None = None,
        share_probe: Callable[[], float] | None = None,
        condition_on_share: bool = False,
    ) -> None:
        self.budget_seconds = budget_seconds if budget_seconds and budget_seconds > 0 else 1.0
        self.stagnation_tau = stagnation_tau
        self.entry_tau = entry_tau
        self.cost_scale_cap = cost_scale_cap
        self.front_gap_probe = front_gap_probe
        self.share_probe = share_probe
        self.condition_on_share = condition_on_share
        self._last_hv_time = 0.0
        self._entry_num = 0.0
        self._entry_den = 0.0
        self._entry_clock = 0.0
        self._cost_ema: list[float] = [0.0, 0.0]
        self._cost_count: list[int] = [0, 0]

    def observe(
        self,
        arm: int,
        seconds: float,
        gain: float,
        entries: int,
        calls: int,
        now: float,
    ) -> None:
        """Update stagnation, decayed entry rate and per-arm call-cost EMAs."""
        if gain > 1e-12:
            self._last_hv_time = max(self._last_hv_time, now)
        dt = max(0.0, now - self._entry_clock)
        decay = math.exp(-dt / self.entry_tau)
        self._entry_num = self._entry_num * decay + max(0, entries)
        self._entry_den = self._entry_den * decay + max(1, calls)
        self._entry_clock = now
        if seconds > 0.0 and calls > 0:
            unit_cost = seconds / calls
            self._cost_count[arm] += 1
            alpha = 1.0 / min(self._cost_count[arm], 30)
            prev = self._cost_ema[arm]
            self._cost_ema[arm] = (
                unit_cost if prev <= 0.0 else (1.0 - alpha) * prev + alpha * unit_cost
            )

    def state(self, now: float) -> tuple[float, ...]:
        """Return the compact normalized state vector in ``[0, 1]^d``."""
        progress = _clip01(now / self.budget_seconds)
        stag_dt = max(0.0, now - self._last_hv_time)
        stagnation = _clip01(1.0 - math.exp(-stag_dt / self.stagnation_tau))
        entry_rate = _clip01(self._entry_num / self._entry_den) if self._entry_den > 0 else 0.0
        c0, c1 = self._cost_ema[0], self._cost_ema[1]
        if c0 > 0.0 and c1 > 0.0:
            ratio = c1 / max(c0, 1e-9)
            cost_ratio = _clip01(math.log1p(ratio) / math.log1p(self.cost_scale_cap))
        else:
            cost_ratio = 0.5
        gap_val = self.front_gap_probe() if self.front_gap_probe is not None else 0.5
        front_gap = _clip01(gap_val if math.isfinite(gap_val) else 0.5)
        if self.condition_on_share:
            share_val = self.share_probe() if self.share_probe is not None else 0.2
            return (progress, stagnation, entry_rate, cost_ratio, front_gap, _clip01(share_val))
        return (progress, stagnation, entry_rate, cost_ratio, front_gap)


class EpisodicKNNCore:
    """Cost-aware k-NN episodic retrieval (``mem_knn``) and its matched ``mem_shuffled`` control."""

    def __init__(self, config: ExperienceConfig) -> None:
        self.config = config
        self.buffers: tuple[deque[Case], deque[Case]] = (
            deque(maxlen=config.max_cases_per_arm),
            deque(maxlen=config.max_cases_per_arm),
        )
        self.total_cases = [0, 0]
        self.distance_sum = 0.0
        self.distance_count = 0

    def add(self, arm: int, case: Case) -> None:
        """Append one case to arm ``0`` or ``1``'s bounded ring buffer."""
        self.buffers[arm].append(case)
        self.total_cases[arm] += 1

    def _estimate_arm(
        self, arm: int, state: tuple[float, ...], now: float, rng: Random
    ) -> tuple[float, float, float]:
        """Return ``(weighted_rate, std_error, mean_dist)`` for ``arm`` at ``state``."""
        buf = list(self.buffers[arm])
        if not buf:
            return 0.0, 0.0, 0.0
        k = min(self.config.k_neighbors, len(buf))
        # Always compute all squared distances so mem_knn and mem_shuffled do identical work.
        dists = [(_sq_dist(state, c.state), idx) for idx, c in enumerate(buf)]
        if self.config.mode == "mem_knn":
            dists.sort(key=lambda pair: (pair[0], pair[1]))
            chosen = dists[:k]
        else:
            indices = rng.sample(range(len(buf)), k)
            chosen = [(dists[idx][0], idx) for idx in indices]
        two_sig2 = 2.0 * self.config.sigma * self.config.sigma
        tau = self.config.tau_seconds
        weights: list[float] = []
        gains: list[float] = []
        secs: list[float] = []
        rates: list[float] = []
        dist_acc = 0.0
        for d2, idx in chosen:
            case = buf[idx]
            dist_acc += math.sqrt(max(0.0, d2))
            fresh = math.exp(-max(0.0, now - case.timestamp) / tau)
            kern = math.exp(-d2 / two_sig2) if self.config.mode == "mem_knn" else 1.0
            w = max(1e-12, kern * fresh)
            weights.append(w)
            gains.append(case.gain)
            secs.append(case.seconds)
            rates.append(case.gain / max(case.seconds, 1e-9))
        w_sum = sum(weights)
        w2_sum = sum(w * w for w in weights)
        n_eff = (w_sum * w_sum) / max(w2_sum, _EPS)
        num = sum(w * g for w, g in zip(weights, gains, strict=True))
        den = sum(w * s for w, s in zip(weights, secs, strict=True))
        rate = num / max(den, 1e-9)
        var = sum(w * (r - rate) * (r - rate) for w, r in zip(weights, rates, strict=True)) / max(
            w_sum, _EPS
        )
        se = math.sqrt(max(0.0, var) / max(n_eff, 1.0))
        return rate, se, dist_acc / len(chosen)

    def predict(
        self, state: tuple[float, ...], now: float, rng: Random, scale: float
    ) -> tuple[float, float, float]:
        """Return ``(control_value, est_rate_1, est_rate_0)``."""
        r0, se0, d0 = self._estimate_arm(0, state, now, rng)
        r1, se1, d1 = self._estimate_arm(1, state, now, rng)
        self.distance_sum += 0.5 * (d0 + d1)
        self.distance_count += 1
        floor_scale = 0.10 * max(scale, r0, r1, 1e-12)
        denom = math.sqrt(se0 * se0 + se1 * se1 + floor_scale * floor_scale)
        z = (r1 - r0) / max(denom, 1e-15)
        prob = _norm_cdf(max(-8.0, min(8.0, z)))
        val = self.config.lo + (self.config.hi - self.config.lo) * prob
        return val, r1, r0


class ContextualTSCore:
    """Cost-aware discounted Bayesian linear Thompson Sampling over compact search contexts."""

    def __init__(self, config: ExperienceConfig, dim: int) -> None:
        self.config = config
        self.dim = dim + 1  # bias + state features
        lam = config.prior_lambda
        self._prec: list[list[list[float]]] = [
            [[lam if i == j else 0.0 for j in range(self.dim)] for i in range(self.dim)]
            for _ in range(2)
        ]
        self._rhs: list[list[float]] = [[0.0] * self.dim for _ in range(2)]
        self._stamp: list[float] = [0.0, 0.0]
        self._obs_weight: list[float] = [0.0, 0.0]
        self._resid_ss: list[float] = [0.0, 0.0]
        self.updates = [0, 0]

    def _decay(self, arm: int, now: float) -> None:
        dt = max(0.0, now - self._stamp[arm])
        if dt <= 0.0:
            return
        gamma = math.exp(-dt / self.config.tau_seconds)
        lam = self.config.prior_lambda
        prec = self._prec[arm]
        rhs = self._rhs[arm]
        for i in range(self.dim):
            rhs[i] *= gamma
            for j in range(self.dim):
                prec[i][j] *= gamma
            prec[i][i] += (1.0 - gamma) * lam
        self._obs_weight[arm] *= gamma
        self._resid_ss[arm] *= gamma
        self._stamp[arm] = now

    def update(
        self, arm: int, state: tuple[float, ...], seconds: float, y_scaled: float, now: float
    ) -> None:
        """Discount arm posterior to ``now`` and incorporate one time-weighted rate observation."""
        self._decay(arm, now)
        x = [1.0, *state]
        weight = min(5.0, max(0.05, seconds))
        # Estimate residual before updating for empirical observation variance
        lower = _cholesky(self._prec[arm])
        theta = _solve_cholesky(lower, self._rhs[arm])
        pred = sum(ti * xi for ti, xi in zip(theta, x, strict=True))
        err = y_scaled - pred
        prec = self._prec[arm]
        rhs = self._rhs[arm]
        for i in range(self.dim):
            xi = x[i]
            rhs[i] += weight * xi * y_scaled
            for j in range(self.dim):
                prec[i][j] += weight * xi * x[j]
        self._obs_weight[arm] += weight
        self._resid_ss[arm] += weight * err * err
        self.updates[arm] += 1

    def _arm_posterior(self, arm: int, x: list[float], now: float) -> tuple[float, float]:
        self._decay(arm, now)
        lower = _cholesky(self._prec[arm])
        theta = _solve_cholesky(lower, self._rhs[arm])
        mean = sum(ti * xi for ti, xi in zip(theta, x, strict=True))
        v = _solve_lower(lower, x)
        quad = sum(vi * vi for vi in v)
        obs_var = (self._resid_ss[arm] + 0.25) / (self._obs_weight[arm] + 1.0)
        sd = math.sqrt(max(1e-9, obs_var * quad))
        return mean, sd

    def predict(
        self, state: tuple[float, ...], now: float, rng: Random, scale: float
    ) -> tuple[float, float, float]:
        """Draw paired Thompson samples and map empirical arm-1 win fraction into ``[lo, hi]``."""
        x = [1.0, *state]
        m0, sd0 = self._arm_posterior(0, x, now)
        m1, sd1 = self._arm_posterior(1, x, now)
        wins = 0
        for _ in range(self.config.ts_samples):
            s0 = rng.gauss(m0, sd0)
            s1 = rng.gauss(m1, sd1)
            if s1 > s0:
                wins += 1
            elif s1 == s0 and rng.random() < 0.5:
                wins += 1
        prob = wins / self.config.ts_samples
        val = self.config.lo + (self.config.hi - self.config.lo) * prob
        return val, max(0.0, m1) * scale, max(0.0, m0) * scale


class OnlineExperiencePolicy:
    """Façade managing window buffering, warm-up, refresh throttling, and overhead telemetry.

    Arm ``0`` is the reference arm (``ordinary`` for GS4, ``evo`` for N7) and arm ``1`` is
    the controlled adaptive arm (``guided`` for GS4, ``ls`` for N7).
    """

    def __init__(
        self,
        config: ExperienceConfig,
        budget_seconds: float | None,
        *,
        front_gap_probe: Callable[[], float] | None = None,
        share_probe: Callable[[], float] | None = None,
        aggregate_arm0: bool = True,
    ) -> None:
        self.config = config
        self.aggregate_arm0 = aggregate_arm0
        self.tracker = SearchStateTracker(
            budget_seconds,
            stagnation_tau=config.stagnation_tau,
            cost_scale_cap=config.cost_scale_cap,
            front_gap_probe=front_gap_probe,
            share_probe=share_probe,
            condition_on_share=config.condition_on_share,
        )
        self._scale = _RunningRateScale()
        dim = 6 if config.condition_on_share else 5
        self._knn = EpisodicKNNCore(config) if config.mode in ("mem_knn", "mem_shuffled") else None
        self._ts = ContextualTSCore(config, dim) if config.mode == "ctx_ts" else None
        self._arm_seconds = [0.0, 0.0]
        self._arm_gain = [0.0, 0.0]
        self._win_seconds = 0.0
        self._win_gain = 0.0
        self._win_slots = 0
        self._win_state: tuple[float, ...] | None = None
        self._cached_value = config.warmup_value
        self._cached_rates = (0.0, 0.0)
        self._last_refresh = -math.inf
        self.queries = 0
        self.controller_seconds = 0.0

    def observe(
        self,
        arm: int,
        seconds: float,
        gain: float,
        entries: int,
        now: float,
        *,
        calls: int = 1,
    ) -> None:
        """Record one completed action/window observation for ``arm`` (``0`` or ``1``)."""
        tick = perf_counter()
        try:
            self.tracker.observe(arm, seconds, gain, entries, calls, now)
            self._arm_seconds[arm] += max(0.0, seconds)
            self._arm_gain[arm] += max(0.0, gain)
            if seconds <= 0.0:
                return
            if arm == 0 and self.aggregate_arm0:
                if self._win_state is None:
                    self._win_state = self.tracker.state(now)
                self._win_seconds += seconds
                self._win_gain += gain
                self._win_slots += max(1, calls)
                if (
                    self._win_seconds >= self.config.window_seconds
                    or self._win_slots >= self.config.window_slots
                ):
                    self._commit_case(0, self._win_state, self._win_seconds, self._win_gain, now)
                    self._win_seconds = 0.0
                    self._win_gain = 0.0
                    self._win_slots = 0
                    self._win_state = None
            else:
                self._commit_case(arm, self.tracker.state(now), seconds, gain, now)
        finally:
            self.controller_seconds += perf_counter() - tick

    def _commit_case(
        self, arm: int, state: tuple[float, ...], seconds: float, gain: float, now: float
    ) -> None:
        rate = gain / max(seconds, 1e-9)
        self._scale.observe(rate)
        if self._knn is not None:
            self._knn.add(arm, Case(state=state, seconds=seconds, gain=gain, timestamp=now))
        if self._ts is not None:
            y_scaled = min(10.0, rate / self._scale.current())
            self._ts.update(arm, state, seconds, y_scaled, now)

    def _flush_arm0_if_needed(self, now: float) -> None:
        if self._win_seconds > 0.0 and self._win_state is not None:
            self._commit_case(0, self._win_state, self._win_seconds, self._win_gain, now)
            self._win_seconds = 0.0
            self._win_gain = 0.0
            self._win_slots = 0
            self._win_state = None

    def value(self, now: float, rng: Random) -> tuple[float, float, float]:
        """Return ``(control_value, est_rate_1, est_rate_0)`` at elapsed run time ``now``."""
        if (
            self._arm_seconds[0] < self.config.warmup_seconds
            or self._arm_seconds[1] < self.config.warmup_seconds
        ):
            r0 = self._arm_gain[0] / self._arm_seconds[0] if self._arm_seconds[0] > 0 else 0.0
            r1 = self._arm_gain[1] / self._arm_seconds[1] if self._arm_seconds[1] > 0 else 0.0
            return self.config.warmup_value, r1, r0
        if now - self._last_refresh < self.config.refresh_seconds:
            return self._cached_value, self._cached_rates[0], self._cached_rates[1]
        tick = perf_counter()
        try:
            self._flush_arm0_if_needed(now)
            state = self.tracker.state(now)
            scale = self._scale.current()
            if self._knn is not None:
                val, r1, r0 = self._knn.predict(state, now, rng, scale)
            else:
                assert self._ts is not None
                val, r1, r0 = self._ts.predict(state, now, rng, scale)
            self._cached_value = min(self.config.hi, max(self.config.lo, val))
            self._cached_rates = (r1, r0)
            self._last_refresh = now
            self.queries += 1
            return self._cached_value, r1, r0
        finally:
            self.controller_seconds += perf_counter() - tick

    def summary(self) -> dict[str, Any]:
        """JSON-ready telemetry for mechanism analysis and overhead auditing."""
        out: dict[str, Any] = dict(
            config=asdict(self.config),
            queries=self.queries,
            controller_seconds=self.controller_seconds,
            arm_seconds=list(self._arm_seconds),
            arm_gain=list(self._arm_gain),
            rate_scale=self._scale.current(),
            final_value=self._cached_value,
        )
        if self._knn is not None:
            out["knn"] = dict(
                buffered=[len(self._knn.buffers[0]), len(self._knn.buffers[1])],
                total_cases=list(self._knn.total_cases),
                mean_neighbor_distance=(
                    self._knn.distance_sum / self._knn.distance_count
                    if self._knn.distance_count
                    else None
                ),
            )
        if self._ts is not None:
            out["ctx_ts"] = dict(updates=list(self._ts.updates))
        return out


N7V2_MODES = ("n7v2_mem", "n7v2_shuf")
ORDINARY, GUIDED, LOCAL_SEARCH = range(3)


@dataclass(frozen=True, slots=True)
class JointWindow:
    """A closed calendar window. Zero seconds identifies a missing arm outcome."""

    state_start: tuple[float, ...]
    timestamp: float
    seconds: tuple[float, float, float]
    gains: tuple[float, float, float]
    entries: tuple[int, int, int]
    calls: tuple[int, int, int]
    guided_failures: int
    frame_reset: bool
    degenerate: bool

    def guided_fraction(self) -> float | None:
        """Return the fraction of evolution exposure spent on guided attempts."""
        ordinary, guided, _ = self.seconds
        return guided / (ordinary + guided) if ordinary + guided else None


class N7WindowLedger:
    """Disjoint active intervals, 3 s calendar settlements and a lagged N7 decision.

    Calendar timestamps are on the inclusive run clock. Time outside an active
    interval is common overhead. Recency strata contain four consecutive epochs.
    The contrast uses exposure-weighted Kish support and the existing 5 s
    warmup scale for continuous shrinkage. Neither frame flags nor the guided
    mix enter the state. Only tracker features available before a window enter it.
    """

    window_seconds = 3.0
    max_windows = 512
    tau_seconds = 120.0
    k_neighbors = 16
    sigma = 0.35
    prior = 0.20
    lo, hi = 0.05, 0.50

    def __init__(
        self,
        mode: str,
        rng: Random,
        budget: float | None,
        now: float,
        elapsed: float,
        front_gap_probe: Callable[[], float] | None = None,
    ) -> None:
        if mode not in ("equimarginal", *N7V2_MODES):
            raise ValueError("Unsupported N7 v2 mode")
        tick = perf_counter()
        self.mode, self.rng = mode, rng
        self.start = now
        self.elapsed_start = elapsed
        self.boundary = now + self.window_seconds
        self.tracker = SearchStateTracker(budget, front_gap_probe=front_gap_probe)
        self.state_start = self.tracker.state(elapsed)
        self.windows: deque[JointWindow] = deque(maxlen=self.max_windows)
        self.active: int | None = None
        self.active_since = now
        self.stopped: float | None = None
        self.seconds = [0.0] * 3
        self.previous_seconds = (0.0, 0.0, 0.0)
        self.total_gain = [0.0] * 3
        self.gains = [0.0] * 3
        self.calls = [0] * 3
        self.entries = [0] * 3
        self.failures = 0
        self.reset = self.degenerate = False
        self.discount_time = [0.0] * 3
        self.time_stamp = [now] * 3
        self.discount_gain = [0.0] * 3
        self.gain_stamp = [now] * 3
        self.action = self.prior
        self.allowance = 0.0
        self.closed = self.resets = self.queries = self.zero = self.at_prior = 0
        self.changed = self.neighbors = 0
        self.distance = self.lag = self.effective = 0.0
        self.controller_seconds = perf_counter() - tick

    def begin(self, source: int, now: float) -> None:
        """Open one actual operator invocation after advancing any elapsed epochs."""
        if self.stopped is not None:
            return
        tick = perf_counter()
        if self.active is not None:
            raise RuntimeError("Overlapping search intervals")
        if now >= self.boundary:
            self._advance(now)
        self.active, self.active_since = source, now
        self.calls[source] += 1
        self.controller_seconds += perf_counter() - tick

    def end(self, now: float, *, failed: bool = False) -> None:
        """Close the active interval, including unsuccessful guided work exactly once."""
        if self.stopped is not None:
            return
        tick = perf_counter()
        source = self.active
        if source is None:
            raise RuntimeError("No active search interval")
        if now >= self.boundary:
            self._advance(now)
        duration = now - self.active_since
        self.seconds[source] += duration
        if self.mode == "equimarginal":
            self.discount_time[source] = self._discounted_time(source, now)
            self.time_stamp[source] = now
        self.active = None
        self.failures += int(failed and source == GUIDED)
        self.controller_seconds += perf_counter() - tick

    def _discounted_time(self, source: int, now: float) -> float:
        value = self.discount_time[source] * math.exp(
            -(now - self.time_stamp[source]) / self.tau_seconds
        )
        if source == self.active:
            value -= self.tau_seconds * math.expm1(-(now - self.active_since) / self.tau_seconds)
        return value

    def _exposure(self, now: float) -> tuple[float, float, float]:
        s = self.seconds.copy()
        if self.active is not None:
            s[self.active] += now - self.active_since
        return s[0], s[1], s[2]

    def insertion(self, now: float, gain: float, reset: bool, degenerate: bool) -> None:
        """Attribute one archive event at its timestamp in the frozen HV frame."""
        if self.stopped is not None or self.active is None:
            return
        tick = perf_counter()
        if now >= self.boundary:
            self._advance(now)
        source = self.active
        self.total_gain[source] += gain
        self.gains[source] += gain
        self.entries[source] += 1
        self.reset |= reset
        self.degenerate |= degenerate
        if self.mode == "equimarginal":
            self.discount_gain[source] *= math.exp(
                -(now - self.gain_stamp[source]) / self.tau_seconds
            )
            self.discount_gain[source] += gain
            self.gain_stamp[source] = now
        self.controller_seconds += perf_counter() - tick

    def _window(self, now: float) -> JointWindow:
        seconds = self._exposure(now)
        a, b, c = (x - y for x, y in zip(seconds, self.previous_seconds, strict=True))
        g, e, k = self.gains, self.entries, self.calls
        return JointWindow(
            self.state_start,
            self.elapsed_start + (now - self.start),
            (a, b, c),
            (g[0], g[1], g[2]),
            (e[0], e[1], e[2]),
            (k[0], k[1], k[2]),
            self.failures,
            self.reset,
            self.degenerate,
        )

    def _advance(self, now: float) -> None:
        while self.boundary <= now:
            close = self.boundary
            self.allowance += self.window_seconds * self.action
            w = self._window(close)
            if any(w.seconds):
                self.windows.append(w)
                self.closed += 1
                self.resets += int(w.frame_reset)
                for arm, indices in enumerate(((ORDINARY, GUIDED), (LOCAL_SEARCH,))):
                    sec = sum(w.seconds[i] for i in indices)
                    if sec > 0:
                        self.tracker.observe(
                            arm,
                            sec,
                            sum(w.gains[i] for i in indices),
                            sum(w.entries[i] for i in indices),
                            sum(w.calls[i] for i in indices),
                            w.timestamp,
                        )
            self.previous_seconds = self._exposure(close)
            self.gains = [0.0] * 3
            self.calls = [0] * 3
            self.entries = [0] * 3
            self.failures = 0
            self.reset = self.degenerate = False
            self.state_start = self.tracker.state(w.timestamp)
            if self.mode in N7V2_MODES and self.windows:
                self.action = self._predict(w.timestamp)
            self.boundary += self.window_seconds

    def _predict(self, now: float) -> float:
        windows = list(self.windows)
        indices = list(range(len(windows)))
        # Rotate by a random nonzero offset within each occupied time stratum.
        # Only the state/outcome correspondence changes. Outcomes carry their
        # original timestamps, paired gains, exposures and missingness.
        start = 0
        while start < len(windows):
            stratum = int((windows[start].timestamp - self.elapsed_start) / 12.0)
            stop = start + 1
            while (
                stop < len(windows)
                and int((windows[stop].timestamp - self.elapsed_start) / 12.0) == stratum
            ):
                stop += 1
            if stop - start > 1:
                shift = self.rng.randrange(1, stop - start)
                if self.mode == "n7v2_shuf":
                    indices[start:stop] = (
                        indices[start + shift : stop] + indices[start : start + shift]
                    )
            start = stop
        nearest = sorted(
            (math.dist(self.state_start, row.state_start), i) for i, row in enumerate(windows)
        )[: self.k_neighbors]
        gain = [0.0, 0.0]
        exposure = [0.0, 0.0]
        squares = [0.0, 0.0]
        for distance, i in nearest:
            j = indices[i]
            row = windows[j]
            lag = now - row.timestamp
            weight = math.exp(-(distance**2) / (2 * self.sigma**2) - lag / self.tau_seconds)
            self.changed += int(j != i)
            self.distance += distance
            self.lag += lag
            for arm, (seconds, reward) in enumerate(
                (
                    (row.seconds[0] + row.seconds[1], row.gains[0] + row.gains[1]),
                    (row.seconds[2], row.gains[2]),
                )
            ):
                if seconds > 0:
                    weighted = weight * seconds
                    exposure[arm] += weighted
                    squares[arm] += weighted**2
                    gain[arm] += weight * reward
        self.neighbors += len(nearest)
        rates = [g / t if t else 0.0 for g, t in zip(gain, exposure, strict=True)]
        support = min(t * t / ss if ss else 0.0 for t, ss in zip(exposure, squares, strict=True))
        self.effective += support
        self.queries += 1
        self.zero += int(not any(rates))
        contrast = (rates[1] - rates[0]) / sum(rates) if any(rates) else 0.0
        t = min(exposure)
        contrast *= support / (support + 1.0) * t / (t + 5.0)
        action = self.prior + contrast * (
            (self.hi - self.prior) if contrast >= 0 else (self.prior - self.lo)
        )
        self.at_prior += int(action == self.prior)
        return action

    def settle(self, now: float) -> None:
        """Close all complete windows without flushing a partial window on a query."""
        tick = perf_counter()
        if self.stopped is None and now >= self.boundary:
            self._advance(now)
        self.controller_seconds += perf_counter() - tick

    def formula_rates(self, now: float) -> tuple[list[float], list[float]]:
        """Return discounted seconds and gain for ordinary, guided and LS at the same instant."""
        now = self.stopped if self.stopped is not None else now
        return (
            [self._discounted_time(i, now) for i in range(3)],
            [
                v * math.exp(-(now - t) / self.tau_seconds)
                for v, t in zip(self.discount_gain, self.gain_stamp, strict=True)
            ],
        )

    def stop(self, now: float) -> None:
        """Seal the nonterminal observation horizon and retain its partial window separately."""
        if self.stopped is None:
            if self.active is not None:
                self.end(now)
            self.settle(now)
            self.stopped = now

    def summary(self) -> dict[str, Any]:
        """Return run totals, individually auditable joint windows and the residual."""
        k, q = max(1, self.neighbors), max(1, self.queries)
        last = self.windows[-1] if self.windows else None
        return dict(
            window_seconds=self.window_seconds,
            max_windows=self.max_windows,
            tau_seconds=self.tau_seconds,
            sigma=self.sigma,
            k_neighbors=self.k_neighbors,
            prior=self.prior,
            bounds=[self.lo, self.hi],
            recency_stratum_seconds=12.0,
            support_seconds=5.0,
            closed_windows=self.closed,
            frame_reset_windows=self.resets,
            queries=self.queries,
            controller_seconds=self.controller_seconds,
            final_value=self.action,
            shuf_changed_neighbors_frac=self.changed / k,
            mean_neighbor_distance=self.distance / k,
            mean_time_lag=self.lag / k,
            mean_n_eff=self.effective / q,
            zero_rate_frac=self.zero / q,
            exact_u0_frac=self.at_prior / q,
            seconds=list(self.seconds),
            gains=list(self.total_gain),
            common_seconds=(self.stopped - self.start - sum(self.seconds))
            if self.stopped is not None
            else None,
            windows=[asdict(w) for w in self.windows],
            last_guided_evo_fraction=last.guided_fraction() if last else None,
            last_guided_attempts=last.calls[GUIDED] if last else 0,
            last_guided_failures=last.guided_failures if last else 0,
            partial=asdict(self._window(self.stopped)) if self.stopped is not None else None,
        )


__all__ = [
    "EXPERIENCE_MODES",
    "Case",
    "ContextualTSCore",
    "EpisodicKNNCore",
    "ExperienceConfig",
    "OnlineExperiencePolicy",
    "SearchStateTracker",
]
