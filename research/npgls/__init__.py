"""Phase 2 equal-wall-clock end-to-end orchestration for MOEAD-B-DIFF x N-PGLS."""

from .phase2_e2e import (
    DEFAULT_LP_DUAL_GAIN,
    PHASE2_ARMS,
    extract_window_duals_from_pulse,
    load_frozen_weights,
    run_phase2_arm,
    verify_front_exact,
)

__all__ = [
    "DEFAULT_LP_DUAL_GAIN",
    "PHASE2_ARMS",
    "extract_window_duals_from_pulse",
    "load_frozen_weights",
    "run_phase2_arm",
    "verify_front_exact",
]
