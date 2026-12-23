"""E2.1 parameters: the residual variance law against the 500-array record of E1.1.

The physics is read from the E1.1 run's config.json, as E2 reads it from E1.
This module holds only what E2.1 adds.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E21Config"]


@dataclass(frozen=True)
class E21Config:
    # the model covers encodings a and b (as E2)
    encodings: tuple = ("a", "b")
    # E2's agreement tolerances, kept as flags for continuity
    tol_sigma_rel: float = 0.10
    tol_mu_rel: float = 0.15
    mu_floor: float = 0.05
    tol_fpr_abs: float = 0.08
    # interval of the rate at the fixed theta of E1.1 (resampling arrays)
    n_boot: int = 2000
    seed_base: int = 20260821
    branch_bootstrap: int = 12
    ci_level: float = 0.95
