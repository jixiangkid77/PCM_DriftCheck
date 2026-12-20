"""E5.2 parameters: a time-aware sign reference for the sign-cell encoding.

The flip ensembles, the dense time grid, kappa and FPR0 are those of E5
(E5Config, E1Config); this module holds only what E5.2 adds.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E52Config"]


@dataclass(frozen=True)
class E52Config:
    # sign rules compared on the same flip ensembles
    rules: tuple = ("pcm_ref", "fixed_th_raw", "fixed_th_norm", "time_aware")
    # time-aware threshold: geometric mean of the two nominal sign levels, each drifted with the mean
    # drift exponent of the model at that level
    n_eps: int = 4001             # quadrature nodes over the programming spread (closed-form flip model); the
                                  # flip probability of a low cell jumps where its threshold crosses the clip of nu
    family_alpha: float = 0.01    # R2: Bonferroni gate |z| <= Phi^-1(1 - family_alpha / (2 n)), n points
    eps_sd_span: float = 6.0
    n_tc_grid: int = 61           # log-spaced model grid for t_c (as E5)
