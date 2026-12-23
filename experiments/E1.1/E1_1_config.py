"""E1.1 parameters: phase A of E1 on 500 arrays.

Physics, encodings, grids, inputs per array (1000 inferences) and the seed
policy are those of E1Config, unchanged; array k uses the E1 seeds of index k,
so arrays 0-19 are the arrays of E1. This module holds only what E1.1 adds.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E11Config"]


@dataclass(frozen=True)
class E11Config:
    n_arrays: int = 500

    # array bootstrap for the intervals of the rate, the mean and the spread;
    # the rate interval recalibrates theta on every replicate
    n_boot: int = 2000
    branch_bootstrap: int = 11
    hist_lo: float = 0.25
    hist_hi: float = 4.0
    hist_bins: int = 2048
    ci_level: float = 0.95
