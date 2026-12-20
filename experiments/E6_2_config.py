"""E6.2 parameters: the bit-true false-alarm backtest of E6 at ensemble scale.

The slice, the bit widths, the band representation (PWL segments, fraction
bits) and the gate are those of E6 (E6Config); the arrays are the E3.1
ensembles (E31Config). This module holds what E6.2 adds: ensemble sizes and the
bootstrap of the intervals.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E62Config"]


@dataclass(frozen=True)
class E62Config:
    n_cal: int = 500          # E3.1 calibration arrays: theta0, full scale, theta0_code, PWL coefficients
    n_eval: int = 500         # the first 500 E3.1 evaluation arrays of the slice
    branch_bootstrap: int = 62
    n_boot: int = 2000
    ci_level: float = 0.95
