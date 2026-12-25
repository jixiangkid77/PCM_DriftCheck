"""E10.1 parameters: what one probe read before the fault adds to the detection bound of E10."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E10_1Config"]


@dataclass(frozen=True)
class E10_1Config:
    seed_base: int = 20261276           # probe inputs: SeedSequence([seed_base, array])
    n_arrays: int = 50                  # the first arrays of E10
    age_ratio: tuple = (0.5, 0.9)       # age of the probe over the age at the decision
    rho: tuple = ("0", "F", "1")        # read draws of the probe and of the decision, as E10
    alpha: float = 0.01
    target: float = 0.90
