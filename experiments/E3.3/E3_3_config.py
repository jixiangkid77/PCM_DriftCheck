"""Configuration of E3.3: an error of the clock that gives the age of the array."""

from __future__ import annotations

from dataclasses import dataclass

# assumed age / true age; an assumed age below t0 counts as t0
FACTORS = (0.1, 0.25, 0.5, 0.8, 1.0, 1.25, 2.0, 4.0, 10.0)
# rules of E9.3 (statistic, kind): band on the residual; band, and band with CUSUM, on the residual
# corrected by a probe of the same age
RULES = (("band_r", "r", "band"), ("band_u", "u", "band"), ("comb_u", "u", "comb"))
READOUTS = ("direct", "ratio")


@dataclass(frozen=True)
class E33Config:
    seed_base: int = 20261245
    variant: str = "hermes1"
    m: int = 16
    c: int = 1
    n_cal: int = 500                 # E9's branch 31, arrays 0 ... 499
    n_eval: int = 1000
    branch_eval: int = 47            # used by no earlier run (smoke runs: 46)
    branch_smoke: int = 46
    rate: float = 0.01
    fpr_budget_ucb: float = 0.015
    cusum_k: float = 0.35
    h_grid: tuple = (0.25, 4000.0, 64)
    h_fine: int = 33
    n_boot: int = 2000
    level: float = 0.95
    workers: int = 2
    chunk: int = 25
