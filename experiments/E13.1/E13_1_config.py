"""Configuration of E13.1: the probe-corrected rules under device deviations shared by a row, a column
or the array, when the shared part is not known."""

from __future__ import annotations

from dataclasses import dataclass

STRUCTURES = ("row", "column", "array")       # E13's structures and quantities
QUANTITIES = ("nu", "prog")
READOUTS = ("direct", "ratio")
# rules: (name, statistic, kind, scale over the age)
#   statistics: r, the residual; u = r - a P, P the residual of the constant input of the same age, a = mean x
#   kinds: band; comb (band at half the rate and CUSUM), as in E14.1
#   scale: law, E11's rho(t), which knows nothing of shared deviations; measured, the root mean square of u
#          over the groups of the array on n_test inputs at that age, over that at t0
RULES = (
    ("band_r", "r", "band", "law"),
    ("band_u", "u", "band", "law"),
    ("comb_u", "u", "comb", "law"),
    ("band_um", "u", "band", "measured"),
    ("comb_um", "u", "comb", "measured"),
)
FAULTS = ("data_line_open", "checksum_column_open")


@dataclass(frozen=True)
class E131Config:
    seed_base: int = 20261243
    variant: str = "hermes1"
    m: int = 16
    c: int = 1
    f_grid: tuple = (0.1, 0.2, 0.3, 0.5)
    n_eval: int = 500                # E13's evaluation arrays (E9's branch 41 with E13's shared draws)
    n_cal_inf: int = 2000            # inferences of an array at t0 that set its limits
    n_test: int = 256                # test inputs per age for the measured scale
    fpr0: float = 0.01
    fpr_budget_ucb: float = 0.015
    cusum_k: float = 0.35
    h_grid: tuple = (0.25, 400.0, 64)
    h_fine: int = 33
    window: int = 100
    alpha_window: float = 0.01
    r0_e13_run: str = "20261220_1907"
    n_boot: int = 2000
    level: float = 0.95
    workers: int = 2
