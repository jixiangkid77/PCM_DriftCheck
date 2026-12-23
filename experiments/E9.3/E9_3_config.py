"""Configuration of E9.3: at which nominal rate a check should run when a group is judged by its
alarms in a window."""

from __future__ import annotations

from dataclasses import dataclass

# statistics: r, the residual; u = r - a P, P the residual of a constant input read at the same age,
# a = sum_i x_i / R; uh, as u with P read at half the age (at t0: at t0)
# rules: (name, statistic, kind); kinds as in E14.1
RULES = (
    ("const_r", "r", "const"),
    ("band_r", "r", "band"),
    ("const_u", "u", "const"),
    ("band_u", "u", "band"),
    ("cusum_u", "u", "cusum"),
    ("comb_u", "u", "comb"),
    ("comb_uh", "uh", "comb"),
)
RATES = (3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4)      # nominal alarm rate per inference and group
READOUTS = ("direct", "ratio")
FAULTS = ("checksum_column_open", "checksum_device_stuck", "data_line_open", "data_column_open")


@dataclass(frozen=True)
class E93Config:
    seed_base: int = 20261241
    variant: str = "hermes1"         # E11's main variant; arrays built by E9's builder
    m: int = 16
    c: int = 1
    n_cal: int = 500                 # E9's branch 31, arrays 0 ... 499
    n_eval: int = 1000
    branch_eval: int = 45            # used by no earlier run (smoke runs: 46)
    branch_smoke: int = 46
    cusum_k: float = 0.35
    h_grid: tuple = (0.25, 4000.0, 64)
    h_fine: int = 33
    windows: tuple = (100, 1000)
    alpha_window: float = 0.01
    n_boot: int = 2000
    level: float = 0.95
    workers: int = 2
    chunk: int = 25                  # arrays per job
