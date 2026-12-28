"""Configuration of E17.12: how many data columns one checksum column serves, in the running network."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
E172_RUN = "results/E17.2/20261225_1413"                 # input codes of the chips 8 to 15
E176_RUN = "results/E17.6/20261225_1704"                 # input codes of the chips 16 to 23
SIZES = (8, 16, 32)                                      # data columns per checksum column
WIDTHS = ("law", "median")
SHARES = {"full": 0.005, "quarter": 0.00125}             # share of the healthy windows of t0 above each of the two limits
MAIN, REFERENCE = "law", 16


@dataclass(frozen=True)
class E1712Config:
    seed_base: int = 20261375            # devices 1, reads 2, sites 3, law 5, replicates 11
    t: tuple = (1.0, 1e2, 1e4, 1e6)      # ages in use; the renewal is at half the age
    dev_chips: int = 8                   # for the limits, inputs of E17's development chips
    first_chip: int = 8
    chips: int = 9                       # 549 arrays per size
    corr: float = 0.65
    law_draws: int = 16
    alpha_window: float = 0.01
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
