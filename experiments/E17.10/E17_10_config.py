"""Configuration of E17.10: how often the band has to be renewed."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
E172_RUN = "results/E17.2/20261225_1413"                 # chips 8 to 15, renewal at half the age
E176_RUN = "results/E17.6/20261225_1704"                 # chips 16 to 23
# age in use over the age of the last renewal, just before the next one is due; 0: the only renewal is that of t0
INTERVALS = (2, 4, 10, 100, 0)
# width in use over the one measured at t0: variance law at the age in use, median of the groups of the tile at the last renewal, width of t0
WIDTHS = ("law", "median", "t0")
SHARES = {"full": 0.005, "quarter": 0.00125}             # share of the healthy windows of t0 above each of the two limits
MAIN = "law"


@dataclass(frozen=True)
class E1710Config:
    seed_base: int = 20261365            # replicates 11; devices, read states, positions, sites and draws of the law are those of E17.2
    t: tuple = (1e2, 1e4, 1e6)           # ages in use
    first_chip: int = 8
    chips: int = 9                       # 549 arrays
    alpha_window: float = 0.01
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
