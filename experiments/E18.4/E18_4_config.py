"""Configuration of E18.4: how often the band has to be renewed in the transformer, as E17.10 in the ResNet-18."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
E18_RUN = "results/E18/20261228_0318"                    # development arrays, and the chips 0 to 7 with a renewal at half the age
# age in use over the age of the last renewal, just before the next one is due; 0: the only renewal is that of t0
INTERVALS = (2, 4, 10, 100, 0)
WIDTHS = ("law", "median", "t0")                         # as in E17.10
SHARES = {"full": 0.005, "quarter": 0.00125}             # share of the healthy windows of t0 above each of the two limits


@dataclass(frozen=True)
class E184Config:
    seed_base: int = 20261400            # replicates 11; devices, read states, positions, sites and draws of the law are those of E18
    t: tuple = (1e2, 1e4, 1e6)           # ages in use
    chips: int = 8                       # 672 arrays
    alpha_window: float = 0.01
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
