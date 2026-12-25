"""Configuration of E17.7: the width of the band from the median over the groups of a tile in place of the variance law."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
E172_RUN = "results/E17.2/20261225_1413"                 # chips 8 to 15
E173_RUN = "results/E17.3/20261225_1442"                 # the same arrays, 34 faults, the fault before or after the last renewal
E176_RUN = "results/E17.6/20261225_1704"                 # chips 16 to 23
E161_RUN = "results/E16.1/20261225_0206"                 # changed arrays, converters, temperatures and images, chips 0 to 3
E162_RUN = "results/E16.2/20261225_0711"
E163_RUN = "results/E16.3/20261225_1625"                 # mean squares of the test inferences in those cases
# width in use over the width of t0: the variance law, the median of the measured ratios of the groups of the tile, the group's own
WIDTHS = ("law", "median", "measured")
MAIN = "median"
WHEN = ("after", "before")
# conditions named in the claims
CLAIMS = (("E16.1", "hermes2"), ("E16.1", "cold_20_renewed"), ("E16.1", "shared"))


@dataclass(frozen=True)
class E177Config:
    seed_base: int = 20261299            # replicates 11 (chips 8 to 23), 12 (changed conditions)
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    t_primary: float = 1e4
    alpha_window: float = 0.01
    often: float = 0.1                   # a group that is reported in more than this share of its windows
    n_boot: int = 1000
    level: float = 0.95
