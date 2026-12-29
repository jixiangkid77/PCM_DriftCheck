"""Configuration of E17.14: the band between two renewals, in both networks."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
E172_RUN = "results/E17.2/20261225_1413"                 # ResNet-18, chips 8 to 15
E176_RUN = "results/E17.6/20261225_1704"                 # chips 16 to 23
E18_RUN = "results/E18/20261228_0318"                    # transformer
# age of a renewal; the next one comes at twice this age. The first four are those of E17.2, E17.6 and E18, in the order of their read states
RENEWALS = (1.0, 5e1, 5e3, 5e5, 5.0, 5e2, 5e4)
POSITIONS = (1.0, 1.5, 2.0)                              # age in use over that of the last renewal: just after it, in the middle, just before the next one
WEIGHTS = (0.25, 0.5, 0.25)                              # mean over an interval, trapezoid in time
# width in use over the one measured at t0
#   law       variance law at the age in use, as in the experiments before
#   law_held  variance law for the end of the interval, set at the renewal and held until the next one
#   median    median of the groups of the tile at the renewal, held until the next one
WIDTHS = ("law_held", "law", "median")
MAIN = "law_held"
SHARES = {"full": 0.005, "quarter": 0.00125}             # share of the healthy windows of t0 above each of the two limits
LATE = (5e3, 5e4, 5e5)                                   # renewals of the claims


@dataclass(frozen=True)
class E1714Config:
    seed_base: int = 20261420            # replicates 11; devices, positions, sites and draws of the law are those of E17.2, E17.6 and E18
    first_chip: int = 8
    chips_resnet: int = 9                # 549 arrays
    chips_vit: int = 6                   # 504 arrays
    alpha_window: float = 0.01
    level_kept: float = 0.01
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
