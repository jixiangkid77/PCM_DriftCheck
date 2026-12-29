"""Configuration of E17.13: groups, tiles and images without a fault, and all fault classes, with limits at a quarter of the share."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"                    # development arrays, limits
E172_RUN = "results/E17.2/20261225_1413"                 # ResNet-18, chips 8 to 15
E176_RUN = "results/E17.6/20261225_1704"                 # chips 16 to 23
E179_RUN = "results/E17.9/20261229_0121"                 # 34 faults after the last renewal or before it, chips 8 to 23; references of the shared converter
E18_RUN = "results/E18/20261228_0318"                    # transformer, chips 0 to 7
SHARES = {"full": 0.005, "half": 0.0025, "quarter": 0.00125}               # share of the healthy windows of t0 above each of the two limits
# width in use: (name, centre). law: the variance law; median: median over the groups of the tile of the measured growth; measured: the group's own
# spread at the last renewal; t0: the width of t0 is kept; constant: the same without a centre
WIDTHS = (("law", "probe"), ("median", "probe"), ("measured", "probe"), ("t0", "probe"), ("constant", "zero"))
WIDTHS_FAULTS, WIDTHS_SHARED = ("law", "median", "measured", "constant"), ("law", "median", "capped")
WHEN = ("after", "before")                               # the fault appears after the last renewal, or was there before it
VERIFY = 8                                               # inferences of a group that are computed again after a report


@dataclass(frozen=True)
class E1713Config:
    seed_base: int = 20261313            # replicates 11
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    t_faults: tuple = (1e2, 1e4, 1e6)
    level_kept: float = 0.01
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
