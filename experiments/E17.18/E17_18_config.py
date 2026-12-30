"""Configuration of E17.18: the check of the test inferences when a converter that serves many columns fails, with three sizes to compare the error of a column with."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"                    # development arrays
E172_RUN = "results/E17.2/20261225_1413"                 # ResNet-18, chips 8 to 15
E176_RUN = "results/E17.6/20261225_1704"                 # chips 16 to 23
E178_RUN = "results/E17.8/20261227_1406"                 # mean squares with a shared converter, chips 8 to 15
E179_RUN = "results/E17.9/20261229_0121"                 # read by the functions of E17.15
E1713_RUN = "results/E17.13/20261229_2102"               # windows with a shared converter, chips 8 to 23
E1715_RUN = "results/E17.15/20261230_0054"               # levels with the median of the tile
E18_RUN = "results/E18/20261228_0318"                    # transformer, chips 0 to 7
NUMBERS = (256, 32)                                      # test inferences
# size that the error of a column is divided by, one number for the data columns of the tile and one for its checksum columns
#   tile   median of the errors of the same renewal (E17.15)
#   first  median of the errors at t0, times the growth that the variance law gives for the tile
#   law    the error that the variance law gives for the tile: nothing measured
FORMS = ("tile", "first", "law")
WHEN = ("before", "since_t0")                            # the fault is there at the last renewal but not at t0, or since t0
WIDTHS = ("law", "median")
SHARE = 0.00125                                          # share of the healthy windows of t0 above each of the two limits of the band (quarter)


@dataclass(frozen=True)
class E1718Config:
    seed_base: int = 20261518            # replicates 11; arrays, inputs, read states and sites are those of E17.2, E17.6 and E18
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    alpha_check: float = 0.001           # healthy groups of t0 that fail the check
    n_few: int = 32                      # number of the claims
    t_primary: float = 1e4
    found: float = 0.9
    failed: float = 0.05
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
