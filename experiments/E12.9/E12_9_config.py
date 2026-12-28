"""Configuration of E12.9: E12.7 and E12.8 on 976 arrays, with the limits at a quarter of the share as well."""

from __future__ import annotations

from dataclasses import dataclass

E127_RUN = "results/E12.7/20261225_1731"                 # names the runs of E17, E17.2, E12.3, E12.4 and E12.6 as well
E128_RUN = "results/E12.8/20261227_0122"
E176_RUN = "results/E17.6/20261225_1704"
# policies: those of E12.8, then
#   quarter          centre at the last probe read, width of the variance law, two window sums, limits at a quarter of the share
#   median_quarter   the same with the width from the median of the groups of the tile
#   band_quarter     as quarter, with the limit on one inference, also at a quarter
POLICIES = ("constant", "sums", "constant_equal", "sums_equal", "band", "half", "tests", "quarter", "median_quarter", "band_quarter")
MAIN = "sums"
BURST_FAULTS = ("flip_7", "flip_6")                      # one bit of a data converter inverted
BURSTS = (1, 5, 10, 20, 50, 100, 200)                    # inferences that an error lasts


@dataclass(frozen=True)
class E129Config:
    seed_base: int = 20261352            # replicates 11; arrays, read states, onsets, errors and phases are those of E12.7 and E12.8
    chips: int = 16                      # chips 0 to 7 of E17 and 8 to 15 of E17.2
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    t_images: tuple = (1.0, 1e2, 1e4)    # whole images without a fault
    image_chips: int = 9                 # chips 0 to 8
    alpha_equal: float = 0.01
    horizon: tuple = (100, 1000, 7000)
    quantiles: tuple = (0.5, 0.9)
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
