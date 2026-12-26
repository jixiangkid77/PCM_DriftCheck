"""Configuration of E12.8: how long and with how many verifications a fault is found, as medians, for a constant tolerance,
the band and test reads."""

from __future__ import annotations

from dataclasses import dataclass

E127_RUN = "results/E12.7/20261225_1731"                 # names the runs of E17, E17.2, E12.3, E12.4 and E12.6 as well
# policies; the last three are those of E12.7
#   constant         centre at zero, width of t0, two window sums, limits of E17, which are set at t0
#   sums             centre at the last probe read, width of the variance law, two window sums, limits of E17
#   constant_equal   as constant, both limits times one factor per stage and age: 1 % of the healthy windows of E17.2
#   sums_equal       as sums, the same
#   band             as sums, with the limit on one inference
#   half             as band, every limit at half its share
#   tests            one test read every 16 inferences
POLICIES = ("constant", "sums", "constant_equal", "sums_equal", "band", "half", "tests")
MAIN = "sums"
COSTLY = ("adc_7_0", "adc_6_1")                          # 86 of the 93 faults that cost more than one point (E14.7)


@dataclass(frozen=True)
class E128Config:
    seed_base: int = 20261330            # replicates 11; arrays, read states and onsets are those of E12.7
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    alpha_equal: float = 0.01            # share of the healthy windows with the limits of the policies _equal
    horizon: tuple = (100, 1000, 7000)   # inferences after the onset; every fault is followed for at least the last
    quantiles: tuple = (0.5, 0.9)
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
