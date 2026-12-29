"""Configuration of E18.6: time and verifications until a fault is found, and errors that end, in the second network."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
E18_RUN = "results/E18/20261228_0318"
# policies: centre, width in use, limits, how many of the three limits, factor
#   constant         centre at zero, width of t0, limits at 0.5 % of the healthy windows of t0 above each of the two window sums
#   law              centre at the last probe read, width of the variance law, the same limits
#   quarter          as law, both limits at 0.125 %
#   median_quarter   the same with the median growth of the groups of the tile
#   band_quarter     as quarter, with the limit on one inference, also at a quarter of its share
#   constant_equal, law_equal    one factor per kind of matrix on the limits, so that 1 % of the healthy windows of this age are reported
POLICIES = {"constant": ("zero", "t0", "full", 2, False), "law": ("probe", "law", "full", 2, False), "quarter": ("probe", "law", "quarter", 2, False), "median_quarter": ("probe", "median", "quarter", 2, False),
            "band_quarter": ("probe", "law", "quarter", 3, False), "constant_equal": ("zero", "t0", "full", 2, True), "law_equal": ("probe", "law", "full", 2, True)}
MAIN = "quarter"
SHARES = {"full": (0.005, 0.005, 0.001), "quarter": (0.00125, 0.00125, 0.00025)}      # healthy windows of t0 above the limits of the running sum, of the sum of squares, and with one inference above the third
FAULTS = ("data_line_open", "adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1", "adc_5_0", "adc_5_1", "adc_4_0", "adc_4_1", "checksum_line_open", "checksum_device_stuck")
COSTLY = ("adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1")
BURST_FAULTS = ("flip_7", "flip_6")                      # one bit of a data converter inverted
BURSTS = (1, 5, 10, 20, 50, 100, 200)                    # inferences that an error lasts


@dataclass(frozen=True)
class E186Config:
    seed_base: int = 20261440            # replicates 11, onsets 4, starts of the errors that end 5; arrays, inputs and read states are those of E18
    chips: int = 8
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    n_verify: int = 8                    # inferences recomputed after a report
    alpha_verify: float = 0.001          # healthy groups of t0 that fail a verification
    alpha_equal: float = 0.01
    horizon: tuple = (100, 1000, 7000)
    quantiles: tuple = (0.5, 0.9)
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
