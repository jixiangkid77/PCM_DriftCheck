"""Configuration of E12.7: the comparisons of E12.4 and E12.6 for the band, whose width follows the variance law."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
E172_RUN = "results/E17.2/20261225_1413"
E123_RUN = "results/E12.3/20261225_0145"
E124_RUN = "results/E12.4/20261225_0541"
E126_RUN = "results/E12.6/20261225_0833"
# policies on the inputs of E17
#   measured   E12.6's online_set: width measured at the last renewal, limits of E17 (two window sums and one inference)
#   band       the same limits, width of t0 times the factor of the variance law
#   half       as band, with every limit at half of E17's share of the healthy windows of t0
#   tests      E12.6's spread_48: one test read every 16 inferences
POLICIES = ("measured", "band", "half", "tests")
# policies on whole images without a fault: E12.4's online_p1 (measured width, two window sums) and the two above
WATCHED = ("online_p1", "band", "half")
FAULTS = ("data_line_open", "data_line_half", "data_dead", "data_short", "data_group8_stuck", "adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1",
          "adc_5_0", "adc_5_1", "adc_4_0", "adc_4_1", "offset_8", "checksum_line_open", "checksum_device_stuck")      # E12.6's
BURST_FAULTS = ("flip_7", "flip_6", "flip_5", "adc_7_1", "adc_6_1", "data_line_open")
BURSTS = (1, 5, 10, 20, 50, 100, 200)
CLAIMS = (("found", "data_line_open", 1000, "band", "measured"), ("found", "adc_6_1", 100, "band", "tests"), ("burst", "flip_7", 10, "band", "tests"), ("burst", "flip_7", 1, "half", "band"))


@dataclass(frozen=True)
class E127Config:
    seed_base: int = 20261299            # replicates 11; arrays, read states, onsets, errors and phases are those of E12.4 and E12.6
    t: tuple = (1.0, 1e2, 1e4, 1e6)      # with faults
    t_images: tuple = (1.0, 1e2, 1e4)    # whole images without a fault
    chips: int = 8
    fault_chips: int = 4
    n_verify: int = 8
    delay: int = 1000
    horizon: tuple = (100, 1000)
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
