"""Configuration of E12.10: time and verifications until a fault is found when the width stays at the one of t0, and with test reads at a quarter of
their share, in both networks."""

from __future__ import annotations

from dataclasses import dataclass

E127_RUN = "results/E12.7/20261225_1731"                 # names the runs of E17, E17.2, E12.3, E12.4 and E12.6 as well
E176_RUN = "results/E17.6/20261225_1704"
E129_RUN = "results/E12.9/20261229_0220"
E18_RUN = "results/E18/20261228_0318"
E186_RUN = "results/E18.6/20261230_0035"                 # limits and tolerances of the transformer
# policies: width of the band (centre at the last probe read, two window sums, limits at a quarter of the share) and whether both limits take the factor,
# or for the test reads the share of the healthy groups that a read of the probe reports
#   quarter          width of the variance law, as in E12.9 and E18.6
#   fixed_quarter    width of t0, the same limits
#   fixed_equal      width of t0, both limits times one factor per part and age: as many healthy windows reported as by quarter
#   tests            one test read every 16 inferences, limit of E12.6
#   tests_quarter    the same with a quarter of the share
POLICIES = {"quarter": ("law", False), "fixed_quarter": ("t0", False), "fixed_equal": ("t0", True), "tests": ("reads", 1.0), "tests_quarter": ("reads", 0.25)}
MAIN = "quarter"
AGAINST = ("fixed_equal", "fixed_quarter", "tests_quarter", "tests")
COSTLY = {"resnet": ("adc_7_0", "adc_6_1"), "vit": ("adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1")}      # as in E12.9 and E18.6
BURST_FAULTS = ("flip_7", "flip_6")                      # one bit of a data converter inverted
BURSTS = (1, 5, 10, 20, 50, 100, 200)                    # inferences that an error lasts


@dataclass(frozen=True)
class E1210Config:
    seed_base: int = 20261540            # phase of the test reads in the transformer 5; all other draws are those of E12.9 and E18.6
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    chips_resnet: int = 16               # chips 0 to 7 of E17 and 8 to 15 of E17.2
    chips_vit: int = 8
    dev_chips: int = 8                   # transformer, limit of a probe column
    dev_states: int = 4                  # read states per development array and age for it
    n_verify: int = 8
    horizon: tuple = (100, 1000, 7000)
    quantiles: tuple = (0.5, 0.9)
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
