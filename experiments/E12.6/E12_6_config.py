"""Configuration of E12.6: E12.5's comparison with a second rule for the checksum column, test reads spread over their
interval, limits set for the noise and the age at hand, noise in the conversions, and the age 10^6 t0."""

from __future__ import annotations

from dataclasses import dataclass

# policies; three of them as in E12.5, with E17's and E12.4's limits: online_p1, online_1, tests_48. Then, with limits set anew
# on development arrays with the noise at hand,
#   online_set, rows_set, dig_set   window sums and the limit on |z| of one inference, as in E17, for the offsets p1, rows (one
#               coefficient per row, the best rule with a checksum column in E17) and dig_p1 (checksum formed in digital)
#   spread_T    the three reads of tests_T one at a time, one every T / 3 inferences in turn: probe, reference 85, reference
#               -86; limit of a probe column per age, so that about 1 % of the healthy groups are reported per 100 inferences,
#               as by the rules
POLICIES = ("online_p1", "online_1", "online_set", "rows_set", "dig_set", "tests_48", "spread_48", "spread_96")
RULES = ("p1_shrunk", "rows_shrunk", "dig_p1_shrunk")
NOISE = (0.0, 0.5, 1.0)              # rms of every conversion in steps of the data converters, new in each
FAULTS = ("data_line_open", "data_line_half", "data_dead", "data_short", "data_group8_stuck", "adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1",
          "adc_5_0", "adc_5_1", "adc_4_0", "adc_4_1", "offset_8", "checksum_line_open", "checksum_device_stuck")      # E12.5's
BURST_FAULTS = ("flip_7", "flip_6", "flip_5", "adc_7_1", "adc_6_1", "data_line_open")
BURSTS = (1, 5, 10, 20, 50, 100, 200)
E17_RUN = "results/E17/20261224_2358"
E123_RUN = "results/E12.3/20261225_0145"
E124_RUN = "results/E12.4/20261225_0541"
E125_RUN = "results/E12.5/20261225_0742"


@dataclass(frozen=True)
class E126Config:
    seed_base: int = 20261271
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    chips: int = 8                   # E17's chips for the healthy groups
    fault_chips: int = 4
    dev_states: int = 4              # read states per development array and age for the limits of the tests
    alpha_window: float = 0.01       # healthy groups reported per 100 inferences by the tests
    n_verify: int = 8
    delay: int = 1000
    horizon: tuple = (100, 1000)
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
