"""Configuration of E12.5: test reads at several intervals against the checksum, for faults that stay and for errors that
last from one inference on."""

from __future__ import annotations

from dataclasses import dataclass

# policies
#   online_p1, dig_p1    E17's rules p1_shrunk and dig_p1_shrunk, window sums, limits per stage; a report is checked on the next
#                        n_verify inferences
#   online_1, dig_1      the same with E17's limit on |z| of one inference; an inference past it is itself recomputed
#   tests_T              E12.4's three reads (probe input, two converter references) every T inferences, checked as a window.
#                        T = 48: 3 / 48 = 1 / 16, as many conversions as the checksum column of a group of 16
RULES = ("p1_shrunk", "dig_p1_shrunk")
INTERVALS = (12, 24, 48, 100, 200, 500)
POLICIES = ("online_p1", "online_1", "dig_p1", "dig_1") + tuple(f"tests_{t}" for t in INTERVALS)
FAULTS = ("data_line_open", "data_line_half", "data_dead", "data_short", "data_group8_stuck", "adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1",
          "adc_5_0", "adc_5_1", "adc_4_0", "adc_4_1", "offset_8", "checksum_line_open", "checksum_device_stuck")      # E12.3's
# errors that end: flip_b inverts bit b of the converter of a data column
BURST_FAULTS = ("flip_7", "flip_6", "flip_5", "adc_7_1", "adc_6_1", "data_line_open")
BURSTS = (1, 5, 10, 20, 50, 100, 200)
E17_RUN = "results/E17/20261224_2358"
E123_RUN = "results/E12.3/20261225_0145"
E124_RUN = "results/E12.4/20261225_0541"


@dataclass(frozen=True)
class E125Config:
    seed_base: int = 20261270
    t: tuple = (1.0, 1e2, 1e4)
    chips: int = 8                   # E17's chips for the healthy groups
    fault_chips: int = 4
    n_verify: int = 8
    horizon: tuple = (100, 1000)
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
