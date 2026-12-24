"""Configuration of E14.2: every fault class on the trained network with the rule of E15.1, in use, at
the next renewal and at the programming, and what the classes cost in accuracy."""

from __future__ import annotations

from dataclasses import dataclass

# faults; j1, j2 data columns of the group, i1, i2 rows, all drawn per array
FAULTS = (
    # one column
    "data_line_open", "data_line_half", "data_pair_open", "data_dead", "data_short", "data_device_stuck", "data_group8_stuck",
    "adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1", "adc_5_0", "adc_5_1", "adc_4_0", "adc_4_1",
    "offset_1", "offset_2", "offset_4", "offset_8", "gain_5", "gain_20",
    # checksum column of the group (its converter has 10 bits, 9 the sign)
    "checksum_line_open", "checksum_pair_open", "checksum_device_stuck", "ckadc_9_1", "ckadc_8_1", "ckadc_7_1", "ckadc_6_1",
    # rows
    "word_line_open", "word_line_break", "dac_7_1", "dac_7_0",
    # two faults in the group
    "two_lines_open", "line_and_adc_5_1",
)
RULES = ("none_shrunk", "p1_shrunk", "rows_shrunk")      # E15.1's rules
MAIN = "p1_shrunk"
# comparison of a renewal with the one before (per array, the largest over the groups or columns)
#   probe    change of the probe residual over the spread of the earlier renewal
#   spread   ratio of the mean squares of the statistic in the test inferences
#   column   change of a data column's probe output, after one common factor, over the mean output
#   row      projection of the changes of the probe outputs on the target weights of a row, the largest
#            over the rows, over the spread of the changes
RENEWAL = ("probe", "spread", "column", "row")
# network runs with one fault in every tile; device and column faults of E14 and E14.1 are not repeated
NET_FAULTS = ("none", "data_line_half", "data_dead", "data_short", "offset_2", "offset_8", "gain_20", "word_line_open", "dac_7_1", "dac_7_0")
LIMITS = "results/E15.1/20261224_1428/limits.csv"


@dataclass(frozen=True)
class E142Config:
    seed_base: int = 20261253
    t: tuple = (1.0, 1e2, 1e4)       # ages in use; the renewal before is at half the age
    draws: int = 4
    zero_steps: int = 4              # a code of more than this many steps at the zero input is reported
    alpha_renewal: float = 0.01      # arrays reported per renewal without a fault, over the four comparisons
    alpha_window: float = 0.01
    persistent: float = 0.1          # a group is persistently reported in use when this share of its windows is
    t_primary: float = 1e4
    net_seeds: tuple = (0, 1, 2)
    net_images: int = 1000
    n_boot: int = 2000
    level: float = 0.95
    workers: int = 2
