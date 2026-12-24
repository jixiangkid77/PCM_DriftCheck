"""Configuration of E14.6: one read of every row at a renewal, compared with the stored weights."""

from __future__ import annotations

from dataclasses import dataclass

from E14_2_config import FAULTS as FAULTS142

# E14.2's faults and further bits of the input register of a row
FAULTS = FAULTS142 + ("dac_6_1", "dac_6_0", "dac_5_1", "dac_5_0", "dac_4_1", "dac_4_0")
# outputs of the array for one row at full input and all others at zero, minus the stored weights, both after the drift
# compensation of the renewal; one value per array:
#   row      largest deviation of a row's gain (its outputs regressed on its weights) from the median row's, over its
#            standard error
#   cell     largest single difference over the rms difference of the data columns
#   column   largest rms difference of a column, those of the checksum included, over the same
#   zero     largest projection of the mean output of ZERO_READS reads of the zero input on a row of the weights, in steps
#   weights  E14.5's comparison: largest rms error of a column in the 256 test inferences over its value at t0
STATS = ("row", "cell", "column", "zero", "weights")
SETS = {"rows": ("row", "cell", "column", "zero"), "weights": ("weights",), "rows+weights": STATS}
ZERO_READS = 16
SE_FLOOR = 1e-3                    # of a row's gain
ARMS = (("ideal", 0.0), ("noise_1", 1.0))      # rms noise of every conversion in steps of the data converters
CLAIMS = ("word_line_open", "dac_7_0", "data_device_stuck", "data_line_open")      # rows minus weights
E17_RUN = "results/E17/20261224_2358"


@dataclass(frozen=True)
class E146Config:
    seed_base: int = 20261269
    t: tuple = (1.0, 1e2, 1e4)       # ages of the renewals, t0 the first one
    chips: int = 8                   # the chips of E17's evaluation
    dev_draws: int = 64              # arrays per development tile for the limits
    alpha: float = 0.01              # share of the healthy arrays above the limits at one renewal, for rows and for weights
    zero_limit: float = 2.5          # five times the projection of converter offsets of half a step
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
