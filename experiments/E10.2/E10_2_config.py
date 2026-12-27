"""E10.2 parameters: the detection bound for every linear code with a given number of check values."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E102Config", "CODES", "KINDS"]

# codes with one check value per 16 weights: (name, direction of the sums, columns per group, check columns per group, coefficients)
CODES = (
    ("sum_16", "column", 16, 1, "one"),            # the checksum of the design: the mean of 16 columns
    ("subset_8", "column", 16, 1, "first_8"),      # only the first 8, 4, 2 columns or the first column of a group enter
    ("subset_4", "column", 16, 1, "first_4"),
    ("subset_2", "column", 16, 1, "first_2"),
    ("subset_1", "column", 16, 1, "first_1"),
    ("linear_16", "column", 16, 1, "linear"),      # weights 1, 2, ..., 16
    ("two_32", "column", 32, 2, "one_and_linear"), # a sum and a sum with the weights 1, 2, ..., 32 over the same 32 columns
    ("sign_128", "column", 128, 8, "walsh"),       # eight sums with signs over all columns
    ("random_128", "column", 128, 8, "normal"),    # eight sums with random coefficients over all columns
    ("row_16", "row", 16, 1, "one"),               # eight check rows, each the mean of 16 rows
    ("both_32", "both", 32, 1, "one"),             # four check columns over 32 columns and four check rows over 32 rows
)

# check values: stored in device pairs at one or three times the scale of the design, or kept without error
KINDS = (("devices", 1.0), ("devices", 3.0), ("exact", 1.0))


@dataclass(frozen=True)
class E102Config:
    seed_base: int = 20261340
    n_arrays: int = 50                     # the first arrays of E10
    alpha: float = 0.01
    target: float = 0.90
    redundancy: tuple = (1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)       # check values per stored weight
    offsets: tuple = (0.25, 0.5, 1.0)      # deviation of one device over the conductance range
    code_offset: float = 1.0
    sampled_codes: tuple = ("sum_16", "subset_4", "linear_16", "two_32", "sign_128")
    sampled_kind: tuple = ("devices", 3.0)
    n_sampled: int = 4000                  # draws of every device of array 0
    n_random_codes: int = 200              # codes with random size and coefficients for R1
    n_gain: int = 1200                     # values of the gain for the hull of the bound
    n_weight: int = 400                    # values of |w| for the means over the weights
