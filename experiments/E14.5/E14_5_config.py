"""Configuration of E14.5: what a renewal takes on when a fault grows slowly or the temperature has changed, and
references that a renewal does not move."""

from __future__ import annotations

from dataclasses import dataclass

# faults that grow from renewal to renewal, at E17's sites:
#   data_line    one polarity of a data column loses its current, in full at p = 1 (E14.2's open line)
#   data_column  both polarities (a dead column)
#   word_line    the amplitude of one input (an open word line)
#   offset       offset of a data converter, 16 steps at p = 1
KINDS = ("data_line", "data_column", "word_line", "offset")
SPANS = (1, 4, 12)                   # renewals from none to the full size
FULL_OFFSET = 16.0
# comparisons of a renewal, one value per array:
#   last_*   with the renewal before (E14.2): probe residual, spread, a column's and a row's probe output
#   first_*  the same with the renewal of t0
#   weights  largest rms error of a column in the test inferences against its recomputation from the stored weights,
#            over its value at the renewal of t0
#   zero     largest code at the zero input, in steps
FOUR = ("probe", "spread", "column", "row")
STATS = tuple(f"last_{c}" for c in FOUR) + tuple(f"first_{c}" for c in FOUR) + ("weights", "zero")
SETS = {"last": tuple(f"last_{c}" for c in FOUR) + ("zero",), "first": tuple(f"first_{c}" for c in FOUR) + ("zero",),
        "weights": ("weights", "zero"), "first+weights": tuple(f"first_{c}" for c in FOUR) + ("weights", "zero")}
TEMPERATURES = (-20.0, -10.0, 10.0, 20.0)      # K, renewal at this step against the renewal before at the old temperature
E17_RUN = "results/E17/20261224_2358"


@dataclass(frozen=True)
class E145Config:
    seed_base: int = 20261264
    renewals: int = 14               # at ages 2^0 to 2^13 t0
    steps_at: tuple = (7, 13)        # renewals (age 128 and 8192 t0) repeated after a temperature step
    chips: int = 8                   # the chips of E17's evaluation
    dev_draws: int = 64              # arrays per development tile for the limits, inputs of E17's development chips in turn
    alpha: float = 0.01              # share of the healthy arrays above the limits of a set at one renewal
    zero_steps: float = 4.0
    persistent: float = 0.1          # share of an interval's windows from which a group counts as reported in use
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
