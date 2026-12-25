"""Configuration of E6.8: stuck-at faults of every register bit of the checker of E6.7 judged by several kinds of windows in
one array per stage, and a self-test whose windows follow one another as in use."""

from __future__ import annotations

from dataclasses import dataclass

# windows of 100 inferences after one another, the reports of every window and group compared with those of the sound checker
WINDOWS = ("none", "none", "adc_6_1", "adc_5_1", "flip_7", "none")     # in every group: no fault, bit 6 or 5 of a converter at 1, bit 7
#                                                                        inverted in one inference of the window
# self-tests: E6.7's eight windows, (share of the limit that must stay silent, share that must be reported)
SHARES = ((0.85, 1.15), (0.95, 1.05))
E17_RUN = "results/E17/20261224_2358"


@dataclass(frozen=True)
class E68Config:
    seed: int = 20261272
    t: tuple = (1.0, 1e2, 1e4)       # ages for the self-test on sound checkers
    chips: int = 4
    fault_t: float = 1e4             # register faults: the first tile of every stage on the first chip
    workers: int = 2
