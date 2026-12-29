"""Configuration of E17.15: how many test inferences the widths need, faults that are present at a renewal or since t0, and the check of the test inferences."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"                    # development arrays
E172_RUN = "results/E17.2/20261225_1413"                 # ResNet-18, chips 8 to 15
E176_RUN = "results/E17.6/20261225_1704"                 # chips 16 to 23
E179_RUN = "results/E17.9/20261229_0121"                 # faults present before the renewal, chips 8 to 23
E18_RUN = "results/E18/20261228_0318"                    # transformer, chips 0 to 7
NUMBERS = (256, 128, 64, 32, 16, 8)                      # test inferences at t0 and at every renewal; 256 is that of the experiments before
WIDTHS = ("law", "median")
WHEN = ("after", "before", "since_t0")                   # the fault appears after the last renewal, was there at the last renewal but not at t0, or is there since t0
SHARES = {"full": 0.005, "quarter": 0.00125}


@dataclass(frozen=True)
class E1715Config:
    seed_base: int = 20261450            # replicates 11; arrays, inputs and read states are those of E17.2, E17.6 and E18
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    alpha_window: float = 0.01
    alpha_check: float = 0.001           # healthy groups of t0 that fail the check of the test inferences
    n_few: int = 32                      # number of the claims
    t_primary: float = 1e4
    claim: float = 0.9
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
