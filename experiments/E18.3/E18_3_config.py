"""Configuration of E18.3: inputs with both signs applied in two steps, and the check of either step or of both."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
E18_RUN = "results/E18/20261228_0318"                    # stored values and input codes of the transformer: development chips for the limits, chips 0 to 7
# one    the inputs with their signs in one step
# two    first the positive parts, then the magnitudes of the negative parts, on the same devices in the same read state, with one converter range
# residuals that are judged: signed (one), positive and negative (two), difference (two: positive minus negative after the conversion)
RESIDUALS = ("signed", "positive", "negative", "difference")
# rules: (name, residuals of which one has to exceed its limits); the share above the limits at t0 is divided among them
RULES = (("one", ("signed",)), ("first", ("positive",)), ("second", ("negative",)), ("difference", ("difference",)), ("either", ("positive", "negative")), ("three", ("positive", "negative", "difference")))
WIDTHS = ("law", "constant")                             # constant: centre at zero and the width of t0
SHARES = {"full": 0.005, "quarter": 0.00125}             # share of the healthy windows of t0 above each of the two limits
MAIN = "either"


@dataclass(frozen=True)
class E183Config:
    seed_base: int = 20261395            # devices 1, reads 3 (development arrays 11 and 13), law 5, replicates 11
    model: str = "hermes1"
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    chips: int = 8
    corr: float = 0.65
    law_draws: int = 16
    alpha_window: float = 0.01
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
