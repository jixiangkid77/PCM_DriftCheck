"""Configuration of E17.1: the window of the decision, 100 against 1000 inferences, with the check of E17."""

from __future__ import annotations

from dataclasses import dataclass

RULES = ("none_const", "p1_shrunk", "dig_p1_shrunk")         # rules of E17, arm timed
MAIN = "p1_shrunk"
SHORT, LONG = 100, 1000
# decisions on 1000 consecutive inferences of a group, each set to the same share of healthy groups reported:
#   short   one or more of its ten windows of 100
#   long    its one window of 1000, limits on the largest running sum and on the sum of squares as for 100
#   both    either, each at half the share
DECISIONS = ("short", "long", "both")
E17_RUN = "results/E17/20261224_2358"


@dataclass(frozen=True)
class E171Config:
    seed_base: int = 20261265
    t: tuple = (1.0, 1e2, 1e4)
    alpha: float = 0.01              # share of the healthy groups reported within 1000 inferences
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
