"""Configuration of E17.4: exact equality, a constant tolerance and online estimates of the width against the band, on the
arrays of E17.2."""

from __future__ import annotations

from dataclasses import dataclass

E17_2_RUN = "results/E17.2/20261225_1413"
# windowed rules: (name, centre as in E17.2, width)
#   t0, law     as in E17.2
#   group, tile exponentially weighted mean of the squares of the windows before, one per group or one factor per tile;
#               the number is the time constant in inferences
RULES = (("constant", "none", "t0"), ("band", "p1", "law"), ("online_zero", "none", ("group", 1024)), ("online_group", "p1", ("group", 1024)),
         ("online_group_64", "p1", ("group", 64)), ("online_tile", "p1", ("tile", 1024)))
MAIN = "band"
# windows after the fault appears: the first 500 inferences, and from 4000 to 8000 inferences on
PHASES = {"first": (0, 5), "late": (40, 80)}


@dataclass(frozen=True)
class E174Config:
    seed_base: int = 20261285            # replicates 11; arrays, inputs, read states and sites are those of E17.2
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    alpha_window: float = 0.01
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
