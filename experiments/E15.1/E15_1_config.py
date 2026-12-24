"""Configuration of E15.1: the spread of the statistic measured per group instead of for the whole
array, on arrays and images that neither E15 nor the trials used."""

from __future__ import annotations

from dataclasses import dataclass

# rules: (name, offset of E15, spread); all decide on the running sum and the sum of squares of a window
#   spread   array   root mean square of the statistic over the test inferences and all groups (E15's "meas")
#            group   the same for each group alone
#            shrunk  the root of the average of the two mean squares
OFFSETS = ("none", "p1", "p4", "rows")
SPREADS = ("array", "group", "shrunk")
RULES = tuple((f"{o}_{s}", o, s) for o in OFFSETS for s in SPREADS)
MAIN = "p1_shrunk"
READS = ("array", "group", "shrunk")
RULES = tuple((f"{o}_{s}", o, s) for o in OFFSETS for s in SPREADS)
MAIN = "p1_shrunk"
# conditions of the arrays, those of E16 with the same names
CONDITIONS = (("base", {}), ("unconverged", {"unconverged": 0.005}), ("shared", {"shared": 0.2}))
READS = ("state", "white")
# sets of arrays: (name, network, tiles, images, draws)
#   dev    the arrays, images and seeds of E15's set dev: limits
#   fresh  tiles that neither E14 nor E15 used, where a layer has any, else E15's; images not used before
SETS = (("dev", "hwa", "e14", "e14", 4), ("fresh", "hwa", "unused", "new", 8))


@dataclass(frozen=True)
class E151Config:
    seed_base: int = 20261252
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    first_image: int = 4000          # position in E14's permutation of the test images
    n_images: int = 500              # for learning and test, and again for evaluation
    t_primary: float = 1e4
    n_boot: int = 2000
    level: float = 0.95
    alpha_window: float = 0.01
    workers: int = 2
