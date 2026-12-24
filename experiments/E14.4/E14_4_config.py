"""Configuration of E14.4: E14.3's question, detection of the faults whose accuracy loss is known, with the check of
E17 in the running network."""

from __future__ import annotations

from dataclasses import dataclass

# losses: E14.1 measured the accuracy with one fault at one site per tile of E14, for the data line open and eight
# stuck converter bits: 630 cases
FAULTS = ("data_line_open",) + tuple(f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1))
RULES = ("none_const", "p1_shrunk", "dig_p1_shrunk")         # rules of E17, arm timed
LIMITS = ("pool", "stage")
MAIN = "p1_shrunk"
WEIGHTS = ("loss", "harmful", "equal")                       # loss in images; cases above harm; all cases
E17_RUN = "results/E17/20261224_2358"
SITES = "results/E14.1/20261224_0223/sites.csv"


@dataclass(frozen=True)
class E144Config:
    seed_base: int = 20261262
    t: tuple = (1.0, 1e2, 1e4)
    chips: int = 8                   # the chips of E17's evaluation, with its stored images and its images in use
    harm: float = 0.01
    site_images: int = 500           # images on which E14.1 measured a loss
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
