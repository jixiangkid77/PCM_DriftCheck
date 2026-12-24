"""Configuration of E14.3: detection of the single faults whose accuracy loss E14.1 measured, with the
rule of E15.1, and the load of its reports per image."""

from __future__ import annotations

from dataclasses import dataclass

# rules: (name, offset of E15.1, spread, when the spread is measured); limits of E15.1
RULES = (("none_const", "none", "array", "t0"), ("none_shrunk", "none", "shrunk", "renewal"), ("p1_shrunk", "p1", "shrunk", "renewal"),
         ("rows_shrunk", "rows", "shrunk", "renewal"))
MAIN = "p1_shrunk"
LIMITS = "results/E15.1/20261224_1428/limits.csv"
SITES = "results/E14.1/20261224_0223/sites.csv"      # block, layer, fault, loss (t0, 500 images, one fault in the network)
# weights of the 630 cases: their loss where positive; cases that cost more than `harm` equally; every case equally
WEIGHTS = ("loss", "harmful", "equal")


@dataclass(frozen=True)
class E143Config:
    seed_base: int = 20261256
    t: tuple = (1.0, 1e2, 1e4)
    draws: int = 8
    harm: float = 0.01               # loss of accuracy above which a case counts as harmful
    site_images: int = 500           # of E14.1's losses
    alpha_window: float = 0.01
    n_verify: int = 8                # inferences recomputed after a report (E12.2), 2048 products each
    t_primary: float = 1e4
    n_boot: int = 2000
    level: float = 0.95
    workers: int = 2
