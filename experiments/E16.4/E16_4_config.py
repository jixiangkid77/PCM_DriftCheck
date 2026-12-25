"""Configuration of E16.4: the part of the read noise that is new in every input."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
E172_RUN = "results/E17.2/20261225_1413"
# (name, conditions of E16.2: correlation of the read states with the probe's at the renewal and in use, share of the variance of
# the read noise that is new in every input)
CONDITIONS = (("state", {"noise_corr": (0.65, 0.0)}), ("half", {"noise_corr": (0.65, 0.0), "noise_white": 0.5}), ("all", {"noise_corr": (0.65, 0.0), "noise_white": 1.0}))
WIDTHS = ("law", "measured")
MAIN = "law"


@dataclass(frozen=True)
class E164Config:
    seed_base: int = 20261298            # noise of the inputs 1, replicates 11; arrays, inputs, read states and sites are E17's
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    chips: int = 8                       # E17's chips
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
