"""Configuration of E17.6: eight more chips for the rules of E17.2, and limits set at half the share of windows."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
E172_RUN = "results/E17.2/20261225_1413"
FIRST_CHIP, CHIPS = 16, 8                                # E17 has the chips 0 to 7, E17.2 the chips 8 to 15
# share of the healthy windows of t0 above each of the two limits: E17's, about 1 % together, and half of it
SHARES = {"full": 0.005, "half": 0.0025}
SETS = ("new", "all")                                    # chips 16 to 23; chips 8 to 23


@dataclass(frozen=True)
class E176Config:
    seed_base: int = 20261297                            # replicates 11
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
