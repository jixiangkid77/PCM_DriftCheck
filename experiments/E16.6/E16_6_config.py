"""Configuration of E16.6: drift that leaves the fitted power law after the first day, in both networks, with the limits and the width of the fitted devices."""

from __future__ import annotations

from dataclasses import dataclass

E16_5_RUN = "results/E16.5/20261227_1700"                # names the runs of E17, E17.2 and E17.8; its arrays and its condition base
E18_7_RUN = "results/E18.7/20261230_2141"                # its condition base
E17_RUN = "results/E17/20261224_2358"                    # plan of the arrays
E18_RUN = "results/E18/20261228_0318"
DAY = 432.0                                              # first day in units of t0 = 200 s
# exponent of every device after the first day: its own one times the factor, or (new) one drawn again from the fitted distribution of its target
T_ = {"noise_corr": (0.65, 0.0)}                         # read states of a renewal as in E16.1
CONDITIONS = (("base", {**T_}), ("stops", {"late": 0.0, **T_}), ("faster", {"late": 1.5, **T_}), ("new", {"late": "new", **T_}))
SHARES = {"full": 0.005, "quarter": 0.00125}             # share of the healthy windows of t0 above each of the two limits
WIDTHS = ("law", "median", "constant")                   # law of the fitted devices at the age; median of the array; constant: centre at zero, width of t0
# largest over the ages of the share of healthy windows reported over the network, minus 1 %, width median, limits quarter
CLAIMS = tuple((net, c) for net in ("resnet", "vit") for c in ("stops", "faster", "new"))


@dataclass(frozen=True)
class E166Config:
    seed_base: int = 20261522            # new exponents 1, replicates 11; the rest are the seeds of E16.5 and E18
    t: tuple = (1.0, 1e2, 1e4, 1e6)      # ages in use; the renewal is at half the age
    resnet_chips: tuple = (4, 5, 6, 7, 8, 9, 10, 11, 12)         # E16.5, 549 arrays
    vit_chips: int = 8                   # E18.7, 672 arrays
    level_kept: float = 0.01
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
