"""Configuration of E18: the check in a second network, a small vision transformer on CIFAR-100. Rule, window, shares and law are those of the ResNet-18
(E17, E17.2, E17.7, E16.5); only the limits are set anew, on development arrays of this network at t0, as they were there."""

from __future__ import annotations

from dataclasses import dataclass

NETWORK = "vit_hwa"
# matrices of a block and their rows x columns; the limits are set per kind of matrix, as per stage in the ResNet-18
KINDS = ("qkv", "proj", "fc1", "fc2")
SHARES = {"full": 0.005, "half": 0.0025, "quarter": 0.00125}          # share of the healthy windows of t0 above each of the two limits
# rules: (name, centre, width in use over the width of t0)
RULES = (("law", "probe", "law"), ("median", "probe", "median"), ("measured", "probe", "measured"), ("law_zero", "zero", "law"), ("constant", "zero", "constant"), ("law_projected", "projected", "law"))
LIMITS17 = "results/E17/20261224_2358/limits.csv"        # limits of the ResNet-18 per stage, for the comparison in transfer.csv


@dataclass(frozen=True)
class E18Config:
    seed_base: int = 20261360            # permutation 0; tiles 1, 2; positions 4, 7; law 5; devices 8; chips 9; replicates 11
    model: str = "hermes1"
    t: tuple = (1.0, 1e2, 1e4, 1e6)      # ages in use; the renewal is at half the age
    n_store: int = 128                   # images for the ranges of the output converters and the design inputs; stored images, run through the chip at a renewal
    n_use: int = 500                     # images in use
    tiles_per_matrix: int = 2
    only: tuple = ()                     # blocks of a short run; empty: all twelve
    dev_chips: int = 8
    chips: int = 8
    corr: float = 0.65                   # read noise of the test inferences and of the probe (E17, arm timed)
    law_draws: int = 16
    batch: int = 50
    alpha_window: float = 0.01
    level_kept: float = 0.01
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
