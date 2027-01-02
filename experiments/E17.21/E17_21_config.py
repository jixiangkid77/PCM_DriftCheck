"""Configuration of E17.21: the rate of healthy windows that the band reports in the first and the last matrix of both networks, on 500 or more arrays of each."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"                    # development arrays of the first stage of the ResNet-18
E1412_RUN = "results/E14.12/20261230_2304"               # development arrays of the other matrices, inputs of the classifiers at t0 and 10^4 t0
# matrix of E14.12 (number), sets of inputs, arrays per tile and set
SIZES = ((0, 64, 8), (1, 8, 16), (2, 8, 6), (3, 8, 32))
FIRST_SET = 1000                                         # number of the first set of inputs of the first layer in the seeds


@dataclass(frozen=True)
class E1721Config:
    seed_base: int = 20261521            # devices 1, renewals 2; replicates 11 (limits), 12 (sets of inputs and arrays)
    t: tuple = (1.0, 1e4, 1e6)           # ages in use; the renewal is at half the age
    kept: float = 0.01
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
