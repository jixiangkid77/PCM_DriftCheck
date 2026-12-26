"""Configuration of E14.8: the faults of E14.7 once more, with the loss of every fault on at least 1000 images, on 2000 if the
band mostly misses it, and with the check on the same devices as the loss."""

from __future__ import annotations

from dataclasses import dataclass

E147_RUN = "results/E14.7/20261226_1658"                 # faults, sites, images in use, first and second look; runs of E17 to E17.3
RULES = (("constant", "none", "t0"), ("law", "p1", "law"), ("median", "p1", "median"))      # rules of E14.7
MAIN = "law"
LIMITS = ("t0", "matched")
SPANS = (1, 10)                                          # one window of 100 inferences; the ten windows of a run of 1000
# arrays with the check: own, the tile of the chip on which the loss is measured; other, the arrays of E17.2 and E17.3; the tables add
# before, the other arrays with a fault that was there before the last renewal
ARRAYS = ("own", "other")


@dataclass(frozen=True)
class E148Config:
    seed_base: int = 20261320            # replicates 11 (tiles), 12 (images)
    third: int = 500                     # further images for every case that E14.7 did not run on them
    third_look: float = 0.004            # share lost of these and the 500 images in use from which a case goes on to all 2000
    hidden: float = 0.5                  # a fault with a report in less than this share of its runs of 1000, new or there before the renewal, goes on as well
    harm: float = 0.01
    harm_other: tuple = (0.005, 0.02)
    corr: float = 0.65                   # read noise of the test inferences and of the probe, arm timed of E17
    alpha_window: float = 0.01
    alpha_run: float = 0.05
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
