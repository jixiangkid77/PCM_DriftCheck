"""Configuration of E14.11: the faults that cost accuracy (E14.10) at the other ages: what they cost there, and how many of them the band reports."""

from __future__ import annotations

from dataclasses import dataclass

E1410_RUN = "results/E14.10/20261229_0444"               # the faults, and what they cost at 10^4 t0
E17_RUN = "results/E17/20261224_2358"                    # development arrays
E172_RUN = "results/E17.2/20261225_1413"                 # ResNet-18, inputs of the chips 8 to 15
E176_RUN = "results/E17.6/20261225_1704"                 # chips 16 to 23
E147_RUN = "results/E14.7/20261226_1658"                 # losses at 10^4 t0: chips 8 to 15
E148_RUN = "results/E14.8/20261227_0020"                 # and the checks on the tiles of these chips
E18_RUN = "results/E18/20261228_0318"                    # transformer, chips 0 to 7
E181_RUN = "results/E18.1/20261228_0551"
RULES = (("constant", "none", "t0"), ("law", "p1", "law"), ("median", "p1", "median"))      # rule, centre, width in use (E14.7)
SHARES = {"full": 0.005, "quarter": 0.00125}             # share of the healthy windows of t0 above each of the two limits
SPANS = (1, 10)                                          # windows of 100 inferences: one, and a run of ten
HARM = 0.01                                              # a harmful fault costs more than this share of the further images


@dataclass(frozen=True)
class E1411Config:
    seed_base: int = 20261430            # replicates 11
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    t_known: float = 1e4                 # age of E14.10
    t_loss: tuple = (1.0, 1e6)           # ages at which the images go through the network again
    n_further: int = 2000                # the images of E14.10
    batch: int = 50
    corr: float = 0.65
    claim: float = 0.9                   # share of the harmful faults of an age that the claims compare with
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
