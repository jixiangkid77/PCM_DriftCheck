"""Configuration of E14.10: the faults that cost accuracy, on twice as many chips, and how many of them are reported when the limits are set at a
half or a quarter of the share. Both networks."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
E172_RUN = "results/E17.2/20261225_1413"                 # inputs of the chips 8 to 15
E176_RUN = "results/E17.6/20261225_1704"                 # and of the chips 16 to 23
E147_RUN = "results/E14.7/20261226_1658"                 # losses on the chips 8 to 15
E148_RUN = "results/E14.8/20261227_0020"
E18_RUN = "results/E18/20261228_0318"
E181_RUN = "results/E18.1/20261228_0551"                 # losses in the transformer
RULES = (("constant", "none", "t0"), ("law", "p1", "law"), ("median", "p1", "median"))      # rules of E14.7
SHARES = {"full": 0.005, "half": 0.0025, "quarter": 0.00125}                                 # share of the healthy windows of t0 above each of the two limits
SPANS = (1, 10)                                          # one window of 100 inferences; the ten windows of a run of 1000
HARM = (0.01, 0.02)                                      # loss above which a fault counts as harmful


@dataclass(frozen=True)
class E1410Config:
    seed_base: int = 20261370            # replicates 11 (tiles)
    new_chip: int = 16
    chips: int = 8                       # chips 16 to 23, added to those of E14.7
    row_chips: tuple = (12, 13, 14, 15, 16)      # chips for the faults of a row, added to 8 to 11 of E14.7
    n_further: int = 2000
    third: int = 500                     # on the first of the new chips every case runs on so many further images (E14.8)
    first_look: float = 0.004            # share lost of the 500 images in use from which a case goes on to the further images (E14.7)
    hidden: float = 0.5                  # a fault that is reported in less than this share of its runs of 1000
    matched: tuple = (0.01, 0.05)        # healthy windows, and healthy runs of ten windows, reported with the limits `matched`
    corr: float = 0.65
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
