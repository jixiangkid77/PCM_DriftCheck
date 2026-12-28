"""Configuration of E17.11: how many programmed chips are needed to set the limits of the band."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"                    # development arrays of the ResNet-18
E172_RUN = "results/E17.2/20261225_1413"                 # chips 8 to 15
E176_RUN = "results/E17.6/20261225_1704"                 # chips 16 to 23
E18_RUN = "results/E18/20261228_0318"                    # both for the transformer
SIZES = (1, 2, 4, 8)                                     # development chips; every choice of that many out of the eight
SHARES = {"full": 0.005, "half": 0.0025, "quarter": 0.00125}
WIDTHS = ("law", "median")


@dataclass(frozen=True)
class E1711Config:
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    chips: int = 8                       # development chips of either network
    level: float = 0.01                  # healthy windows that may be reported
    t_primary: float = 1e4
