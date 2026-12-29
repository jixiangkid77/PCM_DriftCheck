"""Configuration of E17.16: tiles that a matrix does not fill, with the limits of the full tiles, in both networks."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"                    # development arrays (full tiles)
E172_RUN = "results/E17.2/20261225_1413"                 # full tiles of the ResNet-18, chips 8 to 15
E176_RUN = "results/E17.6/20261225_1704"                 # chips 16 to 23
E18_RUN = "results/E18/20261228_0318"                    # full tiles of the transformer
WIDTHS = ("law", "median")
SHARES = {"full": 0.005, "quarter": 0.00125}
FAULTS = ("data_line_open", "adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1", "adc_5_0", "adc_5_1", "adc_4_0", "adc_4_1")


@dataclass(frozen=True)
class E1716Config:
    seed_base: int = 20261460            # arrays 1, renewals 2, sites 3, stored positions 4, laws 5, positions in use 7, replicates 11
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    first_chip: int = 8                  # ResNet-18: chips of E17.2 and E17.6
    chips_resnet: int = 16               # every tile that is not full
    chips_vit: int = 6                   # one tile of every shape of every matrix: 96 tiles
    level_kept: float = 0.01
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
