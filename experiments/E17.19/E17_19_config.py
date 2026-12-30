"""Configuration of E17.19: the scale of the checksum column, which stores c times the mean of its 16 columns, in both networks."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"                    # development arrays, design inputs
E172_RUN = "results/E17.2/20261225_1413"                 # ResNet-18, chips 8 to 15
E176_RUN = "results/E17.6/20261225_1704"                 # chips 16 to 23
E18_RUN = "results/E18/20261228_0318"                    # transformer, chips 0 to 7
SCALES = (1, 2, 3, 4)                                    # c
WIDTHS = ("law", "median")
SHARES = {"full": 0.005, "quarter": 0.00125}             # share of the healthy windows of t0 above each of the two limits
# faults beside the 13 of E15 (names of E14.2)
MORE_FAULTS = ("data_device_stuck", "checksum_pair_open", "ckadc_9_1", "ckadc_8_1", "ckadc_7_1", "ckadc_6_1")
LOSES = "checksum_device_stuck"                          # fault of the checksum column that a larger scale hides


@dataclass(frozen=True)
class E1719Config:
    seed_base: int = 20261519            # design inputs of the transformer 6, replicates 11; arrays, inputs, read states, sites and laws are those of E17.2, E17.6 and E18
    t: tuple = (1.0, 1e4, 1e6)           # ages in use; the renewal is at half the age
    margin: float = 1.1                  # full scale of the checksum converter over the largest output for the design inputs, if that of the data columns is too small
    probe_range: float = 0.9             # share of it that the probe may use
    alpha_window: float = 0.01
    t_primary: float = 1e4
    level_kept: float = 0.01
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
