"""Configuration of E14.7: what a single fault costs in accuracy while the network runs on drifted devices, and which
part of that cost the tolerance band reports."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
E172_RUN = "results/E17.2/20261225_1413"                 # chips 8 to 15: inputs, healthy windows, widths
E173_RUN = "results/E17.3/20261225_1442"                 # the same arrays, windows with a fault
E177_NINE = "results/E17.7/20261225_1816/nine.csv"
# faults of one data column, which the check should see, and faults of one row, which change data and checksum columns alike
COLUMN = ("data_line_open",) + tuple(f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1))
ROW = ("word_line_open", "dac_7_1", "dac_7_0")
# rules: (name, centre as offset of E15, width in use over the one measured at t0)
RULES = (("constant", "none", "t0"), ("law", "p1", "law"), ("median", "p1", "median"))
MAIN = "law"
LIMITS = ("t0", "matched")                               # limits of t0; one factor per stage at equal shares of healthy windows or runs
SPANS = (1, 10)                                          # one window of 100 inferences; the ten windows of a run of 1000


@dataclass(frozen=True)
class E147Config:
    seed_base: int = 20261310            # replicates 11 (tiles), 12 (images)
    t: float = 1e4                       # age in use; the renewal before is at half the age
    first_chip: int = 8                  # chips of E17.2
    chips: int = 8
    row_chips: int = 4                   # the faults of a row on the first of them
    batch: int = 50
    n_further: int = 2000                # further images for the cases that lose at least first_look of the images in use
    first_look: float = 0.004
    harm: float = 0.01                   # loss above which a fault counts as harmful
    harm_other: tuple = (0.005, 0.02)    # the same tables with other thresholds
    alpha_window: float = 0.01           # healthy windows reported with the limits `matched`
    alpha_run: float = 0.05              # healthy runs of ten windows reported with them
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
