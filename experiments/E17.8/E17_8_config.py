"""Configuration of E17.8: a converter that many columns share fails, so that the fault reaches every group of a tile."""

from __future__ import annotations

from dataclasses import dataclass

E17_7_RUN = "results/E17.7/20261225_1816"                # names the runs of E17, E17.2, E17.3, E17.6, E16.1, E16.2 and E16.3 as well
# which columns the converter serves
#   across     one data column of every group
#   tile       all data columns of the tile
#   checksum   all checksum columns of the tile
BITS = ("adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1", "adc_5_0", "adc_5_1", "adc_4_0", "adc_4_1")
CHECK = ("ckadc_9_1", "ckadc_8_1", "ckadc_7_1", "ckadc_6_1")
OTHER = ("offset_8", "gain_20", "data_dead")
CASES = tuple((s, f) for s in ("across", "tile") for f in BITS + OTHER) + tuple(("checksum", f) for f in CHECK)
MEANS = (("across", "bits", BITS), ("tile", "bits", BITS), ("checksum", "bits", CHECK))
WHEN = ("after", "before")                               # the fault appears after the last renewal, or was there before it
# width in use over the width of t0
#   law            the variance law
#   median         median over the groups of the tile of the measured growth (E17.7)
#   capped         the median, but at most cap times the law; cap: what the median exceeds in 1 % of the renewals without a fault
#   measured       the group's own spread
#   t0             1: the width of t0 is kept
#   table          the growth that other chips showed at the same age, one number per stage: no device model, nothing from the array itself
#   capped_table   the median, but at most what it exceeds on other chips at the same age in 1 % of the renewals without a fault
WIDTHS = ("law", "median", "capped", "measured", "t0", "table", "capped_table")
# limits: those of t0; one factor per stage so that 1 % of the healthy windows of a group, or of a tile (one of its groups), are reported
LIMITS = ("t0", "matched", "matched_tile")


@dataclass(frozen=True)
class E178Config:
    seed_base: int = 20261340            # replicates 11 (chips 8 to 15), 12 (changed conditions); arrays, inputs, read states and sites are those of E17.2
    t: tuple = (1e2, 1e4, 1e6)           # ages in use; the renewal is at half the age
    t_primary: float = 1e4
    alpha_window: float = 0.01
    alpha_cap: float = 0.01
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
