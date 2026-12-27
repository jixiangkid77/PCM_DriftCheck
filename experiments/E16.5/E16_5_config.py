"""Configuration of E16.5: the departures of E16.1 and E16.2 on 549 further arrays, at four ages, with the limits of E17 and with limits at half
and a quarter of their share, and with law and limits of the changed devices."""

from __future__ import annotations

from dataclasses import dataclass

E17_8_RUN = "results/E17.8/20261227_1406"                # names the runs of E17, E17.2, E17.6, E16.1, E16.2 and E16.3; its references.csv holds the cap
# share of the healthy windows of t0 above each of the two limits; full: E17, half: E17.6
SHARES = {"full": 0.005, "half": 0.0025, "quarter": 0.00125}
# width in use over the width of t0; centre: the scaled probe read of the last renewal, for constant zero
#   law        the variance law with the device model of the limits
#   median     median over the groups of the tile of the measured growth (E17.7)
#   capped     the median, but at most cap times the law (E17.8)
#   measured   the group's own spread at the last renewal
#   constant   1, around zero: a tolerance that is set once
WIDTHS = ("law", "median", "capped", "measured", "constant")
# conditions with another device model: also with limits from development arrays of that model, and with its law
OWN = {("E16.1", "hermes2"): "hermes2", ("E16.1", "pcmlike"): "pcmlike", ("E16.1", "together"): "hermes2"}
OWN_WIDTHS = ("law_own", "median", "constant")
# largest over the ages of the share of healthy windows reported over the network, minus 1 %: (run, condition, width, limits)
CLAIMS = (("E16.1", "hermes2", "median", "quarter"), ("E16.1", "shared", "median", "quarter"), ("E16.1", "cold_20_renewed", "median", "quarter"), ("E16.1", "together", "median", "quarter"),
          ("E16.1", "hermes2", "law_own", "quarter_own"), ("E16.1", "cold_20_renewed", "law", "quarter"), ("E16.1", "cold_20_rescaled", "median", "quarter"))


@dataclass(frozen=True)
class E165Config:
    seed_base: int = 20261350            # replicates 11; arrays, read states, sites and departures continue the seeds of E17, E16.1 and E16.2
    t: tuple = (1.0, 1e2, 1e4, 1e6)      # ages in use; the renewal is at half the age
    chips: tuple = (4, 5, 6, 7, 8, 9, 10, 11, 12)      # E16.1 and E16.2 used the chips 0 to 3, the cap comes from the chips 16 to 23
    law_draws: int = 256                 # modelled arrays of the difference between renewal and use for the laws of the changed devices (E17.2: 16)
    level_kept: float = 0.01             # the rate that a condition should keep
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
