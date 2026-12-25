"""Configuration of E17.2: where the tolerance band of a group lies and how wide it is while the network runs. The
centre is zero or the residual of a probe scaled to the input; the width is kept from t0, follows the variance law, or
is measured at the last renewal."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
# rules: (name, centre as offset of E15, width in use over the one measured at t0)
#   t0        1
#   law_in0   variance law of the age, with the tile inputs of the renewal at t0
#   law       variance law of the age, with the tile inputs of the last renewal
#   measured  root mean square of 256 test inferences at the last renewal (E17)
RULES = (("zero_t0", "none", "t0"), ("zero_law", "none", "law"), ("probe_t0", "p1", "t0"), ("probe_law_in0", "p1", "law_in0"),
         ("probe_law", "p1", "law"), ("probe_measured", "p1", "measured"))
MAIN = "probe_law"
OFFSETS = ("none", "p1")


@dataclass(frozen=True)
class E172Config:
    seed_base: int = 20261277            # positions 4, 7; modelled draws of the probe difference 5; replicates 11
    t: tuple = (1.0, 1e2, 1e4, 1e6)      # ages in use; the renewal before is at half the age
    first_chip: int = 8                  # E17 used the chips 0 to 7 of its seeds; these are the next ones
    chips: int = 8
    corr: float = 0.65                   # read noise of the test inferences and of the probe, arm timed of E17
    law_draws: int = 16                  # modelled arrays for the spread between a probe and a read one state later
    alpha_window: float = 0.01
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
