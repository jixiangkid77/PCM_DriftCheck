"""Configuration of E18.5: faults of a row in the vision transformer of E18: what they cost, whether the band reports them, and whether reads of single rows find them."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"                    # plan of the arrays
E18_RUN = "results/E18/20261228_0318"
E181_RUN = "results/E18.1/20261228_0551"                 # classes without a fault on the further images
# faults of the row that E18 gave to the tile on the chip
#   word_line_open  the row does not count; the digital side still has its input
#   dac_b_v         bit b of the register that holds the 8-bit two's complement code of the input stuck at v; bit 7 is the sign. The driver has no level for
#                   the code -128 and gives that of -127. The sum of the inputs for the factor of the probe is taken from the same register
FAULTS = ("word_line_open", "dac_7_0", "dac_7_1", "dac_6_0", "dac_6_1")
FLOOR = "dac_0_1"                                        # one level in about half of the inputs of a row: the scatter of a loss without a cause
RULES = (("law", "probe", "law"), ("median", "probe", "median"), ("constant", "zero", "constant"))      # rules of E18
SHARES = {"full": 0.005, "quarter": 0.00125}             # share of the healthy windows of t0 above each of the two limits
SIGNS = ("positive", "negative")                         # reads of every row alone at the renewal: at the largest input, and at the smallest
READS = ("positive", "both")


@dataclass(frozen=True)
class E185Config:
    seed_base: int = 20261410            # row reads 1, development arrays 2, 3; replicates 11 (tiles), 12 (images)
    chips: int = 6                       # the first ones of E18, 504 arrays
    floor_every: int = 8
    t: float = 1e4                       # age of the losses
    t_all: tuple = (1.0, 1e2, 1e4, 1e6)  # ages of the reports and of the row reads
    n_first: int = 250
    n_further: int = 2000
    batch: int = 50
    second_look: float = 0.008
    lead: float = -0.03
    harm: float = 0.01
    harm_other: tuple = (0.005, 0.02)
    harm_sure: float = 0.005
    dev_draws: int = 48                  # arrays without a fault per development tile, for the limits of the row reads
    alpha: float = 0.01                  # healthy arrays reported by the row reads of one renewal
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
