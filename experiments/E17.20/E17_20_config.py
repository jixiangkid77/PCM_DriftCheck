"""Configuration of E17.20: the reads of a renewal, every row alone and 32 test inferences, against the 34 fault classes in both networks, with ideal converters
and with noise in every conversion; and the band in the transformer for the classes that it has not been tested on."""

from __future__ import annotations

from dataclasses import dataclass

from E14_2_config import FAULTS as FAULTS142

E17_RUN = "results/E17/20261224_2358"                    # development arrays of the ResNet-18
E172_RUN = "results/E17.2/20261225_1413"                 # ResNet-18, chips 8 to 15
E176_RUN = "results/E17.6/20261225_1704"                 # chips 16 to 23
E179_RUN = "results/E17.9/20261229_0121"                 # read by the functions of E17.15
E1715_RUN = "results/E17.15/20261230_0054"
E1718_RUN = "results/E17.18/20261230_2002"               # levels of the 32 test inferences over the size by the law
E18_RUN = "results/E18/20261228_0318"                    # transformer, chips 0 to 7
# the 34 classes of E14.2 and bit 6 of the input register of a row
FAULTS = FAULTS142 + ("dac_6_0", "dac_6_1")
ROWS = ("word_line_open", "word_line_break", "dac_7_1", "dac_7_0", "dac_6_0", "dac_6_1")
NINE = ("data_line_open",) + tuple(f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1))
# converters: (name, rms noise of every conversion in steps of the data converters, reads of every row whose mean is taken)
ARMS = (("ideal", 0.0, 1), ("noise_1", 1.0, 1), ("noise_1", 1.0, 4), ("noise_1", 1.0, 16))
# values of the row reads (E14.6), and the 32 test inferences over the size by the law (E17.18)
VALUES = ("row", "cell", "column", "zero")
COMPARED = ("rows", "inferences", "both")
WHEN = ("after", "before")                               # the fault comes after the last renewal of the band, or is there at it
ZERO_READS = 16
SHARE = 0.00125                                          # share of the healthy windows of t0 above each of the two limits of the band (quarter)


@dataclass(frozen=True)
class E1720Config:
    seed_base: int = 20261520            # row reads 1, noise 2, development arrays 3, their reads 4, their noise 5; replicates 11
    t: tuple = (1.0, 1e2, 1e4, 1e6)      # ages in use; the renewal is at half the age
    n_test: int = 32
    dev_draws: int = 64                  # arrays per development tile for the limits of the row reads
    alpha_rows: float = 0.01             # healthy arrays above one of the three limits of the row reads, a third for each
    zero_limit: float = 2.5              # steps (E14.6)
    alpha_check: float = 0.001           # healthy groups of t0 that fail the comparison of the test inferences
    t_primary: float = 1e4
    found: float = 0.9
    found_one: float = 0.5
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
