"""Configuration of E14.13: the faults that cost accuracy (E14.10, E14.11) with 32 test inferences at t0 and at every renewal, and with a band whose centre moves while
its width stays at that of t0."""

from __future__ import annotations

from dataclasses import dataclass

E1410_RUN = "results/E14.10/20261229_0444"               # reports of every case at 10^4 t0; own tiles of the chips 16 to 23
E1411_RUN = "results/E14.11/20261230_0242"               # harmful faults, what they cost at the ages, own tiles at the other ages
E148_RUN = "results/E14.8/20261227_0020"                 # own tiles of the chips 8 to 15 at 10^4 t0
E1715_RUN = "results/E17.15/20261230_0054"               # mean squares of fewer test inferences: development arrays, arrays of E17.2, E17.6 and E18
E17_RUN = "results/E17/20261224_2358"                    # development arrays of the ResNet-18
E172_RUN = "results/E17.2/20261225_1413"                 # healthy windows of the ResNet-18, chips 8 to 15
E176_RUN = "results/E17.6/20261225_1704"                 # and 16 to 23
E18_RUN = "results/E18/20261228_0318"                    # transformer, chips 0 to 7
NUMBERS = (256, 32)                                      # test inferences at t0 and at every renewal
# rule: centre of the band, width in use over the one of t0, numbers of test inferences
#   law      variance law with all 768 stored inputs of a renewal, as in the experiments before
#   law_few  the same with the inputs of the test inferences only
#   median   median growth of the groups of the tile in the test inferences
#   t0       the width of t0 as it is
RULES = (("constant", "zero", "t0", (256,)), ("law", "probe", "law", (256, 32)), ("law_few", "probe", "law_few", (32,)), ("median", "probe", "median", (256, 32)), ("fixed", "probe", "t0", (256, 32)))
SHARES = {"full": 0.005, "quarter": 0.00125}             # share of the healthy windows of t0 above each of the two limits
EQUAL = ("fixed", "law", "quarter")                      # limits `equal`: the first rule at the share of healthy windows that the second one reports with these limits
SPANS = (1, 10)                                          # one window of 100 inferences; the ten windows of a run of 1000
HARM = 0.01                                              # a harmful fault costs more than this share of the 2000 further images


@dataclass(frozen=True)
class E1413Config:
    seed_base: int = 20261600            # replicates 11; arrays, inputs, read states and sites are those of the runs above
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    t_primary: float = 1e4
    n_further: int = 2000
    corr: float = 0.65                   # read noise of the test inferences and of the probe (E17, arm timed)
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
