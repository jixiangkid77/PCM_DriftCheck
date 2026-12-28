"""Configuration of E17.9: the comparisons in the running network that had 488 arrays, on 976."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"                    # chips 0 to 7, development arrays, limits
E172_RUN = "results/E17.2/20261225_1413"                 # chips 8 to 15
E176_RUN = "results/E17.6/20261225_1704"                 # chips 16 to 23
E173_RUN = "results/E17.3/20261225_1442"                 # records on the chips 8 to 15
E174_RUN = "results/E17.4/20261225_1518"
E178_RUN = "results/E17.8/20261227_1406"
E177_RUN = "results/E17.7/20261225_1816"
E164_RUN = "results/E16.4/20261225_1722"
E165_RUN = "results/E16.5/20261227_1700"                 # 31 changed conditions on the chips 4 to 12
E146_RUN = "results/E14.6/20261225_0726"
# parts: online  exact equality, a constant tolerance and widths estimated in use (E17.4)            chips 8 to 23
#        renewal 34 faults after the last renewal or before it, three widths (E17.3, E17.7)          chips 8 to 23
#        shared  a converter that many columns share (E17.8)                                         chips 8 to 23
#        centre  what is subtracted from the residual (E17)                                          chips 8 to 23
#        noise   the part of the read noise that is new in every input (E16.4)                       chips 0 to 15
#        reads   one read of every row at a renewal (E14.6)                                          chips 0 to 15
PARTS = ("online", "renewal", "shared", "centre", "noise", "reads")
CENTRES = ("none_shrunk", "p1_shrunk", "rows_shrunk", "dig_p1_shrunk")       # rules of E17


@dataclass(frozen=True)
class E179Config:
    seed_base: int = 20261363            # replicates 11; arrays, inputs, read states and sites are those of the runs above
    first_chip: int = 8
    chips: int = 16
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    alpha_window: float = 0.01
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
