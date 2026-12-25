"""Configuration of E16.3: the departures of E16.1 and E16.2 with the width of the band from the variance law."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
E172_RUN = "results/E17.2/20261225_1413"
E161_RUN = "results/E16.1/20261225_0206"
E162_RUN = "results/E16.2/20261225_0711"
# width: measured at the last renewal (E16.1, E16.2); law of the device model of the limits; law of the device model of the arrays
WIDTHS = ("measured", "law", "law_own")
OWN = ("hermes2", "pcmlike")                                        # conditions with another device model
MAIN = "law"
# windows of healthy groups with the width of the law, condition minus base
CLAIMS = (("E16.1", "unconverged"), ("E16.1", "shared"), ("E16.1", "gain"), ("E16.2", "line_10"), ("E16.2", "noise_1"), ("E16.1", "cold_20_renewed"), ("E16.2", "offset_noise_16"))


@dataclass(frozen=True)
class E163Config:
    seed_base: int = 20261291            # replicates 11; arrays, inputs, read states and sites are those of E16.1 and E16.2
    law_draws: int = 16                  # modelled arrays of the difference between renewal and use, as in E17.2
    t_primary: float = 1e4
    compared: tuple = (0, 20, 40, 60)    # tiles whose windows are computed again
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
