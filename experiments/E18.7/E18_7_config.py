"""Configuration of E18.7: departures of arrays, converters, temperature and images in the transformer, with the limits of E18."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"                    # plan of the arrays
E18_RUN = "results/E18/20261228_0318"
# (run whose definition it has, name); definitions in the configurations of E16.1 and E16.2
CONDITIONS = tuple(("E16.1", n) for n in ("base", "hermes2", "pcmlike", "shared", "gain", "offset_05", "offset_05_zero", "warm_10_rescaled", "warm_20_renewed", "cold_20_renewed", "together")) \
    + tuple(("E16.2", n) for n in ("noise_05", "noise_1", "line_5", "line_10", "together"))
IMAGES = ("dim", "bright", "noisy")                      # changes of the images in use (E16.1), arrays of base
SHARES = {"full": 0.005, "quarter": 0.00125}             # share of the healthy windows of t0 above each of the two limits
WIDTHS = ("law", "median", "constant")                   # law of the devices of the limits; constant: centre at zero, width of t0
# conditions with other devices: also with limits from development arrays of these devices, and with their law
OWN = {("E16.1", "hermes2"): "hermes2", ("E16.1", "pcmlike"): "pcmlike", ("E16.1", "together"): "hermes2"}
OWN_WIDTHS = ("law_own", "median", "constant")
# largest over the ages of the share of healthy windows reported over the network, minus 1 %, median, quarter: conditions that the ResNet-18 kept (E16.5)
CLAIMS = (("E16.1", "hermes2"), ("E16.1", "shared"), ("E16.1", "warm_20_renewed"), ("E16.1", "cold_20_renewed"), ("E16.2", "noise_05"), ("E16.1", "offset_05_zero"))


@dataclass(frozen=True)
class E187Config:
    seed_base: int = 20261507            # departures 1, laws of the other devices 5, noise of the images 8, replicates 11; the rest are the seeds of E18
    t: tuple = (1.0, 1e2, 1e4, 1e6)      # ages in use; the renewal is at half the age
    dev_chips: int = 8                   # development arrays per tile with the other devices
    chips: int = 8                       # 672 arrays
    law_draws: int = 64                  # modelled arrays of the difference between renewal and use, laws of the other devices
    level_kept: float = 0.01
    alpha_window: float = 0.01           # share of the healthy windows at which nine faults are compared (matched)
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
