"""Configuration of E16.1: the check of E17, limits per stage, on arrays, converters, temperatures and images that
depart from those on which its limits were set."""

from __future__ import annotations

from dataclasses import dataclass

# departures of E16, with E16's meaning; every condition has the read noise of E17's arm timed
T_ = {"noise_corr": (0.65, 0.0)}
CONDITIONS = (
    ("base", {**T_}),
    ("hermes2", {**T_, "model": "hermes2"}),
    ("pcmlike", {**T_, "model": "pcmlike"}),
    ("unconverged", {**T_, "unconverged": 0.005}),
    ("shared", {**T_, "shared": 0.2}),
    ("gain", {**T_, "gain": 0.01}),
    ("compress", {**T_, "compress": 0.02}),
    ("offset_05", {**T_, "offset": 0.5}),
    ("offset_05_zero", {**T_, "offset": 0.5, "zero": True}),
    ("warm_5_rescaled", {**T_, "dT": 5.0, "rescale": True}),
    ("warm_10_rescaled", {**T_, "dT": 10.0, "rescale": True}),
    ("warm_20_rescaled", {**T_, "dT": 20.0, "rescale": True}),
    ("cold_10_rescaled", {**T_, "dT": -10.0, "rescale": True}),
    ("cold_20_rescaled", {**T_, "dT": -20.0, "rescale": True}),
    ("warm_20_renewed", {**T_, "dT": 20.0, "rescale": True, "renew": True}),
    ("cold_20_renewed", {**T_, "dT": -20.0, "rescale": True, "renew": True}),
    ("together", {**T_, "model": "hermes2", "unconverged": 0.005, "shared": 0.2, "gain": 0.01, "compress": 0.02,
                  "offset": 0.5, "zero": True, "dT": 20.0, "rescale": True, "renew": True}),
)
# changes of the images in use, not of the stored ones; the arrays are those of base
#   dim, bright   pixel values times 0.7 or 1.3, cut at the range;  noisy  Gaussian noise of 25 of 255 steps
#   repeat        one image all the time
IMAGES = ("dim", "bright", "noisy", "repeat")
RULES = ("none_const", "p1_shrunk", "dig_p1_shrunk")                          # rules of E17
MAIN = "p1_shrunk"
PRIMARY = ("hermes2", "pcmlike", "together", "bright", "noisy", "repeat")
E17_RUN = "results/E17/20261224_2358"


@dataclass(frozen=True)
class E161Config:
    seed_base: int = 20261263
    t: tuple = (1.0, 1e2, 1e4)
    chips: int = 4                   # the first chips of E17's evaluation
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
