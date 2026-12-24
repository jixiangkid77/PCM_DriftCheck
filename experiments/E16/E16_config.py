"""Configuration of E16: the rule of E15.1 on arrays and converters that depart from the ones on which
its limits were set."""

from __future__ import annotations

from dataclasses import dataclass

# conditions: (name, what differs from E15.1's arrays (set fresh) with a constant read state)
#   model        device model of the arrays (limits always from E15.1's hermes1 arrays)
#   unconverged  share of devices that hold a random conductance instead of their target
#   shared       share of the variance of programming error and drift exponent common to a column
#   noise_white  share of the read-noise variance that is new in every inference
#   noise_corr   correlation with the read state of the probe: of the state in the test inferences, of
#                the state in use (1/f noise: about 1/2 after seconds, 1/5 after hours)
#   gain         rms gain error of the columns' converters
#   compress     loss of the output at full scale (y (1 - compress (y / FS)^2))
#   offset       rms converter offset in steps of the data converters, drawn anew at every renewal and use
#   zero         a zero-input read at every renewal and before use is subtracted
#   dT           temperature in use minus temperature at the renewal (K)
#   rescale      in use the outputs are scaled so that a probe has its magnitude of the renewal
#   renew        probe and spread are taken again at the temperature in use (after rescaling)
CONDITIONS = (
    ("base", {}),
    ("hermes2", {"model": "hermes2"}),
    ("pcmlike", {"model": "pcmlike"}),
    ("unconverged", {"unconverged": 0.005}),
    ("shared", {"shared": 0.2}),
    ("noise_white", {"noise_white": 0.5}),
    ("noise_corr", {"noise_corr": (0.5, 0.2)}),
    ("noise_corr_test_later", {"noise_corr": (0.2, 0.2)}),
    ("gain", {"gain": 0.01}),
    ("compress", {"compress": 0.02}),
    ("offset_025", {"offset": 0.25}),
    ("offset_05", {"offset": 0.5}),
    ("offset_1", {"offset": 1.0}),
    ("offset_05_zero", {"offset": 0.5, "zero": True}),
    ("offset_1_zero", {"offset": 1.0, "zero": True}),
    ("warm_5", {"dT": 5.0}),
    ("warm_5_rescaled", {"dT": 5.0, "rescale": True}),
    ("warm_10_rescaled", {"dT": 10.0, "rescale": True}),
    ("warm_20_rescaled", {"dT": 20.0, "rescale": True}),
    ("cold_5_rescaled", {"dT": -5.0, "rescale": True}),
    ("cold_10_rescaled", {"dT": -10.0, "rescale": True}),
    ("cold_20_rescaled", {"dT": -20.0, "rescale": True}),
    ("warm_20_renewed", {"dT": 20.0, "rescale": True, "renew": True}),
    ("cold_20_renewed", {"dT": -20.0, "rescale": True, "renew": True}),
    ("together", {"model": "hermes2", "unconverged": 0.005, "shared": 0.2, "gain": 0.01, "compress": 0.02,
                  "offset": 0.5, "zero": True, "dT": 20.0, "rescale": True, "renew": True}),
)
# rules: (name, offset, spread, when the spread is measured: at every renewal or at t0 only)
RULES = (("none_const", "none", "array", "t0"), ("none_shrunk", "none", "shrunk", "renewal"), ("p1_array", "p1", "array", "renewal"),
         ("p1_shrunk", "p1", "shrunk", "renewal"), ("p4_shrunk", "p4", "shrunk", "renewal"), ("rows_shrunk", "rows", "shrunk", "renewal"))
MAIN = "p1_shrunk"
PRIMARY = ("hermes2", "pcmlike", "noise_corr", "offset_05_zero", "warm_20_renewed", "together")
LIMITS = "results/E15.1/20261224_1428/limits.csv"


@dataclass(frozen=True)
class E16Config:
    seed_base: int = 20261251
    t: tuple = (1.0, 1e2, 1e4)
    draws: int = 4                   # the first device draws of E15.1's arrays
    ea_amorphous: float = 0.21       # activation energy (eV) at zero conductance ...
    ea_crystalline: float = 0.08     # ... and at full conductance, linear in the target between
    ea_spread: float = 0.015         # standard deviation between devices (eV)
    T0: float = 300.0
    t_primary: float = 1e4
    n_boot: int = 2000
    level: float = 0.95
    alpha_window: float = 0.01
    workers: int = 2
