"""E3.2 parameters: reference cells, the scale-mixture threshold, the check before the
ratio scaling and the all-ones probe on the provisional grid of E3.1.

Physics comes from E1Config, the configuration grid from E3Config, the
ensembles and the interval machinery from E3.1, all unchanged. This module
holds only what E3.2 adds.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E32Config", "RULES"]

# decision rules: (name, readout, number of reference cells, kind)
#   band   f(t) = theta rho(t), rho from the variance law of the readout
#   mixq   ratio readout, threshold factor from the scale mixture of s and the t0 law of the direct
#          statistic of the class
#   probe  band on the residual minus mean(x) times the residual of an all-ones probe input
RULES = (
    ("band_direct", "direct", 0, "band"),
    ("band_ratio", "ratio", 1, "band"),
    ("band_ratio_K2", "ratio", 2, "band"),
    ("band_ratio_K4", "ratio", 4, "band"),
    ("band_ratio_K8", "ratio", 8, "band"),
    ("band_ratio_K16", "ratio", 16, "band"),
    ("band_ratio_K32", "ratio", 32, "band"),
    ("mixq_ratio", "ratio", 1, "mixq"),
    ("probe_direct", "direct", 0, "probe"),
    ("probe_ratio", "ratio", 1, "probe"),
    ("mixq_probe_ratio", "ratio", 1, "mixq_probe"),
)


@dataclass(frozen=True)
class E32Config:
    # configurations: encoding b, the ratio-readout grid of E3 (sigma_nu x m x c)
    encoding: str = "b"
    n_cal: int = 500
    n_eval: int = 500                    # the first evaluation arrays of E3.1 for every configuration

    # extra reference cells per array: _make_ref draws from
    # SeedSequence([e3.seed_base, branch, a, encoding id, sigma index, m index, c index])
    branch_ref_cal: int = 35
    branch_ref_eval: int = 45
    k_max: int = 32

    # bootstrap weights: SeedSequence([seed_base, branch_bootstrap, configuration index])
    seed_base: int = 20261227
    branch_bootstrap: int = 37

    # laws of the K-cell scale and of s_1 by Monte Carlo over reference cells:
    # SeedSequence([seed_base, branch_ref_mc, sigma index])
    branch_ref_mc: int = 39
    n_ref_mc: int = 200_000
    mix_c_lo: float = 0.05               # bisection range (log) and steps for the mixture factor c(t)
    mix_c_hi: float = 1000.0
    mix_steps: int = 60

    # primary claims, fixed before the run: at sigma_nu = 0.04, m = 16, c = 1, the last time point,
    # these rules against band_ratio, false-alarm rate, Holm-adjusted
    primary_rules: tuple = ("band_ratio_K8", "mixq_ratio", "band_direct", "probe_direct")
    primary_conf: tuple = (0.04, 16, 1)
    fpr_lo: float = 0.005                # a rule within budget is also reported when a lower bound falls below this
