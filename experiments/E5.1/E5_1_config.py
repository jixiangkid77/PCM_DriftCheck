"""E5.1 parameters: E5 at ensemble scale and the fault classes of E9.1 under the provisional statistics.

Part A repeats the fault-class table of E5 (encodings a and b, the slice
sigma_nu = 0.02, m = 16, c = 1, ratio readout) on the 500-array evaluation
ensemble of E3.1, with theta0 from the calibration ensemble of E3.1 and array
bootstrap intervals. Part B applies every fault class of E9.1 to the
differential encoding under the provisional statistics (the E3.1 arrays).
Physics from E1Config, grids from E3Config, ensembles from E31Config.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E51Config", "CONFIGS_PROV"]

# Part B: (configuration, statistics, encoding, sigma_nu, m, c)
CONFIGS_PROV = (
    ("prov_s0.02_m16_c1", "provisional", "b", 0.02, 16, 1),
    ("prov_s0.02_m16_c2", "provisional", "b", 0.02, 16, 2),
)


@dataclass(frozen=True)
class E51Config:
    # Part A: the E5 table
    sigma_nu: float = 0.02
    m: int = 16
    c: int = 1
    encodings: tuple = ("a", "b")
    classes: tuple = (("sa0", 0.0), ("sa1", 0.0), ("soft_abs", 0.3), ("soft_abs", 0.95), ("sign_flip", 0.0))
    n_eval: int = 500
    n_trials: int = 20000          # random (array, row, column, inference) trials per class and t, as E5
    fault_seed_branch: int = 19    # E5 used 9
    branch_bootstrap: int = 29
    n_boot: int = 2000
    ci_level: float = 0.95

    # Part B: the digitized datapath of the provisional statistics uses 12 bits (at 8 bits its quantization
    # variance exceeds the provisional sigma(t0)^2, so the band is outside its assumptions there)
    adc_bits: int = 12
