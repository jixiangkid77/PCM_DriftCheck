"""E9.2 parameters: the decision rules of E8.3 under the measured statistics, on the arrays and
read draws of E11.

Device model, arrays, inputs, read states, both read-noise treatments, the laws and the
statistics of the band and of the probe are those of E9 and E11 (`E11_false_alarm_control`,
unchanged); the rule definitions, the count rule on windows and the interval machinery are
those of E8.3 (`E8_3_rule_comparison`, unchanged). This module holds only what E9.2 adds.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E92Config", "ENSEMBLES", "CONFIGURATIONS", "RULES", "READOUTS", "FAULTS"]

READOUTS = ("ratio", "direct")
READS = ("per_time", "per_inference")

# evaluation ensembles of the main model (hermes1, g_min = 0.05, the laws of hermes1):
# (name, evaluation branch, arrays). hermes1: E11's evaluation arrays 0 ... 499 of branch 41 (the E9
# arrays); hermes1_new: branch 44, which no run has used, for the primary claims (smoke and trial runs
# use branch 43 in its place). Calibration arrays: E11's 500 of branch 31.
ENSEMBLES = (("hermes1", 41, 500), ("hermes1_new", 44, 1000))

# configurations: (ensemble index, read-noise treatment)
CONFIGURATIONS = tuple((e, trt) for e in range(len(ENSEMBLES)) for trt in READS)

# decision rules (E8.3's definitions; z = s r with the ratio readout of E11's single reference cell, z = r direct)
RULES = (
    ("const_t0", "const"), ("const_eol", "const"), ("const_age", "const"), ("const_age_prev", "const"),
    ("const_age_next", "const"),
    ("band", "band"), ("probe", "probe"),
    ("ewma_g6", "ewma"), ("ewma_g10", "ewma"), ("ewma_p6", "ewma"), ("ewma_p10", "ewma"),
    ("cusum_t0", "cusum"), ("cusum_band", "cusum"), ("cusum_probe", "cusum"), ("cusum_probe_k1", "cusum"),
    ("cusum_probe_k01", "cusum"),
)

# faults: E11's four faults of group 0 of every evaluation array, and E10's soft fault (an offset of +-d on the
# read conductance of one device) on a data or a checksum device
FAULTS = (
    ("checksum_column_open", "e11", 0.0), ("data_column_open", "e11", 0.0),
    ("checksum_device_stuck", "e11", 0.0), ("data_device_stuck", "e11", 0.0),
    ("data_offset_1", "data_offset", 1.0), ("data_offset_3", "data_offset", 3.0),
    ("checksum_offset_0.1", "checksum_offset", 0.1), ("checksum_offset_0.3", "checksum_offset", 0.3),
    ("checksum_offset_1", "checksum_offset", 1.0),
)


@dataclass(frozen=True)
class E92Config:
    m: int = 16
    c: int = 1
    n_cal: int = 500

    # online estimators (E8)
    ewma_shifts: tuple = (6, 10)
    ewma_passes: int = 3

    # CUSUM (E8.3): reference values in units of sigma_p0 (k = 0.35 and 1.0 as in E8.3; k = 0.1, about half the
    # onset shift of a data offset d = 1 at t0 under the measured statistics); one h per reference value and read
    # treatment, calibrated at t0
    cusum_k: float = 0.35
    cusum_k_large: float = 1.0
    cusum_k_small: float = 0.1
    h_lo: float = 0.8                    # wider than E8.3's grid (0.9 ... 1/0.9, 25 points): the replicate h
    h_hi: float = 1.25                   # spread more with read noise on the probe
    n_h: int = 41
    hm_exp: tuple = (-8, 24, 4)
    h_bisect: int = 50
    h_min: float = 0.3
    h_max: float = 200.0
    r2_arrays: int = 20
    r2_tol: float = 0.02

    # extra draws: SeedSequence([seed_base, branch, ensemble index]) for the bootstrap weights and the fault
    # positions (shared by the two read-noise treatments of an ensemble)
    seed_base: int = 20261230
    branch_bootstrap: int = 92
    branch_fault: int = 93

    # faults
    fault_t: tuple = (1.0, 10.0, 1e2, 1e4, 1e6)
    n_trials: int = 1000                 # per offset fault and ensemble
    latency_n: tuple = (10, 100, 1000)
    window_n: tuple = (10, 100)
    window_alpha: float = 0.01

    # primary claims, fixed before the run: on hermes1_new, Holm over ten
    primary_ensemble: int = 1
    smoke_branch: int = 43               # the second ensemble of a smoke run
    r0_e11_run: str = "20261220_1107"
