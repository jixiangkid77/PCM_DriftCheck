"""E8.3 parameters: the decision rules of E4 and E8, constant tolerances from an age table,
CUSUM rules and a per-group band with an additive drift term, on the calibration and
evaluation arrays of E3.1.

Physics comes from E1Config, the configuration grid from E3Config, the arrays, the
cells and the interval machinery from E3.1, the laws of the band, of the direct readout
and of the probe from E3.2, the online estimators from E8, all unchanged. This module
holds only what E8.3 adds.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E83Config", "RULES", "READOUTS", "CONFIGURATIONS", "FAULTS"]

READOUTS = ("ratio", "direct")

# configurations: (sigma_nu, first evaluation array). Calibration arrays 0 ... 499 of E3.1 in every
# configuration; evaluation arrays 0 ... 499, and for the primary claims arrays 500 ... 999 of E3.1's main
# configuration (sigma_nu = 0.02), which no trial run of this experiment has seen
CONFIGURATIONS = ((0.005, 0), (0.01, 0), (0.02, 0), (0.04, 0), (0.02, 500))

# decision rules: (name, kind). Every rule is applied to the statistic of each readout:
#   z = s r with the ratio readout (s the ratio scale of E3's reference cell), z = r with the direct readout.
#   exact      the checksum column output and its prediction differ after rounding to b bits (E4)
#   const      |z| > theta: theta0 at t0 (t0), the age-table entry theta(t) of the calibration ensemble at the last
#              time point (eol), at the same time point (age), at the previous (age_prev) or the next (age_next)
#              grid point
#   band       |z| > theta0 rho(t), rho from the variance law of the readout (E3.1, E3.2)
#   band_g     |z| / q_g > k_C rho(t), q_g the RMS of group g on a separate t0 stream of the array (E8's C_g)
#   band_g_add |z| / q_g > sqrt(k_C^2 + (theta0 / q_g)^2 (rho(t)^2 - 1)): the group's t0 spread plus the law's
#              growth
#   probe      |z_p| > theta_p rho_p(t), z_p = z - x-bar times the scale times the residual P(t) of an all-ones
#              probe input (E3.2's probe)
#   ewma       |z_n| / sqrt(v_{n-1}) > k, v an EWMA of z^2 with alpha = 2^-s, per group (g) or pooled over the
#              groups of an array (p) (E8's O_g, O_p)
#   cusum      two-sided CUSUM with restart; t0: x_n = (z_n - x-bar_n P0) / sigma_p0, P0 the probe residual
#              read at deployment; band: the same divided by rho(t); probe: x_n = z_p,n / (sigma_p0 rho_p(t)), the
#              probe of the same time point; probe_k1: the same with the larger reference value
RULES = (
    ("exact6", "exact"), ("exact8", "exact"), ("exact10", "exact"),
    ("const_t0", "const"), ("const_eol", "const"), ("const_age", "const"), ("const_age_prev", "const"),
    ("const_age_next", "const"),
    ("band", "band"), ("band_g", "band_g"), ("band_g_add", "band_g_add"), ("probe", "probe"),
    ("ewma_g6", "ewma"), ("ewma_g10", "ewma"), ("ewma_p6", "ewma"), ("ewma_p10", "ewma"),
    ("cusum_t0", "cusum"), ("cusum_band", "cusum"), ("cusum_probe", "cusum"), ("cusum_probe_k1", "cusum"),
)

# faults: (name, kind, size). data_offset / checksum_offset: E10's soft fault, an offset of +-d added to the
# read conductance of one device of a data column or of a checksum column at every t; device: E4's fault, the
# programmed conductance of one data device changed by +-delta and floored; the column faults on group 0
FAULTS = (
    ("data_offset_0.3", "data_offset", 0.3), ("data_offset_1", "data_offset", 1.0),
    ("data_offset_3", "data_offset", 3.0),
    ("checksum_offset_0.1", "checksum_offset", 0.1), ("checksum_offset_0.3", "checksum_offset", 0.3),
    ("checksum_offset_1", "checksum_offset", 1.0),
    ("device_0.3", "device", 0.3), ("device_0.95", "device", 0.95),
    ("checksum_column_open", "column", 0.0), ("data_column_open", "column", 0.0),
)


@dataclass(frozen=True)
class E83Config:
    # encoding b, m = 16, c = 1 (the E4/E8 slice)
    encoding: str = "b"
    m: int = 16
    c: int = 1
    n_cal: int = 500
    n_eval: int = 500

    # exact equality (E4): full scale 2 max |X M(t0)| over every output of the calibration ensemble
    adc_bits: tuple = (6, 8, 10)

    # online estimators (E8)
    ewma_shifts: tuple = (6, 10)
    ewma_passes: int = 3

    # CUSUM: reference values in units of the scale (0.35: half the mean shift of a data offset of 0.3 at t0,
    # lambda E[x] d / sigma_p0; 1.0: about half that of an offset of 1), threshold h calibrated at t0; h grid of
    # the two-stage intervals: n_h log-spaced factors on [h_lo, h_hi] times the calibrated h
    cusum_k: float = 0.35
    cusum_k_large: float = 1.0
    h_lo: float = 0.9
    h_hi: float = 1.0 / 0.9
    n_h: int = 25
    hm_exp: tuple = (-8, 24, 4)          # matched-rate diagnostic: factors 2^(j / 4), j = -8 ... 24, times h
    h_bisect: int = 50                   # bisection steps of h on [h_min, h_max]
    h_min: float = 0.3
    h_max: float = 200.0
    n_stream0: int = 2000                # inputs of the separate t0 stream of each array that sets q_g
    r2_arrays: int = 20                  # evaluation arrays of the direct CUSUM check of R2
    r2_tol: float = 0.02

    # extra draws: SeedSequence([seed_base, branch, a, sigma index]) for array a, branch for calibration and
    # evaluation arrays: the separate t0 stream of inputs (n_stream0 x R)
    seed_base: int = 20261229
    branch_stream_cal: int = 83
    branch_stream_eval: int = 84
    branch_bootstrap: int = 85           # SeedSequence([seed_base, branch_bootstrap, configuration index])
    branch_fault: int = 86               # SeedSequence([seed_base, branch_fault, configuration index])

    # faults (detection), on the evaluation arrays
    fault_t: tuple = (1.0, 10.0, 1e2, 1e4, 1e6, 1e8)
    n_trials: int = 2000                 # per device fault, positions drawn once per configuration
    latency_n: tuple = (10, 100, 1000)
    window_n: tuple = (10, 100)          # group-level count rule on non-overlapping windows (randomized at k* - 1)
    window_alpha: float = 0.01

    # primary claims, fixed before the run: the configuration with the unseen evaluation arrays, Holm over seven
    primary_configuration: int = 4
    r0_e32_run: str = "20261220_1145"
    r0_e31_run: str = "20261220_0404"
