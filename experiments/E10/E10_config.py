"""E10 parameters: the detection bound that holds for every decision rule.

Arrays, mapping and device models are those of E9 (measured statistics) and of
E1 to E8 (provisional statistics, encoding b). This module holds only what
E10 adds.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E10Config", "MODEL_CASES", "DESIGNS"]

# (case name, statistics, device model or sigma_nu, g_min)
MODEL_CASES = (
    ("hermes1", "measured", "hermes1", 0.05),        # main model
    ("hermes2", "measured", "hermes2", 0.05),
    ("pcmlike", "measured", "pcmlike", 0.05),
    ("hermes1_gmin0", "measured", "hermes1", 0.0),
    ("prov_s0.005", "provisional", 0.005, None),
    ("prov_s0.01", "provisional", 0.01, None),
    ("prov_s0.02", "provisional", 0.02, None),
    ("prov_s0.04", "provisional", 0.04, None),
)

# design measures on the main model: (name, m, c, k checksum columns averaged, digital checksum)
DESIGNS = (
    ("m16_c1", 16, 1, 1, False),                     # reference design (the paper's main configuration)
    ("m16_c2", 16, 2, 1, False),
    ("m16_c3", 16, 3, 1, False),
    ("m1_c1", 1, 1, 1, False),                       # m = 1: every column duplicated
    ("m2_c1", 2, 1, 1, False),
    ("m4_c1", 4, 1, 1, False),
    ("m8_c1", 8, 1, 1, False),
    ("m32_c1", 32, 1, 1, False),
    ("m16_c1_k2", 16, 1, 2, False),
    ("m16_c1_k4", 16, 1, 4, False),
    ("m16_c1_k8", 16, 1, 8, False),
    ("m16_c1_digital", 16, 1, 1, True),              # checksum computed exactly in digital logic
    ("m1_c1_digital", 1, 1, 1, True),                # digital copy of every column: the limit
)


@dataclass(frozen=True)
class E10Config:
    R: int = 128
    C: int = 128
    w_sigma: float = 0.5
    m: int = 16
    c: int = 1
    alpha: float = 0.01                 # per group and decision (FPR0)
    alphas: tuple = (1e-4, 1e-3, 1e-2, 0.05, 0.1)
    target_power: float = 0.90          # d_min: detection probability to reach
    n_obs: tuple = (1, 5, 20, 64, 128)  # N*: inferences seen after the fault (Gaussian model)
    horizon_s: float = 2.0e8            # measured models: as E9
    prov_t_rel: tuple = tuple(10.0 ** k for k in range(9))   # provisional: as E1 to E8

    # arrays: the weights of the first evaluation arrays of E9 (first draw of the device
    # generator of SeedSequence([20261220, 41, 16, 1, a]))
    e9_seed_base: int = 20261220
    e9_branch_eval: int = 41
    n_arrays_gauss: int = 50            # Gaussian known-row bound: every row and group of these arrays
    n_arrays_law: int = 10              # bound from the sampled-device law: every row of group 0
    n_arrays_obs: int = 20              # finite observation: group 0 of these arrays
    n_x: int = 50                       # input draws per group for the finite observation
    n_arrays_stuck: int = 5             # stuck-at faults: every row of group 0 of these arrays

    # row law: pair densities from sampled device pairs
    seed_base: int = 20261224
    branch_table: int = 64
    branch_obs: int = 62
    branch_stuck: int = 65
    branch_check: int = 63
    n_v_table: int = 321                # stored values -1 ... 1 of the pair table (161 values of |v|)
    n_dev: int = 1_000_000              # sampled device pairs per table value and time point
    dx_per_sigma: float = 40.0          # grid spacing: median row spread / dx_per_sigma
    half_range_sigma: float = 12.0      # grid half-range: this many of the largest pair or row spread, plus shifts
    window_sigma: float = 12.0          # test window per row: |x| <= window_sigma sigma_i + shift
    cap_sigma: float = 15.0             # shifts above cap_sigma sigma_i count as detected
    stuck_range: float = 1.2            # grid and window allowance for the stuck-at shifts (|shift| <= 1)
    d_grid: tuple = tuple(round(0.05 * 500.0 ** (i / 23), 12) for i in range(24))   # a / sigma_med, 0.05 ... 25

    # pre-fault reference and two read states after the fault (Gaussian model)
    ref_t1: tuple = ("t0", "decade")    # t1 = t0, or t1 = t / 10
    ref_rho: tuple = ("0", "F", "1")    # read draws at t1 and t: independent, F(t1)/F(t), identical

    # simulation check of the row law (sampling whole rows)
    # (case, design, read setting)
    check_jobs: tuple = (("hermes1", "m16_c1", "one_read"), ("hermes2", "m16_c1", "one_read"),
                         ("pcmlike", "m16_c1", "one_read"), ("hermes1_gmin0", "m16_c1", "one_read"),
                         ("prov_s0.02", "m16_c1", "one_read"), ("prov_s0.04", "m16_c1", "one_read"),
                         ("hermes1", "m1_c1", "one_read"), ("hermes1", "m4_c1", "one_read"),
                         ("hermes1", "m16_c3", "one_read"), ("hermes1", "m16_c1_k4", "one_read"),
                         ("hermes1", "m16_c1_digital", "one_read"), ("hermes1", "m1_c1_digital", "one_read"),
                         ("hermes1", "m16_c1", "no_read"))
    check_arrays: int = 10
    check_reps: int = 500
    check_alphas: tuple = (0.01, 0.001)  # false-alarm rates of the most powerful test checked
    check_z: float = 4.0                # tolerance: max(check_z binomial standard errors, check_rel_tol)
    check_rel_tol: float = 0.05
    check_strata: tuple = (0.05, 0.1, 0.2)    # |U| strata edges for the 0.5 % tail shares
    check_z_strata: float = 4.5

    # table spacing: the averaged bound with the table spacing halved (same device samples)
    conv_points: tuple = (("hermes1", "m16_c1", 1.0), ("hermes1", "m16_c1", 1e6),
                          ("hermes1_gmin0", "m16_c1", 1.0), ("hermes1_gmin0", "m16_c1", 1e6),
                          ("pcmlike", "m16_c1", 1e7), ("prov_s0.02", "m16_c1", 1e8),
                          ("prov_s0.04", "m16_c1", 1e8), ("hermes1", "m4_c1", 1e6))
    conv_tol: float = 0.01              # relative change of the averaged bound allowed, every alpha

    # quadrature for the moments (as the E9 law)
    n_z: int = 1601
    z_max: float = 8.0
    n_v: int = 4001
