"""Configuration of E15: which offset estimate, which scale over the age and which decision a check
of the checksum residual should use, on blocks and images that the earlier experiments did not see."""

from __future__ import annotations

from dataclasses import dataclass

# offset estimates: what is subtracted from the residual of an inference x
#   none    nothing
#   p1      a P, P the residual of the mean input p read at the last renewal, a = sum x / sum p
#   p4      the residual on the four leading directions of the inputs, read at the last renewal
#           (two reads per direction, its positive and its negative part)
#   rows    x . d, d (one coefficient per row) learned by ridge regression from n_learn fault-free
#           inferences at the last renewal
#   dig     the checksum column is replaced by the sum computed in digital from the stored targets
#   dig_p1  dig, minus a P as for p1
OFFSETS = ("none", "p1", "p4", "rows", "dig", "dig_p1")

# rules: (name, offset, scale, decision, limits); z is the statistic over its scale
#   scale     const  the spread measured at t0;  meas  the spread measured on n_test inferences at the
#             last renewal;  law  the spread at t0 times rho(t) from the device model (E14.1)
#   decision  mr     in each window of 100 inferences the running sum of z against its limit on either
#             side, and the sum of z^2 against its limit; the group is reported when one is passed
#             band   |z| > theta;  cusum  two-sided CUSUM of z;  comb  the band at half the nominal rate
#             together with the CUSUM; for these three a group is reported at k alarms in the window
#   limits    pool   one set for every array, from the development arrays at t0;  array  the array's own
RULES = tuple((f"{o}_{s}_mr", o, s, "mr", "pool") for o in OFFSETS for s in ("const", "meas")) + (
    ("none_const_band", "none", "const", "band", "pool"),
    ("none_meas_band", "none", "meas", "band", "pool"),
    ("p1_meas_band", "p1", "meas", "band", "pool"),
    ("p1_meas_cusum", "p1", "meas", "cusum", "pool"),
    ("none_meas_comb", "none", "meas", "comb", "pool"),
    ("p1_const_comb", "p1", "const", "comb", "pool"),
    ("p1_meas_comb", "p1", "meas", "comb", "pool"),
    ("rows_meas_comb", "rows", "meas", "comb", "pool"),
    ("p1_law_mr", "p1", "law", "mr", "pool"),
    ("none_law_mr", "none", "law", "mr", "pool"),
    ("none_const_band_array", "none", "const", "band", "array"),
    ("none_law_band_array", "none", "law", "band", "array"),
    ("p1_meas_mr_array", "p1", "meas", "mr", "array"),
    ("p1_law_comb_array", "p1", "law", "comb", "array"),
)
MAIN = "p1_meas_mr"
READS = ("state", "white")
FAULTS = ("data_line_open", "data_pair_open", "data_group8_stuck", "checksum_line_open", "checksum_device_stuck") \
    + tuple(f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1))
# sets of arrays: (name, network, tiles, images, draws)
#   dev    E14's blocks and images: limits, and the trials before the freeze
#   held   four other tiles of every layer that has more than four, and images not used before
#   plain  E14's blocks of the conventionally trained network, images not used before
SETS = (("dev", "hwa", "e14", "e14", 4), ("held", "hwa", "other", "new", 8), ("plain", "plain", "e14", "new", 4))


@dataclass(frozen=True)
class E15Config:
    seed_base: int = 20261250
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    adc_bits_data: int = 8
    adc_bits_ck: int = 10
    fs_margin: float = 1.1           # ADC full scale over the largest output of the target weights
    probe_range: float = 0.9         # share of the full scale that a probe may use
    probe_reads: int = 16            # reads averaged when the read noise is white
    directions: int = 4
    n_learn: int = 512               # fault-free inferences for the rows
    n_test: int = 256                # inferences for the spread
    ridge: float = 1e-2              # times the mean diagonal of X'X
    cal_runs: tuple = (40, 100)
    eval_runs: tuple = (8, 1000)
    design_draws: int = 16           # device draws of the law's spread of the probe difference
    fpr0: float = 0.01
    cusum_k: float = 0.35
    h_grid: tuple = (0.25, 400.0, 64)
    h_fine: int = 33
    window: int = 100
    alpha_window: float = 0.01
    first_image: int = 3000          # position in E14's permutation of the test images after its own
    n_images: int = 500
    t_primary: float = 1e4
    n_boot: int = 2000
    level: float = 0.95
    max_draws: int = 8
    workers: int = 2
