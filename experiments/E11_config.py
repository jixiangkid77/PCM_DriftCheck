"""E11 parameters: false-alarm control under measurement-fitted PCM statistics.

Arrays, devices, inputs, residuals and the band are those of E9; the
calibration arrays and, for the variants that reproduce E9, the evaluation
arrays are the first ones of the E9 ensembles, drawn from the same streams. A
fresh evaluation ensemble of the main model carries the primary claims. This
module holds only what E11 adds.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E11Config", "VARIANTS", "RULES", "READS"]

# (variant, device model of the data, g_min, evaluation arrays, evaluation branch, device model of the laws)
VARIANTS = (
    ("hermes1", "hermes1", 0.05, 1000, 41, "hermes1"),             # main model, the E9 arrays
    ("hermes1_fresh", "hermes1", 0.05, 1000, 42, "hermes1"),       # main model, a fresh ensemble
    ("hermes2", "hermes2", 0.05, 500, 41, "hermes2"),
    ("pcmlike", "pcmlike", 0.05, 500, 41, "pcmlike"),
    ("hermes1_gmin0", "hermes1", 0.0, 500, 41, "hermes1"),
    ("hermes2_data_hermes1_laws", "hermes2", 0.05, 500, 41, "hermes1"),   # laws from another model
)

# read noise: drawn once per time point (one read state shared by every inference and the probe)
# or anew for every inference and for the probe (E9's conditional Gaussian)
READS = ("per_time", "per_inference")

# decision rules: (name, readout, number of reference cells, kind)
#   band      f(t) = theta rho(t), rho from the variance law of the readout (E9)
#   mixq      ratio readout, threshold factor from the scale mixture of s and the t0 law of the
#             direct statistic of the class (mixq: band; mixq_ref, mixq_probe, mixq_refprobe)
#   innorm    band divided by ||x||_2 / sqrt(R/3) per inference
#   group     band times theta_g, the (1 - FPR0) quantile of the group's residuals at a separate
#             t0 read
#   mean      band on the residual minus its mean predicted from the weights (value part)
#   ref       band on the residual minus its prediction from row defects measured at t0
#   probe     band on the residual minus mean(x) times the residual of an all-ones probe input
#   refprobe  the remainder after the t0 prediction, centered with the probe
#   digital   direct readout with the checksum computed digitally from the weights
RULES = (
    ("band_direct", "direct", 0, "band"),
    ("band_ratio", "ratio", 1, "band"),
    ("band_ratio_K2", "ratio", 2, "band"),
    ("band_ratio_K4", "ratio", 4, "band"),
    ("band_ratio_K8", "ratio", 8, "band"),
    ("band_ratio_K16", "ratio", 16, "band"),
    ("band_ratio_K32", "ratio", 32, "band"),
    ("mixq_ratio", "ratio", 1, "mixq"),
    ("innorm_direct", "direct", 0, "innorm"),
    ("innorm_ratio", "ratio", 1, "innorm"),
    ("group_direct", "direct", 0, "group"),
    ("group_ratio", "ratio", 1, "group"),
    ("mean_direct", "direct", 0, "mean"),
    ("mean_ratio", "ratio", 1, "mean"),
    ("ref_direct", "direct", 0, "ref"),
    ("ref_ratio", "ratio", 1, "ref"),
    ("mixq_ref_ratio", "ratio", 1, "mixq_ref"),
    ("probe_direct", "direct", 0, "probe"),
    ("probe_ratio", "ratio", 1, "probe"),
    ("mixq_probe_ratio", "ratio", 1, "mixq_probe"),
    ("refprobe_direct", "direct", 0, "refprobe"),
    ("refprobe_ratio", "ratio", 1, "refprobe"),
    ("mixq_refprobe_ratio", "ratio", 1, "mixq_refprobe"),
    ("digital_direct", "direct", 0, "digital"),
)


@dataclass(frozen=True)
class E11Config:
    m: int = 16
    c: int = 1
    n_cal: int = 500
    fpr0: float = 0.01

    # extra draws per array, from SeedSequence([seed_base, branch, m, c, array]) spawned into seven
    # generators: extra reference cells, the t0 measurement read, the group-calibration inputs,
    # the reads of the extra reference cells, the probe read noise, the group-calibration reads,
    # the independent part of the read noise of the digital checksum rule (per inference)
    seed_base: int = 20261225
    branch_extra_cal: int = 71
    branch_extra_eval: int = 81          # 81 + (evaluation branch - 41) for every evaluation ensemble
    k_max: int = 32                      # reference cells per array (nested sets K = 1, 2, 4, ...)
    n_group_cal: int = 2000              # group-calibration inferences per array at t0

    # bootstrap weights over the calibration and evaluation arrays (shared by every rule of a
    # variant): SeedSequence([seed_base, branch_bootstrap, variant index])
    branch_bootstrap: int = 91

    # laws: E[s_K^2] and the law of s by Monte Carlo over reference cells
    law_seed_ref: int = 20261226
    n_ref_mc: int = 200_000
    mix_c_lo: float = 0.05               # bisection range and steps for the mixture factor c(t)
    mix_c_hi: float = 1000.0
    mix_steps: int = 60
    law_rows: int = 400_000              # weight rows for the laws of the prediction rules
    law_tol_probe: float = 0.02          # law check tolerance for the probe classes (others: E9's 5 %)

    # faults for the detection rates (group 0 of every evaluation array; device faults in row 0,
    # stuck at the farther of g_min and g_max from the device's target)
    faults: tuple = ("checksum_column_open", "data_column_open", "checksum_device_stuck", "data_device_stuck")
    latency_n: tuple = (10, 100, 1000)   # inferences for the latency columns

    # contrasts with BCa intervals: every rule against these
    contrast_bases: tuple = ("band_ratio", "band_direct")

    # primary claims, fixed before the run: these rules against band_ratio, false-alarm rate, on
    # the fresh ensemble with both read-noise treatments, at the last time point, Holm-adjusted
    # over the eight tests; budget: upper bounds at most fpr_hi and lower bounds at least fpr_lo
    primary_rules: tuple = ("mixq_ratio", "band_ratio_K8", "probe_direct", "refprobe_direct")
    primary_variant: str = "hermes1_fresh"
    fpr_lo: float = 0.005
