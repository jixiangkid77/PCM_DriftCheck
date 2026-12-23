"""E8.4 parameters: the transient of E8.1 (excess alarms after a fault appears within a stream)
on the calibration and evaluation arrays of E3.1, with intervals, a detectable large fault and
the rules of E8.3.

Physics (`E1Config`), the arrays (`E3_1_backtest_scale.build_array`, branches 15/16 and 25/26),
the laws of the band and the probe (`E3_2_ratio_robustness.build_laws`), the rule definitions and
the CUSUM and EWMA helpers (`E8_3_rule_comparison`) are unchanged. This module holds only what
E8.4 adds.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E84Config", "RULES", "READOUTS", "FAULTS", "FORMS"]

READOUTS = ("ratio", "direct")

# rules of E8.3 that see a fault appearing within a stream differently: the band (no state), the probe of
# the same time point read before the fault, the EWMA rules started from their healthy steady state, the
# CUSUM rules on the probe statistic started at 0 when the fault appears
RULES = ("band", "probe", "ewma_g6", "ewma_g10", "ewma_p6", "ewma_p10", "cusum_probe", "cusum_probe_k1")

# faults: E4's one-device fault of E8.1 (delta 0.3 and 0.95, 2000 positions each), and a fault the band
# detects at t0 (the checksum output of group 0 of every evaluation array reads 0)
FAULTS = (("device_0.3", "device", 0.3), ("device_0.95", "device", 0.95),
          ("checksum_column_open", "column", 0.0))

# forms of appearance: abrupt at the first inference, or a linear ramp over T inferences (E8.1's
# T = 4 * 2^s for the two EWMA shifts)
FORMS = (("abrupt", 0), ("ramp256", 256), ("ramp4096", 4096))


@dataclass(frozen=True)
class E84Config:
    sigma_nu: float = 0.02
    m: int = 16
    c: int = 1
    n_cal: int = 500
    n_eval: int = 500
    t_list: tuple = (1.0, 1e2, 1e4)

    ewma_shifts: tuple = (6, 10)
    ewma_passes: int = 3                 # E8: three circular passes for the steady state
    passes: int = 3                      # horizon: three circular passes of the 2000 inferences
    cusum_k: float = 0.35
    cusum_k_large: float = 1.0
    h_bisect: int = 50
    h_min: float = 0.3
    h_max: float = 200.0

    # windows of the excess trajectory (inferences after the fault appears) and the points of the
    # cumulative excess
    windows: tuple = ((0, 16), (16, 64), (64, 256), (256, 1024), (1024, 4096), (4096, 6000))
    cum_points: tuple = (16, 64, 256, 1024, 4096, 6000)

    # extra draws: SeedSequence([seed_base, branch]) for the fault positions and the bootstrap weights
    seed_base: int = 20261233
    branch_fault: int = 87
    branch_bootstrap: int = 88
    n_trials: int = 2000
    chunk: int = 500

    # reproduction
    r0_e83_run: str = "20261220_1605"
    r0_e31_run: str = "20261220_0404"
