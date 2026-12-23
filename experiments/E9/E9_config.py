"""E9 parameters: the band under measurement-fitted PCM statistics.

The device models are those of `pcm_drift.devices` (aihwkit 1.2.0 formulas).
The array, inputs, residual and decision rule are those of E3/E3.1 with the
differential encoding; only the cells are different devices.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E9Config", "VARIANTS"]

# (variant name, device model, g_min of the mapping, (m, c) pairs)
GRID = tuple((m, c) for m in (8, 16, 32) for c in (1, 2, 3))
VARIANTS = (
    ("hermes1", "hermes1", 0.05, GRID),          # main model, full grid
    ("hermes2", "hermes2", 0.05, ((16, 1),)),    # sensitivity: two devices per polarity
    ("pcmlike", "pcmlike", 0.05, ((16, 1),)),    # sensitivity: the earlier IBM model
    ("hermes1_gmin0", "hermes1", 0.0, ((16, 1),)),  # sensitivity: RESET device at 0
)


@dataclass(frozen=True)
class E9Config:
    # array and inputs (as E1/E3)
    R: int = 128
    C: int = 128
    w_sigma: float = 0.5
    n_mvm: int = 2000
    g_ref: float = 0.5           # target of the ratio reference cell

    # time axis: t/t0 = 10^0 ... 10^k, k the smallest with t0 10^k >= horizon
    horizon_s: float = 2.0e8     # 6.3 years

    # ensembles
    n_cal: int = 500
    n_eval: int = 500
    n_eval_main: int = 2000
    main: tuple = ("hermes1", 16, 1)

    # decision rule
    fpr0: float = 0.01
    readouts: tuple = ("direct", "ratio")
    read_modes: tuple = ("per_time", "per_inference", "off")

    # seeds: arrays SeedSequence([seed_base, branch, m, c, array]); bootstrap weights
    # SeedSequence([seed_base, branch_bootstrap, m, c]); evaluation weights of the rows on the
    # first n_eval arrays of the main cell and of the variant contrasts
    # SeedSequence([seed_base, branch_contrast, m, c])
    seed_base: int = 20261220
    branch_cal: int = 31
    branch_eval: int = 41
    branch_bootstrap: int = 51
    branch_contrast: int = 52
    law_seed: int = 20261221     # Monte Carlo rows of the value part

    # intervals (as E3.1)
    n_boot: int = 2000
    hist_lo: float = 0.25
    hist_hi: float = 4.0
    hist_bins: int = 2048
    window_lo: float = 0.9
    window_hi: float = 1.1
    ci_level: float = 0.95
    fpr_budget_ucb: float = 0.015

    # analytic law
    law_rows: int = 400_000
    law_tol_rel: float = 0.05    # |sigma_model / sigma_sim - 1| above this is flagged
