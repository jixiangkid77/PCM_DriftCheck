"""E3.1 parameters: the healthy false-alarm backtest of E3 at ensemble scale.

Physics comes from E1Config and the configuration grid from E3Config, both
unchanged. This module holds only what E3.1 adds: the ensemble sizes, the
seed branches of the two independent ensembles, the bootstrap and the
histogram used for the confidence intervals.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E31Config"]


@dataclass(frozen=True)
class E31Config:
    # ensembles: theta0 comes from the calibration ensemble, every reported
    # rate from the evaluation ensemble; the main configuration gets 2000
    n_cal: int = 500
    n_eval: int = 500
    n_eval_main: int = 2000
    main: tuple = ("b", 0.02, 16, 1, True)  # (encoding, sigma_nu, m, c, ratio readout)
    n_mvm: int = 2000

    # seed branches (E1/E2 use 1-3, E3 5-7, E4 8); index a is the array
    branch_cal_device: int = 15
    branch_cal_inputs: int = 16
    branch_eval_device: int = 25
    branch_eval_inputs: int = 26
    branch_bootstrap: int = 27

    # confidence intervals: two-stage array bootstrap over per-array
    # histograms of z = statistic / band
    n_boot: int = 2000
    hist_lo: float = 0.25
    hist_hi: float = 4.0
    hist_bins: int = 2048  # log-spaced; z = 1 is a bin edge (bins symmetric in log z)
    ci_level: float = 0.95
    # cells of z stored per array so that every replicate can be recomputed
    window_lo: float = 0.9
    window_hi: float = 1.1

    # budget criterion: upper confidence bound of the pooled rate
    fpr_budget_ucb: float = 0.015
