"""Configuration of E6.5: the probe-corrected band and CUSUM of E14.1 in hardware."""

from __future__ import annotations

from dataclasses import dataclass

E14_1_RUN = "20261224_0223"               # arrays, thresholds, laws and probes (comb_pm, direct readout)
RULE = "comb_pm"
FAULTS = ("data_line_open", "adc_7_0", "adc_6_1", "adc_5_1", "checksum_device_stuck")
E6_1_CONTROL = {"cells": 790, "area_um2": 7333.2832, "slack_ns": 3.028}   # E6.1 log 20261220_0230
GE_UM2 = 3.7536                           # sky130_fd_sc_hd__nand2_1 area (1 GE)
LIBERTY = "synth/sky130_fd_sc_hd__tt_025C_1v80.lib"

# synthesized blocks: (tag, module, files, parameters, clocked)
VARIANTS = (
    ("checker_top_8_4_nsl5", "checker_top", ("E6/drift_checker.v", "E6/pwl_band.v", "E6/checker_top.v"),
     (("BY", 8), ("LOGM", 4), ("NSL", 5))),                                        # E6.1's checker, the control
    ("band_register", "probe_checker", ("E6.5/probe_checker.v",), (("PRB", 0), ("CUS", 0), ("DEC", 0))),
    ("probe_band", "probe_checker", ("E6.5/probe_checker.v",), (("PRB", 1), ("CUS", 0), ("DEC", 0))),
    ("probe_band_cusum", "probe_checker", ("E6.5/probe_checker.v",), (("PRB", 1), ("CUS", 1), ("DEC", 0))),
    ("probe_band_cusum_decision", "probe_checker", ("E6.5/probe_checker.v",), (("PRB", 1), ("CUS", 1), ("DEC", 1))),
    ("input_sum", "input_sum", ("E6.5/input_sum.v",), (("NP", 8),)),
)


@dataclass(frozen=True)
class E65Config:
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    bd: int = 8                      # data code
    bc: int = 10                     # checksum code
    logm: int = 4
    logk: int = 3
    wa: int = 8                      # mean input code of the inference
    wq: int = 12                     # coefficient of a group, signed
    fq: int = 7                      # its fraction bits
    fu: int = 1                      # fraction bits of the corrected residual and of the limits
    wt: int = 10                     # limits and CUSUM state
    window: int = 100
    alpha_window: float = 0.01
    rtl_cases: int = 6               # RTL simulation: arrays (every second one with an open data line)
    rtl_inferences: int = 600
    rtl_t: float = 1e4
    clock_ns: float = 10.0
    activity: float = 0.2            # transitions per clock at every input, for the power estimate
    g2_fpr: float = 0.001            # largest accepted difference of the false-alarm rate to the float rule
    seed: int = 20261244
    n_boot: int = 2000
    level: float = 0.95
    workers: int = 2
