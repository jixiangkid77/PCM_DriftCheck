"""Configuration of E6.7: the rule of E17 in hardware: limits per stage of the network, a limit on a single inference,
faults in the registers and the self-test."""

from __future__ import annotations

from dataclasses import dataclass

FAULTS = ("data_line_open", "adc_7_0", "adc_6_1", "adc_5_1", "checksum_device_stuck", "flip_7")
E6_1_CONTROL = {"cells": 790, "area_um2": 7333.2832, "slack_ns": 3.028}   # E6.1 log 20261220_0230
GE_UM2 = 3.7536                           # sky130_fd_sc_hd__nand2_1 area (1 GE)
LIBERTY = "synth/sky130_fd_sc_hd__tt_025C_1v80.lib"
E17_RUN = "results/E17/20261224_2358"
# synthesized blocks: (tag, module, files, parameters)
VARIANTS = (
    ("checker_top_8_4_nsl5", "checker_top", ("E6/drift_checker.v", "E6/pwl_band.v", "E6/checker_top.v"),
     (("BY", 8), ("LOGM", 4), ("NSL", 5))),                                        # E6.1's checker, the control
    ("window_checker", "window_checker", ("E6.7/window_checker.v",), ()),
    ("window_checker_4", "window_checker", ("E6.7/window_checker.v",), (("LOGK", 2),)),      # tiles of the first stage: 4 groups
    ("input_sum", "input_sum", ("E6.5/input_sum.v",), (("NP", 8),)),
)
# self-test at a renewal, E6.6's six windows and two with one residual that is not zero:
# (kind, share of the limit, sign, report expected at the end of the window)
SELF_TEST = (("mean", 0.85, 1, False), ("mean", 0.85, -1, False), ("mean", 1.15, 1, True), ("mean", 1.15, -1, True),
             ("square", 0.85, 1, False), ("square", 1.15, 1, True), ("one", 0.85, 1, False), ("one", 1.15, -1, True))


@dataclass(frozen=True)
class E67Config:
    t: tuple = (1.0, 1e2, 1e4)
    chips: int = 4                   # the first chips of E17's evaluation
    logm: int = 4
    logk: int = 3
    bd: int = 8                      # data code
    bc: int = 10                     # checksum code
    wa: int = 8                      # mean input code of the inference
    wp: int = 8                      # a, the reciprocal of the spread
    wb: int = 10                     # b, the probe term, signed
    fa: int = 8                      # their fraction bits
    fz: int = 2                      # fraction bits of z (statistic over spread)
    wz: int = 8                      # z, signed, saturated
    ws: int = 11                     # running sum, signed, saturated
    wq: int = 14                     # sum of squares, saturated
    window: int = 100
    rtl_cases: int = 8               # RTL simulation: two arrays per stage (every second one with a faulty converter)
    rtl_inferences: int = 600
    rtl_t: float = 1e4
    stuck_inferences: int = 200      # register faults: inferences without and with a faulty converter in every group
    clock_ns: float = 10.0
    activity: float = 0.2            # transitions per clock at every input, for the power estimate
    g2_rate: float = 0.001           # largest accepted difference of the window rate to the float rule
    seed: int = 20261266
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
