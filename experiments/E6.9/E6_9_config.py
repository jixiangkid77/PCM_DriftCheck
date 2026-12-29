"""Configuration of E6.9: the checker with limits at a quarter of the share, the width from the variance law and inputs with both signs."""

from __future__ import annotations

from dataclasses import dataclass

from E15_config import FAULTS as FAULTS15

NETWORKS = ("resnet", "vit")
FAULTS = {"resnet": FAULTS15 + ("flip_7",), "vit": FAULTS15}                 # flip_7: bit 7 of a converter inverted in one inference of a window
E17_RUN, E172_RUN, E176_RUN = "results/E17/20261224_2358", "results/E17.2/20261225_1413", "results/E17.6/20261225_1704"
E12_9_RUN, E18_RUN = "results/E12.9/20261229_0220", "results/E18/20261228_0318"
E6_7_RUN = "results/E6.7/20261225_0725"                                       # the control: area and slack of its checker
GE_UM2 = 3.7536                           # sky130_fd_sc_hd__nand2_1 area (1 GE)
LIBERTY = "synth/sky130_fd_sc_hd__tt_025C_1v80.lib"
# synthesized blocks: (tag, module, files, parameters)
VARIANTS = (
    ("window_checker_E6.7", "window_checker", ("E6.7/window_checker.v",), ()),               # the control
    ("window_checker", "window_checker", ("E6.9/window_checker.v",), ()),
    ("window_checker_4", "window_checker", ("E6.9/window_checker.v",), (("LOGK", 2),)),      # tiles of the first stage: 4 groups
    ("input_sum_E6.5", "input_sum", ("E6.5/input_sum.v",), (("NP", 8),)),                    # the control
    ("input_sum", "input_sum", ("E6.9/input_sum.v",), (("NP", 8),)),
)
# self-test at a renewal, one window each: (kind, share of the limit is the first or the second of a pair of SHARES, sign)
SELF_TEST = (("mean", 0, 1), ("mean", 0, -1), ("mean", 1, 1), ("mean", 1, -1), ("square", 0, 1), ("square", 1, 1), ("one", 0, 1), ("one", 1, -1))
SHARES = ((0.85, 1.15), (0.95, 1.05))     # share that has to stay silent, share that has to be reported
# windows for the faults of the registers, one after another; in every group: no fault, bit 6 or 5 of a converter at 1, bit 7 inverted once
WINDOWS = ("none", "none", "adc_6_1", "adc_5_1", "flip_7", "none")


@dataclass(frozen=True)
class E69Config:
    seed: int = 20261311
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    first_chip: int = 8              # of the ResNet-18: chips of E17.2 and E17.6
    chips: int = 9
    vit_chips: int = 8               # of the transformer: chips of E18
    logm: int = 4
    logk: int = 3
    bd: int = 8                      # data code
    bc: int = 10                     # checksum code
    wa: int = 9                      # mean input code of the inference, signed
    wp: int = 8                      # a, the reciprocal of the width
    wb: int = 11                     # b, the probe term, signed
    fa: int = 8                      # their fraction bits
    fz: int = 2                      # fraction bits of z (statistic over width)
    wz: int = 8                      # z, signed, saturated
    ws: int = 12                     # running sum, signed, saturated
    wq: int = 15                     # sum of squares, saturated
    window: int = 100
    rtl_cases: int = 8               # RTL simulation: an array per stage and per kind of matrix, every second one with a faulty converter
    rtl_inferences: int = 600
    rtl_t: float = 1e4
    clock_ns: float = 10.0
    activity: float = 0.2            # transitions per clock at every input, for the power estimate
    g2_rate: float = 0.001           # largest accepted difference of the rate of the healthy windows to the float rule
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
