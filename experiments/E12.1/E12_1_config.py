"""Configuration of E12.1: verification after the alarms of the probe-corrected rules, on the arrays
of E14.1."""

from __future__ import annotations

from dataclasses import dataclass

E14_1_RUN = "20261224_0223"          # arrays, limits, laws, probes and thresholds of this run

SOURCES = ("band", "bandw_pm", "comb_pm", "comb_pm_half")      # rules of E14.1 that raise the alarms
#   alarm   every alarm of a group is verified
#   window  a group is verified when k of its last 100 inferences raised an alarm; the count then restarts
TRIGGERS = ("alarm", "window")
#   columns  the 17 column outputs of the group on this inference against the stored weights
#   probe    both probes read again and compared with their residuals of half the age
#   both     the two together; the group fails if either does
CHECKS = ("columns", "probe", "both")
FAULTS = ("data_line_open", "data_pair_open", "data_device_stuck", "checksum_pair_open", "checksum_device_stuck",
          "adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1", "adc_5_0", "adc_5_1", "adc_4_0", "adc_4_1")


@dataclass(frozen=True)
class E121Config:
    seed_base: int = 20261242
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    readout: str = "direct"
    alpha_v: float = 1e-3            # verification false-positive budget per group
    alpha_window: float = 0.01       # k of the window trigger, from E14.1's calibration runs
    window: int = 100
    t_primary: float = 1e4
    n_boot: int = 2000
    level: float = 0.95
    workers: int = 2
