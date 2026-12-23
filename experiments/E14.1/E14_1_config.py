"""Configuration of E14.1: probe-corrected residual on the trained network, bit-true datapath."""

from __future__ import annotations

from dataclasses import dataclass

# statistics of a check:
#   r        the residual y_ck - lambda sum_j y_j of the digitized columns
#   p1       r - a P1, P1 the residual of a constant input, a = sum_i x_i / sum_i p_i
#   pj       r - a Pm, Pm the residual of the mean calibration input p, a = x . p / p . p
#   pm       r - a Pm, a = sum_i x_i / sum_i p_i (one input accumulator per tile)
#   pm_half  as pm, with Pm read at half the age
#   pm_dec   as pm, with Pm read at a tenth of the age
STATS = ("r", "p1", "pj", "pm", "pm_half", "pm_dec")

# rules: (name, statistic, kind), each calibrated on the array at t0
#   const   |z| > theta0
#   band    |z| > theta0 rho(t), rho(t) E11's law of the readout
#   bandw   |z| > theta0 rho_z(t), rho_z(t) from E11's per-value tables applied to the block's
#           weights and calibration inputs, for the statistic z, with the rounding term and, for a
#           probe read earlier, the spread of the probe difference
#   cusum   two-sided CUSUM of z / (s0 rho_z(t)), restarted after an alarm, limit h
#   comb    bandw at half the nominal rate and the CUSUM together, h set so that both keep the
#           nominal rate; either alarm restarts the CUSUM
RULES = (
    ("const_t0", "r", "const"),
    ("band", "r", "band"),
    ("bandw", "r", "bandw"),
    ("cusum_r", "r", "cusum"),
    ("bandw_p1", "p1", "bandw"),
    ("cusum_p1", "p1", "cusum"),
    ("cusum_pj", "pj", "cusum"),
    ("const_pm", "pm", "const"),
    ("bandw_pm", "pm", "bandw"),
    ("cusum_pm", "pm", "cusum"),
    ("comb_pm", "pm", "comb"),
    ("bandw_pm_half", "pm_half", "bandw"),
    ("cusum_pm_half", "pm_half", "cusum"),
    ("comb_pm_half", "pm_half", "comb"),
    ("comb_pm_dec", "pm_dec", "comb"),
)
MAIN_RULE = "comb_pm_half"
PM_RULES = ("bandw_pm", "comb_pm")        # evaluated in the state before_probe as well
PROBES = ("ones", "mean")
READOUTS = ("direct", "ratio")
READS = ("per_time", "per_inference")

# faults of one group of each array
#   line: one polarity's bit line open; pair: both; dev: one device stuck at the farther of g_min
#   and 1; dev8: eight such devices of the group; adc_b_v: bit b (7 the sign, two's complement) of
#   the ADC of one data column stuck at v; sadc_b_v: the same on one ADC shared by the group's
#   m data columns
ADC_BITS_STUCK = tuple((b, v) for b in (7, 6, 5, 4) for v in (0, 1))
FAULTS = ("data_line_open", "data_pair_open", "data_device_stuck", "data_group8_stuck",
          "checksum_line_open", "checksum_pair_open", "checksum_device_stuck") \
    + tuple(f"adc_{b}_{v}" for b, v in ADC_BITS_STUCK) + tuple(f"sadc_{b}_{v}" for b, v in ADC_BITS_STUCK)
STATES = ("after_probe", "before_probe")     # the fault appears after or before the probe in use

# accuracy
TILE_VARIANTS = ("none", "data_line_open") + tuple(f"adc_{b}_{v}" for b, v in ADC_BITS_STUCK)
TILE_LATE = ("none", "data_line_open", "adc_6_1", "adc_5_1")   # variants at the later age as well
SITE_FAULTS = ("data_line_open",) + tuple(f"adc_{b}_{v}" for b, v in ADC_BITS_STUCK)


@dataclass(frozen=True)
class E141Config:
    seed_base: int = 20261240
    network: str = "hwa"
    draws: int = 8                   # device draws per block (evaluated)
    draws_design: int = 16           # further draws: ADC full scale and the spread of probe differences
    cal_runs: tuple = (40, 100)      # calibration inferences of an array: runs x consecutive positions
    eval_runs: tuple = (8, 1000)     # evaluation inferences of an array
    adc_bits_data: int = 8
    adc_bits_ck: int = 10            # checksum columns: same full scale, step q / 4
    probe_range: float = 0.9         # share of the ADC range that the probe may use at t0
    probe_reads: int = 16            # probe reads averaged when every read is new
    fpr0: float = 0.01               # nominal rate per inference and group, every rule
    cusum_k: float = 0.35
    h_grid: tuple = (0.25, 400.0, 64)   # geometric grid of h, then a linear one inside the bracket
    h_fine: int = 33
    windows: tuple = (100, 1000)
    alpha_window: float = 0.01
    probe_alpha: float = 0.01        # nominal rate per probe comparison and group
    # accuracy
    acc_seeds: tuple = (0, 1, 2)
    acc_t: tuple = (1.0, 1e4)
    n_acc_img: int = 2000            # one fault in every tile
    n_site_img: int = 500            # one fault in the network
    n_range_img: int = 100           # calibration images for the ADC full scale of every tile
    harm: float = 0.01               # accuracy loss above which a single fault counts as harmful
    fpr_budget_ucb: float = 0.015
    t_primary: float = 1e4
    n_boot: int = 2000
    level: float = 0.95
    workers: int = 2
