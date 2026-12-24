"""Configuration of E12.3: E12.2's comparison in the running network of E17, with limits per stage, a second
confirmation before a fault is declared, and a monitor of the converter bits with a short window."""

from __future__ import annotations

from dataclasses import dataclass

# policies; a report is followed by a check: the 16 data columns and the checksum column of the group recomputed from
# the stored weights for the next n_verify inferences. A group that fails is caught; it is declared faulty if it
# fails again in a second check of n_verify inferences that starts delay inferences after the first
#   online_p1        E17's rule p1_shrunk, limits per stage, windows of 100 inferences
#   online_dig       the same with the checksum formed in digital (E17's dig_p1_shrunk)
#   periodic         one inference of every group recomputed every period_check inferences
#   probe            the probe read every period_probe inferences and compared with that of the last renewal
#   bits_1000, bits_100   a bit (7 to 4) of a data converter that kept one value over 1000 or 100 inferences although
#                    it took both often enough in the test inferences of the renewal
#   probe+bits       probe and bits_100;  online_p1+probe   the rule and the probe
POLICIES = ("online_p1", "online_dig", "periodic", "probe", "bits_1000", "bits_100", "probe+bits", "online_p1+probe")
MAIN = "online_p1+probe"
FAULTS = ("data_line_open", "data_line_half", "data_dead", "data_short", "data_group8_stuck", "adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1",
          "adc_5_0", "adc_5_1", "adc_4_0", "adc_4_1", "offset_8", "checksum_line_open", "checksum_device_stuck")
BURSTS = (50, 100, 200, 500)
BURST_FAULTS = ("data_line_open", "adc_7_1", "adc_6_1", "adc_5_1")
E17_RUN = "results/E17/20261224_2358"
RENEWAL_LIMITS = "results/E14.2/20261224_1521/renewal_limits.csv"


@dataclass(frozen=True)
class E123Config:
    seed_base: int = 20261261
    t: tuple = (1.0, 1e2, 1e4)
    chips: int = 8                   # chips of E17 for the healthy groups
    fault_chips: int = 4             # and for the faults
    n_verify: int = 8
    delay: int = 1000
    alpha_verify: float = 0.001      # healthy groups that fail a check at any time
    alpha_check: float = 0.001       # the same for the single inference of a periodic check
    period_check: int = 441
    period_probe: int = 1000
    bit_windows: tuple = (1000, 100)
    alpha_bits: float = 0.0075       # healthy group windows reported by a monitor, as by the two limits of the rule
    horizon: tuple = (100, 1000, 6000)
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
