"""Configuration of E12.2: how long a fault stays unfound, and at what cost, with the rule of E15.1,
with column checks at regular intervals, with repeated probe reads and with a monitor of the
converter bits."""

from __future__ import annotations

from dataclasses import dataclass

# policies; every report is followed by a verification of the group: its 16 data columns and the checksum
# column recomputed from the stored weights for the next n_verify inferences
#   online_p1, online_rows   E15.1's rule p1_shrunk or rows_shrunk in windows of 100 inferences
#   periodic                 one inference of every group recomputed every period_check inferences,
#                            the products of online_p1; periodic_quarter: at a quarter of them
#   probe                    the probe read every period_probe inferences and compared with that of the
#                            last renewal (E14.2's comparisons probe and column)
#   online_p1+probe          the rule and the probe
#   bits                     a bit (7 to 4) of a data converter that kept one value over 1000 inferences
#                            although it took both in the test inferences of the renewal
#   probe+bits               both of these: no checksum in use
POLICIES = ("online_p1", "online_rows", "periodic", "periodic_quarter", "probe", "bits", "probe+bits", "online_p1+probe")
MAIN = "online_p1+probe"
FAULTS = ("data_line_open", "data_line_half", "data_dead", "data_short", "data_group8_stuck", "adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1",
          "adc_5_0", "adc_5_1", "adc_4_0", "adc_4_1", "offset_8", "checksum_line_open", "checksum_device_stuck")
BURSTS = (50, 100, 200, 500)        # inferences during which an intermittent fault is present
BURST_FAULTS = ("data_line_open", "adc_7_1", "adc_6_1", "adc_5_1")
LIMITS = "results/E15.1/20261224_1428/limits.csv"
RENEWAL_LIMITS = "results/E14.2/20261224_1521/renewal_limits.csv"


@dataclass(frozen=True)
class E122Config:
    seed_base: int = 20261254
    t: tuple = (1.0, 1e2, 1e4)
    draws: int = 4
    n_verify: int = 8
    alpha_verify: float = 0.001      # healthy groups that fail a check
    alpha_check: float = 0.001       # the same for the single inference of a periodic check
    period_check: int = 441          # 2048 products per check and group: 4.6 per inference and group
    period_probe: int = 1000
    bit_window: int = 1000
    alpha_bits: float = 0.01         # healthy arrays reported per window by the monitor
    horizon: tuple = (100, 1000, 8000)
    t_primary: float = 1e4
    n_boot: int = 2000
    level: float = 0.95
    workers: int = 2
