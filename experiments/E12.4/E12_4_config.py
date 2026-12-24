"""Configuration of E12.4: healthy groups declared faulty in continuous operation, a second check on stored inferences, and
test reads every 100 inferences as an alternative to the checksum."""

from __future__ import annotations

from dataclasses import dataclass

# policies
#   online_p1   E17's rule p1_shrunk, limits per stage (as in E12.3)
#   tests_100   every period_tests inferences three reads: the probe input, and two references at the converters of the data
#               columns, codes REFERENCES, in which every bit takes both values. A group is reported when the probe code of
#               one of its data columns moved from that of the last renewal, after one common factor, by more than a limit, or
#               a reference is read wrong by more than reference_steps. It uses no checksum column
#   both        either of them
POLICIES = ("online_p1", "tests_100", "both")
REFERENCES = (85, -86)
# second check of a group that failed the first, delay inferences after the report:
#   short    8 inferences in use, as in E12.3
#   stored   the 256 test inferences of the last renewal once more: rms error of a column over that at the renewal
#   twice    both of them
SECOND = ("short", "stored", "twice")
FAULTS = ("data_line_open", "data_line_half", "data_dead", "data_short", "data_group8_stuck", "adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1",
          "adc_5_0", "adc_5_1", "adc_4_0", "adc_4_1", "offset_8", "checksum_line_open", "checksum_device_stuck")      # E12.3's
BURSTS = (50, 100, 200, 500)
BURST_FAULTS = ("data_line_open", "adc_7_1", "adc_6_1", "adc_5_1")
E17_RUN = "results/E17/20261224_2358"
E123_RUN = "results/E12.3/20261225_0145"


@dataclass(frozen=True)
class E124Config:
    seed_base: int = 20261267
    t: tuple = (1.0, 1e2, 1e4)
    chips: int = 8                   # E17's chips
    fault_chips: int = 4
    first_image: int = 5628          # position in E14's permutation of the test images: none of them used before
    pool: int = 4000                 # images from there on, taken in turn by the chips
    images: int = 1000               # per chip
    segments: int = 4                # parts of them with a read state of their own
    n_verify: int = 8
    delay: int = 1000
    alpha_stored: float = 0.001      # healthy groups that fail the check on the stored inferences
    dev_states: int = 4              # read states per development array and age for this limit
    alpha_probe: float = 0.0075      # healthy groups reported by one read of the probe
    period_tests: int = 100
    reference_steps: float = 4.0
    horizon: tuple = (100, 1000, 6000)
    images_per_second: float = 30.0
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
