"""Configuration of E12: the cost of verification after an alarm, and the time to find a fault."""

from __future__ import annotations

from dataclasses import dataclass

READS = ("per_time", "per_inference")
FAULTS = ("checksum_column_open", "data_column_open", "checksum_device_stuck", "data_device_stuck")
COLUMN_TYPES = ("data", "checksum")
REFRESH_WINDOWS = (1, 10, 100)      # inferences watched after a refresh
GOLDEN = ("weights", "readback")    # golden values: the stored weights; a readback of the programmed devices


@dataclass(frozen=True)
class E12Config:
    seed_base: int = 20261238
    variant: str = "hermes1"        # E11's main variant: model, g_min, arrays (E9's branches 31 and 41)
    m: int = 16
    c: int = 1
    n_cal: int = 500                # calibration arrays of the verification tolerance
    n_eval: int = 1000              # evaluation arrays (E11's evaluation arrays of hermes1)
    alpha_v: float = 1e-3           # verification false-positive budget per group
    n_mc: int = 400                 # Monte Carlo draws per array for the refresh policy
    n_boot: int = 2000
    level: float = 0.95
