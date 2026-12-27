"""E9.5 parameters: exact equality at every output resolution under the measured device statistics."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E95Config", "MODELS_USED", "READOUTS", "TREATMENTS", "FAULTS"]

# device models at m = 16, c = 1, as in E9: (name, device model, smallest conductance)
MODELS_USED = (("hermes1", "hermes1", 0.05), ("hermes2", "hermes2", 0.05), ("pcmlike", "pcmlike", 0.05), ("hermes1_gmin0", "hermes1", 0.0))
READOUTS = ("direct", "ratio")
TREATMENTS = ("per_time", "per_inference", "converted")      # one read per age, a new read per inference, one read and converted data outputs

# persistent faults of group 0 (one read per age): (name, place, deviation of the read conductance)
FAULTS = (("data_column_open", "data", None), ("checksum_column_open", "checksum", None), ("data_offset_1", "data", 1.0),
          ("checksum_offset_0.3", "checksum", 0.3), ("checksum_offset_1", "checksum", 1.0))


@dataclass(frozen=True)
class E95Config:
    e9_run: str = "results/E9/20261220_0518"
    m: int = 16
    c: int = 1
    bits: tuple = tuple(range(1, 13))
    bits_main: tuple = (6, 8, 10)
    n_cal: int = 500                       # calibration arrays of E9 (branch 31)
    n_eval: int = 500                      # evaluation arrays of E9 (branch 41)
    budget: float = 0.01
    window: int = 100
    bins: int = 6000                       # histogram of |z| in units of the spread of the law
    bin_top: float = 12.0
    seed_base: int = 20261350              # position of the offsets, split of the read noise, bootstrap
    n_boot: int = 2000
    level: float = 0.95
    workers: int = 2
