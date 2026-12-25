"""Configuration of E9.4: the three encodings under the measured device statistics."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class E94Config:
    seed_base: int = 20261290
    model: str = "hermes1"
    g_min: float = 0.05
    sigma_w: float = 0.5
    R: int = 128
    C: int = 128
    m: int = 16
    c_grid: tuple = (1, 2, 3)            # checksum scale
    sign_levels: tuple = ((0.8, 0.2, 0.5), (1.0, 0.05, 0.4))      # sign device of a positive and of a negative weight, reference device
    n_arrays: int = 1000
    n_inputs: int = 1000
    half_decades: int = 12               # t/t0 = 10^(k/2), k = 0 ... 12
    contamination: float = 0.005         # half of a budget of 1 %
    n_boot: int = 2000
    level: float = 0.95
