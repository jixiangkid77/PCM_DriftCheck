"""Configuration of E6.3: the block-aware band (E14's bandw) in hardware, a writable band table."""

from __future__ import annotations

from dataclasses import dataclass

E14_RUN = "results/E14/20261221_0007"     # blocks, theta0 and rho_w of E14 (bandw_direct)
E6_4_RUN = "results/E6.4/20261220_1914"   # 8-bit design: theta0_code, WR
E6_1_CONTROL = {"cells": 790, "area_um2": 7333.2832, "slack_ns": 3.028}   # E6.1 log 20261220_0230
NSL_GRID = (3, 4, 5)                      # 8, 16 and 32 segments of ln t
GE_UM2 = 3.7536                           # sky130_fd_sc_hd__nand2_1 area (1 GE)


@dataclass(frozen=True)
class E63Config:
    t_max_rel: float = 1e6                # horizon of the measured model (E11's grid)
    n_fine: int = 129                     # points uniform in ln t for the error (nodes of 8, 16, 32 segments)
    read: str = "per_time"                # E14's main read treatment
    by: int = 8                           # E6.1's checker widths
    logm: int = 4
    ub: int = 8
    fb_grid: tuple = (3, 5)               # threshold fraction bits: E6's 3, and 2 more
    eps_f_target: float = 0.02            # E6's PWL error target
    z0: float = 2.5758293035489004        # two-sided 1 % point of the normal (E6's dFPR prediction)
    rtl_blocks: int = 3                   # tables per network simulated in RTL (first, middle, last block)
    y_amp_data: int = 4                   # RTL vectors: data codes in [-4, 4], checksum codes in [-3, 3]
    y_amp_ck: int = 3
    seed: int = 20261239
    clock_ns: float = 10.0
