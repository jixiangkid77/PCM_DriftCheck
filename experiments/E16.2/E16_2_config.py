"""Configuration of E16.2: noise of the conversions, line resistance and an 8-bit checksum converter with the check of
E17."""

from __future__ import annotations

from dataclasses import dataclass

# what differs from E17's arrays (arm timed); keys of E16 and
#   out_noise   rms noise of every conversion, new in each inference, in steps of the data converters (the 10-bit converter of
#               a checksum column has the full scale of the data converters, so its noise is as large in volts)
#   line        a column's line has a resistance: the far row sees its voltage reduced by this share when every input of the
#               tile is at its maximum and every device at the mean conductance; first order, by row and column
#   ck_bits     bits of the checksum converter at the same full scale
#   zero_reads  number of reads of the zero input that are averaged (E16: one)
T_ = {"noise_corr": (0.65, 0.0)}
CONDITIONS = (
    ("base", {**T_}),
    ("noise_05", {**T_, "out_noise": 0.5}),
    ("noise_1", {**T_, "out_noise": 1.0}),
    ("noise_white", {**T_, "noise_white": 0.5}),
    ("line_5", {**T_, "line": 0.05}),
    ("line_10", {**T_, "line": 0.10}),
    ("ck_8", {**T_, "ck_bits": 8}),
    ("ck_8_noise_05", {**T_, "ck_bits": 8, "out_noise": 0.5}),
    ("offset_noise", {**T_, "out_noise": 0.5, "offset": 0.5, "zero": True}),
    ("offset_noise_16", {**T_, "out_noise": 0.5, "offset": 0.5, "zero": True, "zero_reads": 16}),
    ("together", {**T_, "out_noise": 0.5, "noise_white": 0.5, "line": 0.05, "gain": 0.01, "compress": 0.02, "offset": 0.5, "zero": True, "zero_reads": 16}),
)
RULES = ("none_const", "p1_shrunk", "dig_p1_shrunk")                          # rules of E17
MAIN = "p1_shrunk"
RATE_CLAIMS = ("noise_05", "line_5", "ck_8", "together")                      # healthy windows, condition minus base
NINE_CLAIMS = ("noise_1", "ck_8")                                             # nine faults, condition minus base
E17_RUN = "results/E17/20261224_2358"
E161_RUN = "results/E16.1/20261225_0206"


@dataclass(frozen=True)
class E162Config:
    seed_base: int = 20261268
    t: tuple = (1.0, 1e2, 1e4)
    chips: int = 4                   # the first chips of E17's evaluation
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
