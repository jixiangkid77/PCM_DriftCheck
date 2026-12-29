"""Configuration of E9.6: the device models beside measured values from other work."""

from __future__ import annotations

from dataclasses import dataclass

MODELS_USED = ("hermes1", "hermes2", "pcmlike")
LEVELS = tuple(round(k / 10, 1) for k in range(11)) + (0.05, 1 / 6, 1 / 3, 1 / 2, 2 / 3)       # targets relative to the largest conductance
ELEVEN, FOUR = LEVELS[:11], LEVELS[12:]
DAY = 86400.0
# (source, DOI, quantity, levels, measured lower end, measured upper end, unit). A single value has equal ends; "" is an open end.
MEASURED = (
    ("Joshi 2020", "10.1038/s41467-020-16108-9", "median over the levels of the standard deviation after programming", "eleven", 3.76, 3.76, "% of g_max"),   # 0.94 of 25 uS
    ("Joshi 2020", "10.1038/s41467-020-16108-9", "largest standard deviation after programming", "eleven", "", 4.8, "% of g_max"),                          # below 1.2 of 25 uS
    ("Joshi 2020", "10.1038/s41467-020-16108-9", "mean drift exponent", "eleven", 0.06, 0.06, ""),
    ("Nandakumar 2018", "10.1063/1.5042408", "mean drift exponent", "eleven", 0.04, 0.04, ""),
    ("Antolini 2021", "10.3390/ma14071624", "spread after programming, g/g_max = 1/6", "1/6", 5.08, 5.08, "% of g"),
    ("Antolini 2021", "10.3390/ma14071624", "spread after programming, g/g_max = 1/3", "1/3", 5.17, 5.17, "% of g"),
    ("Antolini 2021", "10.3390/ma14071624", "spread after programming, g/g_max = 1/2", "1/2", 3.16, 3.16, "% of g"),
    ("Antolini 2021", "10.3390/ma14071624", "spread after programming, g/g_max = 2/3", "2/3", 2.42, 2.42, "% of g"),
    ("Antolini 2021", "10.3390/ma14071624", "largest decrease of the mean conductance after 14 h", "four", "", 15.0, "%"),
    ("Antolini 2021", "10.3390/ma14071624", "largest spread after 14 h", "four", "", 14.0, "% of the mean"),
)


@dataclass(frozen=True)
class E96Config:
    seed: int = 20261312
    devices: int = 400_000                    # per model and level
    hours: tuple = (1.0, 14.0, 24.0)          # after the first read at t0
    t_rel: tuple = (1e2, 1e4, 1e6)            # and ages of the other experiments
