"""Configuration of E17.3: faults that are already there when the band is renewed, on the arrays of E17.2."""

from __future__ import annotations

from dataclasses import dataclass

E17_2_RUN = "results/E17.2/20261225_1413"
RULES = ("zero_law", "probe_law", "probe_measured")          # rules of E17.2
MAIN = "probe_law"
# when the fault appeared: after the last renewal, or before it, so that the probe and the test inferences contain it
WHEN = ("after", "before")
ROWS = ("word_line_open", "word_line_break", "dac_7_1", "dac_7_0")          # faults of a row reach every group of the tile


@dataclass(frozen=True)
class E173Config:
    seed_base: int = 20261281            # replicates 11; arrays, inputs, read states and sites are those of E17.2
    t: tuple = (1e2, 1e4, 1e6)           # ages in use; the renewal is at half the age
    alpha_window: float = 0.01
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
