"""Configuration of E17.5: the terms of the variance law with a probe, and the product that it leaves out."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
TERMS = ("applied", "read_state", "rounding", "product")


@dataclass(frozen=True)
class E175Config:
    seed_base: int = 20261295
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    chip: int = 0                        # chip of E17 whose stored inputs are used
    arrays: int = 64                     # modelled arrays per tile
    n_boot: int = 1000
    level: float = 0.95
