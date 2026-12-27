"""Configuration of E18.1: what one fault costs in the vision transformer of E18, and how much of it the check reports."""

from __future__ import annotations

from dataclasses import dataclass

E18_RUN = "results/E18/20261228_0318"
RULES = (("constant", "zero", "constant"), ("law", "probe", "law"), ("median", "probe", "median"))      # rules of E18
MAIN = "law"
LIMITS = ("t0", "matched")
SPANS = (1, 10)                                          # one window of 100 inferences; the ten windows of a run of 1000


@dataclass(frozen=True)
class E181Config:
    seed_base: int = 20261380            # replicates 11 (tiles), 12 (images)
    chips: int = 8                       # those of the evaluation of E18
    full_chips: int = 2                  # on the first ones every hidden fault takes the second look
    floor_every: int = 8                 # bit 0 is stuck in every tile of the first chip and in every eighth one of the others
    t: float = 1e4
    n_first: int = 250                   # images for the first look, the first half of those in use in E18
    n_further: int = 2000                # images for the second look, the next ones of E18's permutation
    batch: int = 50
    second_look: float = 0.008           # share of the images of the first look from whose loss a fault takes the second one
    lead: float = -0.03                  # so does a fault that lowers the lead of the right class by this much on average
    hidden: float = 0.5                  # a hidden fault: the main rule reports it in less than this share of its runs of 1000 inferences, with either limits
    harm: float = 0.01                   # a harmful fault loses more than this share of the further images
    harm_other: tuple = (0.005, 0.02)
    harm_sure: float = 0.005             # stricter label: the lower end of the 95 % interval of the loss is above this
    alpha_window: float = 0.01
    alpha_run: float = 0.05
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
