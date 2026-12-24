"""Configuration of E17: the check of E15.1 in the running network. The inputs of every tile come from the
chip itself at its age, the layers are rescaled by the gain of a probe read, and the limits of the window
decision are set per stage of the network."""

from __future__ import annotations

from dataclasses import dataclass

# faults in use: the 34 classes of E14.2, and errors of a single inference per window
FLIPS = ("flip_7", "flip_6")
# arms: (name, inputs of the tiles, correlation of the read noise of the test inferences with the probe's)
#   design  inputs from the network without devices, read states independent (the setting of E15.1)
#   chip    inputs from the network on drifting devices at the age of the renewal and of use
#   timed   as chip, with the test inferences milliseconds after the probe
ARMS = (("design", "ideal", 0.0), ("chip", "chip", 0.0), ("timed", "chip", 0.65))
MAIN_ARM = "timed"
# rules: (name, offset of E15, spread); const: root mean square over the array at the renewal of t0;
# shrunk: root of the mean of the group's and the array's mean square at the last renewal (E15.1)
RULES = (("none_const", "none", "const"), ("none_shrunk", "none", "shrunk"), ("p1_const", "p1", "const"),
         ("p1_shrunk", "p1", "shrunk"), ("rows_shrunk", "rows", "shrunk"), ("dig_p1_shrunk", "dig_p1", "shrunk"))
MAIN = "p1_shrunk"
FAULT_RULES = ("none_const", "p1_shrunk", "rows_shrunk", "dig_p1_shrunk")    # rules with every fault, arm timed
LIMITS = ("pool", "stage")                                                   # one pair for every tile; one per stage
GAINS = ("probe", "current")                                                 # rescaling of the layer outputs
STAGES = ("layer1", "layer2", "layer3", "layer4")


@dataclass(frozen=True)
class E17Config:
    seed_base: int = 20261260
    t: tuple = (1.0, 1e2, 1e4, 1e6)      # ages in use; the renewal before is at half the age
    chips: int = 8                       # programmed networks for the evaluation, one array per tile and chip
    dev_chips: int = 8                   # and for the limits
    n_store: int = 128                   # stored images, run through the chip at a renewal
    n_use: int = 500                     # images in use
    first_image: int = 5000              # position in E14's permutation of the test images
    alpha_pair: float = 0.005            # share of the healthy windows of t0 above each of the two limits
    alpha_one: float = 0.001             # share of the healthy windows of t0 with one |z| above the third limit
    alpha_window: float = 0.01           # share at which rules are compared
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
