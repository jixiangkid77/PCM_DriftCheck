"""Configuration of E14.9: accuracy lost to an error of a converter that lasts for a few inputs."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
E172_RUN = "results/E17.2/20261225_1413"                 # classes of the chips 8 to 15 without a fault
E176_RUN = "results/E17.6/20261225_1704"                 # and of the chips 16 to 23
BITS = (7, 6)                                            # bit of the code that is inverted
# inputs of the tile, one after the other, with the inverted bit; 0: every input of the image
LENGTHS = (1, 10, 100, 0)


@dataclass(frozen=True)
class E149Config:
    seed_base: int = 20261355            # first input with the error 1, replicates 11 (tiles) and 12 (images)
    t: float = 1e4                       # age in use; the renewal before is at half the age
    first_chip: int = 8
    chips: int = 9                       # 549 sites
    images: int = 500                    # images in use of E17
    batch: int = 50
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
