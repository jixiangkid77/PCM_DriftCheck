"""Configuration of E12.11: whole images without a fault with the limits at a quarter of the share, the ResNet-18 at 10^6 t0 and the transformer at four
ages: healthy groups reported, failing the first verification, and declared faulty after the further ones."""

from __future__ import annotations

from dataclasses import dataclass

E127_RUN = "results/E12.7/20261225_1731"                 # names the runs of E17, E17.2, E12.3, E12.4 and E12.6 as well
E176_RUN = "results/E17.6/20261225_1704"
E129_RUN = "results/E12.9/20261229_0220"                 # whole images of the ResNet-18 at the three earlier ages, three limits
E18_RUN = "results/E18/20261228_0318"
E186_RUN = "results/E18.6/20261230_0035"                 # limits and tolerance of the first verification of the transformer
# policies: centre at the last probe read, width of the variance law, limits at a quarter of the share
#   quarter        the two window sums
#   band_quarter   the limit on one inference as well
POLICIES = ("quarter", "band_quarter")
MAIN = "quarter"
COUNTS = ("inferences", "reported", "failed", "failed_short", "failed_stored", "declared")


@dataclass(frozen=True)
class E1211Config:
    seed_base: int = 20261550            # transformer: read noise of the checksum columns 4; replicates 11
    t_resnet: tuple = (1e6,)
    t_vit: tuple = (1.0, 1e2, 1e4, 1e6)
    chips_resnet: int = 9                # chips 0 to 8, as in E12.9
    chips_vit: int = 8
    images: int = 1000                   # per chip and age
    segments: int = 4                    # parts of them with a read state of their own
    first_image: int = 4000              # transformer: position in E18's permutation of the test images; E18 to E18.6 and E14.10 took the first 3384
    pool: int = 4000                     # images from there on, taken in turn by the chips
    n_verify: int = 8
    delay: int = 1000
    alpha_stored: float = 0.001          # healthy groups that fail the check on the stored inferences (E12.4)
    dev_chips: int = 8
    dev_states: int = 4
    declared_bound: float = 1.0          # groups declared faulty per 1000 groups and 1000 images
    failed_bound: float = 0.1            # share of the reports whose first verification fails
    t_primary: float = 1e6
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
