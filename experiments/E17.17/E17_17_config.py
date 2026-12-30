"""Configuration of E17.17: the recommended setting as a whole, fixed beforehand, on chips and images that no earlier run used, in both networks."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"                    # development arrays of the ResNet-18
E18_RUN = "results/E18/20261228_0318"                    # and of the transformer
E186_RUN = "results/E18.6/20261230_0035"                 # their windows with the largest single inference (transformer)
E1715_RUN = "results/E17.15/20261230_0054"               # their widths with fewer test inferences, and the errors of their columns
RENEWALS = (1.0, 5e3, 5e5)                               # age of a renewal; the next one comes at twice this age
POSITIONS = (1.0, 1.5, 2.0)                              # age in use over that of the last renewal
N_TEST = 32                                              # test inferences of a renewal
N_CONSTANT = 256                                         # and of the constant tolerance, as in the experiments before
# policy: centre of the band, width in use over the one of t0, test inferences
#   recommended  probe; variance law for the end of the interval from the inputs of the test inferences; first layer: median
#   median       probe; median of the groups of the tile at the last renewal
#   fixed        probe; width of t0
#   constant     zero; width of t0
POLICIES = ("recommended", "median", "fixed", "constant")
FIRST = "conv1"                                          # tile of 27 rows, inputs with signs
SHARES = {"full": (0.005, 0.005, 0.001), "quarter": (0.00125, 0.00125, 0.00025)}     # share of the healthy windows of t0 above the limits: running sum, sum of squares, largest single inference
FAULTS = ("data_line_open", "adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1", "adc_5_0", "adc_5_1", "adc_4_0", "adc_4_1")


@dataclass(frozen=True)
class E1717Config:
    seed_base: int = 20261470            # tiles 0, arrays 1, renewals 2, sites 3, stored positions 4, laws 5, design positions 6, positions in use 7, replicates 11
    first_chip_resnet: int = 24          # chips 0 to 23 were used before
    chips_resnet: int = 8
    chips_first: int = 32                # further chips of the first layer alone
    first_chip_vit: int = 8              # chips 0 to 7 were used before
    chips_vit: int = 8
    per_matrix_resnet: int = 4           # full tiles per matrix, new ones where the matrix has as many left
    per_matrix_vit: int = 2
    first_image_resnet: int = 9628       # position in the permutation of E17; no run read an image from there on
    first_image_vit: int = 3384          # position in the permutation of E18
    alpha_window: float = 0.01
    alpha_check: float = 0.001           # healthy groups of t0 that fail the comparison of the test inferences with their products (E17.15)
    level_kept: float = 0.01
    claim: float = 0.9
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
