"""Configuration of E14.12: faults in the first and the last matrix of both networks: what they cost, and how many of them the band, the test inferences
and the reads of single rows report."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"                    # development arrays of the first stage of the ResNet-18
E1715_RUN = "results/E17.15/20261230_0054"               # errors of the columns of these arrays in the test inferences
E1716_RUN = "results/E17.16/20261230_0129"               # the first layer on arrays of its own
E147_RUN = "results/E14.7/20261226_1658"                 # classes without a fault on the same images: ResNet-18
E148_RUN = "results/E14.8/20261227_0020"
E181_RUN = "results/E18.1/20261228_0551"                 # and transformer
# network, matrix, width in use that is recommended for it
MATRICES = (("resnet", "conv1", "median"), ("resnet", "linear", "law"), ("vit", "patch_embed.proj", "law"), ("vit", "head", "law"))
LAST = ("linear", "head")                                # classifiers: one inference per image, a fault in every column
RULES = (("constant", "zero", "t0"), ("law", "probe", "law"), ("median", "probe", "median"))      # rule, centre, width in use (E14.7)
SHARES = {"full": 0.005, "quarter": 0.00125}             # share of the healthy windows of t0 above each of the two limits
SPANS = (1, 10)                                          # one window of 100 inferences; the ten windows of a run of 1000
COLUMN = ("data_line_open", "adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1", "adc_5_0", "adc_5_1", "adc_4_0", "adc_4_1")
CHECKSUM = ("checksum_device_stuck", "checksum_line_open")      # these do not change an output of the matrix: reports only
ROW = ("word_line_open", "dac_7_0", "dac_7_1", "dac_6_0", "dac_6_1")      # faults of a row of E18.5, in the first layer of the ResNet-18
READS = ("positive", "both")                             # reads of every row alone at the largest input; and at the smallest one too
NUMBERS = (256, 32)                                      # test inferences whose outputs are compared with their products
HARM = (0.005, 0.01, 0.02)                               # share of the further images lost
HARMFUL = 0.01


@dataclass(frozen=True)
class E1412Config:
    seed_base: int = 20261590            # arrays 1, renewals 2, sites 3, stored positions 4, laws 5, rows 6, positions in use 7, row reads 8, 9; replicates 11
    first_chip: tuple = (8, 0)           # chips of E14.7 (ResNet-18) and E18.1 (transformer)
    chips: int = 8
    t: tuple = (1.0, 1e4)
    t_loss: float = 1e4                  # age of the losses in the first matrices; those in the classifiers at both ages
    sites: tuple = (4, 0, 1, 0)          # columns with a fault per tile and chip; the classifiers: every column
    every: tuple = (1, 1, 3, 1)          # tiles with a fault: b on chip c if b + c is a multiple of this
    row_sites: int = 2                   # rows of the first layer per chip whose faults go through the network; the row reads: every row
    dev_draws: tuple = (0, 32, 2, 8)     # arrays per tile and development chip; the first layer has the limits of the first stage
    read_draws: int = 1000               # arrays without a fault for the limits of the row reads
    alpha_reads: float = 0.01
    alpha_check: float = 0.001           # healthy groups of t0 that fail the comparison of the test inferences (E17.15)
    n_first: int = 500                   # images in use
    n_further: int = 2000
    first_look: float = 0.004            # share of the images in use from whose loss a case in a first matrix goes on to the further ones (E14.7)
    batch: int = 50
    batches: int = 5                     # of a part of the run with the faults of a first matrix
    n_dev: int = 500                     # images in use on a development chip
    claim: float = 0.9
    level_kept: float = 0.01
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
