"""Configuration of E14: the band on the blocks of a trained network, with its activations."""

from __future__ import annotations

from dataclasses import dataclass

# input files (data/E14/; written by E14_train_resnet18.py and E14_finetune_hwa.py, published as
# release assets)
INPUT_SHA256 = {
    "weights.npz": "4c7cc7db7ae91a37829d9329b992a445f73684c5f3dbb501c066b1dad476e9ac",
    "test_set.npz": "42eab41b33193fcbe9ec144ac4faf6963080608c16802be82712b84237de8713",
    "reference.npz": "cbd1d0228d664c3f214e4b91844ba8f9bd04db75d2e72380df24955bd2baf863",
    "weights_hwa.npz": "0c284116c2faa5e0dab4b6baf1bc3a4f210295f3e0225802bb06d5ecb939423b",
    "reference_hwa.npz": "85d735484a22d0e930fd0718b4f743ac77c85262628e1ef066792337bfab244d",
}
SCRIPT_SHA256 = {
    "training/E14_train_resnet18.py": "626f2ed71c4eb6f2a78287c07c9196933e8464a845dc56daf02d697168435cf6",
    "training/E14_finetune_hwa.py": "08455c9baae51c46d9133cd48b048b2a86c3edc27d33f7cff4fbef127712e904",
}
# networks: (weights, reference logits, final test accuracy in the training log)
#   hwa    retrained for analog deployment (forward noise, clipping at 2.5 standard deviations per
#          layer after every update); the main network
#   plain  the conventionally trained network of step 1
NETWORKS = {
    "hwa": ("weights_hwa.npz", "reference_hwa.npz", 0.9329),
    "plain": ("weights.npz", "reference.npz", 0.9296),
}
MAIN = "hwa"
# mapping, both networks: the largest weight magnitude of a layer to the full device range (for the
# hwa network that is its clipping value)

# decision rules on a block: (name, readout, kind)
#   band       f(t) = theta0 rho(t), theta0 calibrated on the block at t0 with workload inputs,
#              rho(t) from E11's law of the readout (synthetic weights, uniform inputs)
#   bandw      as band, with rho(t) from E11's per-value tables applied to the block's own weights
#              and its calibration inputs (mean and variance of every row defect); for the ratio
#              readout times E11's ratio-to-direct factor of the law
#   innormcal  the input-normalized band, theta0 calibrated as for the band
#   innorm     the input-normalized band with E11's theta0 (calibrated on the synthetic arrays)
#   bandsyn    the band with E11's theta0
#   const_t0   theta0 of the band, constant
#   const_eol  constant, calibrated on the block at the last time point
#   oracle     calibrated on the block at every time point (reference, not a rule)
RULES = (
    ("band_direct", "direct", "band"),
    ("band_ratio", "ratio", "band"),
    ("bandw_direct", "direct", "bandw"),
    ("bandw_ratio", "ratio", "bandw"),
    ("innormcal_direct", "direct", "innormcal"),
    ("innormcal_ratio", "ratio", "innormcal"),
    ("innorm_direct", "direct", "innorm"),
    ("innorm_ratio", "ratio", "innorm"),
    ("bandsyn_direct", "direct", "bandsyn"),
    ("bandsyn_ratio", "ratio", "bandsyn"),
    ("const_t0_direct", "direct", "const_t0"),
    ("const_t0_ratio", "ratio", "const_t0"),
    ("const_eol_direct", "direct", "const_eol"),
    ("const_eol_ratio", "ratio", "const_eol"),
    ("oracle_direct", "direct", "oracle"),
    ("oracle_ratio", "ratio", "oracle"),
)
READS = ("per_time", "per_inference")

# faults of one group of each block (detection) and of every tile of every mapped layer (accuracy)
DET_FAULTS = ("data_device_stuck", "data_group8_stuck", "data_column_open",
              "checksum_device_stuck", "checksum_column_open")
ACC_FAULTS = ("data_device_stuck", "data_group8_stuck", "data_column_open")


@dataclass(frozen=True)
class E14Config:
    seed_base: int = 20261236
    model: str = "hermes1"           # device model and law model (E11's main variant)
    g_min: float = 0.05
    m: int = 16
    c: int = 1
    tile: int = 128                  # rows and columns of a tile
    act_quantile: float = 0.999      # DAC full scale of a layer input, from the calibration images
    dac_bits: int = 8
    n_cal_img: int = 500             # images for the calibration inputs of the blocks
    n_eval_img: int = 500            # images for the evaluation inputs of the blocks
    n_acc_img: int = 2000            # images for the accuracy
    n_cal: int = 2000                # calibration inferences per block
    n_eval: int = 2000               # evaluation inferences per block
    blocks_per_layer: int = 4
    group8: int = 8                  # stuck devices of the multi-device fault
    acc_seeds: tuple = (0, 1, 2)
    acc_t: tuple = (1.0, 1e2, 1e4, 1e6)
    n_deciles: int = 10
    fpr0: float = 0.01
    fpr_budget_ucb: float = 0.015
    n_boot: int = 2000
    level: float = 0.95
    batch: int = 100                 # images per forward batch
    workers: int = 2
    r2_blocks: int = 2               # blocks recomputed for the determinism check
