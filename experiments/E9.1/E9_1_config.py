"""E9.1 parameters: fault classes of the differential encoding under the band.

The arrays, inputs, read states, calibration and band are those of E9 (measured
statistics) and of E3.1 (provisional statistics, used by E5.1); this module
holds what E9.1 adds: the fault classes, their parameters and seeds, the ADC of
the digitized datapath and the detection summaries.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["E91Config", "CONFIGS", "CLASSES", "class_list", "SOFT_D"]

# (configuration, statistics, device model or encoding, g_min or sigma_nu, m, c)
CONFIGS = (
    ("hermes1_m16_c1", "measured", "hermes1", 0.05, 16, 1),     # main
    ("hermes1_m16_c2", "measured", "hermes1", 0.05, 16, 2),
    ("hermes2_m16_c1", "measured", "hermes2", 0.05, 16, 1),
    ("pcmlike_m16_c1", "measured", "pcmlike", 0.05, 16, 1),
    ("hermes1_gmin0_m16_c1", "measured", "hermes1", 0.0, 16, 1),
)

# soft faults: an offset added to the read conductance of one device (E10's soft fault), in units of g_max;
# values above 1 exceed the conductance range and serve the comparison with E10's bound
SOFT_D = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0, 4.0, 8.0, 16.0)
OFFSETS_LSB = (2, 8, 32)
GAINS = (0.05, 0.2)


def class_list(bits=8):
    """Every fault class as (name, family, parameters); the order fixes the class index."""
    out = []
    for fam, loc in (("F1", "data"), ("F2", "checksum")):
        out += [(f"{fam}_sa0", "device", {"loc": loc, "kind": "low"}),
                (f"{fam}_sa1", "device", {"loc": loc, "kind": "high"}),
                (f"{fam}_far", "device", {"loc": loc, "kind": "far"}),
                (f"{fam}_flip", "device", {"loc": loc, "kind": "flip"})]
        out += [(f"{fam}_soft{d:g}", "device", {"loc": loc, "kind": "soft", "d": d}) for d in SOFT_D]
    out += [(f"F3_k{k}", "multi", {"k": k}) for k in (2, 4, 8)]
    out += [("F4_both_low", "row", {"kind": "both_low"}),
            ("F4_pos_high", "row", {"kind": "pos_high"}),
            ("F4_pos_low", "row", {"kind": "pos_low"})]
    out += [("F5_full", "bitline", {"loc": "data", "half": False}),
            ("F5_half", "bitline", {"loc": "data", "half": True}),
            ("F6_full", "bitline", {"loc": "checksum", "half": False}),
            ("F6_half", "bitline", {"loc": "checksum", "half": True})]
    out += [("F7_break", "wordline", {"whole": False}),
            ("F7_whole", "wordline", {"whole": True})]
    for loc in ("data", "checksum", "shared"):
        for b in range(bits):
            for v in (0, 1):
                out.append((f"F8_{loc}_bit{b}_{v}", "readout", {"loc": loc, "kind": "bit", "bit": b, "value": v}))
        out += [(f"F8_{loc}_off{o}", "readout", {"loc": loc, "kind": "offset", "lsb": o}) for o in OFFSETS_LSB]
        out += [(f"F8_{loc}_gain{g:g}", "readout", {"loc": loc, "kind": "gain", "g": g}) for g in GAINS]
        out.append((f"F8_{loc}_dead", "readout", {"loc": loc, "kind": "dead"}))
    out += [("F9_stuck1", "input", {"kind": "stuck1"}),
            ("F9_gain", "input", {"kind": "gain", "g": 0.5})]
    out += [("F10_data_dnu0.05", "drift", {"loc": "data", "dnu": 0.05}),
            ("F10_data_dnu0.1", "drift", {"loc": "data", "dnu": 0.1}),
            ("F10_checksum_dnu0.05", "drift", {"loc": "checksum", "dnu": 0.05}),
            ("F10_checksum_dnu0.1", "drift", {"loc": "checksum", "dnu": 0.1}),
            ("F10_row_dnu0.05", "drift", {"loc": "row", "dnu": 0.05})]
    out += [("F11_ref_stuck", "reference", {"kind": "stuck"}),
            ("F11_ref_dnu0.05", "reference", {"kind": "drift", "dnu": 0.05})]
    out += [("F12_bitline_bridge", "bridge", {"kind": "bitline"}),
            ("F12_wordline_bridge", "bridge", {"kind": "wordline"})]
    return tuple(out)


CLASSES = class_list()


@dataclass(frozen=True)
class E91Config:
    # instances: one fault instance per evaluation array (the first n_eval arrays of E9); the positions of an
    # array are shared by every class and by every configuration with the same (m, c)
    n_eval: int = 500
    seed_base: int = 20261228
    branch_fault: int = 101
    branch_bootstrap: int = 102
    n_boot: int = 2000
    ci_level: float = 0.95

    readouts: tuple = ("ratio", "direct")
    datapaths: tuple = ("analog", "digital")    # digital: ADC of adc_bits bits on every logical column
    adc_bits: int = 8
    fs_factor: float = 2.0                      # full scale = fs_factor * max over t of |v| over the calibration
                                                # ensemble, per readout (v = s y or y)
    level_low: float = 0.0                      # a device stuck at low conducts nothing
    level_high: float = 1.0                     # stuck at g_max

    # detection: a count rule on a window of n inferences, at a false-alarm rate alpha per window
    alpha_window: float = 0.01
    n_grid: tuple = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300,
                     400, 500, 600, 800, 1000, 1200, 1500, 2000)
    n_report: tuple = (1, 10, 20, 100, 1000)
    n_star: tuple = (20, 100)
    null_tol: float = 0.05                      # |dG| at t0 below this: the fault leaves its device nearly unchanged

    # end-to-end audit of the incremental fault arithmetic
    n_audit: int = 2
    audit_tol: float = 1e-9
    audit_code_share: float = 1e-3              # affected codes that may differ by one step (rounding ties)
