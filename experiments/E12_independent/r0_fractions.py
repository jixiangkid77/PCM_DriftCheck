#!/usr/bin/env python3
"""E12 R0 with E11's detection records read as what they are: E11 stores, per array and time
point, the share of inferences in which group 0 alarms under each fault (a float), not the
count. This compares the run's counts of group 0's alarms under every fault, divided by the
number of inferences, with those shares, and the fault-free counts of every group with E11's
counts, for both read treatments. The report is written to r0_fractions.txt in the run directory.

    python experiments/E12_independent/r0_fractions.py --run results/E12/<runstamp>
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
E11_RECORDS = ROOT / "results" / "E11" / "20261220_1107" / "records" / "hermes1.npz"
READS = ("per_time", "per_inference")
FAULTS = ("checksum_column_open", "data_column_open", "checksum_device_stuck", "data_device_stuck")


def main() -> int:
    run = Path(sys.argv[sys.argv.index("--run") + 1]).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    n = int(cfg["plan"]["n_mvm"])
    M = np.load(run / "records" / "arrays.npz")
    Z = np.load(E11_RECORDS)
    nE = M["cnt0"].shape[1]
    out = [f"# E12 R0 against E11's records of hermes1 ({run.name}, {nE} arrays, {n} inferences)"]
    ok_all = True
    for ki, trt in enumerate(READS):
        e = Z[f"{trt}__band_direct__cnt"][:nE]
        ok = np.array_equal(e, M["cnt0"][ki])
        ok_all &= ok
        out.append(f"{trt}: fault-free alarm counts of every group equal E11's counts: {ok}")
        for fi, f_ in enumerate(FAULTS):
            mine = M["nA"][fi, ki] / n
            ok = np.array_equal(mine, Z[f"{trt}__band_direct__det_{f_}"][:nE])
            ok_all &= ok
            out.append(f"{trt} {f_}: alarm counts of group 0 / {n} equal E11's shares: {ok}")
    out.append(f"R0 (shares): {'PASS' if ok_all else 'FAIL'}")
    (run / "r0_fractions.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
