#!/usr/bin/env python3
"""P1 of E8.3 with the two readings of its evaluation jackknife.

The BCa interval and p value of P1 (window power at n = 10 of cusum_probe minus probe, both
onset, data_offset_0.3, t0) depend on the leave-one-array-out jackknife through the
acceleration. This prints them with the jackknife over every evaluation array and over the
evaluation arrays that hold trials, next to the values in primary.csv.

    python experiments/E8.3/independent/p1_jackknife.py --run results/E8.3/<runstamp>
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
sys.path.insert(0, str(HERE))

from E3_1_backtest_scale import bca_interval  # noqa: E402
from E11_false_alarm_control import bca_p  # noqa: E402
from e83_check import replicate_means  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--conf", default="b_s0.02_m16_c1_eval500")
    args = ap.parse_args()
    run = ROOT / args.run
    Z = np.load(run / "records" / f"{args.conf}.npz")
    pre = "det__data_offset_0.3__direct__{}__onset__1__"
    x = Z[pre.format("cusum_probe") + "wf10"] - Z[pre.format("probe") + "wf10"]
    arr = Z[pre.format("probe") + "arr"].astype(np.int64)
    we = Z["w_eval"].astype(np.float64)
    n_eval = we.shape[1]
    held = np.bincount(arr, minlength=n_eval) > 0
    print(f"trials {len(x)}, evaluation arrays {n_eval}, arrays holding trials {int(held.sum())}")
    row = [r for r in csv.DictReader(open(run / "primary.csv", encoding="utf-8")) if r["claim"] == "P1"][0]
    print(f"primary.csv: diff {float(row['diff']):.10f}, interval [{float(row['diff_lo']):.10f}, "
          f"{float(row['diff_hi']):.10f}], p {float(row['p_bca']):.10g}")
    for label, drop in (("every evaluation array", False), ("arrays holding trials", True)):
        e, R, J = replicate_means(x[:, None], arr, n_eval, we, drop_empty=drop)
        lo, hi = bca_interval(R[:, 0], e[0], [J[:, 0]], 0.95)
        p = bca_p(R[:, 0], e[0], [J[:, 0]])
        print(f"jackknife over {label} ({J.shape[0]}): diff {e[0]:.10f}, interval [{lo:.10f}, {hi:.10f}], p {p:.10g}")


if __name__ == "__main__":
    main()
