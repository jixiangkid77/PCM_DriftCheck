#!/usr/bin/env python3
"""E17.21, calculation after the run: healthy windows of the two classifiers with the growth of every group itself as the width, from the records.

    python experiments/E17.21/E17_21_own_growth.py results/E17.21/<runstamp>

Writes own_growth.csv into the run directory. Centre at the probe, limits `quarter` of limits.csv. Widths: `law` and `median` as in the run, `own` the square root of
the ratio of the mean square of the group at that age to that at t0. `of_5_percent`: share of the reported windows that lie in the 5 % of the groups with the most of
them. `growth_over_law`: median, over the groups with more than a fifth of their windows reported, of the own growth over that of the law.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

MATRICES = ((1, "resnet", "linear"), (3, "vit", "head"))


def main() -> int:
    run = Path(sys.argv[1])
    ages = json.loads((run / "config.json").read_text(encoding="utf-8"))["plan"]["e17_21"]["t"]
    limits = {(x["matrix"], x["centre"], x["limits"]): (float(x["running_sum"]), float(x["sum_of_squares"])) for x in csv.DictReader(open(run / "limits.csv", encoding="utf-8"))}
    rows = []
    for i, net, name in MATRICES:
        Z = [np.load(p) for p in sorted((run / "records").glob(f"m{i}_*.npz"))]
        a, b = limits[name, "probe", "quarter"]
        for ti, t in enumerate(ages):
            H, ms, first, law = (np.stack([z[k][j] for z in Z]).astype(float) for k, j in (("healthy", (ti, 0)), ("ms", (ti, 0)), ("ms", (0, 0)), ("law", slice(None))))  # sets x draws x groups (x windows x 2); sets x ages x tiles
            own = np.sqrt(ms / first)
            width = np.repeat(np.sqrt(law[:, ti] / law[:, 0]), ms.shape[2] // law.shape[2], axis=1)[:, None]                                                            # every tile has as many groups
            for what, v in (("law", width + 0.0 * own), ("median", np.median(own.reshape(*own.shape[:2], law.shape[2], -1), axis=3).repeat(ms.shape[2] // law.shape[2], axis=2)), ("own", own)):
                share = ((H[..., 0] / v[..., None] > a) | (H[..., 1] / v[..., None] ** 2 > b)).mean(axis=3)
                s, many = np.sort(share.ravel())[::-1], share > 0.2
                rows.append({"network": net, "matrix": name, "t_rel": t, "width": what, "groups": share.size, "reported": float(share.mean()), "of_5_percent": float(s[:round(0.05 * s.size)].sum() / s.sum()) if s.any() else "",
                             "growth_over_law": float(np.median((own / width)[many])) if many.any() else ""})
    with open(run / "own_growth.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for x in rows:
        print(x)
    return 0


if __name__ == "__main__":
    sys.exit(main())
