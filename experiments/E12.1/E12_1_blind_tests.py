#!/usr/bin/env python3
"""E12.1, added after the run: the column check started by an alarm against the same number of
column checks at blind times, from the records of the run.

A blind schedule tests every group with a fixed period and a random phase. Its period is set so
that it costs as many column checks per fault-free group as the policy does at the same age. A
test finds the fault with the share of inferences in which the column check of the faulty group
fails (column_fails of the records), taken as independent from one test to the next. With n tests
in the 8000 inferences on average, n = m + f, a random phase gives m or m + 1 tests, and

    found by a blind schedule = 1 - (1 - p)^m (1 - f p).

Run from the project root:

    python experiments/E12.1/E12_1_blind_tests.py --run results/E12.1/<runstamp>

Output: blind.csv in the run directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
from E3_1_backtest_scale import bca_interval  # noqa: E402
from E12_1_config import FAULTS, SOURCES, TRIGGERS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    run = Path(ap.parse_args().run)
    e = json.loads((run / "config.json").read_text(encoding="utf-8"))["plan"]["e12_1"]
    nb = len(list((run / "records").glob("block_*.npz")))
    Z = [np.load(run / "records" / f"block_{b}.npz") for b in range(nb)]
    N = 8000                                                                         # inferences per array and age
    idx = np.random.default_rng(np.random.SeedSequence([e["seed_base"], 12])).integers(0, nb, (e["n_boot"], nb))
    p = np.stack([z["column_fails"] for z in Z])                                     # block, fault, age, draw
    found = np.stack([z["found"][:, :, 0] < N for z in Z]).astype(float)             # block, source, trigger, fault, age, draw
    rows = []
    for ti, t in enumerate(e["t"]):
        for si, s in enumerate(SOURCES):
            for tr, trigger in enumerate(TRIGGERS):
                n = sum(int(z["trig"][si, tr, ti].sum()) for z in Z) / sum(z["trig"][si, tr, ti].size for z in Z)
                m, f = int(n), n - int(n)
                for fi, fault in enumerate(FAULTS):
                    q = p[:, fi, ti]
                    a, b = found[:, si, tr, fi, ti].mean(axis=1), (1 - (1 - q) ** m * (1 - f * q)).mean(axis=1)
                    d = a - b
                    jack = (d.sum() - d) / (nb - 1)
                    lo, hi = bca_interval(d[idx].mean(axis=1), float(d.mean()), [jack], e["level"])
                    rows.append({"source": s, "trigger": trigger, "t_rel": t, "fault": fault, "checks_per_group": n,
                                 "found": float(a.mean()), "found_blind": float(b.mean()), "difference": float(d.mean()),
                                 "difference_lo": lo, "difference_hi": hi})
    with open(run / "blind.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["t_rel"] == 1e4 and r["fault"] in ("data_line_open", "adc_5_1") and r["source"] in ("band", "comb_pm"):
            print(f"{r['source']}, {r['trigger']}, {r['fault']}, t/t0 {r['t_rel']:g}: {r['checks_per_group']:.2f} checks per group, "
                  f"found {r['found']:.3f}, blind {r['found_blind']:.3f}, difference {r['difference']:+.3f} "
                  f"({r['difference_lo']:+.3f} to {r['difference_hi']:+.3f})")


if __name__ == "__main__":
    main()
