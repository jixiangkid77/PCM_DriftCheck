#!/usr/bin/env python3
"""The summary and R0 lines of an E8.4 log against transient.csv and the R0 result.

The summary lines print, per time point, fault and rule (ratio readout, abrupt form), the excess
rate over the first 16 inferences and over [1024, 4096) and the excess alarms at the last point
of the horizon with its interval. This reads them with the last point taken from the line, and
the R0 verdict from the line `R0 reproduction of E8.3 and E3.1: ...`.

    python experiments/E8.4/independent/log_lines.py --run results/E8.4/<runstamp>
"""

import argparse
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAT = re.compile(r"t/t0 (\S+) (\S+) (\w+): excess rate first 16 (\S+), 1024-4096 (\S+); excess alarms at (\d+) "
                 r"(\S+) \[(\S+), (\S+)\]$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = ROOT / args.run
    log = ROOT / "logs" / "E8.4" / f"E8.4_{run.name}.log"
    rows = {(float(r["t_rel"]), r["fault"], r["rule"]): r for r in csv.DictReader(open(run / "transient.csv", encoding="utf-8"))
            if r["readout"] == "ratio" and r["form"] == "abrupt"}
    n, bad, r0 = 0, 0, []
    for line in open(log, encoding="utf-8"):
        body = line.split(" INFO ", 1)[-1].rstrip("\n")
        if body.startswith("R0 reproduction of E8.3 and E3.1:"):
            r0.append(body)
        m = PAT.match(body)
        if not m:
            continue
        t, fault, rule, e16, e1024, q, ea, lo, hi = m.groups()
        r = rows[(float(t), fault, rule)]
        mine = [f"{float(r['excess_rate_0_16']):.4f}", f"{float(r['excess_rate_1024_4096']):.4f}",
                f"{float(r['excess_alarms_' + q]):.2f}", f"{float(r['excess_alarms_' + q + '_lo']):.2f}",
                f"{float(r['excess_alarms_' + q + '_hi']):.2f}"]
        n += 1
        bad += mine != [e16, e1024, ea, lo, hi]
    print(f"summary lines read: {n} (rows of transient.csv, ratio readout, abrupt form: {len(rows)}); "
          f"differing from transient.csv to the printed digits: {bad}")
    print("R0 verdict lines: " + " | ".join(r0))


if __name__ == "__main__":
    main()
