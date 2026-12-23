#!/usr/bin/env python3
"""Independent check of blind.csv of an E12.1 run: the blind schedule walked through for a grid of
phases, the found shares from faults.csv, and the intervals with a BCa routine of its own."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--run", required=True)
run = Path(ap.parse_args().run)
N, B, SEED = 8000, 2000, [20261242, 12]
SRC, TRG = ["band", "bandw_pm", "comb_pm", "comb_pm_half"], ["alarm", "window"]
FLT = ["data_line_open", "data_pair_open", "data_device_stuck", "checksum_pair_open", "checksum_device_stuck",
       "adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1", "adc_5_0", "adc_5_1", "adc_4_0", "adc_4_1"]
AGE = [1.0, 1e2, 1e4, 1e6]
read = lambda n: list(csv.DictReader(open(run / n, encoding="utf-8")))  # noqa: E731
Z = [dict(np.load(run / "records" / f"block_{b}.npz")) for b in range(len(list((run / "records").glob("block_*.npz"))))]
nb = len(Z)
idx = np.random.default_rng(np.random.SeedSequence(SEED)).integers(0, nb, (B, nb))
table = {(r["source"], r["trigger"], float(r["t_rel"]), r["fault"]): float(r["found"]) for r in read("faults.csv") if r["check"] == "columns"}
worst = {"checks": 0.0, "found": 0.0, "blind": 0.0, "interval": 0.0}
R = read("blind.csv")
for r in R:
    s, tr, ti, fi = SRC.index(r["source"]), TRG.index(r["trigger"]), AGE.index(float(r["t_rel"])), FLT.index(r["fault"])
    n = np.concatenate([z["trig"][s, tr, ti].ravel() for z in Z]).mean()
    # number of tests at period N / n for 20000 phases
    phase = (np.arange(20000) + 0.5) / 20000 * N / n
    tests = np.where(phase < N, np.floor((N - phase) / (N / n)) + 1, 0).astype(int)
    m, c = np.unique(tests, return_counts=True)
    p = np.stack([z["column_fails"][fi, ti] for z in Z])
    blind = 1 - sum(ci * (1 - p) ** mi for mi, ci in zip(m, c)) / c.sum()
    hit = np.stack([(z["found"][s, tr, 0, fi, ti] < N) for z in Z]).astype(float)
    d = hit.mean(axis=1) - blind.mean(axis=1)
    bt = np.sort(d[idx].mean(axis=1))
    est = d.mean()
    z0 = norm.ppf(np.clip(((bt < est).sum() + (bt == est).sum() / 2) / B, 0.5 / B, 1 - 0.5 / B))
    u = d - est
    a = (u ** 3).sum() / nb ** 3 / (6 * ((u ** 2).sum() / nb ** 2) ** 1.5) if u.any() else 0.0
    ci_ = [np.percentile(bt, 100 * norm.cdf(z0 + (z0 + q) / (1 - a * (z0 + q)))) for q in norm.ppf([0.025, 0.975])]
    for k, v in (("checks", abs(n - float(r["checks_per_group"]))),
                 ("found", max(abs(hit.mean() - float(r["found"])), abs(table[(r["source"], r["trigger"], float(r["t_rel"]), r["fault"])] - float(r["found"])))),
                 ("blind", abs(blind.mean() - float(r["found_blind"]))),
                 ("interval", max(abs(ci_[0] - float(r["difference_lo"])), abs(ci_[1] - float(r["difference_hi"]))))):
        worst[k] = max(worst[k], v)
lim = {"checks": 1e-9, "found": 1e-12, "blind": 1e-3, "interval": 5e-3}
lines = [f"{len(R)} rows, {k}: largest difference {v:.2e}, allowed {lim[k]:.0e}  {'ok' if v <= lim[k] else 'MISMATCH'}" for k, v in worst.items()]
lines.append(f"blind.csv: {'PASS' if all(v <= lim[k] for k, v in worst.items()) else 'FAIL'}")
print("\n".join(lines))
(run / "independent_check_blind.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
sys.exit(0 if lines[-1].endswith("PASS") else 1)
