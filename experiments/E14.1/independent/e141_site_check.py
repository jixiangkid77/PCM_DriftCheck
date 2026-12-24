#!/usr/bin/env python3
"""Independent check of sites_same_column.csv and coverage_same_column.csv of an E14.1 run: the
losses from the stored predictions, the window counts of draw 0 from the records, matched k found
again from the fault-free windows, shares and intervals with routines of its own."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--run", required=True)
run = Path(ap.parse_args().run).resolve()
root = run.parents[2]
P = json.loads((run / "config.json").read_text(encoding="utf-8"))["plan"]
rules, faults, ages, sf = [r[0] for r in P["rules"]], P["faults"], P["t_grid"], P["site_faults"]
read = lambda n: list(csv.DictReader(open(run / n, encoding="utf-8")))  # noqa: E731
Z = [np.load(run / "records" / f"block_{b}.npz") for b in range(len(P["blocks"]) if "blocks" in P else 70)]
S = [np.load(run / "records" / f"site_{i}.npz") for i in range(len(list((run / "records").glob("site_*.npz"))))]
pred, ref = np.concatenate([s["pred"] for s in S], axis=2), np.concatenate([s["ref"] for s in S])
y_all = np.load(root / "data" / "E14" / "test_set.npz")["y"]
n_cal, n_eval = P["e14"]["n_cal_img"], P["e14"]["n_eval_img"]
perm = np.random.default_rng(np.random.SeedSequence([P["e14"]["seed_base"], 1])).permutation(len(y_all))
y = y_all[perm[n_cal + n_eval:][:len(ref)]]
ten = lambda c: c.reshape(c.shape[:-1] + (-1, 10)).sum(axis=-1)  # noqa: E731  runs of 1000


def smallest_k(u, t, n):
    c = np.concatenate([(z["ev_w"][u, 0, 0, t].astype(int) if n == 100 else ten(np.moveaxis(z["ev_w"][u, 0, 0, t].astype(int), 1, -1))).ravel() for z in Z])
    k = 0
    while (c >= k).mean() > P["e14_1"]["alpha_window"]:
        k += 1
    return k


bad, n_ok, kk = [], 0, {}
A = read("sites_same_column.csv")
ft = [z["ft_w"][:, :, 0, 0, :, 0].astype(int) for z in Z]
for r in A:
    b, f = int(r["block"]), r["fault"]
    loss = int((ref == y).sum() - (pred[b, sf.index(f)] == y).sum()) / len(y)
    want = {"loss": loss}
    for c in r:
        if c in ("block", "layer", "fault", "loss"):
            continue
        u, n, t = c.rsplit("_", 2)
        key = (rules.index(u), ages.index(float(t[1:])), int(n))
        kk[key] = kk.get(key) or smallest_k(*key)
        w = ft[b][faults.index(f), key[0], key[1]]
        want[c] = ((w if key[2] == 100 else ten(w)) >= kk[key]).mean()
    for c, v in want.items():
        n_ok += 1
        if abs(v - float(r[c])) > 1e-12:
            bad.append((b, f, c, v, r[c]))
line = [f"sites_same_column.csv: {n_ok} values, {len(bad)} differ"]
nb = len(Z)
idx = np.random.default_rng(np.random.SeedSequence([P["e14_1"]["seed_base"], 14])).integers(0, nb, (P["e14_1"]["n_boot"], nb))
B = np.array([int(r["block"]) for r in A])
L = np.array([float(r["loss"]) for r in A])
worst = 0.0
C = read("coverage_same_column.csv")
for r in C:
    w = {"loss, every case": np.maximum(L, 0), "harmful cases, equal": (L > 0.01 + 1e-12) * 1.0, "harmful cases, loss": np.maximum(L, 0) * (L > 0.01 + 1e-12)}[r["weights"]]
    s = f"_{r['n']}_t{float(r['t_rel']):g}"
    x = np.array([float(a[r["rule"] + s]) - (float(a[r["minus"] + s]) if r["minus"] else 0.0) for a in A])
    num, den = np.array([(w * x)[B == b].sum() for b in range(nb)]), np.array([w[B == b].sum() for b in range(nb)])
    est = num.sum() / den.sum()
    d = den[idx].sum(axis=1)
    bt = np.where(d > 0, num[idx].sum(axis=1) / np.maximum(d, 1e-12), 0.0)
    jk = (num.sum() - num) / (den.sum() - den)
    p = np.clip(((bt < est).sum() + (bt == est).sum() / 2) / len(bt), 0.5 / len(bt), 1 - 0.5 / len(bt))
    u = (nb - 1) * (jk.mean() - jk)
    a = (u ** 3).sum() / nb ** 3 / (6 * ((u ** 2).sum() / nb ** 2) ** 1.5) if u.any() else 0.0
    z0 = norm.ppf(p)
    q = [np.percentile(bt, 100 * norm.cdf(z0 + (z0 + v) / (1 - a * (z0 + v)))) for v in norm.ppf([0.025, 0.975])]
    worst = max(worst, abs(est - float(r["value"])))
    r["d"] = max(abs(q[0] - float(r["lo"])), abs(q[1] - float(r["hi"])))
line.append(f"coverage_same_column.csv: {len(C)} rows, largest difference of a value {worst:.1e}, of an interval end {max(r['d'] for r in C):.1e}")
ok = not bad and worst < 1e-12 and max(r["d"] for r in C) < 1e-2
line.append(f"site detection: {'PASS' if ok else 'FAIL'} (interval ends within 0.01: means of few cases repeat, so ties fall either way)")
print("\n".join(line))
(run / "independent_check_sites.txt").write_text("\n".join(line) + "\n", encoding="utf-8")
sys.exit(0 if ok else 1)
