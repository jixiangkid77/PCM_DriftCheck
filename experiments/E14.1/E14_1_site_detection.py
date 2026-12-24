#!/usr/bin/env python3
"""E14.1, correction after the run: detection of a fault at the column whose accuracy loss was measured.

sites.csv and coverage.csv of the run put the accuracy loss of a fault at the site of the first
device draw beside its detection averaged over all eight draws, whose faults sit in other groups
and columns. Here both belong to the same site: the loss of the site runs (t0, 500 images) and the
share of windows in which the first draw's faulty group is reported, at t0 and at 10^4 t0, direct
readout, one read state per age, with the matched k of windows.csv.

Run from the project root:

    python experiments/E14.1/E14_1_site_detection.py --run results/E14.1/<runstamp>

Outputs in the run directory: sites_same_column.csv, coverage_same_column.csv.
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

SHOW = ("const_t0", "band", "bandw", "const_pm", "bandw_pm", "comb_pm", "comb_pm_half")
HARM = 0.01


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def write(p, rows):
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    run = Path(ap.parse_args().run)
    P = json.loads((run / "config.json").read_text(encoding="utf-8"))["plan"]
    e, rules, faults, ages = P["e14_1"], [r[0] for r in P["rules"]], P["faults"], P["t_grid"]
    kk = {(r["rule"], float(r["t_rel"]), int(r["n"])): int(r["k_matched"]) for r in read(run / "windows.csv")
          if r["readout"] == "direct" and r["read"] == "per_time"}
    sites = read(run / "sites.csv")
    nb = 1 + max(int(r["block"]) for r in sites)
    ft = [np.load(run / "records" / f"block_{b}.npz")["ft_w"][:, :, 0, 0, :, 0].astype(int) for b in range(nb)]     # fault, rule, age, window
    cols = [(u, t, n) for t in (1.0, e["t_primary"]) for u in SHOW for n in e["windows"]]
    rows = []
    for r in sites:
        w = ft[int(r["block"])][faults.index(r["fault"])]
        o = {"block": int(r["block"]), "layer": r["layer"], "fault": r["fault"], "loss": float(r["loss"])}
        for u, t, n in cols:
            c = w[rules.index(u), ages.index(t)].reshape(-1, n // e["windows"][0]).sum(axis=1)
            o[f"{u}_{n}_t{t:g}"] = float((c >= kk[(u, t, n)]).mean())
        rows.append(o)
    write(run / "sites_same_column.csv", rows)
    idx = np.random.default_rng(np.random.SeedSequence([e["seed_base"], 14])).integers(0, nb, (e["n_boot"], nb))
    blk, loss = np.array([r["block"] for r in rows]), np.array([max(r["loss"], 0.0) for r in rows])
    harm = np.array([r["loss"] > HARM + 1e-12 for r in rows])
    out = []

    def share(name, weight, x, ref, base):
        """Weighted mean of x (minus that of ref) with the interval over the blocks."""
        num = np.bincount(blk, weight * (x - ref), nb)
        den = np.bincount(blk, weight, nb)
        bt = num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1e-12)
        jk = (num.sum() - num) / np.maximum(den.sum() - den, 1e-12)
        est = float(num.sum() / den.sum())
        lo, hi = bca_interval(bt, est, [jk], e["level"])
        out.append({"weights": name, **base, "value": est, "lo": lo, "hi": hi})

    for t in (1.0, e["t_primary"]):
        for n in e["windows"]:
            v = {u: np.array([r[f"{u}_{n}_t{t:g}"] for r in rows]) for u in SHOW}
            for name, w in (("loss, every case", loss), ("harmful cases, equal", harm.astype(float)), ("harmful cases, loss", loss * harm)):
                for u in SHOW:
                    share(name, w, v[u], 0.0, {"t_rel": t, "n": n, "rule": u, "minus": ""})
                for a, b in (("comb_pm_half", "band"), ("comb_pm_half", "const_t0"), ("comb_pm", "const_t0"), ("comb_pm", "const_pm")):
                    share(name, w, v[a], v[b], {"t_rel": t, "n": n, "rule": a, "minus": b})
    write(run / "coverage_same_column.csv", out)
    print(f"{len(rows)} cases, {int(harm.sum())} harmful; share of the loss in the harmful cases {loss[harm].sum() / loss.sum():.3f}")
    for r in out:
        if r["n"] == 1000:
            print(f"{r['weights']:22s} t/t0 {r['t_rel']:g}  {r['rule']}{' - ' + r['minus'] if r['minus'] else ''}: {r['value']:+.3f} ({r['lo']:+.3f} to {r['hi']:+.3f})")


if __name__ == "__main__":
    main()
