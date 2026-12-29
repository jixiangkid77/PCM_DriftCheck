#!/usr/bin/env python3
"""Independent check of an E9.6 run, from the protocol: the same quantities by quadrature from the formulas of the models, written out here, against
the drawn devices of the run, and comparison.csv from levels.csv.

    python experiments/E9.6/independent/e96_check.py --run results/E9.6/<runstamp>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import erf

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
from pcm_drift.provenance import same_version  # noqa: E402

BAD = 0
Z = np.linspace(-9, 9, 20001)
PDF = np.exp(-Z * Z / 2) / math.sqrt(2 * math.pi) * (Z[1] - Z[0])


def line(what, n, bad):
    global BAD
    BAD += bad > 0
    print(f"{what}: {n} compared, {bad} differ, {'PASS' if bad == 0 else 'FAIL'}")


def mean(f):
    """Mean of f of a standard normal variable."""
    return float((f(Z) * PDF).sum())


def log_(x):
    return math.log(max(x, 1e-7))


def model(name, g):
    """Largest conductance (uS), t0 (s), pulse of the read (s), spread after programming, mean and spread of the exponent before its absolute value."""
    if name == "hermes1":
        s = (0.15781817 + 2.32443916 * g - 2.16310839 * g ** 2 + 0.68841818 * g ** 3) / 10.35
        mu = min(max(-0.0387 * log_(g) - 0.0182, 0.0720), 0.13) if g < 0.0945 else 0.0736 - 0.0126 * g - 0.0436 * g * g
        sd = min(max(-0.0120 * log_(g) - 0.0023, 0.0124), 0.04) if g < 0.3039 else 0.0104 + 0.0116 * g - 0.0165 * g * g
        return 10.35, 200.0, 512e-9, s, mu, sd
    if name == "hermes2":
        s = (0.16603222 + 4.71806468 * g - 8.48101252 * g ** 2 + 4.68961419 * g ** 3) / 20.7
        mu = min(max(-0.0387 * log_(g) - 0.0182, 0.0720), 0.13) if g < 0.0945 else 0.0736 - 0.0126 * g - 0.0436 * g * g
        sd = min(max(-0.0117 * log_(g) - 0.0057, 0.0091), 0.04) if g < 0.3055 else 0.0073 + 0.0093 * g - 0.0118 * g * g
        return 20.7, 300.0, 512e-9, s, mu, sd
    s = (0.26348 + 1.9650 * g - 1.1731 * g * g) / 25.0
    return 25.0, 20.0, 250e-9, s, min(max(0.0244 - 0.0155 * log_(g), 0.049), 0.1), min(max(-0.0059 - 0.0125 * log_(g), 0.008), 0.045)


def noise(name, g):
    """Relative read noise at the programmed conductance g (array)."""
    g = np.maximum(g, 1e-300)
    if name == "pcmlike":
        return np.minimum(0.0088 / np.maximum(g ** 0.65, 1e-3), 0.2)
    if name == "hermes1":
        return np.where(g < 0.1591, np.clip(0.0038 - 0.0078 * np.log(g), 0.0179, 0.04), 0.0088 + 0.0768 * g - 0.1352 * g ** 2 + 0.0664 * g ** 3)
    return np.where(g < 0.16, np.clip(-0.0069 - 0.0117 * np.log(g), 0.015, 0.04), 0.0123 + 0.0211 * g - 0.0280 * g ** 2 + 0.0069 * g ** 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    run = Path(ap.parse_args().run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, n = cfg["plan"], cfg["plan"]["e9_6"]["devices"]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]), sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    rows = list(csv.DictReader(open(run / "levels.csv", encoding="utf-8")))
    tot, bad, worst, tol = 0, 0, 0.0, 6.0 / math.sqrt(n)
    for r in rows:
        name, g = r["model"], float(r["g_over_gmax"])
        gmax, t0, tr, s, mu, sd = model(name, g)
        prog, nu = lambda z: np.maximum(g + s * z, 0.0), lambda z: np.abs(mu + sd * z)  # noqa: E731,B023
        m1, m2, n1, n2 = mean(prog), mean(lambda z: prog(z) ** 2), mean(nu), mean(lambda z: nu(z) ** 2)
        want = {"sd_programmed_uS": math.sqrt(m2 - m1 ** 2) * gmax, "sd_programmed_pct_of_gmax": 100 * math.sqrt(m2 - m1 ** 2), "nu_mean": n1, "nu_sd": math.sqrt(n2 - n1 ** 2), "nu_sd_over_mean": math.sqrt(n2 - n1 ** 2) / n1}
        if g:
            want["sd_programmed_pct_of_g"] = want["sd_programmed_pct_of_gmax"] / g
        for k, t in [(f"{h:g}h", 1 + 3600 * h / t0) for h in P["e9_6"]["hours"]] + [(f"{t:g}t0", t) for t in P["e9_6"]["t_rel"]]:
            f = math.log((t0 * t + tr) / (2 * tr))
            d1, d2 = mean(lambda z: t ** -nu(z)), mean(lambda z: t ** (-2 * nu(z)))  # noqa: B023
            u = lambda z: noise(name, prog(z)) * math.sqrt(f)  # noqa: E731,B023  relative noise of the read, which ends at zero
            low, d = lambda x: 0.5 * (1 + erf(1 / x / math.sqrt(2))), lambda x: x * np.exp(-0.5 / x ** 2) / math.sqrt(2 * math.pi)  # noqa: E731
            q1, q2 = mean(lambda z: prog(z) * (low(u(z)) + d(u(z)))), mean(lambda z: prog(z) ** 2 * ((1 + u(z) ** 2) * low(u(z)) + d(u(z))))  # noqa: B023
            want[f"decrease_pct_{k}"], want[f"spread_pct_{k}"] = 100 * (1 - d1), 100 * math.sqrt(q2 * d2 / (q1 * d1) ** 2 - 1)
        for k, v in want.items():
            got = float(r[k])
            if k.startswith("decrease"):                                      # its error: spread of the drift factor over the root of the number of devices
                off = abs(got - v) / (100 * tol * max(math.sqrt(n2 - n1 ** 2) * 14 * (1 + 2 * (g < 0.05)), 0.01))
            else:
                off = abs(got / v - 1) / (tol * (3 if g < 0.05 else 1.5))
            tot, bad, worst = tot + 1, bad + (off > 1), max(worst, off)
    line(f"B levels.csv against quadrature (largest deviation {worst:.2f} of the allowed one)", tot, bad)
    T = {(r["model"], round(float(r["g_over_gmax"]), 6)): r for r in rows}
    n = bad = 0
    sets = {"eleven": [round(0.1 * k, 1) for k in range(11)], "four": [1 / 6, 1 / 3, 1 / 2, 2 / 3], "1/6": [1 / 6], "1/3": [1 / 3], "1/2": [1 / 2], "2/3": [2 / 3]}
    old = list(csv.DictReader(open(run / "comparison.csv", encoding="utf-8")))
    for r, want in zip(old, P["measured"]):
        n, bad = n + 1, bad + ([r[k] for k in ("source", "doi", "quantity", "levels", "measured_lo", "measured_hi", "unit")] != [str(x) for x in want])
        for m in P["models"]:
            col, how = {"median": ("sd_programmed_pct_of_gmax", np.median), "mean d": ("nu_mean", np.mean), "spread": ("sd_programmed_pct_of_g", np.max), "largest de": ("decrease_pct_14h", np.max),
                        "largest sp": ("spread_pct_14h", np.max), "largest st": ("sd_programmed_pct_of_gmax", np.max)}[next(k for k in ("median", "mean d", "spread", "largest de", "largest sp", "largest st") if r["quantity"].startswith(k))]
            v = how([float(T[m, round(g, 6)][col]) for g in sets[r["levels"]]])
            n, bad = n + 1, bad + (abs(float(r[m]) - v) > 1e-9 * abs(v))
    line("C comparison.csv from levels.csv and the plan", n, bad + abs(len(old) - len(P["measured"])))
    print(f"R3 independent check: {'FAIL' if BAD else 'PASS'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
