#!/usr/bin/env python3
"""Independent check of an E10.1 run, written from experiments/E10.1/E10_1_protocol.md; the experiment code is not used.

  A  hashed inputs of the run
  B  every row of bound.csv from device moments on Gauss-Hermite nodes and root finding
  C  the share of the variance removed by the probe, against sampled devices

    python experiments/E10.1/independent/e101_check.py --run results/E10.1/<runstamp>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
from pcm_drift.devices import MODELS  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

CASES = {"hermes1": ("hermes1", 0.05), "hermes2": ("hermes2", 0.05), "pcmlike": ("pcmlike", 0.05),
         "hermes1_gmin0": ("hermes1", 0.0)}
LAM, M = 1.0 / 16.0, 16
OK = True


def line(name, good, text):
    global OK
    OK &= bool(good)
    print(f"{name}: {'PASS' if good else 'FAIL'} - {text}", flush=True)


def trapezoid():
    x = np.linspace(-9.0, 9.0, 3001)
    w = np.exp(-x * x / 2.0)
    w[[0, -1]] *= 0.5
    return x, w / w.sum()


X, WX = trapezoid()


class Dev:
    """Moments of one device: E[G(t)], E[G(t) G(t1)] with read draws of correlation rho."""

    def __init__(self, dev, n=1201, gmin=0.05):
        self.dev, self.g = dev, np.linspace(gmin, 1.0, n)
        gp = np.clip(self.g[:, None] + dev.sigma_prog(self.g)[:, None] * X, 0.0, None)
        mu, sd = dev.nu_params(self.g)
        self.nu = np.abs(mu[:, None] + sd[:, None] * X)
        self.a1, self.a2 = (gp * WX).sum(1), (gp * gp * WX).sum(1)
        self.aq = ((gp * dev.q_read(gp)) ** 2 * WX).sum(1)

    def decay(self, lt):
        return (np.exp(-self.nu * lt) * WX).sum(1)

    def cov(self, t, t1, rho):
        l, l1 = math.log(t), math.log(t1)
        f = rho * float(self.dev.read_factor(t)) * float(self.dev.read_factor(t1))
        return (self.a2 + f * self.aq) * self.decay(l + l1) - self.a1 ** 2 * self.decay(l) * self.decay(l1)


def rows_of(table, g, gmin, w, U):
    def pair(v):
        a = np.abs(v)
        return np.interp(gmin + (1.0 - gmin) * a, g, table) + table[0]
    return pair(U) + LAM ** 2 * pair(w).sum(-1)


def stored(a):
    rng = np.random.default_rng(np.random.SeedSequence([20261220, 41, 16, 1, a]).spawn(4)[0])
    W = np.clip(rng.normal(0.0, 0.5, (128, 128)), -1.0, 1.0).reshape(128, 8, M)
    return W, np.clip(W.sum(-1) / 16.0, -1.0, 1.0)


def dmin(var, alpha, target):
    s = np.sqrt(var).ravel()
    z = norm.isf(alpha / 2.0)

    def f(lx):
        d = math.exp(lx) * LAM / s
        return float(np.mean(norm.cdf(d - z) + norm.cdf(-d - z))) - target
    return math.exp(brentq(f, math.log(1e-5), math.log(1e4), xtol=1e-12))


def sampled(dev, gmin, w, U, p, t, t1, rho, n, seed):
    """Share of the variance of D_i(t) removed by the probe for the rows of one group, from n sampled copies."""
    rng = np.random.default_rng(seed)
    R = len(U)
    D, D1 = np.zeros((n, R)), np.zeros((n, R))
    v = np.concatenate([U[:, None], w], axis=1)
    coef = np.array([1.0] + [-LAM] * M)
    for sign in (1.0, -1.0):
        g = gmin + (1.0 - gmin) * np.maximum(sign * v, 0.0)
        for j in range(M + 1):
            gj = np.broadcast_to(g[:, j], (n, R))
            xi, ze, e1, e2 = rng.standard_normal((4, n, R))
            gp = dev.program(gj, xi)
            nu = dev.drift_nu(gj, ze)
            D += sign * coef[j] * dev.read(gp, dev.drifted(gp, nu, t), t, rho * e1 + math.sqrt(1.0 - rho ** 2) * e2)
            D1 += sign * coef[j] * dev.read(gp, dev.drifted(gp, nu, t1), t1, e1)
    D, D1 = D - D.mean(0), D1 - D1.mean(0)
    P = D1 @ p
    # least squares of row i on the probe and the other rows: partial correlation from the joint covariance
    J = np.concatenate([D, P[:, None]], axis=1)
    C = np.cov(J.T)
    Q = np.linalg.inv(C)
    return Q[:R, R] ** 2 / (np.diag(Q)[:R] * Q[R, R])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    run = run if run.is_absolute() else REPO / run
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    c = cfg["config"]
    bad = [k for k, h in cfg["input_sha256"].items() if not same_version(REPO, k, h)]
    line("A inputs", not bad, f"{len(cfg['input_sha256'])} hashed files" + (f"; differ: {bad}" if bad else " as in the run"))

    tab = list(csv.DictReader(open(run / "bound.csv", encoding="utf-8")))
    A = [stored(a) for a in range(c["n_arrays"])]
    p = np.stack([np.random.default_rng(np.random.SeedSequence([c["seed_base"], a])).random(128) for a in range(c["n_arrays"])])[:, :, None]
    worst, seen = 0.0, 0
    for name, (model, gmin) in CASES.items():
        dv = Dev(MODELS[model], gmin=gmin)
        V = {}

        def var(t, t1=None, rho=1.0):
            k = (t, t1, rho)
            if k not in V:
                m = dv.cov(t, t if t1 is None else t1, rho)
                V[k] = np.stack([rows_of(m, dv.g, gmin, w, U) for w, U in A])
            return V[k]
        for r in [r for r in tab if r["case"] == name]:
            t, t1 = float(r["t_rel"]), max(float(r["t1_over_t"]) * float(r["t_rel"]), 1.0)
            F, F1 = (float(MODELS[model].read_factor(x)) for x in (t, t1))
            rho = {"0": 0.0, "F": F1 / F, "1": 1.0}[r["rho_kind"]]
            s, s1, cv = var(t), var(t1), var(t, t1, rho)
            rest = p ** 2 * np.maximum(s1 - cv ** 2 / s, 0.0)
            N = rest.sum(1, keepdims=True) - rest
            gone = p ** 2 * cv ** 2 / (p ** 2 * s1 + N) / s
            mine = (dmin(s, c["alpha"], c["target"]), dmin(s * (1 - gone), c["alpha"], c["target"]),
                    dmin(s - cv ** 2 / s1, c["alpha"], c["target"]), float(np.median(gone)))
            for x, k in zip(mine, ("dmin_none", "dmin_probe", "dmin_every_row", "removed_p50")):
                worst = max(worst, abs(x / float(r[k]) - 1.0))
            seen += 1
    line("B table", seen == len(tab) and worst < 2e-3, f"{seen} rows, largest relative difference {worst:.1e}")

    dev, gmin = MODELS["hermes1"], 0.05
    dv = Dev(dev)
    R, txt, good = 16, [], True
    w, U, q = A[0][0][:R, 0], A[0][1][:R, 0], p[0, :R, 0]
    for t, kind in ((1e2, "0"), (1e4, "0"), (1e4, "F"), (1e4, "1")):
        t1 = 0.5 * t
        rho = {"0": 0.0, "F": float(dev.read_factor(t1) / dev.read_factor(t)), "1": 1.0}[kind]
        s, s1, cv = (rows_of(m, dv.g, gmin, w, U) for m in (dv.cov(t, t, 1.0), dv.cov(t1, t1, 1.0), dv.cov(t, t1, rho)))
        rest = q ** 2 * (s1 - cv ** 2 / s)
        gone = q ** 2 * cv ** 2 / (q ** 2 * s1 + rest.sum() - rest) / s
        got = sampled(dev, gmin, w, U, q, t, t1, rho, 40000, [77, int(t), "0F1".index(kind)])
        good &= bool(np.abs(got - gone).max() < 0.02 and abs(got.mean() / gone.mean() - 1) < 0.05)
        txt.append(f"t {t:g}, reads {kind}: {got.mean():.3f} sampled, {gone.mean():.3f} computed")
    line("C sampled devices", good, f"a group of {R} rows; " + "; ".join(txt))
    print("result:", "PASS" if OK else "FAIL")
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())
