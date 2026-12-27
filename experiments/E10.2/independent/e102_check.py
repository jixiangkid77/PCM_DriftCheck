#!/usr/bin/env python3
"""Independent check of an E10.2 run, written from experiments/E10.2/E10_2_protocol.md, the plan and the protocol of E10; the experiment code
is not used. Device formulas are those of the check of E9.

  A  hashed inputs of the run; its plan against the protocol; rows of the tables
  B  mean and variance of a pair by Gauss-Legendre quadrature between the kinks of the device formulas; every column of the tables:
     x_j from the Cholesky factor of S or in closed form, the hull as the largest chord over pairs of points, offsets by a root finder
     the plain sum on the arrays of E10 against the offsets of E10, whatever the number of arrays of the run
  C  sampled.csv against devices drawn here with other seeds. The draws of the devices are independent, the weights of an array are not (16
     of them share a check value): the standard error is that of the mean over the draws, each draw one share over the whole array
  D  identities on random codes: x_j as a leverage from a QR factor, y_j from a code without the pair j
     codes with coefficients that are optimised to exceed the bound, tested on weights that the optimisation did not see

    python experiments/E10.2/independent/e102_check.py --run results/E10.2/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import brentq, minimize  # noqa: E402
from scipy.special import ndtr, ndtri  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E9")]
from e17_check import table  # noqa: E402
from e9_check import Device, time_grid  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

# ---- the protocol ----
CASES = {"hermes1": ("hermes1", 0.05), "hermes2": ("hermes2", 0.05), "pcmlike": ("pcmlike", 0.05), "hermes1_gmin0": ("hermes1", 0.0)}
CODES = [["sum_16", "column", 16, 1, "one"], ["subset_8", "column", 16, 1, "first_8"], ["subset_4", "column", 16, 1, "first_4"], ["subset_2", "column", 16, 1, "first_2"],
         ["subset_1", "column", 16, 1, "first_1"], ["linear_16", "column", 16, 1, "linear"], ["two_32", "column", 32, 2, "one_and_linear"], ["sign_128", "column", 128, 8, "walsh"],
         ["random_128", "column", 128, 8, "normal"], ["row_16", "row", 16, 1, "one"], ["both_32", "both", 32, 1, "one"]]
KINDS = [["devices", 1.0], ["devices", 3.0], ["exact", 1.0]]
PLAN = {"alpha": 0.01, "target": 0.9, "redundancy": [1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0], "offsets": [0.25, 0.5, 1.0], "code_offset": 1.0,
        "sampled_codes": ["sum_16", "subset_4", "linear_16", "two_32", "sign_128"], "sampled_kind": ["devices", 3.0], "n_gain": 1200, "n_weight": 400}
FULL = {"seed_base": 20261340, "n_arrays": 50, "n_sampled": 4000, "n_random_codes": 200}
N, SHARE, E10_RUN = 128, 1 / 16, "20261220_0851"
Z2, Z1 = -ndtri(PLAN["alpha"] / 2), -ndtri(PLAN["alpha"])
STUCK = ["high device stuck low", "high device stuck high", "low device stuck low", "low device stuck high"]

# ---- what may differ ----
TOL = 1e-5             # two quadratures of the device moments: at most 4e-7 of the variance and 3e-6 of what follows from it
ROOT = 1e-6            # R0, as in the protocol
ERRORS = 4.5           # standard errors of a difference of two samples, 20 values
BAD = []


def item(what, mine, rec, tol, small=0.0, keys=None, unit=None):
    """One line: values, largest difference relative to the value (or to `small` if the value is less; in units of `unit` if given), where it is, verdict."""
    a, b = np.asarray(mine, float).ravel(), np.asarray(rec, float).ravel()
    if a.shape != b.shape:
        d = np.array([np.inf])
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            d = np.where(a == b, 0.0, np.abs(a - b) / (np.maximum(np.abs(a), small) if unit is None else np.asarray(unit)))
    d = np.where(np.isnan(d), np.inf, d)
    bad = int((d > tol).sum()) + (d.size == 0)
    where = f" at {' '.join(map(str, keys[int(d.argmax())]))}, {bad} beyond" if bad and keys and len(keys) == d.size else ""
    print(f"{what:<118s} {d.size:>6d} values, largest difference {d.max(initial=0):.1e} (allowed {tol:.1e}){where} {'FAIL' if bad else 'PASS'}", flush=True)
    if bad:
        BAD.append(what)


def count(what, n, bad, note=""):
    print(f"{what:<118s} {n:>6d} values, {bad} differ {note} {'PASS' if not bad else 'FAIL'}", flush=True)
    if bad:
        BAD.append(what)


# ---- devices ----
class Moments:
    """Mean conductance and variance of a device over the target, mean and variance of a pair over the stored value; linear between 2001 values of |v|."""

    def __init__(self, case, t):
        name, self.lo = CASES[case]
        dev = Device(name)
        self.v = np.arange(2001) / 2000
        g = self.lo + (1 - self.lo) * self.v
        mu, sd = dev.nu_params(g)
        c = np.array({"hermes1": [0.1591, math.exp(-0.0362 / 0.0078), math.exp(-0.0141 / 0.0078)], "hermes2": [0.16, math.exp(-0.0469 / 0.0117), math.exp(-0.0219 / 0.0117)],
                      "pcmlike": [0.044 ** (1 / 0.65), 1e-3 ** (1 / 0.65)]}[name])                  # where the read noise changes its form
        x, w = self.nodes((np.append(0, c) - g[:, None]) / dev.sigma_p(g)[:, None])
        y, u = self.nodes((-mu / sd)[:, None])
        gp, nu = dev.program(g[:, None], x), dev.drift_nu(g[:, None], y)
        self.m = (gp * w).sum(axis=1) * (t ** -nu * u).sum(axis=1)
        self.d = (gp ** 2 * (1 + (dev.F(t) * np.nan_to_num(dev.q(gp))) ** 2) * w).sum(axis=1) * (t ** (-2 * nu) * u).sum(axis=1) - self.m ** 2
        self.var = self.d + self.d[0]

    @staticmethod
    def nodes(at):
        """Gauss-Legendre points and normal weights on [-8, 8] with panels that end at the given places."""
        x, w = np.polynomial.legendre.leggauss(12)
        p = np.sort(np.clip(np.column_stack([np.tile(np.arange(-8.0, 9.0), (len(at), 1)), at]), -8, 8), axis=1)
        a, h = (p[:, :-1, None] + p[:, 1:, None]) / 2, (p[:, 1:, None] - p[:, :-1, None]) / 2
        z = a + h * x
        return z.reshape(len(p), -1), (h * w * np.exp(-z * z / 2) / math.sqrt(2 * math.pi)).reshape(len(p), -1)

    def ve(self, v):
        return np.interp(np.abs(v), self.v, self.var)

    def h(self, v):
        return np.sign(v) * (np.interp(np.abs(v), self.v, self.m) - self.m[0])


def weights(a):
    """Weights of array a of E10: the first draw of the first of the four generators of E9."""
    return np.clip(0.5 * np.random.default_rng(np.random.SeedSequence([20261220, 41, 16, 1, a]).spawn(4)[0]).standard_normal((N, N)), -1, 1)


def power(d):
    return ndtr(d - Z2) + ndtr(-d - Z2)


# ---- codes ----
def coefficients(kind, g, q, c, seed):
    j = np.arange(g)
    if kind == "walsh":
        B = np.array([[(-1.0) ** bin(k & i).count("1") for i in j] for k in range(q)])
    elif kind == "normal":
        B = np.random.default_rng(np.random.SeedSequence([seed, 1])).standard_normal((q, g))
    else:
        B = {"one": [j * 0 + 1.0], "linear": [j + 1.0], "one_and_linear": [j * 0 + 1.0, j + 1.0]}.get(kind) or [(j < int(kind.split("_")[1])) * 1.0]
    B = np.array(B)
    return B * c / 4 / np.sqrt((B ** 2).sum(axis=1, keepdims=True))


def gains(code, kind, c, W, V, mo, seed):
    """x_j of every weight; arrays x rows x columns."""
    _, way, g, q, form = code
    n = len(W)
    if way == "both":
        # a block of g rows and g columns shares no check value with another block: g row sums, then g column sums
        b, K = c / 4 / math.sqrt(g), N // g
        w, v = [x.reshape(n, K, g, K, g).transpose(0, 1, 3, 2, 4).reshape(-1, g, g) for x in (W, V)]
        S = np.zeros((len(w), 2 * g, 2 * g))
        S[:, :g, g:], S[:, g:, :g] = b * b * v, b * b * v.transpose(0, 2, 1)
        i, s = np.arange(2 * g), np.concatenate([w.sum(axis=2), w.sum(axis=1)], axis=1)
        S[:, i, i] = b * b * np.concatenate([v.sum(axis=2), v.sum(axis=1)], axis=1) + (mo.ve(np.clip(b * s, -1, 1)) if kind == "devices" else 0.0)
        m = 2 * g - (kind == "exact")                                                                # exact: the last column sum follows from the others
        L = np.zeros((len(w), 2 * g, 2 * g))
        L[:, :m, :m] = np.linalg.inv(np.linalg.cholesky(S[:, :m, :m]))
        M = L.transpose(0, 2, 1) @ L
        x = b * b * (M[:, i[:g], i[:g]][:, :, None] + M[:, i[g:], i[g:]][:, None, :] + 2 * M[:, :g, g:])
        return x.reshape(n, K, K, g, g).transpose(0, 1, 3, 2, 4).reshape(n, N, N)
    if way == "row":
        return gains(["", "column", g, q, form], kind, c, W.transpose(0, 2, 1), V.transpose(0, 2, 1), mo, seed).transpose(0, 2, 1)
    B = coefficients(form, g, q, c, seed)
    w, v = W.reshape(n, N, N // g, g), V.reshape(n, N, N // g, g)
    D = mo.ve(np.clip(w @ B.T, -1, 1)) if kind == "devices" else np.zeros((n, N, N // g, q))
    if q == 1:
        x = B[0] ** 2 / (D + (v * B[0] ** 2).sum(axis=-1, keepdims=True))
    elif q == 2:
        a, d, o = [(v * p).sum(axis=-1, keepdims=True) for p in (B[0] ** 2, B[1] ** 2, B[0] * B[1])]
        a, d = a + D[..., :1], d + D[..., 1:]
        x = (d * B[0] ** 2 + a * B[1] ** 2 - 2 * o * B[0] * B[1]) / (a * d - o * o)
    else:
        S = np.einsum("...j,kj,lj->...kl", v, B, B, optimize=True)
        S[..., np.arange(q), np.arange(q)] += D
        x = np.square(np.linalg.inv(np.linalg.cholesky(S)) @ B).sum(axis=-2)
    return x.reshape(n, N, N)


def root(f, guess):
    """Offset at which the rising function f crosses zero."""
    a, b = 0.8 * guess, 1.25 * guess
    while f(a) > 0:
        a *= 0.6
    while f(b) < 0:
        b *= 1.6
    return brentq(f, a, b, xtol=1e-13 * guess, rtol=1e-11)


# ---- bound ----
class Bound:
    """Points of the hull for the weights of the run."""

    def __init__(self, mo, share, mean_v):
        self.v, self.p = mo.var[::5], share
        y = np.append(0, 10 ** np.linspace(-6, 6, PLAN["n_gain"]))[:, None] / mean_v
        x = y / (1 + self.v * y)
        self.a, self.r = (self.v * x) @ share, np.sqrt(x)

    def points(self, offset, test=power):
        return test(offset * self.r) @ self.p

    def at(self, P, s):
        """Hull at the abscissa s: the highest chord from a point at or before s to one behind it."""
        k = int(np.searchsorted(self.a, s, side="right"))
        if k == len(self.a):
            return P[-1]                                                                             # behind the last point the bound no longer rises
        l, h = self.a[:k, None], self.a[None, k:]
        return float((P[:k, None] + (P[None, k:] - P[:k, None]) * (s - l) / (h - l)).max())


def optimise(B0, W, V, mo, kind, length, rounds):
    """Coefficients (check values x weights) with the largest mean detection of an offset of 1 over the rows of W, rows of B of the given length."""
    q, n = B0.shape

    def f(b):
        b = b.reshape(q, n)
        size = np.sqrt((b * b).sum(axis=1, keepdims=True))
        B = b * length / size
        D = mo.ve(np.clip(W @ B.T, -1, 1)) if kind == "devices" else np.zeros((len(W), q))
        S = np.einsum("ij,kj,lj->ikl", V, B, B, optimize=True)
        S[:, np.arange(q), np.arange(q)] += D + 1e-12
        A = np.linalg.solve(S, np.broadcast_to(B, (len(W), q, n)))
        r = np.sqrt(np.maximum((A * B).sum(axis=1), 1e-300))
        phi = (np.exp(-(r - Z2) ** 2 / 2) - np.exp(-(r + Z2) ** 2 / 2)) / math.sqrt(2 * math.pi) / (2 * r)
        P = A * phi[:, None]
        G = (2 * P - 2 * np.einsum("ikl,ilj->ikj", np.einsum("ikj,ilj->ikl", P, A), B[None] * V[:, None], optimize=True)).sum(axis=0) / phi.size      # the variance of the check value held fixed
        G = (G - (G * B).sum(axis=1, keepdims=True) * B / length ** 2) * length / size
        return -power(r).mean(), -G.ravel()
    return minimize(f, B0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": rounds}).x.reshape(q, n)


def sampled(rec, T, w, e):
    """C: shares of the normal test on devices drawn here; array 0."""
    kind, c = PLAN["sampled_kind"]
    draws, got, normal = 2000, {}, {}
    for ti, t in enumerate((T[0], T[-1])):
        mo, dev, rng = Moments("hermes1", t), Device("hermes1"), np.random.default_rng([e["seed_base"], 102, ti])
        v, B, U, fac = mo.ve(w), {}, {}, {}
        for x in CODES:
            if x[0] in PLAN["sampled_codes"]:
                b = B[x[0]] = coefficients(x[4], x[2], x[3], c, e["seed_base"])
                u = U[x[0]] = np.clip(w.reshape(N, -1, x[2]) @ b.T, -1, 1)
                S = np.einsum("...j,kj,lj->...kl", v.reshape(N, -1, x[2]), b, b, optimize=True)
                S[..., np.arange(len(b)), np.arange(len(b))] += mo.ve(u)
                A = np.linalg.solve(S, np.broadcast_to(b, (*S.shape[:2], *b.shape)))
                g = np.sqrt((A * b).sum(axis=-2))
                fac[x[0]] = A, g, g > 0
                got[t, x[0]], normal[t, x[0]] = ([], []), power(g[g > 0]).mean()

        def pairs(s, k):
            """k draws of the pairs that store s, less their mean."""
            out = -mo.h(s)  # noqa: B023
            for sign in (1, -1):
                g = mo.lo + (1 - mo.lo) * np.maximum(sign * s, 0)  # noqa: B023
                z = rng.standard_normal((3, k, *s.shape), np.float32)  # noqa: B023
                gp = dev.program(g, z[0])  # noqa: B023
                out = out + sign * dev.read(gp, dev.drift(gp, dev.drift_nu(g, z[1]), t), t, z[2])  # noqa: B023
            return out
        for _ in range(draws // 40):
            data = pairs(w, 40)
            for x, (A, g, on) in fac.items():
                s = pairs(U[x], 40) - data.reshape(40, N, -1, B[x].shape[1]) @ B[x].T
                z = np.einsum("...kj,...k->...j", A, s, optimize=True) / np.where(on, g, 1)
                f = lambda y: (np.abs(y)[:, on] > Z2).mean(axis=1)  # noqa: B023, E731
                got[t, x][0].extend(f(z))
                got[t, x][1].extend((f(z + g) + f(z - g)) / 2)                                       # both signs of the offset for every draw
    a, b, lim = [], [], []
    keys = [(t, x) for t, x in got if ("hermes1", t, x, kind, c) in rec]
    near = math.sqrt(1 / draws + 1 / e["n_sampled"])
    for t, x in keys:
        r = rec["hermes1", t, x, kind, c]
        y = np.array(got[t, x])
        a, b, lim = [*a, *y.mean(axis=1)], b + [float(r["false_alarms"]), float(r["detection"])], [*lim, *(y.std(axis=1) * near)]
    for i, name in enumerate(("false alarms", "detection of an offset of 1")):
        print(f"  sampled {name}: standard error of a difference {min(lim[i::2]):.1e} to {max(lim[i::2]):.1e}, from the counts alone it would be "
              f"{min(math.sqrt(p * (1 - p) / float(rec['hermes1', t, x, kind, c]['draws'])) for p, (t, x) in zip(a[i::2], keys)):.1e} or more")
        item(f"C sampled.csv: {name}, in standard errors of a difference", a[i::2], b[i::2], ERRORS, 0.0, keys, lim[i::2])
    item("C sampled.csv: normal value of the detection", [normal[k] for k in keys], [rec[("hermes1", *k, kind, c)]["detection_normal"] for k in keys], TOL, 0.0, keys)
    size = {x[0]: 0.25 if x[0] == "subset_4" else 1.0 for x in CODES}
    whole = lambda x: abs(x - round(x)) < 1e-6  # noqa: E731
    alike = {"sum_16": 16, "subset_4": 4, "linear_16": 16, "two_32": 1, "sign_128": 16}              # weights with the same |T|
    count("C sampled.csv: share of the weights, number of draws, alarms are whole numbers", 4 * len(keys), sum((float(r["weights_covered"]) != size[k[2]]) + (float(r["draws"]) != size[k[2]] * N * N * e["n_sampled"])
          + (not whole(float(r["draws"]) * float(r["false_alarms"]) / alike[k[2]])) + (not whole(2 * float(r["draws"]) * float(r["detection"]))) for k, r in rec.items()))


def random_codes(seed):
    """D: identities on codes with random size, coefficients and variances."""
    rng, worst, m = np.random.default_rng([seed, 103]), np.zeros(5), 400
    for i in range(m):
        k = int(rng.integers(2, 65))
        q = int(rng.integers(1, k + 1))
        B, v = rng.standard_normal((q, k)) * rng.choice([0.01, 1, 30], (q, 1)), np.exp(rng.uniform(-9, -2, k))
        D = np.zeros(q) if i % 4 == 0 else np.exp(rng.uniform(-12, 0, q))
        Q = np.linalg.qr(np.vstack([(B * np.sqrt(v)).T, np.diag(np.sqrt(D))]))[0]
        lev, tail = (Q[:k] ** 2).sum(axis=1), (Q[k:] ** 2).sum()                                      # v_j x_j, and the part of the check values
        S = (B * v) @ B.T + np.diag(D)
        x, sk = (B * np.linalg.solve(S, B)).sum(axis=0), ((B * B) @ v)
        j = int(rng.integers(k))
        rest = S - v[j] * np.outer(B[:, j], B[:, j])
        if np.linalg.cond(rest) < 1e9:
            y = B[:, j] @ np.linalg.solve(rest, B[:, j])
            worst[2] = max(worst[2], abs(x[j] - y / (1 + v[j] * y)) * v[j])
        worst = np.maximum(worst, [abs(lev.sum() - q + tail), np.abs(v * x - lev).max(), 0.0, lev.sum() - q, lev.sum() - (sk / (sk + D)).sum()])
        worst[3] = max(worst[3], lev.max() - 1)
    item("D random codes: what the check values share out is q less the trace; x_j from two factors; x from y", worst[:3], np.zeros(3), 1e-8, 1.0)
    item("D random codes: never more than q, 1 for a weight, and what the plain sums over separate groups reach", np.maximum(worst[3:], 0), np.zeros(2), 1e-8, 1.0)


def optimised(rows, seed):
    """D: codes over 32 weights that are fitted on some rows of the arrays and tested on others."""
    train, test, high = rows[:1500], rows[len(rows) // 2:][:20000], []
    for case, t in (("hermes1", 1.0), ("hermes1", 1e6), ("hermes1_gmin0", 1e6)):
        mo = Moments(case, t)
        Vt, Vs, mv = mo.ve(train), mo.ve(test), mo.ve(test).mean()
        share_ = np.bincount(np.rint(np.abs(test) * PLAN["n_weight"]).astype(int).ravel(), minlength=PLAN["n_weight"] + 1) / test.size
        hull = Bound(mo, share_, mv)
        for (kind, c), q in ((k, q) for k in KINDS for q in (1, 2, 4)):
            s = c * c / 16 * mv
            top_ = hull.at(hull.points(1.0), q / 32 * (1.0 if kind == "exact" else s / (s + mo.var.min())))
            best = None
            for start in range(3):
                B = np.random.default_rng([seed, 104, start]).standard_normal((q, 32)) if start else np.array([[(-1.0) ** bin(k & i).count("1") for i in range(32)] for k in range(q)]) * (np.arange(32) < (8 * q if c == 1.0 else 16 * q))
                B = optimise(B + 1e-3, train, Vt, mo, kind, c / 4, 60)
                B *= c / 4 / np.sqrt((B * B).sum(axis=1, keepdims=True))
                S = np.einsum("ij,kj,lj->ikl", Vs, B, B, optimize=True)
                S[:, np.arange(q), np.arange(q)] += mo.ve(np.clip(test @ B.T, -1, 1)) if kind == "devices" else 1e-13
                p = power(np.sqrt((np.linalg.solve(S, np.broadcast_to(B, (len(test), q, 32))) * B).sum(axis=1))).mean(axis=1)
                if best is None or p.mean() > best[0]:
                    best = p.mean(), p.std() / math.sqrt(len(p))
            b, v = c / 4 / math.sqrt(32 / q), Vs.reshape(len(test), q, -1)                           # plain sums of 32 / q weights
            y = b * b / (b * b * v.sum(axis=2) + (mo.ve(np.clip(b * test.reshape(v.shape).sum(axis=2), -1, 1)) if kind == "devices" else 0.0))
            high.append((best[0] - top_, best[1], best[0], top_, power(np.sqrt(y)).mean()))
    high = np.array(high)
    i = int(np.argmax(high[:, 0]))
    print(f"  optimised codes: {(high[:, 2] > high[:, 4]).sum()} of {len(high)} find more than the plain sum, by up to {(high[:, 2] - high[:, 4]).max():.3f}; "
          f"closest to the bound {high[i, 0]:+.4f} (detection {high[i, 2]:.4f}, bound {high[i, 3]:.4f}, standard error {high[i, 1]:.1e})")
    item("D optimised codes, one, two and four check values per 32 weights: mean detection above the bound, less three errors", np.maximum(high[:, 0] - 3 * high[:, 1], 0), 0 * high[:, 0], 1e-9, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    run, t0 = Path(ap.parse_args().run).resolve(), time.time()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e10_2"]
    # A
    if not P["smoke"]:
        count("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
              sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
        count("A plan: seed, arrays, draws, random codes", len(FULL), sum(e[k] != v for k, v in FULL.items()))
    count("A plan: level, redundancies, offsets, sampled codes, points of the hull; codes and check values", len(PLAN) + 2, sum(e[k] != v for k, v in PLAN.items()) + (P["codes"] != CODES) + (P["kinds"] != KINDS))
    T = {c: [float(t) for t in time_grid(Device(m), 2e8)] for c, (m, _) in CASES.items()}
    at = [(c, t) for c in CASES for t in T[c]]
    uses = [(k, s, u) for k, s in map(tuple, KINDS) for u in (("any", "plain") if k == "devices" else ("any",))]
    want = {"bound": {(*a, r, *u) for a in at for r in PLAN["redundancy"] for u in uses}, "stuck": {(*a, SHARE, *u) for a in at for u in uses},
            "codes": {(c, t, x[0], *k) for c, t in at for x in CODES for k in map(tuple, KINDS) if x[0] == "sum_16" or c == "hermes1" or t in (T[c][0], T[c][-1])},
            "sampled": {("hermes1", t, x, *PLAN["sampled_kind"]) for t in (T["hermes1"][0], T["hermes1"][-1]) for x in PLAN["sampled_codes"]}}
    names = {"bound": ("redundancy", "check_values", "scale", "use"), "stuck": ("redundancy", "check_values", "scale", "use"), "codes": ("code", "check_values", "scale"), "sampled": ("code", "check_values", "scale")}
    rec, primary = {}, {r["claim"]: r for r in table(run / "primary.csv")}
    for k, keys in names.items():
        x = table(run / f"{k}.csv")
        rec[k] = {(r["case"], float(r["t_rel"]), *(float(r[y]) if y in ("redundancy", "scale") else r[y] for y in keys)): r for r in x}
        count(f"A {k}.csv: one row of every combination of the protocol", len(x), len(want[k] ^ set(rec[k])) + len(x) - len(rec[k]))
    # B
    n, more = e["n_arrays"], 50
    W = np.array([weights(a) for a in range(max(n, more))])
    share = np.bincount(np.rint(np.abs(W[:n]) * PLAN["n_weight"]).astype(int).ravel(), minlength=PLAN["n_weight"] + 1) / (n * N * N)
    mine, zero = {k: {} for k in rec}, {}
    for case, t in at:
        mo = Moments(case, t)
        V = mo.ve(W)
        x = gains(CODES[0], "devices", 1.0, W, V, mo, 0)
        zero[case, t] = root(lambda d: power(d * np.sqrt(x)).mean() - PLAN["target"], 3.0)  # noqa: B023
        V = V[:n]
        mv, rate = V.mean(), {}
        for code in CODES:
            for kind, c in KINDS:
                key = (case, t, code[0], kind, c)
                if key not in want["codes"]:
                    continue
                r = np.sqrt(gains(code, kind, c, W[:n], V, mo, e["seed_base"]))
                p = power(PLAN["code_offset"] * r)
                a, line_ = p.mean(axis=(1, 2)), p.mean(axis=(0, 2) if code[1] == "row" else (0, 1))
                every = bool((r > 0).all())
                rate[code[0], kind, c] = (V * r * r).mean() / SHARE
                mine["codes"][key] = [rate[code[0], kind, c], a.mean(), a.std(ddof=1) / math.sqrt(n), line_.min(), line_.max(), p.min(), *(power(d * r).mean() for d in PLAN["offsets"][:2]), root(lambda d: power(d * r).mean() - PLAN["target"], 2.0) if every else np.inf]  # noqa: B023
        hull, points = Bound(mo, share, mv), {}
        for d in PLAN["offsets"]:
            points[d] = hull.points(d)
        g = mo.m[::5]
        off = [g - mo.lo, 1 - g, 0 * g + g[0] - mo.lo, 0 * g + 1 - g[0]]
        side = [hull.points(np.abs(o), lambda d: ndtr(d - Z1)) for o in off]
        for kind, c, use in uses:
            s = c * c / 16 * mv
            used = rate["sum_16", kind, c] if use == "plain" else 1.0 if kind == "exact" else s / (s + mo.var.min())
            for red in PLAN["redundancy"]:
                every = brentq(lambda d: power(d) - PLAN["target"], 1, 9, xtol=1e-14) * math.sqrt(max(mv / (red * used), hull.v.max()))
                mine["bound"][case, t, red, kind, c, use] = [mv, used, every, root(lambda d: hull.at(hull.points(d), red * used) - PLAN["target"], every), *(hull.at(points[d], red * used) for d in PLAN["offsets"])]  # noqa: B023
            mine["stuck"][case, t, SHARE, kind, c, use] = [y for o, q in zip(off, side) for y in (np.abs(o) @ share, hull.at(q, SHARE * used))]
    cols = {"codes": ["used", "mean_detection", "standard_error", "weakest_line", "strongest_line", "weakest_weight", "mean_detection_0.25", "mean_detection_0.5", "dmin_mean"], "stuck": [y for x in STUCK for y in (x + ", mean offset", x)],
            "bound": ["pair_variance", "used", "dmin_every", "dmin_mean"] + [f"mean_detection_{d:g}" for d in PLAN["offsets"]]}
    for k, names_ in cols.items():
        keys = [x for x in mine[k] if x in rec[k]]
        for i, y in enumerate(names_):
            item(f"B {k}.csv: {y}", [mine[k][x][i] for x in keys], [rec[k][x][y] for x in keys], TOL, {"standard_error": 1e-4, STUCK[2] + ", mean offset": 0.01}.get(y, 0.0), keys)
    count("B codes.csv: flag of an offset that is never reached", len(rec["codes"]), sum(r["dmin_mean_flag"] != ("inf" if math.isinf(mine["codes"][k][-1]) else "") for k, r in rec["codes"].items()))
    old = {(r["case"], float(r["t_rel"])): float(r["dmin_gauss"]) for r in table(REPO / "results" / "E10" / E10_RUN / "dmin.csv") if (r["design"], r["read"], r["fault"]) == ("m16_c1", "one_read", "data") and r["case"] in CASES}
    item("B R0: offset for 90 % of the plain sum on the 50 arrays of E10, rebuilt here, against E10", [zero[k] for k in at], [old[k] for k in at], ROOT)
    if n == more:
        item("B R0: the same offset in codes.csv against E10", [float(rec["codes"][(*k, "sum_16", "devices", 1.0)]["dmin_mean"]) for k in at], [old[k] for k in at], ROOT)
    low = {k: v[1] for k, v in mine["codes"].items()}
    top = {(c, t, *k, u): mine["bound"][(c, t, SHARE, *k, u)][-1] for c, t in at for *k, u in uses}
    claims = {"P1": ({(c, t, "exact", 1.0): top[c, t, "exact", 1.0, "any"] - low[c, t, "sum_16", "exact", 1.0] for c, t in at}, lambda v: v < 0.05),
              "P2": ({(x, c, t, k, s): v - top[c, t, k, s, "any"] for (c, t, x, k, s), v in low.items()}, lambda v: v <= 0.002),
              "P3": ({(x, c, t, k, s): v - low[c, t, "sum_16", k, s] for (c, t, x, k, s), v in low.items() if x != "sum_16"}, lambda v: v < 0.07),
              "reported": ({(x, c, t, k, s): v - top[c, t, k, s, "plain"] for (c, t, x, k, s), v in low.items() if k == "devices"}, None)}
    count("B primary.csv: three claims and a value that is reported", len(primary), len(set(primary) ^ set(claims)))
    x = [(k, primary[k], v, max(v.values()), ok) for k, (v, ok) in claims.items() if k in primary]
    item("B primary.csv: largest difference of every row", [y for *_, y, _ in x], [r["value"] for _, r, *_ in x], TOL, 1.0, [(k,) for k, *_ in x])
    count("B primary.csv: where, and what holds", 2 * len(x), sum((r["at"] not in {" ".join(map(str, z)) for z, d in v.items() if d > y - 1e-9}) + (r["holds"] != ("" if ok is None else str(bool(ok(y))))) for _, r, v, y, ok in x))
    sampled(rec["sampled"], T["hermes1"], W[0], e)
    random_codes(e["seed_base"])
    optimised(W.reshape(-1, 32), e["seed_base"])
    print(f"R3 independent check: {'FAIL' if BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return int(bool(BAD))


if __name__ == "__main__":
    sys.exit(main())
