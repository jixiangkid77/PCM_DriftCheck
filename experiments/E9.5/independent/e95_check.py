#!/usr/bin/env python3
"""Independent check of an E9.5 run, written from experiments/E9.5/E9_5_protocol.md, the plan and the protocol of E9; the experiment code is
not used. Device formulas are those of the check of E9; spread of the law and limit of the band are read from the tables of E9.

  A  hashed inputs of the run; its plan against the protocol; shape of the records; rows of the tables
  B  every calibration array at t0: range of the outputs, limits of the windows
     every evaluation array, age and readout: alarms, windows, faults, limits, histogram; the converted outputs on --converted arrays per model.
     A count may differ only by the number of outputs that lie within EDGE steps of the boundary between two codes; none is expected in the
     3e10 comparisons of a full run, since the rounding of an output is 1e-12 steps, and those that differ are counted
     band and calibration against the records of E9
  C  every table from the records: intervals from the replicates, the law by numerical integration, limits with the same false alarms from the
     histogram, randomised limits of the counts, claims

    python experiments/E9.5/independent/e95_check.py --run results/E9.5/<runstamp> [--converted 100]
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["OPENBLAS_CORETYPE"] = "Haswell"                                  # one code path of the matrix library

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E9")]
from e17_check import table  # noqa: E402
from e9_check import Device, time_grid  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

# ---- the protocol ----
MODELS = [["hermes1", "hermes1", 0.05], ["hermes2", "hermes2", 0.05], ["pcmlike", "pcmlike", 0.05], ["hermes1_gmin0", "hermes1", 0.0]]
READOUTS, TREATMENTS = ["direct", "ratio"], ["per_time", "per_inference", "converted"]
FAULTS = [["data_column_open", "data", None], ["checksum_column_open", "checksum", None], ["data_offset_1", "data", 1.0], ["checksum_offset_0.3", "checksum", 0.3], ["checksum_offset_1", "checksum", 1.0]]
PLAN = {"e9_run": "results/E9/20261220_0518", "m": 16, "c": 1, "bits": list(range(1, 13)), "bits_main": [6, 8, 10], "budget": 0.01, "window": 100, "bins": 6000, "bin_top": 12.0, "level": 0.95}
FULL = {"seed_base": 20261350, "n_cal": 500, "n_eval": 500, "n_boot": 2000}
R, M, K, N, L, NW = 128, 16, 8, 2000, 100, 20                                # rows, columns and groups, inferences, length and number of windows
BITS, NB, MAIN, WIDTH = PLAN["bits"], 12, PLAN["bits_main"], PLAN["bin_top"] / PLAN["bins"]
E9 = REPO / PLAN["e9_run"]
IDEAL = ["devices without errors", "devices without errors, converted outputs"]
LIMITS = ["limit of t0", "limit of t0 with the law", "limit of the age"]
NAMES = [f[0] for f in FAULTS]

# ---- what may differ ----
EDGE, SUM, HALF, TAB, LAW = 1e-9, 1e-11, 1.2e-7, 1e-10, 1e-9                 # steps; sums in 64 bits; 32 bits; tables from the records; two integrations of the law
BAD = []


def item(what, mine, rec, tol, small=0.0, keys=None):
    """One line: values, largest difference relative to the value (or to `small` if the value is less), where it is, verdict."""
    a, b = np.asarray(mine, float).ravel(), np.asarray(rec, float).ravel()
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(a == b, 0.0, np.abs(a - b) / np.maximum(np.abs(a), small)) if a.shape == b.shape else np.array([np.inf])
    d = np.where(np.isnan(d), np.inf, d)
    bad = int((d > tol).sum()) + (d.size == 0)
    where = f" at {' '.join(map(str, keys[int(d.argmax()) * len(keys) // d.size]))}, {bad} beyond" if bad and keys else ""
    print(f"{what:<110s} {d.size:>8d} values, largest difference {d.max(initial=0):.1e} (allowed {tol:.1e}){where} {'FAIL' if bad else 'PASS'}", flush=True)
    if bad:
        BAD.append(what)


def count(what, n, bad, most=0, note=""):
    """One line: values that are whole numbers or text, how many differ, by how much at most."""
    print(f"{what:<110s} {n:>8d} values, {bad} differ, largest difference {most} {note}{'FAIL' if bad else 'PASS'}", flush=True)
    if bad:
        BAD.append(what)


# ---- arrays ----
class Array:
    """Array a of a branch of E9: weights, devices, inputs and its generators for the reads."""

    def __init__(self, dev, lo, branch, a):
        self.dev = dev
        make, self.read, self.infer, x = [np.random.default_rng(s) for s in np.random.SeedSequence([20261220, branch, M, 1, a]).spawn(4)]
        w = np.clip(0.5 * make.standard_normal((R, K * M)), -1, 1)
        self.v = np.column_stack([w, np.clip(w.reshape(R, K, M).mean(axis=2), -1, 1)])
        xi, zeta = [make.standard_normal((2, *self.v.shape)) for _ in range(2)]
        aim = lo + (1 - lo) * np.maximum([self.v, -self.v], 0)
        self.gp, self.nu, half = dev.program(aim, xi), dev.drift_nu(aim, zeta), np.array(0.5)
        self.ref = dev.program(half, make.standard_normal()), dev.drift_nu(half, make.standard_normal())
        self.x = x.random((N, R))

    def state(self, t):
        """Conductance difference of every pair after one read and without its noise, variance of the noise, read conductance of the reference device."""
        g = self.dev.drift(self.gp, self.nu, t)
        e, one = self.read.standard_normal(g.shape), self.read.standard_normal()
        now, s = self.dev.read(self.gp, g, t, e), (g * self.dev.q(self.gp) * self.dev.F(t)) ** 2
        return now[0] - now[1], g[0] - g[1], s[0] + s[1], float(self.dev.read(self.ref[0], self.dev.drift(self.ref[0], self.ref[1], t), t, one))


def group(y):
    """Mean of every group of columns."""
    return y @ np.repeat(np.eye(K), M, axis=0) / M


def codes(y, near=None):
    """Nearest code of outputs in steps; near: a list that takes the number of outputs at a boundary, by bits."""
    c = np.rint(y)
    if near is not None:
        near.append((np.abs(np.abs(y - c) - 0.5) < EDGE).reshape(-1, y.shape[-1]).sum(axis=0))
    return c


def shares(z):
    return np.minimum(np.abs(z), 1).sum(axis=(0, 1))


def rebuild(dev, lo, a, T, q, sigma, band, limits, seed, converted, near=None):
    """The records of evaluation array a; q: steps; sigma: age x readout. near: a dictionary that takes the numbers of outputs at a boundary."""
    A, nt = Array(dev, lo, 41, a), len(T)
    z = {k: np.zeros(v) for k, v in (("alarms", (nt, 2, 3, NB)), ("soft", (nt, 2, 2, NB)), ("band", (nt, 2, 2)), ("found", (nt, 2, 6, NB)), ("sharp", (nt, 2, 6, NB)), ("sharp_all", (nt, 2, NB)),
                                     ("wcount", (nt, 2, NB, L + 1)), ("wfound", (nt, 2, 5, NB, L + 1)), ("wsquare", (nt, 2, NW, K)), ("wsquare_f", (nt, 2, 5, NW)), ("magnitude", (nt, 2)), ("ideal", (2, NB)))}
    hist, split = np.zeros((nt, 2, 2, PLAN["bins"] + 1), int), np.random.default_rng(np.random.SeedSequence([seed, 41, a]))
    place = np.random.default_rng(np.random.SeedSequence([seed, 7, a]))
    row = int(place.integers(R))
    turn = 1 if place.random() < 0.5 else -1
    at = lambda *k: None if near is None else near.setdefault(k, [])  # noqa: E731

    def windows(d):
        """Unequal codes per window -> how many windows have 0 to 100 of them; d: inferences x groups x bits."""
        n = d.reshape(NW, L, -1, NB).sum(axis=1).reshape(-1, NB)
        return np.array([np.bincount(n[:, b], minlength=L + 1) for b in range(NB)])
    Y = A.x @ ((1 - lo) * A.v)
    z["ideal"][0] = (codes(Y[:, -K:, None] / q, at("ideal")) != codes(group(Y[:, :-K])[..., None] / q, at("ideal"))).sum(axis=(0, 1))
    if converted:
        z["ideal"][1] = turned(Y, q, 1.0, at("ideal"))
    for i, t in enumerate(T):
        d, d0, var, now = A.state(t)
        first = now if i == 0 else first  # noqa: F821
        Y = A.x @ d
        c, s = Y[:, -K:], group(Y[:, :-K])
        c0, s0 = A.x @ d0[:, -K:], A.x @ group(d0[:, :-K])
        vc, vd = A.x ** 2 @ var[:, -K:], A.x ** 2 @ group(var[:, :-K]) / M
        n = np.sqrt(vc + vd) * A.infer.standard_normal((N, K))
        nc = vc / (vc + vd) * n + np.sqrt(vc * vd / (vc + vd)) * split.standard_normal((N, K))
        for r, g in enumerate((1.0, first / now)):
            for k, (u, v) in enumerate(((c, s), (c0 + nc, s0 + nc - n))):
                e, w = g * (u - v), codes(g * u[..., None] / q, at(i, r)) != codes(g * v[..., None] / q, at(i, r))
                z["alarms"][i, r, k], z["soft"][i, r, k] = w.sum(axis=(0, 1)), shares(e[..., None] / q)
                hist[i, r, k] = np.bincount(np.minimum(np.abs(e) / sigma[i, r] / WIDTH, PLAN["bins"]).astype(int).ravel(), minlength=PLAN["bins"] + 1)
                if k == 0:
                    z["band"][i, r, 0], z["magnitude"][i, r], z["wsquare"][i, r] = (np.abs(e) > band[i, r]).sum(), np.abs(e).sum(), (e * e).reshape(NW, L, K).mean(axis=1)
                    z["sharp_all"][i, r], z["wcount"][i, r] = (np.abs(e)[..., None] > limits[i, r]).sum(axis=(0, 1)), windows(w)
                    z["found"][i, r, 0], z["sharp"][i, r, 0] = w[:, 0].sum(axis=0), (np.abs(e[:, :1]) > limits[i, r]).sum(axis=0)
            if converted:
                z["alarms"][i, r, 2] = turned(Y, q, g, at(i, r))
            for f, (_, where, off) in enumerate(FAULTS):
                u, v = c[:, 0], s[:, 0]
                if off is None:
                    u, v = (0 * u, v) if where == "checksum" else (u, v - Y[:, 0] / M)
                else:
                    move = turn * off * A.x[:, row]
                    u, v = (u + move, v) if where == "checksum" else (u, v + move / M)
                w, e = codes(g * u[:, None] / q, at(i, r)) != codes(g * v[:, None] / q, at(i, r)), g * (u - v)
                z["found"][i, r, f + 1], z["sharp"][i, r, f + 1] = w.sum(axis=0), (np.abs(e)[:, None] > limits[i, r]).sum(axis=0)
                z["wfound"][i, r, f], z["wsquare_f"][i, r, f] = windows(w[:, None]), (e * e).reshape(NW, L).mean(axis=1)
    return z, hist


def turned(Y, q, g, near):
    """Alarms with converted outputs, by bits, evaluated from left to right as in the protocol: the sum of 16 codes lies on a boundary in one of 16 cases, and there the rounding of the products decides."""
    out, edge = np.zeros(len(q)), np.zeros(len(q), int)
    for b, w in enumerate(q):
        one = None if near is None else []
        y = codes((Y / w)[..., None], one)[..., 0]
        u, v = g * y[:, -K:] * w / w, g * group(y[:, :-K]) * w / w
        out[b] = (np.rint(u) != np.rint(v)).sum()
        if near is not None:
            if g != 1:
                codes(np.stack([u, v])[..., None], one)
            edge[b] = sum(int(x[0]) for x in one)
    if near is not None:
        near.append(edge)
    return out


def calibration(dev, lo, n, bits):
    """Range of the outputs, root mean square of the checksum outputs, |r| in order, mean squares of the windows and unequal codes in them for every bit width; one read at t0."""
    top, c, s = 0.0, np.empty((n, N, K)), np.empty((n, N, K))
    for a in range(n):
        A = Array(dev, lo, 31, a)
        Y = A.x @ A.state(1.0)[0]
        top, c[a], s[a] = max(top, Y.max(), -Y.min()), Y[:, -K:], group(Y[:, :-K])
    n_ = [np.bincount((np.rint(c * 2.0 ** b / (2 * top)) != np.rint(s * 2.0 ** b / (2 * top))).reshape(n, NW, L, K).sum(axis=2).ravel(), minlength=L + 1) for b in bits]
    return top, math.sqrt(np.vdot(c, c) / c.size), np.sort(np.abs(c - s), axis=None), ((c - s) ** 2).reshape(n, NW, L, K).mean(axis=2).ravel(), np.array(n_)


# ---- tables ----
def upper(x, share):
    """Value that the share of x exceeds, linear between the two next values."""
    x = np.sort(x, axis=None)
    at = (1 - share) * (x.size - 1)
    i = min(int(at), x.size - 2)
    return x[i] + (at - i) * (x[i + 1] - x[i])


def randomised(h):
    """Smallest count from which at most the budget of the windows lies, and the share of those with one less that fills the budget."""
    tail, want = np.append(h[::-1].cumsum()[::-1], 0), PLAN["budget"] * h.sum()
    k = int(np.argmax(tail <= want))
    return k, (want - tail[k]) / h[k - 1]


def same_share(h, k, sigma):
    """|r| that k of the values exceed, from the histogram of |r| / sigma, linear within a bin; its upper end if more than k lie beyond it."""
    tail = h[::-1].cumsum()[::-1]
    if tail[-1] > k:
        return sigma * PLAN["bin_top"]
    j = int(np.argmax(tail <= k))
    return sigma * WIDTH * (j - (k - tail[j]) / (tail[j - 1] - tail[j]) if j else 0.0)


def law(a):
    """Mean of min(|z| / a, 1) over the normal law, by Gauss-Legendre quadrature on both sides of a."""
    x, w = np.polynomial.legendre.leggauss(16)
    out = 0.0
    for start, end, inside in ((0.0, min(a, 40.0), True), (a, a + 40.0, False)):
        e = np.linspace(start, end, 81)
        z = (e[1:, None] + e[:-1, None]) / 2 + (e[1:, None] - e[:-1, None]) / 2 * x
        out += ((z / a if inside else 1.0) * np.exp(-z * z / 2) * w * (e[1] - e[0]) / 2).sum()
    return 2 * out / math.sqrt(2 * math.pi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--converted", type=int, default=100, help="evaluation arrays per model with converted outputs")
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e9_5"]
    n, B, seed = e["n_eval"], e["n_boot"], e["seed_base"]
    # A
    if not P["smoke"]:
        count("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]), sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
        count("A plan: seed, arrays, replicates", len(FULL), sum(e[k] != v for k, v in FULL.items()))
    count("A plan: run of E9, group, bits, budget, windows, histogram; models, readouts, treatments, faults", len(PLAN) + 4,
          sum(e[k] != v for k, v in PLAN.items()) + sum(P[k] != v for k, v in (("models", MODELS), ("readouts", READOUTS), ("treatments", TREATMENTS), ("faults", FAULTS))))
    T = {name: [float(t) for t in time_grid(Device(d), 2e8)] for name, d, _ in MODELS}
    Z = {name: dict(np.load(run / "records" / f"{name}.npz")) for name, *_ in MODELS}
    axes = {"alarms": (n, 0, 2, 3, NB), "soft": (n, 0, 2, 2, NB), "band": (n, 0, 2, 2), "found": (n, 0, 2, 6, NB), "sharp": (n, 0, 2, 6, NB), "sharp_all": (n, 0, 2, NB), "wcount": (n, 0, 2, NB, L + 1), "wfound": (n, 0, 2, 5, NB, L + 1),
            "wsquare": (n, 0, 2, NW, K), "wsquare_f": (n, 0, 2, 5, NW), "magnitude": (n, 0, 2), "ideal": (n, 2, NB), "limits": (0, 2, NB), "hist": (0, 2, 2, PLAN["bins"] + 1)}
    count("A records: names and shapes", len(axes) * len(Z), sum(set(z) != set(axes) or any(z[k].shape != tuple(len(T[m]) if x == 0 else x for x in v) for k, v in axes.items()) for m, z in Z.items()))
    every = [(m, r, t) for m, *_ in MODELS for r in READOUTS for t in T[m]]
    keys = {"steps": ({(m[0], b) for m in MODELS for b in BITS}, ("model", "bits")),
            "rates": ({(m, k, r, t, b) for m, r, t in every for k in TREATMENTS for b in BITS} | {(m[0], k, "direct", "", b) for m in MODELS for k in IDEAL for b in BITS}, ("model", "treatment", "readout", "t_rel", "bits")),
            "law": ({(m, k, r, t, b) for m, r, t in every for k in TREATMENTS[:2] for b in BITS}, ("model", "treatment", "readout", "t_rel", "bits")),
            "detection": ({(*x, f, b) for x in every for f in NAMES for b in BITS}, ("model", "readout", "t_rel", "fault", "bits")),
            "windows": ({(*x, "sum of squares", "", y) for x in every for y in LIMITS} | {(*x, "count of unequal codes", b, y) for x in every for b in BITS for y in LIMITS[::2]}, ("model", "readout", "t_rel", "statistic", "bits", "limit")),
            "window_pairs": ({(*x, f, b) for x in every for f in NAMES for b in BITS}, ("model", "readout", "t_rel", "fault", "bits")), "primary": ({(k,) for k in ("P1", "P2a", "P2b", "reported", "P3a", "P3b", "P3c", "P4")}, ("claim",))}
    tab = {}
    for k, (want, names) in keys.items():
        x = table(run / f"{k}.csv")
        tab[k] = {tuple(r[y] if y not in ("t_rel", "bits") or r[y] == "" else float(r[y]) if y == "t_rel" else int(r[y]) for y in names): r for r in x}
        count(f"A {k}.csv: one row of every combination of the protocol", len(x), len(want ^ set(tab[k])) + len(x) - len(tab[k]))
        tab[k] = {y: r for y, r in tab[k].items() if y in want}
    ref = {(r["variant"], r["readout"], float(r["t_rel"])): r for r in table(E9 / "fpr.csv") if (r["m"], r["c"], r["read_noise"]) == ("16", "1", "per_time")}
    sig = {(r["variant"], r["readout"], float(r["t_rel"])): float(r["sigma_model"]) for r in table(E9 / "sigma.csv") if (r["m"], r["c"], r["read_noise"]) == ("16", "1", "per_time")}
    sig = {m: np.array([[sig[m, r, t] for r in READOUTS] for t in T[m]]) for m in T}
    first = {(r["readout"], float(r["t_rel"])): float(r["fpr_band"]) for r in table(E9 / "main_first_arrays.csv") if r["read_noise"] == "per_time"}
    # B
    step, count_t0, square_t0, limits = {}, {}, {}, {}
    mine, theta = {}, []
    for m, d, lo in MODELS:
        top, rms, r_, sq, h = calibration(Device(d), lo, e["n_cal"], BITS)
        at = 0.99 * (r_.size - 1)
        theta.append(r_[int(at)] + (at % 1) * (r_[int(at) + 1] - r_[int(at)]))
        step[m], count_t0[m], square_t0[m] = 2 * top / 2.0 ** np.array(BITS), [randomised(x) for x in h], upper(sq, PLAN["budget"])
        for i, b in enumerate(BITS):
            mine[m, b] = [2 * top, step[m][i], step[m][i] / sig[m][0, 0], step[m][i] / rms, count_t0[m][i][0] - count_t0[m][i][1], square_t0[m]]
        print(f"  calibration of {m}: {time.time() - t0:.0f} s", flush=True)
    x = list(tab["steps"])
    for i, y in enumerate(("range", "step", "step_over_spread_t0", "step_over_output", "count_limit less count_share", "square_limit")):
        item(f"B steps.csv, every calibration array: {y}", [mine[k][i] for k in x], [float(tab["steps"][k]["count_limit"]) - float(tab["steps"][k]["count_share"]) if y.startswith("count") else tab["steps"][k][y] for k in x], TAB, 0.0, x)
    count("B steps.csv: the limit of the count is a whole number, the share lies between 0 and 1", 2 * len(x), sum((not r["count_limit"].isdigit()) + (not 0 <= float(r["count_share"]) <= 1) for r in tab["steps"].values()))
    if e["n_cal"] == FULL["n_cal"]:
        item("B R0: limit of t0 from the calibration arrays against theta0 of E9", theta, [ref[m, "direct", 1.0]["theta0"] for m, *_ in MODELS], TAB)
    for m, d, lo in MODELS:
        z, nt, dev = Z[m], len(T[m]), Device(d)
        limits[m] = np.array([[[same_share(z["hist"][i, r, 0], z["alarms"][:, i, r, 0, b].sum(), sig[m][i, r]) for b in range(NB)] for r in range(2)] for i in range(nt)])
        item(f"B {m}: limits with the same false alarms, from the histogram", limits[m], z["limits"], TAB)
        band = np.array([[float(ref[m, r, t]["theta0"]) * float(ref[m, r, t]["rho"]) for r in READOUTS] for t in T[m]])
        whole, sums, hist = {k: [0, 0, 0, 0] for k in ("alarms", "ideal", "found", "wcount", "wfound", "sharp", "sharp_all", "band")}, {k: [] for k in ("soft", "magnitude", "wsquare", "wsquare_f")}, 0
        for a in range(n):
            args = (dev, lo, a, T[m], step[m], sig[m], band, limits[m], seed, a < a_.converted)
            y, h = rebuild(*args)
            hist, near = hist + h, None
            for k, c in whole.items():
                u, v = y[k], z[k][a].astype(float)
                if a >= a_.converted and k in ("alarms", "ideal"):
                    u, v = (u[:, :, :2], v[:, :, :2]) if k == "alarms" else (u[:1], v[:1])
                off = np.abs(u - v)
                c[0], c[1], c[2] = c[0] + u.size, c[1] + int((off > 0).sum()), max(c[2], int(off.max()))
                if off.any() and k in ("alarms", "ideal", "found", "wcount", "wfound"):
                    if near is None:
                        near = {}
                        rebuild(*args, near)
                    for j in np.argwhere(off):
                        edge = near.get(("ideal",) if k == "ideal" else tuple(int(x) for x in j[:2]), [])
                        c[3] += off[tuple(j)] <= sum(int(x[j[2 if k == "wcount" else 1 if k == "ideal" else 3]]) for x in edge)
            for k, c in sums.items():
                u, v = y[k], z[k][a].astype(float)
                c.append(float(np.max(np.abs(u - v) / np.maximum(u, 1e-300 if k != "soft" else 1e-9))) if np.isfinite(v).all() else np.inf)
        what = {"alarms": "alarms of exact equality", "ideal": "devices without errors", "found": "alarms of group 0, healthy and with faults", "wcount": "windows by their count", "wfound": "the same with faults",
                "sharp": "group 0 above the limit with the same false alarms", "sharp_all": "every group above it", "band": "above the band of E9"}
        for k, (size, bad, most, free) in whole.items():
            count(f"B {m}, {n} arrays: {what[k]} ({k})", size, bad - free, most, f"[{free} from an output at a boundary] " if free else "")
        for k, c in sums.items():
            item(f"B {m}, {n} arrays: sums of the residual ({k})", c, np.zeros(n), HALF if k.startswith("w") else SUM, 1.0, [(a,) for a in range(n)])
        off = np.abs(hist - z["hist"])
        count(f"B {m}: histogram of |r| (hist)", off.size, int((off > 0).sum()), int(off.max()))
        old = E9 / "records" / f"{m}_m16_c1.npz"                                                        # not in the history
        if old.exists():
            with np.load(old) as x:
                old = np.stack([x[f"{r}_per_time_cnt_band"][:n].sum(axis=-1) for r in READOUTS], axis=-1)
            count(f"B {m} R0: above the band, those of E9", old.size, int((old != z["band"][:, :, :, 0]).sum()), int(np.abs(old - z["band"][:, :, :, 0]).max()))
        if n == FULL["n_eval"]:
            item(f"B {m} R0: false alarms of the band, table of E9", z["band"][..., 0].mean(axis=0) / (N * K), [[first[r, t] if m == "hermes1" else ref[m, r, t]["fpr_band"] for r in READOUTS] for t in T[m]], TAB)
        print(f"  arrays of {m}: {time.time() - t0:.0f} s", flush=True)
    # C
    W = np.vstack([np.ones(n), [np.bincount(x, minlength=n) for x in np.random.default_rng(np.random.SeedSequence([seed, 8])).integers(0, n, (B, n))]]) / n

    def ends(x):
        """Mean over the arrays and its interval, the replicates of rank 2.5 and 97.5 %; x: arrays x quantities."""
        v = W @ np.asarray(x, float)
        u = np.sort(v[1:], axis=0)
        return v[0], *(u[math.ceil(round(q * B, 6)) - 1] for q in ((1 - PLAN["level"]) / 2, (1 + PLAN["level"]) / 2))

    def compare(name, cols, rows):
        """Columns of a table; rows: key -> values."""
        k = list(tab[name])
        for i, y in enumerate(cols):
            item(f"C {name}.csv: {y}", [rows[x][i] for x in k], [tab[name][x][y] for x in k], LAW if name == "law" else TAB, 1e-3 if name != "law" else 1e-6, k)
    rates, laws, found, wins, pairs = {}, {}, {}, {}, {}
    ages, size = {m: {t: i for i, t in enumerate(T[m])} for m in T}, N * K
    k = list(keys["rates"][0])
    x = np.array([Z[m]["ideal"][:, IDEAL.index(tr), b - 1] if t == "" else Z[m]["alarms"][:, ages[m][t], READOUTS.index(r), TREATMENTS.index(tr), b - 1] for m, tr, r, t, b in k]).T / size
    rates = dict(zip(k, zip(*ends(x))))
    compare("rates", ("false_alarms", "lo", "hi"), rates)
    unit = brentq(lambda a: law(a) - PLAN["budget"], 10, 200, xtol=1e-12)
    for m, tr, r, t, b in keys["law"][0]:
        i, j, s = ages[m][t], READOUTS.index(r), sig[m][ages[m][t], READOUTS.index(r)]
        a = step[m][b - 1] / s
        laws[m, tr, r, t, b] = [a, rates[m, tr, r, t, b][0], law(a), Z[m]["soft"][:, i, j, TREATMENTS.index(tr), b - 1].mean() / size, math.sqrt(2 / math.pi) / a, math.log2(2 * step[m][0] / (unit * s))]
    compare("law", ("step_over_spread", "measured", "law_normal", "law_residuals", "first_order", "bits_for_budget"), laws)
    for m, r, t in every:
        z, i, j = Z[m], ages[m][t], READOUTS.index(r)
        for f, name in enumerate(NAMES):
            eq, sh = z["found"][:, i, j] / N, z["sharp"][:, i, j] / N
            g, g0, s, s0 = eq[:, f + 1], eq[:, 0], sh[:, f + 1], sh[:, 0]                              # the excess is over group 0, the rates of the table are those of all groups
            _, lo_, hi_ = ends((s - s0) - (g - g0))
            for b in BITS:
                x = [v[:, b - 1].mean() for v in (g0, s0, g, s)]
                found[m, r, t, name, b] = [z["alarms"][:, i, j, 0, b - 1].mean() / size, limits[m][i, j, b - 1], z["sharp_all"][:, i, j, b - 1].mean() / size, x[2], x[3], x[2] - x[0], x[3] - x[1], (x[3] - x[1]) - (x[2] - x[0]), lo_[b - 1], hi_[b - 1]]
        # windows: reports of every array, healthy and with each fault
        sq, sf, wc, wf = z["wsquare"][:, i, j].astype(float), z["wsquare_f"][:, i, j].astype(float), z["wcount"][:, i, j].astype(float), z["wfound"][:, i, j].astype(float)
        own, growth, at_age = {}, (sig[m][i, j] / sig[m][0, j]) ** 2, upper(sq, PLAN["budget"])
        for y, lim in zip(LIMITS, (square_t0[m], square_t0[m] * growth, at_age)):
            own["sum of squares", "", y] = np.column_stack([(sq > lim).mean(axis=(1, 2)), (sf > lim).mean(axis=2)])
        for b in BITS:
            for y, (k, share) in ((LIMITS[0], count_t0[m][b - 1]), (LIMITS[2], randomised(wc[:, b - 1].sum(axis=0)))):
                own["count of unequal codes", b, y] = np.column_stack([(h[..., k:].sum(axis=-1) + share * h[..., k - 1]) / h.sum(axis=-1) for h in (wc[:, b - 1], *wf[:, :, b - 1].transpose(1, 0, 2))])
        for y, v in own.items():
            mean, lo_, hi_ = ends(v)
            wins[(m, r, t, *y)] = [mean[0], lo_[0], hi_[0], *mean[1:]]
        for b in BITS:
            u, v = own["sum of squares", "", LIMITS[2]][:, 1:], own["count of unequal codes", b, LIMITS[2]][:, 1:]
            d, lo_, hi_ = ends(u - v)
            for f, name in enumerate(NAMES):
                pairs[m, r, t, name, b] = [u[:, f].mean(), v[:, f].mean(), d[f], lo_[f], hi_[f]]
    compare("detection", ("false_alarms", "limit_same_rate", "false_alarms_limit", "detection", "detection_limit", "excess", "excess_limit", "limit_minus_equality", "lo", "hi"), found)
    compare("windows", ("false_reports", "lo", "hi", *NAMES), wins)
    compare("window_pairs", ("sum_of_squares", "count", "difference", "lo", "hi"), pairs)
    x = [abs(Z[m]["sharp_all"][:, i, j, b - 1].sum() - Z[m]["alarms"][:, i, j, 0, b - 1].sum()) / (n * size) for m in Z for i in range(len(T[m])) for j in (0, 1) for b in MAIN]
    item("C R1: a limit with the same false alarms reports the same share at 6, 8 and 10 bits", x, 0 * np.array(x), 2e-4, 1.0)
    # claims: the values by place, the one that the row gives, whether the claim holds
    say = lambda *k: " ".join(map(str, (*k, "bits")))  # noqa: E731
    far = lambda v: max(v.values(), key=abs)  # noqa: E731
    keep = {k: v for k, v in rates.items() if k[3] != "" and v[2] <= PLAN["budget"]}                     # upper end at most 1 %
    cells = [(m, r, t, b) for m, tr, r, t, b in keep if tr == "per_time"]
    open_ = [(k, found[(*k[:3], "checksum_column_open", k[3])]) for k in cells]
    claims = {"P1": ({say(m, r, tr, t, b): v[1] for (m, tr, r, t, b), v in rates.items() if t != "" and b in MAIN}, lambda v: min(v.values()), lambda x: x > 0.01),
              "P2a": ({say(m, r, tr, t, b): v[1] - v[3] for (m, tr, r, t, b), v in laws.items() if b in MAIN}, far, lambda x: abs(x) <= 0.005),
              "P2b": ({say(m, r, tr, t, b): v[1] - v[2] for (m, tr, r, t, b), v in laws.items() if b in MAIN and r == "direct"}, far, lambda x: abs(x) <= 0.02),
              "reported": ({say(m, r, tr, t, b): v[1] - v[2] for (m, tr, r, t, b), v in laws.items() if b in MAIN and r == "ratio"}, far, None),
              "P3a": ({say(m, r, tr, t, b): b for m, tr, r, t, b in keep}, lambda v: max(v.values()), lambda x: x <= 4),
              "P3b": ({say(*k): v[5] for k, v in open_}, lambda v: max(v.values()), lambda x: x < 0.05),
              "P3c": ({say(*k): v[8] for k, v in open_}, lambda v: min(v.values()), lambda x: x > 0),
              "P4": ({say(m, r, t, b): v[3] for (m, r, t, f, b), v in pairs.items() if (m, f) == ("hermes1", "checksum_column_open") and b in (8, 10)}, lambda v: min(v.values()), lambda x: x > 0)}
    x = [(k, tab["primary"][k,], v, pick(v), ok) for k, (v, pick, ok) in claims.items() if (k,) in tab["primary"]]
    item("C primary.csv: values", [y for *_, y, _ in x], [r["value"] for _, r, *_ in x], TAB, 1e-3, [(k,) for k, *_ in x])
    count("C primary.csv: where, and what holds", 2 * len(x), sum((abs(v.get(r["at"], np.inf) - y) > 1e-12) + (r["holds"] != ("" if ok is None else str(bool(ok(y))))) for _, r, v, y, ok in x))
    print(f"R3 independent check: {'FAIL' if BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return int(bool(BAD))


if __name__ == "__main__":
    sys.exit(main())
