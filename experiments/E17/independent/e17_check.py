#!/usr/bin/env python3
"""Independent check of an E17 run, written from experiments/E17/E17_protocol.md and the plan. The experiment code
of the repository is not used; device formulas are typed from the aihwkit source in third_party/.

  A  hashed inputs of the run; the plan
  B  one chip at one age: input and converter ranges, probes, gains, predictions and tile inputs of the first images
  C  every window statistic of some arrays (all arms, rules, ages and faults) and of one development array
  D  limits and every table from the records; intervals of a part of the rows and of the primary claims

    python experiments/E17/independent/e17_check.py --run results/E17/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
from pcm_drift.provenance import same_version  # noqa: E402

GMIN, M = 0.05, 16
OFFS = ("none", "p1", "p4", "rows", "dig", "dig_p1")
STAGES = ("layer1", "layer2", "layer3", "layer4")
BAD = []


def line(what, n, bad, note=""):
    print(f"{what:<100s} {n:>9d} values, {bad} differ {note} {'ok' if bad == 0 else 'MISMATCH'}", flush=True)
    if bad:
        BAD.append(what)


def close(what, a, b, tol=1e-9, allow=0.0):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    bad = int((np.abs(a - b) > tol * np.maximum(1.0, np.abs(b))).sum())
    line(what, a.size, 0 if bad <= allow * a.size else bad, f"({bad} of them within the allowance)" if bad and bad <= allow * a.size else "")


def ss(*k):
    return np.random.default_rng(np.random.SeedSequence([int(i) for i in k]))


# ---- HERMES devices, one per polarity ----
def s_prog(g):
    return (0.15781817 + 2.32443916 * g - 2.16310839 * g ** 2 + 0.68841818 * g ** 3) / 10.35


def drift_exponent(g, z):
    r = np.maximum(np.abs(g), 1e-7)
    mu = np.where(r < 0.0945, np.clip(-0.0387 * np.log(r) - 0.0182, 0.0720, 0.13), -0.0436 * r ** 2 - 0.0126 * r + 0.0736)
    sd = np.where(r < 0.3039, np.clip(-0.0120 * np.log(r) - 0.0023, 0.0124, 0.04), -0.0165 * r ** 2 + 0.0116 * r + 0.0104)
    return np.abs(mu + sd * z)


def q_noise(g):
    r = np.abs(g)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = np.clip(-0.0078 * np.log(r) + 0.0038, 0.0179, 0.04)
    return np.where(r < 0.1591, lo, 0.0664 * r ** 3 - 0.1352 * r ** 2 + 0.0768 * r + 0.0088)


def read_state(gp, nu, t, e):
    G = gp if t <= 1 else gp * t ** (-nu)
    return np.maximum(G + np.abs(G) * q_noise(gp) * math.sqrt(math.log((200.0 * t + 512e-9) / 1024e-9)) * e, 0.0)


def adc(y, q, bits):
    return np.clip(np.rint(y / q), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1)


def set_bit(c, b, v, bits=8):
    n = 1 << bits
    u = c.astype(np.int64) & (n - 1)
    u = (u | (1 << b)) if v else (u & (n - 1 - (1 << b)))
    return np.where(u >= n // 2, u - n, u)


# ---- the network ----
class Net:
    def __init__(self):
        D = REPO / "data" / "E14"
        self.w = dict(np.load(D / "weights_hwa.npz"))
        T, R = np.load(D / "test_set.npz"), np.load(D / "reference_hwa.npz")
        self.img, self.y, self.mean, self.std = T["x"], T["y"], R["mean"], R["std"]
        self.spec = {"conv1": ("conv1.weight", 3, 1, 1)}
        for li, st in ((1, 1), (2, 2), (3, 2), (4, 2)):
            for b in (0, 1):
                p, s = f"layer{li}.{b}", st if b == 0 else 1
                self.spec[p + ".conv1"], self.spec[p + ".conv2"] = (p + ".conv1.weight", 3, s, 1), (p + ".conv2.weight", 3, 1, 1)
                if p + ".shortcut.0.weight" in self.w:
                    self.spec[p + ".shortcut"] = (p + ".shortcut.0.weight", 1, s, 0)
        self.spec["linear"] = ("linear.weight", 1, 1, 0)
        self.W = {n: self.w[k].reshape(self.w[k].shape[0], -1).T.astype(np.float32) for n, (k, *_) in self.spec.items()}
        self.big = {n: float(np.abs(v).max()) for n, v in self.W.items()}
        self.V = {n: np.clip(v.astype(np.float64) / self.big[n], -1, 1) for n, v in self.W.items()}

    def x(self, idx):
        return ((self.img[idx].astype(np.float32) / 255.0 - self.mean) / self.std).transpose(0, 3, 1, 2).astype(np.float32)

    def norm(self, x, p):
        g, b, m, v = (self.w[f"{p}.{k}"][None, :, None, None] for k in ("weight", "bias", "running_mean", "running_var"))
        return ((x - m) / np.sqrt(v + 1e-5) * g + b).astype(np.float32)

    def cols(self, n, inp):
        if n == "linear":
            return inp, 1, 1
        _, k, s, pad = self.spec[n]
        x = np.pad(inp, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        w = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(2, 3))[:, :, ::s, ::s]
        return np.ascontiguousarray(w.transpose(0, 2, 3, 1, 4, 5)).reshape(-1, x.shape[1] * k * k), w.shape[2], w.shape[3]

    def run(self, x, mult):
        """mult(name, input) gives the layer output before the bias, images*positions x columns."""
        def lay(n, inp):
            y, ho, wo = mult(n, inp)
            return y + self.w["linear.bias"] if n == "linear" else y.reshape(len(inp), ho, wo, -1).transpose(0, 3, 1, 2)
        x = np.maximum(self.norm(lay("conv1", x), "bn1"), 0)
        for li in (1, 2, 3, 4):
            for b in (0, 1):
                p = f"layer{li}.{b}"
                o = self.norm(lay(p + ".conv2", np.maximum(self.norm(lay(p + ".conv1", x), p + ".bn1"), 0)), p + ".bn2")
                x = np.maximum(o + (self.norm(lay(p + ".shortcut", x), p + ".shortcut.1") if p + ".shortcut" in self.spec else x), 0)
        return lay("linear", x.mean(axis=(2, 3)))

    def plain(self, seen=None):
        def f(n, inp):
            if seen:
                seen(n, inp)
            c, h, w = self.cols(n, inp)
            return c @ self.W[n], h, w
        return f


class Ranges:
    """Input ranges, converter steps and probes from the calibration images."""

    def __init__(self, net, cal, n_store):
        self.net, top, count = net, {}, {}

        def look(n, inp):
            v = (np.abs(inp) if n == "conv1" else inp).ravel()
            count[n] = count.get(n, 0) + v.size
            top[n] = np.sort(np.concatenate([top.get(n, v[:0]), v]))[-max(1000, int(v.size / 100 * len(cal) * 0.0012)):]
        for i in range(0, len(cal), 100):
            net.run(net.x(cal[i:i + 100]), net.plain(look))
        self.a = {n: float(v[len(v) - (count[n] - math.ceil(0.999 * (count[n] - 1)))]) for n, v in top.items()}
        g, peak, total = 1.0 - GMIN, {}, {}

        def look2(n, inp):
            u, _, _ = net.cols(n, self.dac(n, inp))
            total[n] = total.get(n, 0.0) + np.abs(u).sum(axis=0, dtype=np.float64)
            y = np.stack([np.abs(u[:, r:r + 128] @ (net.V[n][r:r + 128] * g).astype(np.float32)).max(axis=0) for r in range(0, u.shape[1], 128)])
            peak[n] = np.maximum(peak.get(n, 0.0), y)
        for i in range(0, n_store, 50):
            net.run(net.x(cal[:n_store][i:i + 50]), net.plain(look2))
        self.q, self.p, self.k0 = {}, {}, {}
        for n, y in peak.items():
            fs = 1.1 * np.stack([np.concatenate([np.full(len(r[c:c + 128]), r[c:c + 128].max()) for c in range(0, len(r), 128)]) for r in y])
            self.q[n], p, k0 = (fs / 128).astype(np.float32), [], 0.0
            for i, r in enumerate(range(0, net.V[n].shape[0], 128)):
                T_, v = net.V[n][r:r + 128] * g, total[n][r:r + 128]
                v = v / v.max()
                v = np.rint(255 * v * min(1.0, float((0.9 * fs[i] / np.maximum(np.abs(v @ T_), 1e-12)).min()))) / 255
                p.append(v)
                k0 += float(np.abs(v @ T_).sum())
            self.p[n], self.k0[n] = np.concatenate(p), k0

    def dac(self, n, inp):
        lv, lo = (127, -1.0) if n == "conv1" else (255, 0.0)
        return (np.rint(np.clip(inp / self.a[n], lo, 1.0) * lv) / lv).astype(np.float32)


def chip_state(net, seq, t, role):
    out = {}
    for li, n in enumerate(net.spec):
        V = net.V[n]
        tp, tn = GMIN + (1 - GMIN) * np.maximum(V, 0), GMIN + (1 - GMIN) * np.maximum(-V, 0)
        z, e = ss(*seq, 0, li).standard_normal((4,) + V.shape), ss(*seq, 1, li, role).standard_normal((2,) + V.shape)
        gp, gn = (np.maximum(a + s_prog(a) * b, 0).astype(np.float32) for a, b in ((tp, z[0]), (tn, z[1])))
        out[n] = (read_state(gp, drift_exponent(tp, z[2]).astype(np.float32), t, e[0]) - read_state(gn, drift_exponent(tn, z[3]).astype(np.float32), t, e[1])).astype(np.float32)
    return out


def gain_of(R, G):
    out = {}
    for n, g in G.items():
        s = 0.0
        for i, r in enumerate(range(0, g.shape[0], 128)):
            q = R.q[n][i]
            s += float(np.abs(adc(R.p[n][r:r + 128] @ g[r:r + 128], q, 8) * q).sum())
        out[n] = R.k0[n] / s
    return out


def analog(net, R, G, gain, seen=None):
    def f(n, inp):
        if seen:
            seen(n, inp)
        u, h, w = net.cols(n, R.dac(n, inp))
        y = sum(adc(u[:, r:r + 128] @ G[n][r:r + 128], R.q[n][i], 8) * R.q[n][i] for i, r in enumerate(range(0, u.shape[1], 128)))
        return (y * (gain[n] * R.a[n] * net.big[n] / (1 - GMIN))).astype(np.float32), h, w
    return f


# ---- one array ----
class Tile:
    def __init__(self, V, Xd, seq):
        self.R, self.C = V.shape
        self.K = self.C // M
        U = np.clip(V.reshape(self.R, self.K, M).sum(axis=2) / M, -1, 1)
        A = np.concatenate([V, U], axis=1)
        self.tp, self.tn = GMIN + (1 - GMIN) * np.maximum(A, 0), GMIN + (1 - GMIN) * np.maximum(-A, 0)
        z = np.random.default_rng(np.random.SeedSequence([int(i) for i in seq]).spawn(3)[0]).standard_normal((4,) + A.shape)
        self.gp, self.gn = np.maximum(self.tp + s_prog(self.tp) * z[0], 0), np.maximum(self.tn + s_prog(self.tn) * z[1], 0)
        self.np, self.nn = drift_exponent(self.tp, z[2]), drift_exponent(self.tn, z[3])
        T = A * (1 - GMIN)
        self.q = 1.1 * float(np.abs(Xd @ T).max()) / 128
        v = Xd.mean(axis=0) / Xd.mean(axis=0).max()
        self.p = np.rint(255 * v * min(1.0, 0.9 * 128 * self.q / float(np.abs(v @ T).max()))) / 255
        self.Ut, self.k0 = U * (1 - GMIN), float(np.abs(self.p @ T[:, :self.C]).sum())

    def state(self, t, e):
        return read_state(self.gp, self.np, t, e[0]), read_state(self.gn, self.nn, t, e[1])

    def codes(self, X, S):
        y = X @ (S[0] - S[1])
        return adc(y[:, :self.C], self.q, 8), adc(y[:, self.C:], self.q / 4, 10)

    def parts(self, cd, ck):
        return ck * self.q / 4, self.q / M * cd.reshape(len(cd), self.K, M).sum(axis=2)

    def renew(self, t, Xl, Xt, corr, rng):
        e1 = rng.standard_normal((2,) + self.gp.shape)
        e2 = corr * e1 + math.sqrt(1 - corr ** 2) * rng.standard_normal((2,) + self.gp.shape)
        S = self.state(t, e1)
        cd, ck = self.codes(self.p[None], S)
        c, s = self.parts(cd, ck)
        k = {"P": (c - s)[0], "kap": self.k0 / float(np.abs(cd * self.q).sum())}
        k["Pd"] = self.p @ self.Ut - k["kap"] * s[0]
        c, s = self.parts(*self.codes(Xl, S))
        A = Xl.T @ Xl
        k["D"] = np.linalg.solve(A + 0.01 * np.trace(A) / self.R * np.eye(self.R), Xl.T @ (c - s))
        c, s = self.parts(*self.codes(Xt, self.state(t, e2)))
        k["ms"] = {o: (self.z(o, Xt, c, s, k, slice(None)) ** 2).mean(axis=0) for o in ("none", "p1", "rows", "dig_p1")}
        return k

    def z(self, o, X, c, s, k, g):
        a = (X.sum(axis=1) / self.p.sum())[:, None]
        if o == "none":
            return c - s
        if o == "p1":
            return c - s - a * k["P"][g]
        if o == "rows":
            return c - s - X @ k["D"][:, g]
        return X @ self.Ut[:, g] - k["kap"] * s - a * k["Pd"][g]

    def fault(self, X, S, f, fp, cd, ck, at):
        """Inputs, checksum output and group sum of the group fp['g'] with the fault f."""
        g, j1, i1 = fp["g"], fp["j1"], fp["i1"]
        cols = list(range(g * M, g * M + M)) + [self.C + g]
        P, N = S[0][:, cols].copy(), S[1][:, cols].copy()
        X0, cg, kg = X, cd[:, cols[:M]].copy(), ck[:, g].copy()
        name = f.split("_")
        if f in ("word_line_open", "dac_7_1", "dac_7_0"):
            X = X.copy()
            u = np.rint(X[:, i1] * 255).astype(int)
            X[:, i1] = 0 if f == "word_line_open" else (u | 128 if f == "dac_7_1" else u & 127) / 255
        if f == "word_line_break":
            P[i1, M] = N[i1, M] = 0
        half = slice(self.R // 2, None) if f == "data_line_half" else slice(None)
        for j in {"data_line_open": [j1], "data_line_half": [j1], "checksum_line_open": [M], "two_lines_open": [j1, fp["j2"]], "line_and_adc_5_1": [j1]}.get(f, []):
            (P if fp["pol"] == 0 else N)[half, j] = 0
        if f in ("data_pair_open", "checksum_pair_open"):
            P[:, j1 if f[0] == "d" else M] = N[:, j1 if f[0] == "d" else M] = 0
        cells = {"data_device_stuck": [(i1, j1)], "checksum_device_stuck": [(i1, M)], "data_group8_stuck": list(zip(fp["i8"], fp["j8"]))}.get(f, [])
        for i, j in cells:
            t = self.tp[i, cols[j]]
            P[i, j] = 1.0 if t - GMIN < 1.0 - t else GMIN
        if f.startswith(("data_line", "data_pair", "data_short", "data_dev", "data_group", "checksum_", "offset", "gain", "word", "dac", "two", "line")):
            y = X @ (P - N)
            if f == "data_short":
                y[:, j1] = y[:, fp["near"]] = (y[:, j1] + y[:, fp["near"]]) / 2
            if name[0] == "offset":
                y[:, j1] += int(name[1]) * self.q
            if name[0] == "gain":
                y[:, j1] *= 1 - int(name[1]) / 100
            cg, kg = adc(y[:, :M], self.q, 8), adc(y[:, M], self.q / 4, 10)
        if f == "data_dead":
            cg[:, j1] = 0
        if name[0] == "adc":
            cg[:, j1] = set_bit(cg[:, j1], int(name[1]), int(name[2]))
        if f == "line_and_adc_5_1":
            cg[:, fp["j2"]] = set_bit(cg[:, fp["j2"]], 5, 1)
        if name[0] == "ckadc":
            kg = set_bit(kg, int(name[1]), int(name[2]), 10)
        if name[0] == "flip":
            u = cg[at, j1].astype(np.int64) & 255
            cg[at, j1] = np.where((u >> int(name[1])) & 1, set_bit(u, int(name[1]), 0), set_bit(u, int(name[1]), 1))
        del X0
        return X, (kg * self.q / 4)[:, None], (cg.sum(axis=1) * self.q / M)[:, None]


def three(z, w=100):
    z = z.reshape(-1, w, z.shape[1])
    return np.stack([np.abs(np.cumsum(z, axis=1)).max(axis=1) / w, (z ** 2).sum(axis=1) / w, np.abs(z).max(axis=1)], axis=-1)


def site(seed, b, d, R, K):
    r = ss(seed, 3, 1, b, d)
    g, i1, j1 = int(r.integers(K)), int(r.integers(R)), int(r.integers(M))
    c = r.choice(R * M, size=8, replace=False)
    j2 = int((j1 + 1 + ss(seed, 3, b, d).integers(M - 1)) % M)
    return {"g": g, "i1": i1, "j1": j1, "i8": c // M, "j8": c % M, "pol": (b + d) % 2, "j2": j2, "near": j1 + 1 if j1 < M - 1 else j1 - 1}


def differ(a, b):
    """Values that differ by more than the rounding to 16 bits."""
    a, b = np.minimum(np.asarray(a, np.float64), 6e4), np.asarray(b, np.float64)
    return int((np.abs(a - b) > 1.1e-3 * np.maximum(np.abs(a), 1e-3)).sum())


# ---- tables ----
def table(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def draws(stage, n, *key):
    r, W = ss(*key), np.ones((n + 1, len(stage)), int)
    for s in dict.fromkeys(stage):
        i = np.nonzero(np.array(stage) == s)[0]
        k = r.integers(0, len(i), (n, len(i)))
        W[1:, i] = (k[:, :, None] == np.arange(len(i))).sum(axis=1)
    return W


def quant(v, own, w, q):
    """Smallest value at which the summed weight reaches the share q."""
    o = np.argsort(v, kind="stable")
    c = np.cumsum(w[own[o]])
    return v[o][np.nonzero(c >= q * c[-1])[0][0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    run, t0 = Path(ap.parse_args().run).resolve(), time.time()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, seed = P["e17"], P["e17"]["seed_base"]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    J = json.loads((run / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bu, bd = J["blocks"]["use"], J["blocks"]["dev"]
    rules, arms, faults, T = [tuple(r) for r in P["rules"]], [tuple(a) for a in P["arms"]], P["faults"], e["t"]
    names, main_arm = [r[0] for r in rules], [a[0] for a in arms].index(P["main"][0])
    fr = [r for r in ("none_const", "p1_shrunk", "rows_shrunk", "dig_p1_shrunk")]
    other = ["data_line_open", "data_pair_open", "data_group8_stuck", "checksum_line_open", "checksum_device_stuck"] + \
        [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)] + ["flip_7", "flip_6"]
    # B
    net = Net()
    order = ss(20261236, 1).permutation(len(net.y))
    cal, a = order[:500], e["first_image"]
    sets = {"dev": (cal[:e["n_store"]], order[500:500 + e["n_use"]]), "use": (order[a:a + e["n_store"]], order[a + e["n_store"]:a + e["n_store"] + e["n_use"]])}
    R = Ranges(net, cal, e["n_store"])
    ti = len(T) - 2 if len(T) > 2 else len(T) - 1
    seq, rec = (seed, 9, 1, 0), np.load(run / "partial" / "use_0.npz")
    gain = gain_of(R, chip_state(net, seq, max(T[ti] / 2, 1.0), 1 + 2 * ti))
    close(f"B chip 0, t/t0 {T[ti]:g}: gains of the layers", [gain[n] for n in net.spec], rec[f"gain_probe_{ti}"], 1e-5)
    G, idx = chip_state(net, seq, T[ti], 2 + 2 * ti), sets["use"][1][:100]
    plan = P["e15"]["eval_runs"]
    hw = {}
    net.run(net.x(idx[:1]), net.plain(lambda n, v: hw.setdefault(n, net.cols(n, v)[1:])))
    seen_ = {k: [0, 0] for k in STAGES}
    pos = {}
    for b, (ln, r0, c0, cb) in enumerate(bu):
        f = ss(seed, 7, 1, 0, b).integers(0, e["n_use"] * hw[ln][0] * hw[ln][1] - plan[1] + 1, (plan[0], 1)) + np.arange(plan[1])
        pos[b] = f.ravel()
    now = {"i": 0}

    def tap(n, inp):
        ids = [b for b in pos if bu[b][0] == n]
        if not ids:
            return
        u, h, w = net.cols(n, inp)
        for b in ids:
            lo = now["i"] * h * w
            sel = np.nonzero((pos[b] >= lo) & (pos[b] < lo + len(inp) * h * w))[0]
            mine = np.rint(np.clip(u[pos[b][sel] - lo, bu[b][1]:bu[b][1] + 128] / R.a[n], 0, 1) * 255)
            d = np.abs(mine - rec[f"use_{ti}_{b}"][sel].astype(float))
            q_ = seen_[n.split(".")[0]]
            q_[0], q_[1] = q_[0] + int((d > 0).sum()), q_[1] + d.size
    pred = []
    for i in range(0, len(idx), 50):
        now["i"] = i
        pred.append(net.run(net.x(idx[i:i + 50]), analog(net, R, G, gain, tap)).argmax(axis=1))
    line(f"B chip 0, t/t0 {T[ti]:g}: predictions of the first images", len(idx), 0 if (np.concatenate(pred) != rec[f"pred_probe_{ti}"][:len(idx)]).sum() <= 1 else 1)
    # the last digit of single precision moves a converter code that lies on a rounding limit by a step; every layer passes
    # such steps on to all positions that see them, so the share of changed inputs grows with the depth
    for k, allow in zip(STAGES, (1e-3, 1e-2, 5e-2, 0.2)):
        c_, n_ = seen_[k]
        line(f"B chip 0, t/t0 {T[ti]:g}: tile inputs of {k} at the positions in these images", n_, 0 if c_ <= allow * n_ else c_, f"[{c_} changed by rounding, {c_ / max(n_, 1):.1e}]")
    # C
    des = np.load(run / "partial" / "design.npz")

    def array(b, d, kind):
        si, (ln, r0, c0, cb) = (1, bu[b]) if kind == "use" else (0, bd[b])
        return Tile(net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"{kind}{b}"] / 255.0, (seed, 1, si, b, d))

    def spread(k, k1, o, sp):
        return np.sqrt(np.full_like(k["ms"][o], k1["ms"][o].mean()) if sp == "const" else (k["ms"][o].mean() + k["ms"][o]) / 2)

    nl = P["e15"]["n_learn"]
    for b, d in ((0, e["chips"] - 1), (len(bu) // 2, 0), (len(bu) - 1, 1)):
        E, U, A = np.load(run / "records" / f"ev_{b}.npz"), np.load(run / "partial" / f"use_{d}.npz"), array(b, d, "use")
        fp, nw = site(seed, b, d, A.R, A.K), plan[0] * plan[1] // 100
        at = np.arange(nw) * 100 + ss(seed, 5, b, d).integers(0, 100, nw)
        nh = bh = nf = bf = 0
        for ai, (_, src, corr) in enumerate(arms):
            first = None
            for i, t in enumerate(T):
                rng, tag = ss(seed, 2, 1, b, d, i), "ideal" if src == "ideal" else i
                Xs, X = U[f"store_{tag}_{b}"] / 255.0, U[f"use_{tag}_{b}"] / 255.0
                k = A.renew(max(t / 2, 1.0), Xs[:nl], Xs[nl:], corr, rng)
                first = first or k
                S = A.state(t, rng.standard_normal((2,) + A.gp.shape))
                cd, ck = A.codes(X, S)
                c, s = A.parts(cd, ck)
                for ui, (_, o, sp) in enumerate(rules):
                    mine = three(A.z(o, X, c, s, k, slice(None)) / spread(k, first, o, sp))
                    nh, bh = nh + mine.size, bh + differ(mine, E["healthy"][ai, ui, i, d])
                g = slice(fp["g"], fp["g"] + 1)
                for f in faults if ai == main_arm else other:
                    Xf, cf, sf = A.fault(X, S, f, fp, cd, ck, at)
                    for r in fr if ai == main_arm else fr[:2]:
                        _, o, sp = rules[names.index(r)]
                        mine = three(A.z(o, Xf, cf, sf, k, g) / spread(k, first, o, sp)[fp["g"]])[:, 0]
                        if ai == main_arm:
                            nf, bf = nf + mine.size, bf + differ(mine, E["faulty"][fr.index(r), i, d, :, faults.index(f)])
                        if f in other and r in fr[:2]:
                            nf, bf = nf + mine.size, bf + differ(mine, E["arms"][ai, fr.index(r), i, d, :, other.index(f)])
        line(f"C tile {b}, chip {d}: healthy windows, every arm, rule and age", nh, bh)
        line(f"C tile {b}, chip {d}: faulty group, every arm, rule, age and fault", nf, bf)
    b, d = len(bd) // 3, 1
    A, U, nc, bc = array(b, d, "dev"), np.load(run / "partial" / f"dev_{d}.npz"), 0, 0
    for ai, (_, src, corr) in enumerate(arms):
        rng, tag = ss(seed, 2, 0, b, d, 0), "ideal" if src == "ideal" else 0
        Xs, X = U[f"store_{tag}_{b}"] / 255.0, U[f"use_{tag}_{b}"] / 255.0
        k = A.renew(1.0, Xs[:nl], Xs[nl:], corr, rng)
        c, s = A.parts(*A.codes(X, A.state(1.0, rng.standard_normal((2,) + A.gp.shape))))
        for ui, (_, o, sp) in enumerate(rules):
            mine = three(A.z(o, X, c, s, k, slice(None)) / spread(k, k, o, sp))
            old = np.load(run / "records" / f"cal_{b}.npz")["cal"][ai, ui, d]
            nc, bc = nc + mine.size, bc + int((np.abs(mine - old) > 1e-5 * np.maximum(mine, 1e-3)).sum())
    line(f"C development tile {b}, chip {d}: window statistics at t0", nc, bc)
    # D
    sd, su = [x[0].split(".")[0] for x in bd], [x[0].split(".")[0] for x in bu]
    stages = [s for s in STAGES if s in su]
    B = e["n_boot"]
    Wd, Wu = draws(sd, B, seed, 11, 0), draws(su, B, seed, 11, 1)
    cals = [np.load(run / "records" / f"cal_{i}.npz")["cal"] for i in range(len(bd))]
    recs = [dict(np.load(run / "records" / f"ev_{i}.npz")) for i in range(len(bu))]
    layer = [x[0] for x in bu]
    tw = np.array([J["tiles"][n] / layer.count(n) for n in layer])
    chk = np.zeros(len(stages))
    for n in net.spec:
        s = {"conv1": "layer1", "linear": "layer4"}.get(n, n.split(".")[0])
        r, c = net.V[n].shape
        chk[stages.index(s)] += math.ceil(r / 128) * math.ceil(c / M) * hw[n][0] * hw[n][1]
    per_image, sw = chk.sum() / 100, chk / chk.sum()
    alphas = (e["alpha_pair"], e["alpha_pair"], e["alpha_one"])
    store = {}

    def limit(ai, ui, how, rows):
        """Limits per replicate, evaluated tile and statistic."""
        out = np.empty((len(rows), len(bu), 3))
        for s in stages if how == "stage" else ["all"]:
            ids = [i for i in range(len(bd)) if s in ("all", sd[i])]
            for kk in range(3):
                if (ai, ui, s, kk) not in store:
                    store[ai, ui, s, kk] = (np.concatenate([cals[i][ai, ui, ..., kk].ravel() for i in ids]),
                                            np.concatenate([np.full(cals[i][ai, ui, ..., kk].size, i) for i in ids]))
                v, own = store[ai, ui, s, kk]
                for n_, r in enumerate(rows):
                    out[n_, [j for j in range(len(bu)) if s in ("all", su[j])], kk] = quant(v, own, Wd[r], 1 - alphas[kk])
        return out

    def above(x, L, one=False):
        x = x.astype(np.float32).reshape(-1, 3)
        L = L.astype(np.float32)
        h = (x[:, 0] > L[0]) | (x[:, 1] > L[1])
        return float((h | (x[:, 2] > L[2])).mean() if one else h.mean())

    def windows(ai, ui, i, f=None):
        if f is None:
            return [r["healthy"][ai, ui, i] for r in recs]
        if ai == main_arm and names[ui] in fr:
            return [r["faulty"][fr.index(names[ui]), i, :, :, faults.index(f)] for r in recs]
        return [r["arms"][ai, fr.index(names[ui]), i, :, :, other.index(f)] for r in recs]

    def per_stage(sh, w):
        return np.array([sum(sh[j] * w[j] for j in range(len(bu)) if su[j] == s) / sum(w[j] for j in range(len(bu)) if su[j] == s) for s in stages])

    def lev(x, L):
        x = x.astype(np.float32)
        return np.maximum(x[..., 0] / np.float32(L[0]), np.sqrt(x[..., 1] / np.float32(L[1])))

    def network(ai, ui, how, i, r, one=False):
        L = limit(ai, ui, how, [r])[0]
        return per_stage([above(x, L[j], one) for j, x in enumerate(windows(ai, ui, i))], Wu[r])

    def tiles(ai, ui, how, i, f, r):
        L = limit(ai, ui, "stage" if how == "matched" else how, [0 if how == "matched" else r])[0]
        X = windows(ai, ui, i, f)
        if how == "matched":
            H, sh = windows(ai, ui, i), np.empty(len(bu))
            for s in stages:
                ids = [j for j in range(len(bu)) if su[j] == s]
                v = [lev(H[j], L[j]).ravel() for j in ids]
                k = quant(np.concatenate(v), np.concatenate([np.full(x.size, j) for x, j in zip(v, ids)]), Wu[r], 1 - e["alpha_window"])
                for j in ids:
                    sh[j] = float((lev(X[j], L[j]) > k).mean())
        else:
            sh = np.array([above(x, L[j]) for j, x in enumerate(X)])
        w = Wu[r] * tw
        return float((sh * w).sum() / w.sum()), sh

    lim_t = {(r["arm"], r["rule"], r["limits"], r["stage"]): r for r in table(run / "limits.csv")}
    an = [x[0] for x in arms]
    mine, old = [], []
    for ai, ui in np.ndindex(len(arms), len(rules)):
        for how in ("pool", "stage"):
            L = limit(ai, ui, how, [0])[0]
            for s in stages if how == "stage" else ["all"]:
                row = lim_t[an[ai], names[ui], how, s]
                mine += list(L[0 if s == "all" else su.index(s)])
                old += [float(row[c]) for c in ("running_sum", "sum_of_squares", "one_inference")]
    close("D limits.csv", mine, old, 1e-6)
    mine, old, mi, oi = [], [], [], []
    load = {(r["arm"], r["rule"], r["limits"], r["with_one_inference"], float(r["t_rel"])): r for r in table(run / "load.csv")}
    rates = {(r["arm"], r["rule"], r["limits"], r["with_one_inference"], float(r["t_rel"]), r["part"]): r for r in table(run / "rates.csv")}
    done = set()
    for (an_, rn, how, one, t, part), r in rates.items():
        if (an_, rn, how, one, t) in done:
            continue
        done.add((an_, rn, how, one, t))
        v = network(an.index(an_), names.index(rn), how, T.index(t), 0, one == "True")
        mine += list(v) + [float(v @ sw)]
        old += [float(rates[an_, rn, how, one, t, p]["windows_reported"]) for p in stages + ["network"]]
        mi += [float(v @ sw) * per_image, per_image]
        oi += [float(load[an_, rn, how, one, t][c]) for c in ("false_reports_per_image", "windows_per_image")]
    close("D rates.csv: windows of healthy groups reported, per stage and over the network", mine, old, 1e-7)
    close("D load.csv", mi, oi, 1e-7)
    det, mine, old, nine = table(run / "detection.csv"), [], [], {}
    for r in det:
        ai, ui, i = an.index(r["arm"]), names.index(r["rule"]), T.index(float(r["t_rel"]))
        v, sh = tiles(ai, ui, r["limits"], i, r["fault"], 0)
        mine += [v, float(np.mean(sh))] + list(per_stage(sh, np.ones(len(bu))))
        old += [float(r[c]) for c in ["tiles", "blocks"] + stages]
        cells = [(r["limits"], v)]
        if r["matched_tiles"]:
            m, _ = tiles(ai, ui, "matched", i, r["fault"], 0)
            mine.append(m)
            old.append(float(r["matched_tiles"]))
            cells.append(("matched", m))
        for h, x in cells:
            if r["fault"].startswith("adc_") or r["fault"] == "data_line_open":
                nine.setdefault((r["arm"], r["rule"], h, float(r["t_rel"])), []).append(x)
    close("D detection.csv", mine, old, 1e-7)
    t9 = {(r["arm"], r["rule"], r["limits"], float(r["t_rel"])): float(r["nine_tiles"]) for r in table(run / "nine.csv")}
    close("D nine.csv", [np.mean(v) for v in nine.values()], [t9[k] for k in nine], 1e-7)
    pr = [dict(np.load(run / "partial" / f"use_{c}.npz")) for c in range(e["chips"])]
    y, rows, mine, old = net.y[sets["use"][1]], table(run / "accuracy.csv"), [], []
    r = ss(seed, 11, 2)
    ic, im = r.integers(0, e["chips"], (B, e["chips"])), r.integers(0, len(y), (B, len(y)))
    VA = {}
    for q in rows:
        key = "pred_ideal" if q["gain"] == "ideal" else f"pred_{q['gain']}_{T.index(float(q['t_rel']))}"
        ok = np.array([p[key] == y for p in pr], float)
        v = np.array([ok.mean()] + [ok[a][:, b].mean() for a, b in zip(ic, im)])
        VA[q["gain"], q["t_rel"]] = v
        mine += [v[0], *np.quantile(v[1:], [0.025, 0.975]), ok.mean(axis=1).min(), ok.mean(axis=1).max()]
        old += [float(q[c]) for c in ("accuracy", "lo", "hi", "lowest_chip", "highest_chip")]
    close("D accuracy.csv with its intervals", mine, old)
    # intervals from the first replicates and the primary claims
    ip, mn, nc = T.index(e["t_primary"]), names.index("p1_shrunk"), names.index("none_const")
    n9 = ["data_line_open"] + [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)]
    some = range(0, B + 1) if P["smoke"] else range(0, 201)
    c, d_ = an.index("chip"), an.index("design")
    est = {"P1": VA["probe", str(e["t_primary"])] - VA["current", str(e["t_primary"])],
           "P2": [network(main_arm, mn, "stage", ip, r) @ sw - 0.01 for r in some],
           "P3": [(network(c, mn, "stage", ip, r) - network(d_, mn, "stage", ip, r)) @ sw for r in some],
           "P4": [tiles(main_arm, mn, "stage", ip, "data_line_open", r)[0] - tiles(main_arm, mn, "pool", ip, "data_line_open", r)[0] for r in some]}
    few = some if P["smoke"] else range(0, 61)
    dg = names.index("dig_p1_shrunk")
    M9 = {u: np.array([np.mean([tiles(main_arm, u, "matched", ip, f, r)[0] for f in n9]) for r in few]) for u in (nc, mn, dg)}
    est["P5"], est["P6"] = M9[mn] - M9[nc], M9[dg] - M9[mn]
    prim = {r["id"]: r for r in table(run / "primary.csv")}
    for k, v in est.items():
        v, r = np.array(v), prim[k]
        full = len(v) == B + 1
        lo, hi = np.quantile(v[1:], [0.025, 0.975])
        width = float(r["hi"]) - float(r["lo"])
        tol = 1e-7 if full else 0.35 * width
        ok = abs(v[0] - float(r["estimate"])) < 1e-7 and abs(lo - float(r["lo"])) <= tol and abs(hi - float(r["hi"])) <= tol
        print(f"D {k}: {v[0]:+.4f} ({lo:+.4f} to {hi:+.4f}) from {len(v) - 1} replicates, table {float(r['estimate']):+.4f} ({float(r['lo']):+.4f} to {float(r['hi']):+.4f}) {'ok' if ok else 'MISMATCH'}")
        if not ok:
            BAD.append(k)
    print(f"R3 independent check: {'FAIL' if BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
