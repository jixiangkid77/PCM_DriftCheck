#!/usr/bin/env python3
"""Independent check of an E15 run, written from experiments/E15/E15_protocol.md and the plan; the
experiment code of E15, E14.1 and E14 is not used. The network, the converters and the interval
functions are those of E14.1's independent check.

  A  plan, hashed inputs and files of the run
  B  the calibration streams of every development array and the pooled limits; for some arrays of
     every set all decisions: inputs from an own forward pass of the network, devices, renewals,
     statistics, scalar CUSUM loops, windows of the healthy groups and of the faulty group
  C  every table from the records, with own intervals for a part of the rows

    python experiments/E15/independent/e15_check.py --run results/E15/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))] + [str(REPO / "experiments" / "E14.1" / "independent")]
from pcm_drift.devices import MODELS  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E11_config import VARIANTS as LAW_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
from E14_config import INPUT_SHA256, E14Config  # noqa: E402
import e141_check as base  # noqa: E402
from e141_check import DATA, bca, force_bit, line, read_csv, same, scalar_cusum, ss, to_code  # noqa: E402
import E15_config as plan_file  # noqa: E402

RULES, READS, OFFSETS, FAULTS, SETS = plan_file.RULES, plan_file.READS, plan_file.OFFSETS, plan_file.FAULTS, plan_file.SETS
NETS = {"hwa": ("weights_hwa.npz", "reference_hwa.npz"), "plain": ("weights.npz", "reference.npz")}


class Net(base.Net):
    def __init__(self, network):
        super().__init__()
        w, r = NETS[network]
        self.w = dict(np.load(DATA / w))
        ref = np.load(DATA / r)
        self.mean, self.std = ref["mean"], ref["std"]

    def shape_of(self, idx):
        out = {}
        self.run(self.images(idx[:1]), self.digital,
                 lambda n, v: out.setdefault(n, None if n == "linear" else self.windows(n, v).shape[2:4]))
        return out


def tiles_of(net, e, e14, other):
    mine = [tuple(b) for b in base.choose(net, e14)]
    if not other:
        return mine
    out = []
    for i, n in enumerate(n for n in net.names if n not in ("conv1", "linear") and net.matrix(n).shape[0] >= 128):
        r, c = net.matrix(n).shape
        cb = min(128, c)
        every = [(n, a * 128, b * cb, cb) for a in range(r // 128) for b in range(c // cb)]
        left = [t for t in every if t not in mine]
        left = left if left else every
        k = np.random.default_rng(ss(e.seed_base, 2, i)).choice(len(left), size=min(e14.blocks_per_layer, len(left)), replace=False)
        out += [left[j] for j in np.sort(k)]
    return out


class Inputs:
    """DAC codes of the inputs of the blocks of one set, from an own forward pass."""

    def __init__(self, si, e, e14, run):
        name, network, tiles, images, draws = SETS[si]
        self.net, self.draws = Net(network), draws
        net = self.net
        n_all = len(net.y)
        cal14, ev14, _ = base.image_sets(e14, n_all)
        perm = np.random.default_rng(ss(e14.seed_base, 1)).permutation(n_all)
        cal, ev = (cal14, ev14) if images == "e14" else (perm[e.first_image:][:e.n_images], perm[e.first_image + e.n_images:][:e.n_images])
        self.blocks = tiles_of(net, e, e14, tiles == "other")
        top = {n: [] for n in net.names}
        for i in range(0, len(cal14), 100):
            net.run(net.images(cal14[i:i + 100]), net.digital, lambda n, v: top[n].append((np.abs(v) if n == "conv1" else v).ravel().copy()))
        aq = {n: float(np.quantile(np.concatenate(v), e14.act_quantile, method="higher")) for n, v in top.items()}
        top.clear()
        size = net.shape_of(cal14)
        self.x = {}
        off = steps = tot = 0
        prep = run / "partial" / f"prep_{name}.npz"
        J = np.load(prep) if prep.exists() else None
        for key, part, idx, (n_run, n_len) in ((4, "Xl", cal, (e.n_learn + e.n_test, 1)), (6, "Xc", cal, e.cal_runs), (7, "Xe", ev, e.eval_runs)):
            pos = {}
            for b, blk in enumerate(self.blocks):
                h, w = size[blk[0]]
                st = np.random.default_rng(ss(e.seed_base, key, si, b)).integers(0, len(idx) * h * w - n_len + 1, (draws * n_run, 1))
                pos[b] = (st + np.arange(n_len)).ravel()
                self.x[(part, b)] = np.zeros((pos[b].size, 128), np.uint8)
            for i in range(0, len(idx), 100):
                def look(n, v):
                    win = None
                    for b, blk in enumerate(self.blocks):
                        if blk[0] != n:
                            continue
                        h, w = size[n]
                        im = pos[b] // (h * w)
                        sel = np.nonzero((im >= i) & (im < i + 100))[0]
                        if sel.size:
                            win = net.windows(n, v) if win is None else win
                            q = pos[b][sel]
                            val = win[im[sel] - i, :, (q // w) % h, q % w].reshape(sel.size, -1)[:, blk[1]:blk[1] + 128]
                            self.x[(part, b)][sel] = np.round(np.clip(val / aq[n], 0, 1) * 255)
                net.run(net.images(idx[i:i + 100]), net.digital, look)
            if J is not None:                    # the run's own codes, where its job inputs are still there: compared, then used
                for b in range(len(self.blocks)):
                    ref = J[f"{part}{b}"].reshape(-1, 128)
                    d = np.abs(self.x[(part, b)].astype(np.int16) - ref)
                    off, steps, tot = off + int((d > 0).sum()), max(steps, int(d.max())), tot + d.size
                    self.x[(part, b)] = ref.copy()
        if J is not None:
            line(f"B set {name}: DAC codes of the inputs ({off} differ, by {steps} step at most; single precision)", tot,
                 max(0, off - tot // 100_000) + (off if steps > 1 else 0))

    def of(self, part, b, d):
        a = self.x[(part, b)]
        return a.reshape(self.draws, -1, 128)[d] / 255.0

    def weights(self, b):
        n, r, c, w = self.blocks[b]
        M = self.net.matrix(n)
        return (M / np.abs(M).max())[r:r + 128, c:c + w]


class Chip:
    """One array, in integers: data codes in steps q, checksum codes in steps q / 4."""

    def __init__(self, W, Xl, dev, e, seq, g_ref):
        self.e, self.dev = e, dev
        d, *self.gen = [np.random.default_rng(s) for s in seq.spawn(3)]
        R, C = W.shape
        self.K, self.C, self.R = C // 16, C, R
        V = np.hstack([W, np.clip(W.reshape(R, -1, 16).mean(axis=2), -1, 1)])
        self.tp, tn = 0.05 + 0.95 * np.where(V > 0, V, 0), 0.05 + 0.95 * np.where(V < 0, -V, 0)
        a = d.standard_normal((4,) + V.shape)
        self.gp, self.gn, self.np_, self.nn_ = dev.program(self.tp, a[0]), dev.program(tn, a[1]), dev.drift_nu(self.tp, a[2]), dev.drift_nu(tn, a[3])
        T = 0.95 * V
        self.U = T[:, C:]
        self.q = 1.1 * np.abs(Xl @ T).max() / 128
        dac = lambda v: np.round(255 * (v / v.max()) * min(1.0, 0.9 * 128 * self.q / np.abs((v / v.max()) @ T).max())) / 255  # noqa: E731
        self.p = dac(Xl.mean(axis=0))
        self.D4 = np.linalg.svd(Xl, full_matrices=False)[2][:e.directions]
        self.kap = np.abs(self.p @ T[:, :C]).sum()
        self.dac = dac

    def state(self, t, g):
        dp, dn = self.dev.drifted(self.gp, self.np_, t), self.dev.drifted(self.gn, self.nn_, t)
        z = g.standard_normal((2,) + dp.shape)
        f = float(self.dev.read_factor(t))
        return dp, dn, self.dev.read(self.gp, dp, t, z[0]), self.dev.read(self.gn, dn, t, z[1]), \
            (dp * self.dev.q_read(self.gp) * f) ** 2, (dn * self.dev.q_read(self.gn) * f) ** 2

    def out(self, X, S, wh, g):
        dp, dn, rp, rn, vp, vn = S
        z = g.standard_normal((len(X), self.C + self.K)) if wh else None
        y = X @ (dp - dn) + np.sqrt((X * X) @ (vp + vn)) * z if wh else X @ (rp - rn)
        return to_code(y[:, :self.C], self.q, 8), to_code(y[:, self.C:], self.q / 4, 10), z

    def total(self, cd):
        return np.stack([cd[:, 16 * k:16 * k + 16].sum(axis=1) for k in range(self.K)], axis=1)

    def broken(self, X, S, wh, z, cd, ck, site):
        """Checksum code, sum of the data codes of the faulty group and change flag per fault."""
        dp, dn, rp, rn, vp, vn = S
        g, i1, j1, i8, j8, pol = site
        A, B = np.zeros((len(X), len(FAULTS)), np.int64), np.zeros((len(X), len(FAULTS)), np.int64)
        ch = np.zeros((len(X), len(FAULTS)), bool)
        for fi, f in enumerate(FAULTS):
            G, k = cd[:, 16 * g:16 * g + 16].copy(), ck[:, g].copy()
            if f[:3] == "adc":
                G[:, j1] = force_bit(G[:, j1], int(f[4]), int(f[6]))
            else:
                where = {"data_line_open": [(None, j1)], "data_pair_open": [(None, j1)], "checksum_line_open": [(None, 16)],
                         "checksum_device_stuck": [(i1, 16)], "data_group8_stuck": list(zip(i8, j8))}[f]
                for j in {b for _, b in where}:
                    a = self.C + g if j == 16 else 16 * g + j
                    P, N, Q, O, VP, VN = (m[:, a].copy() for m in (rp, rn, dp, dn, vp, vn))
                    for i, b in where:
                        if b != j:
                            continue
                        if i is None:
                            if pol == 0 or f == "data_pair_open":
                                P[:], Q[:], VP[:] = 0, 0, 0
                            if pol == 1 or f == "data_pair_open":
                                N[:], O[:], VN[:] = 0, 0, 0
                        else:
                            far = 1.0 if self.tp[i, a] < 0.525 else 0.05
                            P[i], Q[i], VP[i] = far, far, 0
                    y = X @ (Q - O) + np.sqrt((X * X) @ (VP + VN)) * z[:, a] if wh else X @ (P - N)
                    if j == 16:
                        k = to_code(y, self.q / 4, 10)
                    else:
                        G[:, j] = to_code(y, self.q, 8)
            A[:, fi], B[:, fi] = k, G.sum(axis=1)
            ch[:, fi] = (k != ck[:, g]) | (G != cd[:, 16 * g:16 * g + 16]).any(axis=1)
        return A, B, ch

    def renewal(self, t, Xl, Xt, wh, g):
        S = self.state(t, g)
        n = self.e.probe_reads if wh else 1

        def shot(v):
            cd, ck, _ = self.out(np.tile(v, (n, 1)), S, wh, g)
            return self.q / 4 * ck.mean(axis=0), self.q / 16 * self.total(cd).mean(axis=0), self.q * np.abs(cd.mean(axis=0)).sum()
        c, s, y = shot(self.p)
        k = {"p1": c - s, "kap": self.kap / y}
        k["dig"] = self.p @ self.U - k["kap"] * s
        k["p4"] = []
        for v in self.D4:
            tot = np.zeros(self.K)
            for sg in (1, -1):
                part = np.where(sg * v > 0, sg * v, 0.0)
                if part.max() > 1e-9:
                    b = self.dac(part)
                    c, s, _ = shot(b)
                    tot = tot + sg * (part @ part) / (b @ part) * (c - s)
            k["p4"].append(tot)
        cd, ck, _ = self.out(Xl, S, wh, g)
        Y = self.q / 16 * (4 * ck - self.total(cd))
        lam = math.sqrt(self.e.ridge * (Xl ** 2).sum() / self.R)
        k["rows"] = np.linalg.lstsq(np.vstack([Xl, lam * np.eye(self.R)]), np.vstack([Y, np.zeros((self.R, self.K))]), rcond=None)[0]
        cd, ck, _ = self.out(Xt, self.state(t, g), wh, g)
        u = self.after(Xt, ck, self.total(cd), k, None)
        k["s"] = np.array([math.sqrt((v ** 2).mean()) for v in u])
        return k

    def after(self, X, ck, sm, k, own):
        """The six statistics (list of inferences x columns); own: the group to which every column belongs."""
        w = np.arange(self.K) if own is None else np.full(ck.shape[1], own)
        r = self.q / 16 * (4 * ck - sm)
        a = X.sum(axis=1, keepdims=True) / self.p.sum()
        r4 = r - sum(np.outer(X @ v, c[w]) for v, c in zip(self.D4, k["p4"]))
        rd = (X @ self.U)[:, w] - k["kap"] * self.q / 16 * sm
        return [r, r - a * k["p1"][w], r4, r - (X @ k["rows"])[:, w], rd, rd - a * k["dig"][w]]


def window_pair(z):
    """Largest magnitude of the running sums and sum of squares of windows of 100, over 100."""
    L = np.tril(np.ones((100, 100)))
    a = np.stack([np.abs(L @ z[i:i + 100]).max(axis=0) for i in range(0, len(z), 100)]) / 100
    b = np.stack([(z[i:i + 100] ** 2).sum(axis=0) for i in range(0, len(z), 100)]) / 100
    return a, b


def order_quantile(x, p):
    x = np.sort(np.asarray(x, float).ravel())
    h = p * (len(x) - 1)
    i = int(h)
    return x[i] + (h - i) * (x[min(i + 1, len(x) - 1)] - x[i])


def cusum_rate(z, k, h, c):
    S = np.zeros((2, z.shape[1]))
    n = 0
    for v in z:
        S = np.maximum(S + np.stack([v, -v]) - k, 0.0)
        a = (S > h).any(axis=0) | (np.abs(v) > c)
        n += int(np.count_nonzero(a))
        S[:, a] = 0.0
    return n / z.size


def limits_agree(z, lim, e, tol):
    """Compares six limits with the calibration streams z (inferences x columns); mismatches."""
    a, b = window_pair(z)
    q = [order_quantile(np.abs(z), 0.99) * (1 + 1e-9), order_quantile(np.abs(z), 0.995) * (1 + 1e-9),
         order_quantile(a, 0.995), order_quantile(b, 0.995)]
    bad = sum(abs(x - y) > tol * abs(y) for x, y in zip(q, lim[[0, 2, 4, 5]]))
    coarse = np.geomspace(*e.h_grid[:2], e.h_grid[2])
    for h, c in ((lim[1], np.inf), (lim[3], lim[2])):
        i = int(np.searchsorted(coarse, h * (1 - 1e-12)))
        fine = np.linspace(coarse[i - 1], coarse[i], e.h_fine)
        j = int(np.argmin(np.abs(fine - h)))
        before = fine[j - 1] if j else np.linspace(coarse[i - 2], coarse[i - 1], e.h_fine)[-2]
        bad += int(abs(fine[j] - h) > 1e-9 * h or cusum_rate(z, e.cusum_k, h, c) > e.fpr0 or cusum_rate(z, e.cusum_k, before, c) <= e.fpr0)
    return bad


def verdict(z, kind, lim, e):
    if kind == "mr":
        a, b = window_pair(z)
        return np.maximum(a / lim[4], (b / lim[5]) ** 0.5)
    if kind == "band":
        al = np.abs(z) > lim[0]
    elif kind == "cusum":
        al = scalar_cusum(z, e.cusum_k, lim[1])
    else:
        al = scalar_cusum(z, e.cusum_k, lim[3], lim[2])
    return base.per_window(al)


def law_ratio(W, Xc, p, q, laws, e, e14, seq, dev):
    """rho(t) without and with one probe."""
    K = W.shape[1] // 16
    W3 = W.reshape(128, K, 16)
    U = np.clip(W3.mean(axis=2), -1, 1)
    V = np.hstack([W, U])
    tp, tn = 0.05 + 0.95 * np.where(V > 0, V, 0), 0.05 + 0.95 * np.where(V < 0, -V, 0)
    dif = np.zeros((len(e.t), e.design_draws, K))
    for d in range(e.design_draws):
        g, r = [np.random.default_rng(s) for s in ss(*seq, d).spawn(2)]
        a = g.standard_normal((4,) + V.shape)
        gp, gn, n1, n2 = dev.program(tp, a[0]), dev.program(tn, a[1]), dev.drift_nu(tp, a[2]), dev.drift_nu(tn, a[3])
        for i, t in enumerate(e.t):
            v = []
            for age in (t, max(t / 2, 1.0)):
                z = r.standard_normal((2,) + V.shape)
                y = p @ (dev.read(gp, dev.drifted(gp, n1, age), age, z[0]) - dev.read(gn, dev.drifted(gn, n2, age), age, z[1]))
                v.append(y[16 * K:] - y[:16 * K].reshape(K, 16).mean(axis=1))
            dif[i, d] = v[0] - v[1]
    am = Xc.sum(axis=1) / p.sum()
    out = []
    for corr in (0, 1):
        Z = Xc - corr * np.outer(am, p)
        G, m2 = Z.T @ Z / len(Z), corr * (am ** 2).mean()
        v = []
        for i in range(len(e.t)):
            mu = np.interp(U, laws["v"], laws["h"][i]) - np.interp(W3, laws["v"], laws["h"][i]).mean(axis=2)
            va = np.interp(U, laws["v"], laws["ve"][i]) + np.interp(W3, laws["v"], laws["ve"][i]).sum(axis=2) / 256
            v.append(np.mean([mu[:, k] @ G @ mu[:, k] + np.diag(G) @ va[:, k] for k in range(K)]) + m2 * (dif[i] ** 2).mean()
                     + q * q / 8 / 12 * (1 + m2))
        out.append(np.sqrt(np.array(v) / v[0]))
    return np.array(out)


def rebuild(si, b, d, inp, run, laws, e, e14, g_ref):
    """Every record of one array."""
    name = SETS[si][0]
    Z = dict(np.load(run / "records" / f"{name}_{b}.npz"))
    pool = np.load(run / "records" / "limits.npz")["pool"]
    W, dev = inp.weights(b), MODELS[e14.model]
    X = {k: inp.of(k, b, d) for k in ("Xl", "Xc", "Xe")}
    Xl, Xt = X["Xl"][:e.n_learn], X["Xl"][e.n_learn:]
    A = Chip(W, Xl, dev, e, ss(e.seed_base, 1, si, b, d), g_ref)
    rf = np.random.default_rng(ss(e.seed_base, 3, si, b, d))
    g, i1, j1 = int(rf.integers(A.K)), int(rf.integers(128)), int(rf.integers(16))
    cells = rf.choice(128 * 16, size=8, replace=False)
    site = (g, i1, j1, cells // 16, cells % 16, (b + d) % 2)
    cnt = {}

    def note(k, a, r, tol=0.0):
        a, r = np.asarray(a, float), np.asarray(r, float)
        c = cnt.setdefault(k, [0, 0])
        c[0] += a.size
        c[1] += int((np.abs(a - r) > tol * np.maximum(np.abs(a), np.abs(r))).sum()) if a.shape == r.shape else a.size
    first = Chip(W, inp.of("Xl", b, 0)[:e.n_learn], dev, e, ss(e.seed_base, 1, si, b, 0), g_ref) if d else A
    rho = law_ratio(W, inp.of("Xc", b, 0), first.p, first.q, laws, e, e14, (e.seed_base, 5, si, b), dev)
    note("scale of the law", rho, Z["rho"], 1e-8)
    note("site", g, Z["group"][d])
    own_used = {r[1] for r in RULES if r[4] == "array"}
    for ki, trt in enumerate(READS):
        wh, gen = trt == "white", A.gen[ki]
        k0 = A.renewal(1.0, Xl, Xt, wh, gen)
        S = A.state(1.0, gen)
        cd, ck, _ = A.out(X["Xc"], S, wh, gen)
        cal = [u / k0["s"][o] for o, u in enumerate(A.after(X["Xc"], ck, A.total(cd), k0, None))]
        lim = {("pool", o): pool[ki, o] for o in range(len(OFFSETS))}
        for o, on in enumerate(OFFSETS):
            if on in own_used:
                lim[("array", o)] = Z["limits"][ki, o, d]
                note("limits of the array", limits_agree(cal[o], lim[("array", o)], e, 1e-8), 0)
        for ui, (_, on, _, kind, src) in enumerate(RULES):
            o = OFFSETS.index(on)
            note("windows, calibration", verdict(cal[o], kind, lim[(src, o)], e), Z["cal"][ki, ui, d], 1e-5 if kind == "mr" else 0)
        for ti, t in enumerate(e.t):
            kr = k0 if ti == 0 else A.renewal(t / 2, Xl, Xt, wh, gen)
            S = A.state(t, gen)
            cd, ck, z = A.out(X["Xe"], S, wh, gen)
            fk, fs, ch = A.broken(X["Xe"], S, wh, z, cd, ck, site)
            h, f = A.after(X["Xe"], ck, A.total(cd), kr, None), A.after(X["Xe"], fk, fs, kr, g)
            note("spread measured at the renewal, and in use", np.concatenate([kr["s"], [math.sqrt((u ** 2).mean()) for u in h]]),
                 np.concatenate([Z["s"][ki, ti, d], Z["rms"][ki, ti, d]]), 1e-9)
            note("inferences in which a fault changes a code, clipped codes", np.append(ch.mean(axis=0), np.mean((cd == -128) | (cd == 127))),
                 np.append(Z["act"][ki, ti, d], Z["clip"][ki, ti, d]), 1e-12)
            for ui, (_, on, sc, kind, src) in enumerate(RULES):
                o = OFFSETS.index(on)
                div = {"const": k0["s"][o], "meas": kr["s"][o], "law": k0["s"][o] * rho[1 if on == "p1" else 0, ti]}[sc]
                v = verdict(np.hstack([h[o], f[o]]) / div, kind, lim[(src, o)], e)
                tol = 1e-5 if kind == "mr" else 0
                note("windows, healthy groups", v[:, :A.K], Z["healthy"][ki, ui, ti, d], tol)
                note("windows, group with a fault", v[:, A.K:], Z["faulty"][ki, ui, ti, d], tol)
    for k, (n, bad) in cnt.items():
        line(f"B {name} block {b} draw {d}: {k}", n, bad)


def pooled(inp, run, e, e14, g_ref):
    """Calibration streams of every development array; the pooled limits."""
    Z = [[[] for _ in OFFSETS] for _ in READS]
    dev = MODELS[e14.model]
    for b in range(len(inp.blocks)):
        W = inp.weights(b)
        for d in range(min(inp.draws, e.max_draws)):
            Xl = inp.of("Xl", b, d)
            A = Chip(W, Xl[:e.n_learn], dev, e, ss(e.seed_base, 1, 0, b, d), g_ref)
            Xc = inp.of("Xc", b, d)
            for ki, trt in enumerate(READS):
                g = A.gen[ki]
                k = A.renewal(1.0, Xl[:e.n_learn], Xl[e.n_learn:], trt == "white", g)
                cd, ck, _ = A.out(Xc, A.state(1.0, g), trt == "white", g)
                for o, u in enumerate(A.after(Xc, ck, A.total(cd), k, None)):
                    Z[ki][o].append((u / k["s"][o]).astype(np.float32))
    pool = np.load(run / "records" / "limits.npz")["pool"]
    n = sum(x.shape[1] for x in Z[0][0])
    for ki, trt in enumerate(READS):
        bad = sum(limits_agree(np.hstack(Z[ki][o]).astype(float), pool[ki, o], e, 1e-6) for o in range(len(OFFSETS)))
        line(f"B pooled limits, read noise {trt}: {n} groups of the development arrays, six limits per offset estimate", 6 * len(OFFSETS), bad)
    rows = read_csv(run / "limits.csv")
    same("C limits.csv", [pool[READS.index(r["read"]), OFFSETS.index(r["offset"])] for r in rows],
         [[float(r[k]) for k in ("band", "cusum", "band_half", "cusum_half", "running_sum", "sum_of_squares")] for r in rows], 1e-12)


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def steps(v, kind):
    v = v.astype(float)
    return np.minimum(np.floor(100 * v), 1000).astype(int) if kind == "mr" else v.astype(int)


def at_least(x, n):
    """For k = 0 .. n: how many entries of x are at least k."""
    x = np.sort(np.asarray(x).ravel())
    return len(x) - np.searchsorted(x, np.arange(n + 1), side="left")


def resample(T, idx):
    """Rows: the sample, the replicates, the samples without one block."""
    full = T.sum(axis=0)
    rep = np.concatenate([T[idx[i:i + 100]].sum(axis=1) for i in range(0, len(idx), 100)])
    return np.concatenate([full[None], rep, full[None] - T])


def exact_limit(H, alpha):
    p = H / H[:, :1]
    k = np.array([int(np.nonzero(r <= alpha)[0][0]) for r in p])
    i = np.arange(len(H))
    return k, np.where(k > 0, (alpha - p[i, k]) / np.where(k > 0, p[i, k - 1] - p[i, k], 1), 0.0)


def hit(F, k, g):
    i = np.arange(len(F))
    return (F[i, k] + g * np.where(k > 0, F[i, np.maximum(k - 1, 0)] - F[i, k], 0)) / F[:, 0]


def tables(run, e, inps, log):
    names = [r[0] for r in RULES]
    recs = {s[0]: [dict(np.load(run / "records" / f"{s[0]}_{b}.npz")) for b in range(len(inps[s[0]].blocks))] for s in SETS}
    fpr = {(r["set"], r["read"], r["rule"], float(r["t_rel"])): r for r in read_csv(run / "fpr.csv")}
    det = {(r["set"], r["read"], r["rule"], float(r["t_rel"]), r["fault"]): r for r in read_csv(run / "detection.csv")}
    grp = {(r["set"], r["read"], r["rule"], float(r["t_rel"])): r for r in read_csv(run / "groups.csv")}
    arr = {(r["set"], r["read"], r["rule"], float(r["t_rel"]), r["fault"]): r for r in read_csv(run / "arrays.csv")}
    used = {"none_const_mr", "p1_const_mr", "p1_meas_comb", "rows_meas_mr", "p1_law_mr", plan_file.MAIN}
    some = np.random.default_rng(15).random(len(fpr)) < (0.03 if e.n_boot > 500 else 0.1)
    tp = e.t_primary
    est, eg, iv, ig, gr, gg, ar, ag, keep = [], [], [], [], [], [], [], [], {}
    for ci, ((sn, rd, rn, t), r) in enumerate(fpr.items()):
        Z, ki, ui, ti = recs[sn], READS.index(rd), names.index(rn), e.t.index(t)
        kind = RULES[ui][3]
        n = 1001 if kind == "mr" else 101
        C = [steps(z["healthy"][ki, ui, ti], kind) for z in Z]
        cal = np.concatenate([steps(z["cal"][ki, ui], kind).ravel() for z in recs["dev"]])
        k0 = 100
        if kind != "mr":
            k0 = next(k for k in range(102) if (cal >= k).mean() <= e.alpha_window)
        H = np.stack([at_least(c, n) for c in C])
        F = {f: np.stack([at_least(steps(z["faulty"][ki, ui, ti, ..., fi], kind), n) for z in Z]) for fi, f in enumerate(FAULTS)}
        rates = H[:, k0] / H[:, 0]
        k, g = exact_limit(H.sum(axis=0)[None], e.alpha_window)
        est += [k0, rates.mean() if len({h[0] for h in H}) == 1 else H[:, k0].sum() / H[:, 0].sum(), rates.max(), k[0], g[0]]
        eg += [float(r[c]) for c in ("k_t0", "window_rate", "window_rate_block_max", "k_matched", "g_matched")]
        if kind != "mr":
            al, sz = np.array([c.sum() for c in C]), np.array([c.size * 100 for c in C])
            est += [al.sum() / sz.sum(), (al / sz).max()]
            eg += [float(r["fpr"]), float(r["block_max"])]
        for f in FAULTS:
            T = F[f].sum(axis=0)[None]
            est += [hit(T, k, g)[0], T[0, k0] / T[0, 0]]
            eg += [float(det[(sn, rd, rn, t, f)][c]) for c in ("power", "power_t0_limits")]
            q = arr.get((sn, rd, rn, t, f))
            if q is not None:
                fi = FAULTS.index(f)
                x = np.array([[(w >= k[0]).mean() + g[0] * (w == k[0] - 1).mean() for w in steps(z["faulty"][ki, ui, ti, ..., fi], kind)] for z in Z])
                lay = [b[0] for b in inps[sn].blocks]
                net = inps[sn].net
                wt = np.array([(net.matrix(v).shape[0] // 128) * max(1, net.matrix(v).shape[1] // 128) / lay.count(v) for v in lay])
                ar += [x.size, (x <= 0.05).mean(), (x >= 0.95).mean(), *(order_quantile(x, p) for p in (0.25, 0.5, 0.75)), x.mean(),
                       (wt * x.mean(axis=1)).sum() / wt.sum()]
                ag += [float(q[c]) for c in ("arrays", "at_most_005", "at_least_095", "p25", "p50", "p75", "mean", "mean_by_tiles")]
        q = grp.get((sn, rd, rn, t))
        if q is not None:
            x = np.concatenate([c.sum(axis=1).ravel() / (100 * c.shape[1]) for c in C])
            gr += [x.size, *(order_quantile(x, p) for p in (0.5, 0.9, 0.99)), x.max(), (x == 0).mean(), (x > 0.02).mean(), (x > 0.1).mean()]
            gg += [float(q[c]) for c in ("groups", "p50", "p90", "p99", "largest", "never", "above_2_percent", "above_10_percent")]
        main = sn == "held" and rd == "state" and t == tp and rn in used
        if some[ci] or main:
            nb = len(Z)
            idx = np.random.default_rng(ss(e.seed_base, 11, nb)).integers(0, nb, (e.n_boot, nb))
            cut = lambda v: (v[1:1 + e.n_boot], v[0], v[1 + e.n_boot:])  # noqa: E731
            HR = resample(H, idx)
            kk, gk = exact_limit(HR, e.alpha_window)
            w = HR[:, k0] / HR[:, 0]
            keep[("rate", rn)] = w if main else keep.get(("rate", rn))
            iv += [*bca(*cut(w))[:2], *(order_quantile(kk[1:1 + e.n_boot], p) for p in (0.025, 0.975))]
            ig += [float(r[c]) for c in ("window_rate_lo", "window_rate_hi", "k_matched_lo", "k_matched_hi")]
            for f in FAULTS:
                FR = resample(F[f], idx)
                v = hit(FR, kk, gk)
                if main:
                    keep[(f, rn)] = v
                v0 = FR[:, k0] / FR[:, 0]
                iv += [*bca(*cut(v))[:2], *bca(*cut(v0))[:2]]
                ig += [float(det[(sn, rd, rn, t, f)][c]) for c in ("power_lo", "power_hi", "power_t0_limits_lo", "power_t0_limits_hi")]
    same("C fpr.csv, detection.csv: every estimate, limit and count k", est, eg, 1e-9)
    same("C fpr.csv, detection.csv: intervals of the rows drawn and of the primary claims", iv, ig, 1e-9)
    same("C groups.csv", gr, gg, 1e-9)
    same("C arrays.csv", ar, ag, 1e-9)
    exp, got = [], []
    for r in read_csv(run / "spread.csv"):
        Z, ki, oi, ti = recs[r["set"]], READS.index(r["read"]), OFFSETS.index(r["offset"]), e.t.index(float(r["t_rel"]))
        a = np.concatenate([z["rms"][ki, ti, :, oi] / z["rms"][ki, 0, :, 0] for z in Z])
        b = np.concatenate([z["rms"][ki, ti, :, oi] / z["s"][ki, ti, :, oi] for z in Z])
        exp += [order_quantile(a, 0.5), *(order_quantile(b, p) for p in (0.5, 0.1, 0.9))]
        got += [float(r[c]) for c in ("spread_over_residual_at_t0", "spread_over_measured", "spread_over_measured_p10", "spread_over_measured_p90")]
    same("C spread.csv", exp, got, 1e-9)
    prod = {"none": 0, "p1": 8, "p4": 4 * 136, "rows": 1024, "dig": 1024, "dig_p1": 1032}
    rows = read_csv(run / "cost.csv")
    same("C cost.csv: products and coefficients of a 128 x 128 tile", [[prod[r["offset"]], prod[r["offset"]] / 16384, prod[r["offset"]]] for r in rows],
         [[float(r[c]) for c in ("products_per_inference", "share_of_tile_products", "coefficients")] for r in rows], 1e-12)
    M = plan_file.MAIN
    nine = lambda n: sum(keep[(f, n)] for f in FAULTS if f == "data_line_open" or f[:3] == "adc") / 9  # noqa: E731
    cl = [keep[("rate", M)] - 0.01] + [keep[(f, M)] - keep[(f, "none_const_mr")] for f in ("data_line_open", "adc_5_1")] + \
        [nine(M) - nine("p1_const_mr"), nine(M) - nine("p1_meas_comb"), nine("rows_meas_mr") - nine(M), keep[("rate", M)] - keep[("rate", "p1_law_mr")]]
    res = [(v[0],) + bca(v[1:1 + e.n_boot], v[0], v[1 + e.n_boot:]) for v in cl]
    ps = np.array([r[3] for r in res])
    adj, top = np.zeros(len(ps)), 0.0
    for i, j in enumerate(np.argsort(ps, kind="stable")):
        top = max(top, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = top
    rows = read_csv(run / "primary.csv")
    same("C primary.csv: estimates, intervals, p, Holm", [list(r) + [a] for r, a in zip(res, adj)],
         [[float(r[k]) for k in ("estimate", "lo", "hi", "p", "p_holm")] for r in rows], 1e-9)
    line("C run log: the lines of the primary claims equal primary.csv", len(rows), sum(
        f"{r['id']} {r['claim']}: {float(r['estimate']):+.4f} ({float(r['lo']):+.4f} to {float(r['hi']):+.4f}), p {float(r['p']):.4f}, Holm {float(r['p_holm']):.4f}"
        not in log for r in rows))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    t0 = time.time()
    run = Path(a.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    as_tuple = lambda v: tuple(map(as_tuple, v)) if isinstance(v, list) else v  # noqa: E731
    e = plan_file.E15Config(**{k: as_tuple(v) for k, v in P["e15"].items()})
    e14 = E14Config(**{k: as_tuple(v) for k, v in P["e14"].items()})
    j = lambda x: json.loads(json.dumps(x))  # noqa: E731
    line("A plan: rules, offsets, reads, faults, sets equal the plan file", None, int(not (
        P["rules"] == j(RULES) and P["offsets"] == j(OFFSETS) and P["reads"] == j(READS) and P["faults"] == j(FAULTS)
        and P["sets"] == j(SETS) and P["main"] == plan_file.MAIN)))
    if not P["smoke"]:
        line("A plan: parameters equal the plan file", None, int(j(dataclasses.asdict(plan_file.E15Config())) != P["e15"]
                                                                 or j(dataclasses.asdict(E14Config())) != P["e14"]))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    line("A data/E14 files equal E14's frozen SHA-256", len(INPUT_SHA256), sum(sha(DATA / n) != s for n, s in INPUT_SHA256.items()))
    inp = {k: v for k, v in cfg["input_sha256"].items() if not (P["smoke"] and k.endswith(".md"))}
    bad = [k for k, v in inp.items() if not same_version(REPO, k, v)]
    line("A hashed inputs of config.json equal the files or a version of them in the history", len(inp), len(bad), note=", ".join(bad))
    g_ref = E9Config().g_ref
    inps = {SETS[si][0]: Inputs(si, e, e14, run) for si in range(len(SETS))}
    held = {b[:3] for b in inps["held"].blocks}
    shared = sorted({b[0] for b in inps["dev"].blocks if b[:3] in held})
    line(f"A held-out tiles shared with the development set only in layers without others ({', '.join(shared)})", len(held), sum(
        1 for n in shared if len({b[:3] for b in inps['held'].blocks if b[0] == n} - {b[:3] for b in inps['dev'].blocks}) > 0))
    need = [f"{s[0]}_{b}.npz" for s in SETS for b in range(len(inps[s[0]].blocks))]
    line("A records of every block present", len(need), sum(not (run / "records" / n).exists() for n in need))
    pooled(inps["dev"], run, e, e14, g_ref)
    e9, e11 = E9Config(), E11Config()
    if P["smoke"]:
        e9, e11 = dataclasses.replace(e9, law_rows=40_000), dataclasses.replace(e11, n_ref_mc=20_000, law_rows=40_000)
    laws = build_laws(0, LAW_VARIANTS[0], e9, e11, list(e.t))
    pick = {"dev": [(1, 1)], "held": [(0, 0), (5, 1)], "plain": [(3, 1)]} if P["smoke"] else \
        {"dev": [(2, 3)], "held": [(1, 7), (20, 2), (40, 5)], "plain": [(11, 0), (50, 3)]}
    for si, s in enumerate(SETS):
        for b, d in pick[s[0]]:
            rebuild(si, b, d, inps[s[0]], run, laws, e, e14, g_ref)
    log = (REPO / "logs" / "E15" / f"E15_{cfg['runstamp']}.log").read_text(encoding="utf-8")
    line("A run log: R2 reports equality", 1, 1 - log.count("every record equal: True"))
    tables(run, e, inps, log)
    base.LINES.append(f"R3 independent check: {'PASS' if not base.FAIL else 'FAIL'}")
    print(base.LINES[-1], f"({time.time() - t0:.0f} s)")
    (run / "independent_check.txt").write_text(f"Independent check of E15 run {cfg['runstamp']}\n" + "\n".join(base.LINES) + "\n", encoding="utf-8")
    return 0 if not base.FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
