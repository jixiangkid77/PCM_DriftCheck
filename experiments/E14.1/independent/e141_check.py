#!/usr/bin/env python3
"""Independent check of an E14.1 run, written from experiments/E14.1/E14_1_protocol.md and the plan;
the experiment code of E14.1 and E14 is not used.

  A  plan, hashed inputs and files of the run
  B  arrays rebuilt from the seeds for some blocks and draws: inputs from an own forward pass of the
     network, devices, integer residuals 4 ck - sum cd, probes, thresholds, scalar CUSUM loops, alarms
     per window for every rule, readout, read treatment, time point and fault
  C  predictions with digitized tiles for some images: one fault in every tile, one fault at a site
  D  every table from the records: rates, window decisions, detection, probe comparison, accuracy,
     coverage, load per image, primary claims, with own intervals

    python experiments/E14.1/independent/e141_check.py --run results/E14.1/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))]
from pcm_drift.devices import MODELS  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E11_config import VARIANTS as LAW_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
from E14_config import INPUT_SHA256, E14Config  # noqa: E402
import E14_1_config as plan_file  # noqa: E402

DATA = REPO / "data" / "E14"
LINES, FAIL = [], []


def line(text, n=None, bad=0, worst=None, note=""):
    ok = bad == 0
    s = f"{text:<96} "
    if n is not None:
        s += f"{n} values, {bad} differ" + (f", worst {worst:.2e}" if worst is not None else "")
    s += "  ok" if ok else "  MISMATCH"
    LINES.append(s + (f"  ({note})" if note else ""))
    print(LINES[-1], flush=True)
    if not ok:
        FAIL.append(text)


def same(text, a, b, tol=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        line(text, a.size, a.size, note=f"shapes {a.shape} {b.shape}")
        return
    d = np.abs(a - b)
    rel = d / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-300)
    bad = (d > 0) & (rel > tol) & (d > tol * 1e-3) if tol else d > 0
    line(text, a.size, int(bad.sum()), float(np.where(d > 0, rel, 0.0).max()) if a.size else 0.0)


def agree(text, a, b, share=0.02):
    """Predictions: tile outputs next to a rounding step may round differently in single precision."""
    d = int((a != b).sum())
    line(text + f" ({d} predictions differ, at most {share:.0%} allowed)", len(a), 0 if d <= share * len(a) else d)


def read_csv(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def ss(*a):
    return np.random.SeedSequence(list(a))


# ---------------------------------------------------------------------------
# network
# ---------------------------------------------------------------------------

class Net:
    """ResNet-18 for 32 x 32 inputs from the weight file, convolutions on sliding windows."""

    def __init__(self):
        self.w = dict(np.load(DATA / "weights_hwa.npz"))
        ref = np.load(DATA / "reference_hwa.npz")
        self.mean, self.std = ref["mean"], ref["std"]
        t = np.load(DATA / "test_set.npz")
        self.x, self.y = t["x"], t["y"]
        self.names = ["conv1"]
        for a in (1, 2, 3, 4):
            for b in (0, 1):
                p = f"layer{a}.{b}"
                self.names += [p + ".conv1", p + ".conv2"] + ([p + ".shortcut"] if p + ".shortcut.0.weight" in self.w else [])
        self.names.append("linear")

    def key(self, n):
        return n + (".0.weight" if n.endswith("shortcut") else ".weight")

    def geom(self, n):
        w = self.w[self.key(n)]
        k = w.shape[2]
        s = 2 if (n.endswith(".0.conv1") or n.endswith("shortcut")) and n[5] in "234" else 1
        return k, s, 1 if k == 3 else 0

    def matrix(self, n):
        w = self.w[self.key(n)]
        return w.reshape(w.shape[0], -1).T.astype(np.float64)

    def images(self, idx):
        x = (self.x[idx].astype(np.float32) / 255.0 - self.mean.astype(np.float32)) / self.std.astype(np.float32)
        return np.moveaxis(x, 3, 1).astype(np.float32)

    def windows(self, n, x):
        k, s, p = self.geom(n)
        if p:
            x = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
        return np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(2, 3))[:, :, ::s, ::s]

    def norm(self, x, p):
        w = self.w
        sh = (1, -1, 1, 1)
        return ((x - w[p + ".running_mean"].reshape(sh)) / np.sqrt(w[p + ".running_var"].reshape(sh) + 1e-5)
                * w[p + ".weight"].reshape(sh) + w[p + ".bias"].reshape(sh)).astype(np.float32)

    def run(self, x, conv, see=None):
        """conv(name, input) gives the output before normalization; see(name, input) looks on."""
        def c(n, v):
            if see:
                see(n, v)
            return conv(n, v)
        x = np.maximum(self.norm(c("conv1", x), "bn1"), 0)
        for a in (1, 2, 3, 4):
            for b in (0, 1):
                p = f"layer{a}.{b}"
                h = np.maximum(self.norm(c(p + ".conv1", x), p + ".bn1"), 0)
                h = self.norm(c(p + ".conv2", h), p + ".bn2")
                r = self.norm(c(p + ".shortcut", x), p + ".shortcut.1") if p + ".shortcut" in self.names else x
                x = np.maximum(h + r, 0)
        return c("linear", x.mean(axis=(2, 3)))

    def digital(self, n, v):
        if n == "linear":
            return v @ self.w["linear.weight"].T + self.w["linear.bias"]
        return np.moveaxis(np.tensordot(self.windows(n, v), self.w[self.key(n)], axes=((1, 4, 5), (1, 2, 3))), 3, 1)


def image_sets(e14, n):
    p = np.random.default_rng(ss(e14.seed_base, 1)).permutation(n)
    a, b = e14.n_cal_img, e14.n_cal_img + e14.n_eval_img
    return p[:a], p[a:b], p[b:b + e14.n_acc_img]


def choose(net, e14):
    out = []
    det = [n for n in net.names if n not in ("conv1", "linear") and net.matrix(n).shape[0] >= 128]
    for i, n in enumerate(det):
        r, c = net.matrix(n).shape
        cb = min(128, c)
        tiles = [(a, b) for a in range(r // 128) for b in range(c // cb)]
        pick = np.random.default_rng(ss(e14.seed_base, 2, i)).choice(len(tiles), size=min(e14.blocks_per_layer, len(tiles)), replace=False)
        out += [(n, tiles[t][0] * 128, tiles[t][1] * cb, cb) for t in sorted(pick)]
    return out


# ---------------------------------------------------------------------------
# arrays
# ---------------------------------------------------------------------------

def to_code(y, step, bits):
    return np.minimum(np.maximum(np.round(y / step), -(1 << (bits - 1))), (1 << (bits - 1)) - 1).astype(np.int64)


def force_bit(c, b, v):
    out = np.where(c < 0, c + 256, c)
    has = (out // (1 << b)) % 2
    out = out + (v - has) * (1 << b)
    return np.where(out >= 128, out - 256, out)


def device_states(W, dev, seq, ages, e14, g_ref):
    d, r = [np.random.default_rng(s) for s in seq.spawn(2)]
    R, C = W.shape
    U = np.clip(W.reshape(R, -1, 16).sum(axis=2) / 16.0, -1, 1)
    V = np.hstack([W, U])
    tp, tn = 0.05 + 0.95 * np.where(V > 0, V, 0.0), 0.05 + 0.95 * np.where(V < 0, -V, 0.0)
    a = d.standard_normal((4,) + V.shape)
    b = d.standard_normal(2)
    gp, gn, np_, nn_ = dev.program(tp, a[0]), dev.program(tn, a[1]), dev.drift_nu(tp, a[2]), dev.drift_nu(tn, a[3])
    gr, nr = np.array(float(dev.program(np.array(g_ref), b[0]))), np.array(float(dev.drift_nu(np.array(g_ref), b[1])))
    out, first = [], None
    for t in ages:
        ep, en = r.standard_normal((2,) + V.shape)
        dp, dn = dev.drifted(gp, np_, t), dev.drifted(gn, nn_, t)
        ref = float(dev.read(gr, dev.drifted(gr, nr, t), t, r.standard_normal()))
        first = first or ref
        f = float(dev.read_factor(t))
        out.append((dp, dn, dev.read(gp, dp, t, ep), dev.read(gn, dn, t, en), (np.abs(dp) * dev.q_read(gp) * f) ** 2,
                    (np.abs(dn) * dev.q_read(gn) * f) ** 2, first / ref))
    return out, tp


class Block:
    """One block rebuilt: thresholds and alarms per window of one draw, compared with the records."""

    def __init__(self, bi, blk, net, Xc, Xe, e, e14, laws, t_grid):
        self.bi, self.e, self.e14, self.tg = bi, e, e14, t_grid
        self.dev, self.g_ref = MODELS[e14.model], E9Config().g_ref
        n, r0, c0, cb = blk
        M = net.matrix(n)
        self.W = (M / np.abs(M).max())[r0:r0 + 128, c0:c0 + cb]
        self.K = cb // 16
        self.Xc, self.Xe, self.laws = Xc, Xe, laws
        self.ages = sorted(set(t_grid) | {t / 2 for t in t_grid[1:]})
        self.now = [self.ages.index(t) for t in t_grid]
        self.half = [self.ages.index(t / 2) if i else 0 for i, t in enumerate(t_grid)]
        self.design()

    def residuals(self, X, S, ro, trt, z):
        """Integer residuals 4 ck - sum cd per group, data and checksum codes."""
        dp, dn, rp, rn, vp, vn, s = S
        s = s if ro == 1 else 1.0
        y = X @ (rp - rn) if trt == 0 else X @ (dp - dn) + np.sqrt((X * X) @ (vp + vn)) * z
        C = 16 * self.K
        cd, ck = to_code(s * y[:, :C], self.q[ro], 8), to_code(s * y[:, C:], self.q[ro] / 4, 10)
        return 4 * ck - cd.reshape(len(X), self.K, 16).sum(axis=2), cd, ck

    def with_faults(self, X, S, ro, trt, z, cd, ck, tp, site):
        """Integer residuals of the faulty group per fault, and where a code changed."""
        dp, dn, rp, rn, vp, vn, s = S
        s = s if ro == 1 else 1.0
        g, i1, j1, i8, j8, pol = site
        C = 16 * self.K
        base, mark = [], []
        for f in plan_file.FAULTS:
            D, k = cd[:, 16 * g:16 * g + 16].copy(), ck[:, g].copy()
            D0, k0 = D.copy(), k.copy()
            if "adc" in f:
                b, v = int(f.split("_")[1]), int(f.split("_")[2])
                js = range(16) if f.startswith("sadc") else [j1]
                for j in js:
                    D[:, j] = force_bit(D[:, j], b, v)
            else:
                P, N, Q, O, VP, VN = {}, {}, {}, {}, {}, {}
                ck_side = f.startswith("checksum")
                cells = {"data_line_open": None, "data_pair_open": None, "checksum_line_open": None, "checksum_pair_open": None,
                         "data_device_stuck": [(i1, j1)], "checksum_device_stuck": [(i1, 16)],
                         "data_group8_stuck": list(zip(i8, j8))}[f]
                cols = {16 if ck_side else j1} if cells is None else {j for _, j in cells}
                for j in cols:
                    a = C + g if j == 16 else 16 * g + j
                    P[j], N[j], Q[j], O[j], VP[j], VN[j] = (m[:, a].copy() for m in (rp, rn, dp, dn, vp, vn))
                    if cells is None:
                        if f.endswith("pair_open") or pol == 0:
                            P[j][:] = Q[j][:] = VP[j][:] = 0.0
                        if f.endswith("pair_open") or pol == 1:
                            N[j][:] = O[j][:] = VN[j][:] = 0.0
                    else:
                        for i, jj in cells:
                            if jj == j:
                                target = tp[i, a]
                                far = 1.0 if target - 0.05 < 1.0 - target else 0.05
                                P[j][i], Q[j][i], VP[j][i] = far, far, 0.0
                for j in cols:
                    a = C + g if j == 16 else 16 * g + j
                    if trt == 0:
                        y = s * (X @ (P[j] - N[j]))
                    else:
                        y = s * (X @ (Q[j] - O[j]) + np.sqrt(np.maximum((X * X) @ (VP[j] + VN[j]), 0.0)) * z[:, a])
                    if j == 16:
                        k = to_code(y, self.q[ro] / 4, 10)
                    else:
                        D[:, j] = to_code(y, self.q[ro], 8)
            base.append(4 * k - D.sum(axis=1))
            mark.append((D != D0).any(axis=1) | (k != k0))
        return np.stack(base, axis=1), np.stack(mark, axis=1)

    def probe(self, v, S, ro, trt, rng, tp=None, site=None):
        n = 1 if trt == 0 else self.e.probe_reads
        X = np.tile(v, (n, 1))
        z = None if trt == 0 else rng.standard_normal((n, 17 * self.K))
        N, cd, ck = self.residuals(X, S, ro, trt, z)
        u = self.q[ro] / 16
        return N.mean(axis=0) * u, None if site is None else self.with_faults(X, S, ro, trt, z, cd, ck, tp, site)[0].mean(axis=0) * u

    def design(self):
        e = self.e
        X = self.Xc.reshape(-1, 128) / 255.0
        m = X.mean(axis=0)
        st = [device_states(self.W, self.dev, ss(e.seed_base, 2, self.bi, d), self.ages, self.e14, self.g_ref)[0]
              for d in range(e.draws_design)]
        hi, hm, h1 = [0.0, 0.0], 0.0, 0.0
        for d, s in enumerate(st):
            Xd = self.Xc[d % e.draws] / 255.0
            for ti, i in enumerate(self.now):
                L = s[i][2] - s[i][3]
                y = np.abs(Xd @ L).max()
                hi = [max(hi[0], y), max(hi[1], y * s[i][6])]
                if ti == 0:
                    hm, h1 = max(hm, np.abs(m @ L).max()), max(h1, np.abs(L.sum(axis=0)).max())
        self.q = [h / 128 for h in hi]
        self.pm = np.round(255 * m * min(1 / m.max(), 0.9 * hi[0] / hm)) / 255
        self.p1 = np.full(128, math.floor(255 * min(1.0, 0.9 * hi[0] / h1)) / 255)
        dif = np.zeros((2, 2, 2, 2, len(self.tg), len(st), self.K))
        for d, s in enumerate(st):
            rng = np.random.default_rng(ss(e.seed_base, 4, self.bi, d))
            for v in (0, 1):
                for trt in (0, 1):
                    for ro in (0, 1):
                        vec = (self.p1, self.pm)[v]
                        a = [self.probe(vec, s[i], ro, trt, rng)[0] for i in self.now]
                        for ti in range(1, len(self.tg)):
                            dif[0, v, ro, trt, ti, d] = a[ti] - self.probe(vec, s[self.half[ti]], ro, trt, rng)[0]
                            dif[1, v, ro, trt, ti, d] = a[ti] - a[ti - 1]
        self.dsd = np.sqrt((dif ** 2).mean(axis=(5, 6)))
        # second moments of the statistics under E11's law
        lw = self.laws
        W3 = self.W.reshape(128, self.K, 16)
        U = np.clip(W3.sum(axis=2) / 16, -1, 1)
        amp = {"r": None, "p1": X.sum(axis=1) / self.p1.sum(), "pj": X @ self.pm / (self.pm ** 2).sum(), "pm": X.sum(axis=1) / self.pm.sum()}
        kr = np.asarray(lw["sig_r"]) / np.asarray(lw["sig_d"])
        kr = kr / kr[0]
        self.rho = {}
        for sn in plan_file.STATS:
            a = amp[sn[:2]] if sn != "r" else None
            Z = X if a is None else X - np.outer(a, self.p1 if sn == "p1" else self.pm)
            G = Z.T @ Z / len(Z)
            a2 = 0.0 if a is None else (a ** 2).mean()
            for ro in (0, 1):
                for trt in (0, 1):
                    v = []
                    for ti in range(len(self.tg)):
                        mu = np.interp(U, lw["v"], lw["h"][ti]) - np.interp(W3, lw["v"], lw["h"][ti]).sum(axis=2) / 16
                        vr = np.interp(U, lw["v"], lw["ve"][ti]) + np.interp(W3, lw["v"], lw["ve"][ti]).sum(axis=2) / 256
                        q2 = np.mean([mu[:, g] @ G @ mu[:, g] + np.diag(G) @ vr[:, g] for g in range(self.K)])
                        x = q2 * (kr[ti] ** 2 if ro else 1.0) + self.q[ro] ** 2 * (1 / 16 + 1 / 16) / 12 * (1 + a2)
                        if sn in ("pm_half", "pm_dec"):
                            x += a2 * self.dsd[0 if sn == "pm_half" else 1, 1, ro, trt, ti] ** 2
                        v.append(x)
                    self.rho[(sn, ro, trt)] = np.sqrt(np.array(v) / v[0])

    def draw(self, d, Z, t_list):
        """Everything of draw d; Z: the record of the block."""
        e, K, bi = self.e, self.K, self.bi
        Xc, Xe = self.Xc[d] / 255.0, self.Xe[d] / 255.0
        st, tp = device_states(self.W, self.dev, ss(e.seed_base, 1, bi, d), self.ages, self.e14, self.g_ref)
        rz, rp = [np.random.default_rng(s) for s in ss(e.seed_base, 5, bi, d).spawn(2)]
        rf = np.random.default_rng(ss(e.seed_base, 3, bi, d))
        g, i1, j1 = int(rf.integers(K)), int(rf.integers(128)), int(rf.integers(16))
        cells = rf.choice(128 * 16, size=8, replace=False)
        site = (g, i1, j1, cells // 16, cells % 16, (bi + d) % 2)
        nT, nF = len(self.tg), len(plan_file.FAULTS)
        amp = lambda X: {"p1": X.sum(axis=1) / self.p1.sum(), "pj": X @ self.pm / (self.pm ** 2).sum(), "pm": X.sum(axis=1) / self.pm.sum()}  # noqa: E731
        ac, ae = amp(Xc), amp(Xe)
        lw = self.laws
        bE = [np.asarray(lw["base"][("band_direct", "per_time")]), np.asarray(lw["base"][("band_ratio", "per_time")])]
        cnt = {k: [0, 0] for k in ("limits", "cal", "ev", "ft", "bf", "act", "actal", "P", "Pf")}

        def note(k, a, b, tol=0.0, scale=0.0):
            a, b = np.asarray(a, float), np.asarray(b, float)
            cnt[k][0] += a.size
            cnt[k][1] += int((np.abs(a - b) > tol * np.maximum(np.maximum(np.abs(a), np.abs(b)), scale)).sum())
        for trt in (0, 1):
            P, prev, dat = {}, {}, {}
            for ti in range(nT):
                S, Sh = st[self.now[ti]], st[self.half[ti]]
                zc = rz.standard_normal((len(Xc), 17 * K)) if trt and ti == 0 else None
                ze = rz.standard_normal((len(Xe), 17 * K)) if trt else None
                for ro in (0, 1):
                    for v, vec in enumerate((self.p1, self.pm)):
                        a, af = self.probe(vec, S, ro, trt, rp, tp, site)
                        h = self.probe(vec, Sh, ro, trt, rp)[0] if ti else a
                        P[(v, ro, ti)] = (a, af, h)
                        note("P", [a, h], Z["P"][:, v, ro, trt, ti, d], 1e-9, self.q[ro])
                        note("Pf", af, Z["Pf"][:, v, ro, trt, ti, d], 1e-9, self.q[ro])
                    if ti not in t_list and ti:
                        continue
                    N, cd, ck = self.residuals(Xe, S, ro, trt, ze)
                    Nf, mk = self.with_faults(Xe, S, ro, trt, ze, cd, ck, tp, site)
                    Nc = self.residuals(Xc, S, ro, trt, zc)[0] if ti == 0 else None
                    dat[(ro, ti)] = (N * self.q[ro] / 16, Nf * self.q[ro] / 16, mk, None if Nc is None else Nc * self.q[ro] / 16)
                    note("act", mk.sum(axis=0), Z["act"][:, ro, trt, ti, d])
            for ro in (0, 1):
                for ui, (name, sn, kind) in enumerate(plan_file.RULES):
                    def corr(r, a, ti, own=None, fault=False):
                        if sn == "r":
                            return r
                        v = 0 if sn == "p1" else 1
                        t_ = max(ti - 1, 0) if sn == "pm_dec" else ti
                        p = P[(v, ro, t_)][1 if fault else (2 if sn == "pm_half" else 0)]
                        p = p if own is None else np.full(r.shape[1], p[own])
                        return r - a[sn[:2]][:, None] * p[None]
                    zc = corr(dat[(ro, 0)][3], ac, 0)
                    s0 = math.sqrt((zc ** 2).mean())
                    x = zc / s0
                    lim = Z["theta0"][ui, :, ro, trt, d]
                    if kind in ("const", "band", "bandw"):
                        note("limits", np.sort(np.abs(x).ravel())[[int(0.99 * (x.size - 1)), int(0.99 * (x.size - 1)) + 1]] @
                             [1 - (0.99 * (x.size - 1)) % 1, (0.99 * (x.size - 1)) % 1], lim[0], 1e-8)
                        note("cal", per_window(np.abs(x) > lim[0]), Z["cal_w"][ui, ro, trt, d])
                    else:
                        c = np.inf
                        if kind == "comb":
                            c = float(np.quantile(np.abs(x), 0.995))
                            note("limits", c, lim[1], 1e-8)
                        al = scalar_cusum(x, e.cusum_k, lim[0], c)
                        note("cal", per_window(al), Z["cal_w"][ui, ro, trt, d])
                        # the limit is the first grid value at or below the nominal rate
                        gg = np.geomspace(*e.h_grid[:2], e.h_grid[2])
                        i = int(np.searchsorted(gg, lim[0] - 1e-12))
                        fine = np.linspace(gg[i - 1], gg[i], e.h_fine)
                        j = int(np.argmin(np.abs(fine - lim[0])))
                        below = fine[j - 1] if j > 0 else gg[i - 1]
                        note("limits", [al.mean() <= e.fpr0, scalar_cusum(x, e.cusum_k, below, c).mean() > e.fpr0,
                                        abs(fine[j] - lim[0]) < 1e-9 * lim[0]], [1, 1, 1])
                    for ti in t_list:
                        r, rfv, mk, _ = dat[(ro, ti)]
                        f = {"const": 1.0, "band": bE[ro][ti]}.get(kind, self.rho[(sn, ro, trt)][ti]) * s0
                        full = np.hstack([corr(r, ae, ti), corr(rfv, ae, ti, own=g)]) / f
                        if name in plan_file.PM_RULES:
                            full = np.hstack([full, corr(rfv, ae, ti, fault=True) / f])
                        al = np.abs(full) > lim[0] if kind in ("const", "band", "bandw") else scalar_cusum(full, e.cusum_k, lim[0], lim[1])
                        w = per_window(al)
                        note("ev", w[:, :K], Z["ev_w"][ui, ro, trt, ti, d])
                        note("ft", w[:, K:K + nF].T, Z["ft_w"][:, ui, ro, trt, ti, d])
                        note("actal", (al[:, K:K + nF] & mk).sum(axis=0), Z["act_al"][:, ui, ro, trt, ti, d])
                        if name in plan_file.PM_RULES:
                            note("bf", w[:, K + nF:].T, Z["bf_w"][:, plan_file.PM_RULES.index(name), ro, trt, ti, d])
        for k, what in (("P", "probe residuals"), ("Pf", "probe residuals with a fault"), ("limits", "thresholds and CUSUM limits"),
                        ("cal", "alarms per calibration window"), ("ev", "alarms per evaluation window"),
                        ("act", "inferences in which a fault changes a code"), ("ft", "alarms per window with a fault"),
                        ("actal", "alarms in those inferences"), ("bf", "alarms per window, fault before the probe")):
            line(f"B block {bi} draw {d}: {what}", *cnt[k])


def per_window(al, n=100):
    return np.add.reduceat(al.astype(np.int64), np.arange(0, len(al), n), axis=0)


def scalar_cusum(x, k, h, c=np.inf):
    out = np.zeros(x.shape, bool)
    for j in range(x.shape[1]):
        up = dn = 0.0
        col = x[:, j].tolist()
        for i, v in enumerate(col):
            up = up + v - k
            if up < 0.0:
                up = 0.0
            dn = dn - v - k
            if dn < 0.0:
                dn = 0.0
            if up > h or dn > h or v > c or -v > c:
                out[i, j] = True
                up = dn = 0.0
    return out


# ---------------------------------------------------------------------------
# digitized network
# ---------------------------------------------------------------------------

class Tiles:
    """Effective weights of E14 (seed, age) and tile outputs rounded to 8 bits."""

    def __init__(self, net, aq, seed, e, e14, cal):
        self.net, self.aq, self.seed, self.e14 = net, aq, seed, e14
        self.dev = MODELS[e14.model]
        self.g, self.tot = {}, {}
        for li, n in enumerate(net.names):
            M = net.matrix(n)
            s = np.abs(M).max()
            V = M / s
            tp, tn = 0.05 + 0.95 * np.maximum(V, 0), 0.05 + 0.95 * np.maximum(-V, 0)
            a = np.random.default_rng(ss(e14.seed_base, 9, seed, li)).standard_normal((4,) + V.shape)
            self.g[n] = (self.dev.program(tp, a[0]), self.dev.program(tn, a[1]), self.dev.drift_nu(tp, a[2]), self.dev.drift_nu(tn, a[3]), s)
        self.age(0, 1.0)
        self.top = {}
        net.run(net.images(cal), self.measure)

    def age(self, ti, t):
        self.P, self.N = {}, {}
        for li, n in enumerate(self.net.names):
            gp, gn, a, b, s = self.g[n]
            ep, en = np.random.default_rng(ss(self.e14.seed_base, 12, self.seed, li, ti)).standard_normal((2,) + gp.shape)
            p, m = self.dev.read(gp, self.dev.drifted(gp, a, t), t, ep), self.dev.read(gn, self.dev.drifted(gn, b, t), t, en)
            tot = float((p + m).sum())
            self.tot.setdefault(n, tot)
            f = self.tot[n] / tot * s / 0.95
            self.P[n], self.N[n] = (p * f).astype(np.float32), (m * f).astype(np.float32)

    def rows(self, n, v):
        a = self.aq[n]
        if n == "conv1":
            v = (np.round(np.clip(v / a, -1, 1) * 127) / 127 * a).astype(np.float32)
        else:
            v = (np.round(np.clip(v / a, 0, 1) * 255) / 255 * a).astype(np.float32)
        if n == "linear":
            return v, None
        w = self.net.windows(n, v)
        N, c, ho, wo, k, _ = w.shape
        return np.ascontiguousarray(w.transpose(0, 2, 3, 1, 4, 5)).reshape(N * ho * wo, c * k * k), (N, ho, wo)

    def done(self, n, y, sh):
        return y + self.net.w["linear.bias"] if sh is None else np.moveaxis(y.reshape(sh + (-1,)), 3, 1)

    def measure(self, n, v):
        X, sh = self.rows(n, v)
        M = self.P[n] - self.N[n]
        y = np.zeros((len(X), M.shape[1]), np.float32)
        for a in range(0, M.shape[0], 128):
            p = X[:, a:a + 128] @ M[a:a + 128]
            for b in range(0, M.shape[1], 128):
                k = (n, a // 128, b // 128)
                self.top[k] = max(self.top.get(k, 0.0), float(np.abs(p[:, b:b + 128]).max()))
            y += p
        return self.done(n, y, sh)

    def conv(self, faults):
        """faults: {layer: [(row tile, column, fault, polarity)]}"""
        def f(n, v):
            X, sh = self.rows(n, v)
            M = self.P[n] - self.N[n]
            y = np.zeros((len(X), M.shape[1]), np.float32)
            for a in range(0, M.shape[0], 128):
                q = np.array([self.top[(n, a // 128, j // 128)] / 128 for j in range(M.shape[1])]).astype(np.float32)
                p = X[:, a:a + 128] @ M[a:a + 128]
                c = np.clip(np.rint(p / q), -128, 127)
                y += (c * q).astype(np.float32)
                for ra, j, ft, pol in faults.get(n, ()):
                    if ra != a // 128:
                        continue
                    old = np.clip(np.rint(X[:, a:a + 128] @ M[a:a + 128, j] / q[j]), -128, 127).astype(np.int64)
                    if ft == "data_line_open":
                        keep = -self.N[n][a:a + 128, j] if pol == 0 else self.P[n][a:a + 128, j]
                        new = np.clip(np.rint(X[:, a:a + 128] @ keep / q[j]), -128, 127).astype(np.int64)
                    else:
                        new = force_bit(old, int(ft[4]), int(ft[6]))
                    y[:, j] += ((new - old) * q[j]).astype(np.float32)
            return self.done(n, y, sh)
        return f


def tile_sites(rows, cols, seed, li, e14):
    rng = np.random.default_rng(ss(e14.seed_base, 10, seed, li))
    out = []
    for a in range(0, rows, 128):
        h = min(128, rows - a)
        for b in range(0, cols, 128):
            w = min(128, cols - b)
            rng.integers(h), rng.integers(w)
            g = int(rng.integers(max(1, w // 16)))
            gw = min(b + 16 * (g + 1), b + w) - (b + 16 * g)
            rng.choice(h * gw, size=min(e14.group8, h * gw), replace=False)
            out.append((a // 128, b + int(rng.integers(w))))
    return out


# ---------------------------------------------------------------------------
# intervals and tables
# ---------------------------------------------------------------------------

def bca(boot, est, jack, level=0.95):
    b = np.sort(boot)
    p = (np.count_nonzero(b < est) + np.count_nonzero(b == est) / 2) / len(b)
    z0 = norm.ppf(min(max(p, 0.5 / len(b)), 1 - 0.5 / len(b)))
    n = len(jack)
    u = (n - 1) * (jack.mean() - jack)
    v2 = (u ** 2).sum() / n ** 2
    acc = (u ** 3).sum() / n ** 3 / (6 * v2 ** 1.5) if v2 > 0 else 0.0
    res = []
    for q in ((1 - level) / 2, (1 + level) / 2):
        z = norm.ppf(q)
        res.append(np.percentile(b, 100 * norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))))
    p0 = (np.count_nonzero(b < 0) + np.count_nonzero(b == 0) / 2) / len(b)
    w = norm.ppf(min(max(p0, 0.5 / len(b)), 1 - 0.5 / len(b))) - z0
    pv = 1 / len(b)
    if 1 + acc * w > 0:
        lev = norm.cdf(w / (1 + acc * w) - z0)
        pv = min(max(2 * min(lev, 1 - lev), 1 / len(b)), 1.0)
    return res[0], res[1], pv


def ratio(num, den, idx):
    num, den = np.asarray(num, float), np.asarray(den, float)
    return num.sum() / den.sum(), num[idx].sum(axis=1) / den[idx].sum(axis=1), (num.sum() - num) / (den.sum() - den)


def first_k(counts, alpha):
    c = np.sort(np.asarray(counts).ravel())
    k = 0
    while (len(c) - np.searchsorted(c, k)) / len(c) > alpha:
        k += 1
    return k


def tables(run, e, e14, t_grid, net, blocks):
    F, RU, RO, RE = plan_file.FAULTS, [r[0] for r in plan_file.RULES], plan_file.READOUTS, plan_file.READS
    nb, nT = len(blocks), len(t_grid)
    Z = [dict(np.load(run / "records" / f"block_{b}.npz")) for b in range(nb)]
    idx = np.random.default_rng(ss(e.seed_base, 11)).integers(0, nb, (e.n_boot, nb))
    tens = lambda w: w.reshape(w.shape[:-2] + (-1, 10, w.shape[-1])).sum(axis=-2)  # noqa: E731  (.., windows, groups)
    ev = [[z["ev_w"].astype(np.int64) for z in Z]]
    ev.append([tens(w) for w in ev[0]])
    cal = [[z["cal_w"].astype(np.int64) for z in Z]]
    cal.append([tens(w) for w in cal[0]])
    ft = [[z["ft_w"].astype(np.int64)[..., None] for z in Z]]
    ft.append([tens(w) for w in ft[0]])
    bf = [[z["bf_w"].astype(np.int64)[..., None] for z in Z]]
    bf.append([tens(w) for w in bf[0]])
    kf, km = {}, {}
    for wi, n in enumerate(e.windows):
        for ix in np.ndindex(len(RU), 2, 2):
            kf[(wi,) + ix] = first_k(np.concatenate([w[ix].ravel() for w in cal[wi]]), e.alpha_window)
            for ti in range(nT):
                km[(wi,) + ix + (ti,)] = first_k(np.concatenate([w[ix + (ti,)].ravel() for w in ev[wi]]), e.alpha_window)
    keep = {}
    exp, got = [], []
    for r in read_csv(run / "fpr.csv"):
        ix = (RU.index(r["rule"]), RO.index(r["readout"]), RE.index(r["read"]), t_grid.index(float(r["t_rel"])))
        num, den = [w[ix].sum() for w in ev[0]], [w[ix].size * 100 for w in ev[0]]
        a = ratio(num, den, idx)
        keep[("fpr",) + ix] = a
        per = np.array(num) / np.array(den)
        exp.append([a[0], *bca(a[1], a[0], a[2])[:2], np.median(per), np.quantile(per, 0.9), per.max(), (per > e.fpr_budget_ucb).sum()])
        got.append([float(r[k]) for k in ("fpr", "fpr_lo", "fpr_hi", "block_p50", "block_p90", "block_max", "blocks_above_budget")])
    same("D fpr.csv: rates, intervals, block quantiles, blocks above budget", exp, got, 1e-9)
    exp, got = [], []
    for r in read_csv(run / "windows.csv"):
        ix = (RU.index(r["rule"]), RO.index(r["readout"]), RE.index(r["read"]))
        ti, wi = t_grid.index(float(r["t_rel"])), e.windows.index(int(r["n"]))
        a = ratio([(w[ix + (ti,)] >= kf[(wi,) + ix]).sum() for w in ev[wi]], [w[ix + (ti,)].size for w in ev[wi]], idx)
        m = km[(wi,) + ix + (ti,)]
        exp.append([kf[(wi,) + ix], a[0], *bca(a[1], a[0], a[2])[:2], m, np.mean(np.concatenate([(w[ix + (ti,)] >= m).ravel() for w in ev[wi]]))])
        got.append([float(r[k]) for k in ("k_fixed", "window_fpr_fixed", "window_fpr_fixed_lo", "window_fpr_fixed_hi", "k_matched", "window_fpr_matched")])
    same("D windows.csv: counts k, false decisions, intervals", exp, got, 1e-9)
    exp, got = [], []
    ninf = [w.shape[-3] * w.shape[-2] * 100 for w in ft[0]]
    for r in read_csv(run / "detection.csv"):
        fi, after = F.index(r["fault"]), r["state"] == "after_probe"
        ui = RU.index(r["rule"])
        ro, re_, ti = RO.index(r["readout"]), RE.index(r["read"]), t_grid.index(float(r["t_rel"]))
        src = ft if after else bf
        jx = (fi, ui if after else plan_file.PM_RULES.index(r["rule"]), ro, re_, ti)
        act = sum(z["act"][fi, ro, re_, ti].sum() for z in Z)
        x = [sum(w[jx].sum() for w in src[0]) / sum(ninf), act / sum(ninf)]
        y = [float(r["p1"]), float(r["active"])]
        if after:
            x.append(sum(z["act_al"][fi, ui, ro, re_, ti].sum() for z in Z) / max(act, 1))
            y.append(float(r["p1_active"]))
        for wi, n in enumerate(e.windows):
            for mn, k in (("fixed", kf[(wi, ui, ro, re_)]), ("matched", km[(wi, ui, ro, re_, ti)])):
                a = ratio([(w[jx] >= k).sum() for w in src[wi]], [w[jx].size for w in src[wi]], idx)
                if after and mn == "matched":
                    keep[("pw", fi, ui, ro, re_, ti, n)] = a
                x += [a[0], *bca(a[1], a[0], a[2])[:2]]
                y += [float(r[f"power_{mn}_{n}{s}"]) for s in ("", "_lo", "_hi")]
        exp += x
        got += y
    same("D detection.csv: rates, active shares, window power, intervals", exp, got, 1e-9)
    exp, got = [], []
    zq = norm.ppf(1 - e.probe_alpha / 2)
    pcr = {}
    for r in read_csv(run / "probe_check.csv"):
        v, ro, re_, ti = plan_file.PROBES.index(r["probe"]), RO.index(r["readout"]), RE.index(r["read"]), t_grid.index(float(r["t_rel"]))
        num, den = [], []
        for z in Z:
            lim = zq * z["dP_sd"][0, v, ro, re_, ti]
            if r["fault"] == "none":
                hit = np.abs(z["P"][0, v, ro, re_, ti] - z["P"][1, v, ro, re_, ti]) > lim
            else:
                hit = np.array([abs(z["Pf"][F.index(r["fault"]), v, ro, re_, ti, d] - z["P"][1, v, ro, re_, ti, d, z["group"][d]]) > lim
                                for d in range(e.draws)])
            num.append(hit.sum())
            den.append(hit.size)
        a = ratio(num, den, idx)
        pcr[(r["fault"], v, ro, re_, ti)] = np.array(num) / np.array(den)
        exp.append([a[0], *bca(a[1], a[0], a[2])[:2], (np.array(num) / np.array(den)).max()])
        got.append([float(r[k]) for k in ("rate", "rate_lo", "rate_hi", "block_max")])
    same("D probe_check.csv", exp, got, 1e-9)
    # accuracy
    acc = image_sets(e14, len(net.y))[2][:e.n_acc_img]
    y = net.y[acc]
    ib = np.random.default_rng(ss(e.seed_base, 13)).integers(0, len(y), (e.n_boot, len(y)))
    exp, got, far = [], [], []
    for r in read_csv(run / "accuracy.csv"):
        D = [np.load(run / "records" / f"tile_{s}_{e.acc_t.index(float(r['t_rel']))}.npz") for s in e.acc_seeds]
        ok = np.array([d[r["variant"]] == y for d in D], float)
        ref = np.array([d["none"] == y for d in D], float)
        lo = hi = lo_x = hi_x = 0.0
        if r["variant"] != "none":
            # the mean over the seeds in floating point, as in the run: equal bootstrap means can differ in the last digit
            df = np.mean(ref - ok, axis=0)
            lo, hi = bca(df[ib].mean(axis=1), df.mean(), (df.sum() - df) / (len(df) - 1))[:2]
            # the same interval from integer counts, where equal means compare equal
            dn, unit = (ref - ok).sum(axis=0), len(D) * len(y)
            lo_x, hi_x = (v / unit for v in bca(dn[ib].sum(axis=1), dn.sum(), len(dn) * (dn.sum() - dn) / (len(dn) - 1))[:2])
        exp.append([ok.mean(), ok.mean(axis=1).min(), ok.mean(axis=1).max(), np.mean(ref - ok), lo, hi])
        got.append([float(r[k]) for k in ("accuracy", "accuracy_min", "accuracy_max", "loss", "loss_lo", "loss_hi")])
        far += [abs(lo_x - got[-1][4]), abs(hi_x - got[-1][5])]
    same("D accuracy.csv", exp, got, 1e-9)
    line(f"D accuracy.csv: intervals against those from integer counts (largest distance {100 * max(far):.3f} points, 0.1 allowed)",
         len(far), sum(v > 1e-3 for v in far))
    S = [np.load(run / "records" / f"site_{b}.npz") for b in range(max(1, e.n_site_img // e14.batch))]
    ref, pred = np.concatenate([s["ref"] for s in S]), np.concatenate([s["pred"] for s in S], axis=2)
    tp = t_grid.index(e.t_primary) if e.t_primary in t_grid else nT - 1
    show = ("const_t0", "band", "bandw_pm_half", "cusum_pm_half", plan_file.MAIN_RULE)
    exp, got, rows = [], [], read_csv(run / "sites.csv")
    col = [f"{n}_{w}" for n in show for w in e.windows] + [f"probe_{v}" for v in plan_file.PROBES]
    mine = []
    for r in rows:
        bi, si = int(r["block"]), plan_file.SITE_FAULTS.index(r["fault"])
        fi = F.index(r["fault"])
        ls = ((ref == y[:len(ref)]).astype(int) - (pred[bi, si] == y[:len(ref)]).astype(int)).mean()
        x = [ls, (pred[bi, si] != ref).mean(), Z[bi]["act"][fi, 0, 0, tp].sum() / ninf[bi]]
        for n in show:
            for wi, w in enumerate(e.windows):
                x.append((ft[wi][bi][fi, RU.index(n), 0, 0, tp] >= km[(wi, RU.index(n), 0, 0, tp)]).mean())
        x += [pcr[(r["fault"], v, 0, 0, tp)][bi] for v in (0, 1)]
        mine.append(x)
        exp.append(x)
        got.append([float(r[k]) for k in ["loss", "changed", "active"] + col])
    same("D sites.csv: loss, changed predictions, detection at the site", exp, got, 1e-9)
    mine = np.array(mine)
    fs = np.array([r["fault"] for r in rows])
    exp, got = [], []
    for r in read_csv(run / "coverage.csv"):
        sel = {"all": np.ones(len(fs), bool), "data_line_open": fs == "data_line_open", "adc": fs != "data_line_open"}[r["faults"]]
        A, L = mine[sel][:, 3 + col.index(r["rule"])], mine[sel][:, 0]
        h = L > e.harm + 1e-12
        w = np.maximum(L, 0)
        x = [sel.sum(), h.sum(), A.mean()] + ([A[h].mean(), (A[h] >= 0.9).mean()] if h.any() else []) + ([(w * A).sum() / w.sum()] if w.sum() > 0 else [])
        exp += x
        got += [float(r["sites"]), float(r["harmful"]), float(r["all_power_mean"])] + ([float(r["harmful_power_mean"]), float(r["harmful_power_90"])] if h.any() else []) \
            + ([float(r["loss_weighted_power"])] if w.sum() > 0 else [])
    same("D coverage.csv", exp, got, 1e-9)
    # load per image
    size = {}
    net.run(net.images(np.array([0])), net.digital, lambda n, v: size.setdefault(n, 1 if n == "linear" else int(np.prod(net.windows(n, v).shape[2:4]))))
    load = {n: math.ceil(net.matrix(n).shape[0] / 128) * math.ceil(net.matrix(n).shape[1] / 16) * size[n] for n in net.names}
    exp, got = [], []
    for r in read_csv(run / "per_image.csv"):
        ix = (RU.index(r["rule"]), RO.index(r["readout"]), RE.index(r["read"]))
        ti = t_grid.index(float(r["t_rel"]))
        per = {}
        for n in dict.fromkeys(b[0] for b in blocks):
            ws = [ev[0][i][ix + (ti,)] for i, b in enumerate(blocks) if b[0] == n]
            per[n] = (sum(w.sum() for w in ws) / sum(w.size * 100 for w in ws), sum((w >= kf[(0,) + ix]).sum() for w in ws) / sum(w.size for w in ws))
        av = np.mean(list(per.values()), axis=0)
        exp.append([sum(load.values()), sum(load[n] * per.get(n, av)[0] for n in load), sum(load[n] * per.get(n, av)[1] for n in load) / 100])
        got.append([float(r[k]) for k in ("checks_per_image", "false_alarms_per_image", "false_decisions_100_per_image")])
    same("D per_image.csv", exp, got, 1e-9)
    # primary claims
    U = RU.index
    M, L_ = plan_file.MAIN_RULE, "data_line_open"
    pw = lambda f, n: keep[("pw", F.index(f), U(n), 0, 0, tp, e.windows[0])]  # noqa: E731
    fa = lambda n, ti: keep[("fpr", U(n), 0, 0, ti)]  # noqa: E731
    sub = lambda a, b: tuple(x - y for x, y in zip(a, b))  # noqa: E731
    cl = [sub(pw(f, M), pw(f, "band")) for f in (L_, "adc_6_1", "adc_5_1")] + \
        [sub(pw(L_, "cusum_pm"), pw(L_, "cusum_r")), sub(pw(L_, M), pw(L_, "bandw_pm_half")), tuple(x - e.fpr0 for x in fa(M, tp)),
         tuple(x - e.fpr0 for x in fa(M, nT - 1)), sub(fa("comb_pm_dec", tp), fa(M, tp))]
    res = [(a[0],) + bca(a[1], a[0], a[2]) for a in cl]
    ps = np.array([r[3] for r in res])
    adj, run_ = np.zeros(len(ps)), 0.0
    for i, j in enumerate(np.argsort(ps, kind="stable")):
        run_ = max(run_, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run_
    rows = read_csv(run / "primary.csv")
    same("D primary.csv: estimates, intervals, p, Holm", [list(r) + [a] for r, a in zip(res, adj)],
         [[float(r[k]) for k in ("estimate", "lo", "hi", "p", "p_holm")] for r in rows], 1e-9)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--blocks", type=int, nargs="*", default=None)
    ap.add_argument("--no-net", action="store_true", help="skip part C")
    a = ap.parse_args()
    t0 = time.time()
    run = Path(a.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    as_tuple = lambda v: tuple(map(as_tuple, v)) if isinstance(v, list) else v  # noqa: E731
    e = plan_file.E141Config(**{k: as_tuple(v) for k, v in P["e14_1"].items()})
    e14 = E14Config(**{k: as_tuple(v) for k, v in P["e14"].items()})
    t_grid = P["t_grid"]
    j = lambda x: json.loads(json.dumps(x))  # noqa: E731
    line("A plan: rules, statistics, faults, variants equal the plan file", None, int(not (
        P["rules"] == j(plan_file.RULES) and P["faults"] == j(plan_file.FAULTS) and P["stats"] == j(plan_file.STATS)
        and P["tile_variants"] == j(plan_file.TILE_VARIANTS) and P["site_faults"] == j(plan_file.SITE_FAULTS))))
    if not P["smoke"]:
        line("A plan: parameters equal the plan file", None, int(j(dataclasses.asdict(plan_file.E141Config())) != P["e14_1"] or
                                                                 j(dataclasses.asdict(E14Config())) != P["e14"]))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    line("A data/E14 files equal E14's frozen SHA-256", len(INPUT_SHA256), sum(sha(DATA / n) != s for n, s in INPUT_SHA256.items()))
    # this check itself was changed after the run (intervals of accuracy.csv, see the record in the protocol)
    own = Path(__file__).resolve().relative_to(REPO).as_posix()
    inp = {k: v for k, v in cfg["input_sha256"].items() if k != own}
    bad = [k for k, v in inp.items() if not same_version(REPO, k, v)]
    line("A hashed inputs of config.json, without this check, equal the files or a version of them in the history", len(inp), len(bad), note=", ".join(bad))
    net = Net()
    blocks = choose(net, e14)
    need = [f"records/block_{b}.npz" for b in range(len(blocks))] + [f"records/tile_{s}_{t}.npz" for s in e.acc_seeds for t in range(len(e.acc_t))]
    line("A records of every job present", len(need), sum(not (run / n).exists() for n in need))
    cal, evs, acc = image_sets(e14, len(net.y))
    # DAC full scales and the inputs of the blocks to rebuild
    pick = a.blocks if a.blocks is not None else ([0, len(blocks) - 1] if P["smoke"] else [2, 37, 66])
    top = {n: [] for n in net.names}
    for i in range(0, len(cal), 100):
        net.run(net.images(cal[i:i + 100]), net.digital, lambda n, v: top[n].append(np.abs(v).ravel() if n == "conv1" else v.ravel()))
    aq = {n: float(np.quantile(np.concatenate(v), e14.act_quantile, method="higher")) for n, v in top.items()}
    del top
    X = {}
    for k_, idx, pl in ((6, cal, e.cal_runs), (7, evs, e.eval_runs)):
        want = {}
        for b in pick:
            n = blocks[b][0]
            v = net.images(cal[:1])
            box = {}
            net.run(v, net.digital, lambda nn, vv: box.setdefault(nn, net.windows(nn, vv).shape[2:4] if nn != "linear" else None))
            ho, wo = box[n]
            st = np.random.default_rng(ss(e.seed_base, k_, b)).integers(0, len(idx) * ho * wo - pl[1] + 1, (e.draws * pl[0], 1))
            want[b] = ((st + np.arange(pl[1])).ravel(), ho, wo)
            X[(k_, b)] = np.zeros((want[b][0].size, 128), np.uint8)
        for i in range(0, len(idx), 100):
            def look(n, v):
                for b in pick:
                    if blocks[b][0] != n:
                        continue
                    f, ho, wo = want[b]
                    sel = np.nonzero((f // (ho * wo) >= i) & (f // (ho * wo) < i + 100))[0]
                    if sel.size:
                        w = net.windows(n, v)
                        q = f[sel]
                        r0 = blocks[b][1]
                        val = w[q // (ho * wo) - i, :, (q // wo) % ho, q % wo].reshape(sel.size, -1)[:, r0:r0 + 128]
                        X[(k_, b)][sel] = np.round(np.clip(val / aq[n], 0, 1) * 255)
            net.run(net.images(idx[i:i + 100]), net.digital, look)
    # the run's own codes, where its job inputs are still there: compared, then used
    prep = run / "partial" / "prep.npz"
    if prep.exists():
        with np.load(prep) as J:
            for (k_, b), x in X.items():
                ref = J[f"{'Xc' if k_ == 6 else 'Xe'}{b}"].reshape(x.shape)
                d = np.abs(x.astype(int) - ref.astype(int))
                line(f"B block {b}: {'calibration' if k_ == 6 else 'evaluation'} inputs, DAC codes ({int((d > 0).sum())} differ by one step, "
                     "single precision)", d.size, int((d > 1).sum()) + max(0, int((d > 0).sum()) - d.size // 100_000 - 1))
                X[(k_, b)] = ref.copy()
    e9, e11 = E9Config(), E11Config()
    if P["smoke"]:
        e9, e11 = dataclasses.replace(e9, law_rows=40_000), dataclasses.replace(e11, n_ref_mc=20_000, law_rows=40_000)
    laws = build_laws(0, LAW_VARIANTS[0], e9, e11, t_grid)
    for b in pick:
        Z = dict(np.load(run / "records" / f"block_{b}.npz"))
        B = Block(b, blocks[b], net, X[(6, b)].reshape(e.draws, -1, 128), X[(7, b)].reshape(e.draws, -1, 128), e, e14, laws, t_grid)
        same(f"B block {b}: converter steps, probes", np.concatenate([B.q, B.pm, B.p1]), np.concatenate([Z["q"], Z["p_m"], Z["p_1"]]), 1e-9)
        same(f"B block {b}: rho of every statistic, readout and read treatment",
             [B.rho[(sn, ro, trt)] for sn in plan_file.STATS for ro in (0, 1) for trt in (0, 1)],
             [Z["rho"][si, ro, trt] for si in range(len(plan_file.STATS)) for ro in (0, 1) for trt in (0, 1)], 1e-8)
        same(f"B block {b}: spread of the probe differences", B.dsd, Z["dP_sd"], 1e-8)
        for d in ([0] if P["smoke"] else [0, e.draws - 1]):
            B.draw(d, Z, list(range(len(t_grid))) if P["smoke"] else [0, 2, 4, 6])
    if not a.no_net:
        T = Tiles(net, aq, 0, e, e14, cal[:e.n_range_img])
        n_i = 100
        x = net.images(acc[:n_i])
        rec = np.load(run / "records" / "tile_0_0.npz")
        for v in ("none", "data_line_open", "adc_6_1"):
            fl = {}
            if v != "none":
                for li, n in enumerate(net.names):
                    sh = net.matrix(n).shape
                    fl[n] = [(r_, c_, v, k % 2) for k, (r_, c_) in enumerate(tile_sites(*sh, 0, li, e14))]
            p = net.run(x, T.conv(fl)).argmax(axis=1)
            agree(f"C one fault in every tile, seed 0, t0: {v}, first {n_i} images", p, rec[v][:n_i])
        S = np.load(run / "records" / "site_0.npz")
        for b in pick:
            n, r0, c0, cb = blocks[b]
            rf = np.random.default_rng(ss(e.seed_base, 3, b, 0))
            g, _, j1 = int(rf.integers(cb // 16)), rf.integers(128), int(rf.integers(16))
            for f in ("data_line_open", "adc_7_0"):
                p = net.run(x, T.conv({n: [(r0 // 128, c0 + 16 * g + j1, f, b % 2)]})).argmax(axis=1)
                agree(f"C one fault at the site of block {b}: {f}, first {n_i} images", p, S["pred"][b, plan_file.SITE_FAULTS.index(f)])
    tables(run, e, e14, t_grid, net, blocks)
    log = (REPO / "logs" / "E14.1" / f"E14.1_{cfg['runstamp']}.log").read_text(encoding="utf-8")
    pr = read_csv(run / "primary.csv")
    line("D run log: the lines of the primary claims equal primary.csv", len(pr), sum(
        f"{r['id']} {r['claim']}: {float(r['estimate']):+.4f} ({float(r['lo']):+.4f} to {float(r['hi']):+.4f}), p {float(r['p']):.4f}, Holm {float(r['p_holm']):.4f}"
        not in log for r in pr))
    line("D run log: R2 and the site runs report equality", 3, 3 - log.count(": True"))
    LINES.append(f"R3 independent check: {'PASS' if not FAIL else 'FAIL'}")
    print(LINES[-1], f"({time.time() - t0:.0f} s)")
    (run / "independent_check.txt").write_text(f"Independent check of E14.1 run {cfg['runstamp']}\n" + "\n".join(LINES) + "\n", encoding="utf-8")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
