#!/usr/bin/env python3
"""E17: the check of E15.1 in the running network: accuracy over the age with the layers rescaled by a probe
read, and false reports and detection when the inputs come from the drifting chip and the limits are set per
stage of the network.

Run from the project root:

    python experiments/E17/E17_running_network.py              (full run)
    python experiments/E17/E17_running_network.py --smoke      (pipeline check, on development tiles and images)
    python experiments/E17/E17_running_network.py --resume results/E17/<runstamp>

Outputs per run: results/E17/<runstamp>/{config.json, accuracy.csv, limits.csv, rates.csv, load.csv,
detection.csv, primary.csv, records/*.npz}, logs/E17/E17_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
import pcm_drift  # noqa: E402
from pcm_drift import io_utils  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402
from E3_1_backtest_scale import LIB_MODULES  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E14_config import E14Config, INPUT_SHA256  # noqa: E402
import E14_workload as net14  # noqa: E402
import E14_1_probe_rules as e141  # noqa: E402
from E14_2_config import E142Config, FAULTS as CLASSES  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E15_config import FAULTS as SHORT, OFFSETS as ALL_OFFSETS, E15Config  # noqa: E402
import E15_rule_design as e15m  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
import E15_1_group_spread as e151  # noqa: E402
from E17_config import ARMS, FAULT_RULES, FLIPS, GAINS, LIMITS, MAIN, MAIN_ARM, RULES, STAGES, E17Config  # noqa: E402

EXP = "E17"
DATA = ROOT / "data" / "E14"
FAULTS = CLASSES + FLIPS
OTHER = tuple(f for f in SHORT) + FLIPS                      # faults of the other arms, for two rules
NAMES = [r[0] for r in RULES]
HARM = tuple(f for f in SHORT if f.startswith("adc_") or f == "data_line_open")      # E15's nine


# ---------------------------------------------------------------------------
# the network on drifting devices
# ---------------------------------------------------------------------------

class Design:
    """What is known before the devices are programmed: weights, input ranges, converter ranges, probes."""

    def __init__(self, e, e14, e15):
        self.e, self.e14, self.e15 = e, e14, e15
        self.W, self.T, self.R = net14.load_inputs("hwa")
        self.specs = net14.layer_specs(self.W)
        self.M0 = {n: net14.as_matrix(self.W[sp[0]]) for n, sp in self.specs.items()}
        cal, ev, _ = net14.splits(e14, len(self.T["y"]))
        perm = np.random.default_rng(np.random.SeedSequence([e14.seed_base, 1])).permutation(len(self.T["y"]))
        a = e.first_image
        self.images = {"dev": (cal[:e.n_store], ev[:e.n_use]), "use": (perm[a:a + e.n_store], perm[a + e.n_store:a + e.n_store + e.n_use])}
        self.cal = cal
        self.aq = net14.dac_scales(self.W, self.M0, self.specs, self.T, self.R, cal, e14)
        self.scale = {n: net14.mapping_scale(m.astype(np.float64)) for n, m in self.M0.items()}
        self.V = {n: np.clip(self.M0[n].astype(np.float64) / self.scale[n], -1.0, 1.0) for n in self.specs}
        self.hw = net14.output_sizes(self.W, self.M0, self.specs, self.T, self.R, cal)
        self._ranges()

    def x(self, idx):
        return net14.images(self.T, self.R, idx)

    def codes(self, name, inp):
        """Inputs of a layer in units of the DAC range, digitized."""
        return net14.quant(inp, self.aq[name], self.e14.dac_bits, name == "conv1") / np.float32(self.aq[name])

    def _ranges(self):
        """Full scale of the converters of every tile (E15's rule) and one probe input per row of tiles."""
        g, top, mean, n = 1.0 - self.e14.g_min, {}, {}, 0
        idx = self.cal[:self.e.n_store]

        def hook(name, inp):
            u = self.codes(name, inp)
            col = u if name == "linear" else net14.im2col(u, *self.specs[name][1:4])[0]
            mean[name] = mean.get(name, 0.0) + np.abs(col).sum(axis=0, dtype=np.float64)
            for a in range(0, col.shape[1], 128):
                y = np.abs(col[:, a:a + 128] @ (self.V[name][a:a + 128] * g).astype(np.float32)).max(axis=0)
                t_ = top.setdefault(name, np.zeros((math.ceil(col.shape[1] / 128), y.size)))
                t_[a // 128] = np.maximum(t_[a // 128], y)

        for i in range(0, len(idx), self.e14.batch):
            net14.forward(self.x(idx[i:i + self.e14.batch]), self.W, self.M0, self.specs, None, 8, hook)
        self.q, self.probe, self.k0 = {}, {}, {}
        for name, sp in self.specs.items():
            fs = np.stack([np.repeat([r[b:b + 128].max() for b in range(0, len(r), 128)], 128)[:len(r)] for r in top[name]]) * self.e15.fs_margin
            self.q[name] = (fs / 2 ** (self.e15.adc_bits_data - 1)).astype(np.float32)
            p, k0 = np.zeros(sp[4]), 0.0
            for a in range(0, sp[4], 128):
                v = mean[name][a:a + 128] / mean[name][a:a + 128].max()
                y = np.abs(v @ (self.V[name][a:a + 128] * g))
                p[a:a + 128] = np.rint(255.0 * v * min(1.0, float((self.e15.probe_range * fs[a // 128] / np.maximum(y, 1e-12)).min()))) / 255.0
                k0 += float(np.abs(p[a:a + 128] @ (self.V[name][a:a + 128] * g)).sum())
            self.probe[name], self.k0[name] = p, k0


class Chip:
    """One programmed network. at() sets the age and the read state of every device."""

    def __init__(self, D, dev, seq):
        self.D, self.dev, self.seq = D, dev, seq
        self.state, self.tot0 = {}, {}
        g = D.e14.g_min
        for li, n in enumerate(D.specs):
            tp, tn = g + (1.0 - g) * np.maximum(D.V[n], 0.0), g + (1.0 - g) * np.maximum(-D.V[n], 0.0)
            xi = np.random.default_rng(np.random.SeedSequence([*seq, 0, li])).standard_normal((4,) + tp.shape)
            self.state[n] = [v.astype(np.float32) for v in (dev.program(tp, xi[0]), dev.program(tn, xi[1]), dev.drift_nu(tp, xi[2]), dev.drift_nu(tn, xi[3]))]

    def at(self, t, role):
        """Read state number role at age t."""
        self.M, self.tot = {}, {}
        for li, (n, (gp, gn, nup, nun)) in enumerate(self.state.items()):
            ep, en = np.random.default_rng(np.random.SeedSequence([*self.seq, 1, li, role])).standard_normal((2,) + gp.shape)
            Rp, Rn = self.dev.read(gp, self.dev.drifted(gp, nup, t), t, ep), self.dev.read(gn, self.dev.drifted(gn, nun, t), t, en)
            self.M[n], self.tot[n] = (Rp - Rn).astype(np.float32), float((Rp + Rn).sum())
            self.tot0.setdefault(n, self.tot[n])

    def gains(self, kind):
        """One factor per layer: from the converted outputs of the probe inputs, against those of the
        targets, or from the summed device current, against that of t0 (E14)."""
        if kind == "current":
            return {n: self.tot0[n] / self.tot[n] for n in self.M}
        out = {}
        for n, M in self.M.items():
            s = 0.0
            for a in range(0, M.shape[0], 128):
                q = self.D.q[n][a // 128]
                s += float(np.abs(np.clip(np.rint((self.D.probe[n][a:a + 128] @ M[a:a + 128]) / q), -128, 127) * q).sum())
            out[n] = self.D.k0[n] / s
        return out

    def layer(self, name, inp, gain):
        D = self.D
        u = D.codes(name, inp)
        col, ho, wo = (u, 1, 1) if name == "linear" else net14.im2col(u, *D.specs[name][1:4])
        M = self.M[name]
        out = np.zeros((col.shape[0], M.shape[1]), np.float32)
        for a in range(0, M.shape[0], 128):
            q = D.q[name][a // 128]
            y = col[:, a:a + 128] @ M[a:a + 128]
            np.divide(y, q, out=y)
            np.rint(y, out=y)
            np.clip(y, -128.0, 127.0, out=y)
            out += y * q
        out *= np.float32(gain[name] * D.aq[name] * D.scale[name] / (1.0 - D.e14.g_min))
        return out + D.W["linear.bias"] if name == "linear" else out.reshape(-1, ho, wo, M.shape[1]).transpose(0, 3, 1, 2)

    def forward(self, x, gain, hook=None):
        W, specs = self.D.W, self.D.specs

        def lay(name, inp):
            if hook is not None:
                hook(name, inp)
            return self.layer(name, inp, gain)

        x = np.maximum(net14.bn(lay("conv1", x), W, "bn1"), 0)
        for li in (1, 2, 3, 4):
            for b in (0, 1):
                p = f"layer{li}.{b}"
                o = np.maximum(net14.bn(lay(p + ".conv1", x), W, p + ".bn1"), 0)
                o = net14.bn(lay(p + ".conv2", o), W, p + ".bn2")
                sc = x if (p + ".shortcut") not in specs else net14.bn(lay(p + ".shortcut", x), W, p + ".shortcut.1")
                x = np.maximum(o + sc, 0)
        return lay("linear", x.mean(axis=(2, 3)))


class Tap:
    """Collects the DAC codes of the inputs of the tiles at the positions pos of a set of images."""

    def __init__(self, D, blocks, pos):
        self.D, self.blocks, self.pos, self.i0, self.n = D, blocks, pos, 0, 0
        self.X = [np.zeros((len(p), 128), np.uint8) for p in pos]
        self.by = {}
        for bi, b in enumerate(blocks):
            self.by.setdefault(b[0], []).append(bi)

    def __call__(self, name, inp):
        for bi in self.by.get(name, ()):
            _, k, s, pad, _, _ = self.D.specs[name]
            xp = np.pad(inp, ((0, 0), (0, 0), (pad, pad), (pad, pad))) if pad else inp
            p = self.pos[bi]
            sel = np.nonzero((p[:, 0] >= self.i0) & (p[:, 0] < self.i0 + self.n))[0]
            if sel.size:
                j = np.arange(self.blocks[bi][1], self.blocks[bi][1] + 128)
                ch, ky, kx = j // (k * k), (j // k) % k, j % k
                v = xp[(p[sel, 0] - self.i0)[:, None], ch[None], (p[sel, 1] * s)[:, None] + ky[None], (p[sel, 2] * s)[:, None] + kx[None]]
                self.X[bi][sel] = np.round(np.clip(v / self.D.aq[name], 0.0, 1.0) * 255.0).astype(np.uint8)


def run_images(D, idx, blocks, pos, net, gain):
    """Tile inputs and predictions over the images idx; net None: the network without devices."""
    tap, pred = Tap(D, blocks, pos), []
    for i in range(0, len(idx), D.e14.batch):
        tap.i0, tap.n = i, len(idx[i:i + D.e14.batch])
        x = D.x(idx[i:i + D.e14.batch])
        y = net14.forward(x, D.W, D.M0, D.specs, None, 8, tap) if net is None else net.forward(x, gain, tap)
        pred.append(y.argmax(axis=1).astype(np.int8))
    return tap.X, np.concatenate(pred)


def positions(D, blocks, seq, plan, n_img):
    return [e141.runs(np.random.SeedSequence([*seq, bi]), 1, plan, n_img, *D.hw[b[0]]) for bi, b in enumerate(blocks)]


def chip_job(kind, ci, D, blocks, e, e15):
    """Inputs of the tiles from chip ci: at every renewal (stored images) and in use; and the predictions."""
    si = 0 if kind == "dev" else 1
    store, use = D.images["dev" if kind == "dev" else "use"]
    plan = e15.cal_runs if kind == "dev" else e15.eval_runs
    ps = positions(D, blocks, (e.seed_base, 4, si, ci), (e15.n_learn + e15.n_test, 1), len(store))
    pu = positions(D, blocks, (e.seed_base, 7, si, ci), plan, len(use))
    chip = Chip(D, MODELS[D.e14.model], (e.seed_base, 9, si, ci))
    out = {}

    def keep(tag, X):
        out.update({f"{tag}_{bi}": x for bi, x in enumerate(X)})

    for tag, idx, pos in (("store", store, ps), ("use", use, pu)):
        X, pred = run_images(D, idx, blocks, pos, None, None)
        keep(f"{tag}_ideal", X)
        if tag == "use":
            out["pred_ideal"] = pred
    chip.at(1.0, 0)                                                           # the current of t0 of E14's gain
    for ti, t in enumerate((1.0,) if kind == "dev" else e.t):
        chip.at(max(t / 2.0, 1.0), 1 + 2 * ti)
        gain = chip.gains("probe")
        X, _ = run_images(D, store, blocks, ps, chip, gain)
        keep(f"store_{ti}", X)
        chip.at(t, 2 + 2 * ti)
        X, pred = run_images(D, use, blocks, pu, chip, gain)
        keep(f"use_{ti}", X)
        out[f"pred_probe_{ti}"], out[f"gain_probe_{ti}"] = pred, np.array(list(gain.values()))
        if kind != "dev" and t > 1.0:
            gain = chip.gains("current")
            _, pred = run_images(D, use, [], [], chip, gain)
            out[f"pred_current_{ti}"], out[f"gain_current_{ti}"] = pred, np.array(list(gain.values()))
    return out


# ---------------------------------------------------------------------------
# arrays with their checker
# ---------------------------------------------------------------------------

class Array(e151.Array):
    """E15.1's array whose test inferences, the second read of a renewal, may share noise with the probe's."""
    corr, first = 0.0, None

    def read(self, t):
        a, dev = self.arr, self.dev
        n = self.rng.standard_normal((2,) + a["gp"].shape)
        if self.first is not None:
            n = self.corr * self.first + math.sqrt(1.0 - self.corr ** 2) * n
        if self.renewing:
            self.first = n
        Gp, Gn = dev.drifted(a["gp"], a["nup"], t), dev.drifted(a["gn"], a["nun"], t)
        return {"Gp": Gp, "Gn": Gn, "Rp": dev.read(a["gp"], Gp, t, n[0]), "Rn": dev.read(a["gn"], Gn, t, n[1]), "vp": 0.0, "vn": 0.0}

    renewing = False

    def renew_timed(self, t, Xl, Xt, corr):
        self.corr, self.first, self.renewing = corr, None, True
        k = self.renew(t, Xl, Xt, False)
        self.first, self.renewing = None, False
        return k

    def group(self, X, S, f, fp, cd, ck, flip):
        """Checksum output and group sum of the group of the fault f, whose healthy codes are cd and ck."""
        g, m = fp["g"], self.m
        cols = np.r_[g * m:(g + 1) * m, self.C + g]
        cg, kg = cd[:, g * m:(g + 1) * m], ck[:, g]
        if f in FLIPS:
            cg, b = cg.copy(), 1 << int(f[-1])
            u = (cg[flip, fp["j1"]] & 255) ^ b
            cg[flip, fp["j1"]] = np.where(u > 127, u - 256, u)
        elif f.startswith("adc_"):
            b, v = map(int, f.split("_")[1:])
            cg = cg.copy()
            cg[:, fp["j1"]] = e141.stuck_code(cg[:, fp["j1"]], b, v)
        elif f.startswith("ckadc_"):
            b, v = map(int, f.split("_")[1:])
            u = kg & 1023
            u = (u | (1 << b)) if v else (u & ~(1 << b))
            kg = np.where(u > 511, u - 1024, u)
        elif f == "data_dead":
            cg = cg.copy()
            cg[:, fp["j1"]] = 0
        else:
            if f in ("word_line_open", "dac_7_1", "dac_7_0"):
                c = np.rint(255.0 * X[:, fp["i1"]]).astype(np.int64)
                new = np.zeros(len(X)) if f == "word_line_open" else (c | 128 if f == "dac_7_1" else c & 127) / 255.0
                X = X.copy()
                X[:, fp["i1"]] = new
            D_ = (S["Rp"] - S["Rn"])[:, cols]
            y = X @ D_
            if f == "word_line_break":
                y[:, m] -= X[:, fp["i1"]] * D_[fp["i1"], m]
            for j in {"data_line_open": (fp["j1"],), "data_line_half": (fp["j1"],), "checksum_line_open": (m,),
                      "two_lines_open": (fp["j1"], fp["j2"]), "line_and_adc_5_1": (fp["j1"],)}.get(f, ()):
                G = S["Rp" if fp["pol"] == 0 else "Rn"][:, cols[j]] * (1.0 if fp["pol"] == 0 else -1.0)
                r = slice(self.R // 2, None) if f == "data_line_half" else slice(None)
                y[:, j] -= X[:, r] @ G[r]
            if f in ("data_pair_open", "checksum_pair_open"):
                y[:, fp["j1"] if f[0] == "d" else m] = 0.0
            if f in ("data_device_stuck", "checksum_device_stuck", "data_group8_stuck"):
                for i, j in (zip(fp["i8"], fp["j8"]) if f == "data_group8_stuck" else [(fp["i1"], fp["j1"] if f[0] == "d" else m)]):
                    y[:, j] += X[:, i] * (float(net14.far(self.arr["gt_p"][i, cols[j]], self.g_min)) - S["Rp"][i, cols[j]])
            if f == "data_short":
                y[:, fp["j1"]] = y[:, fp["near"]] = 0.5 * (y[:, fp["j1"]] + y[:, fp["near"]])
            if f.startswith("offset_"):
                y[:, fp["j1"]] += int(f.split("_")[1]) * self.q
            if f.startswith("gain_"):
                y[:, fp["j1"]] *= 1.0 - int(f.split("_")[1]) / 100.0
            cg = e141.codes(y[:, :m], self.q, self.e.adc_bits_data)
            kg = e141.codes(y[:, m], self.q * self.stp, self.e.adc_bits_ck)
            if f == "line_and_adc_5_1":
                cg[:, fp["j2"]] = e141.stuck_code(cg[:, fp["j2"]], 5, 1)
        return X, (kg * (self.q * self.stp))[:, None], (self.lam * self.q * cg.sum(axis=1))[:, None]


OI = [ALL_OFFSETS.index(o) for _, o, _ in RULES]


def spreads(k, k_first):
    """Spread per rule and group (rules x K)."""
    ms, m0 = k["all"], k_first["all"]
    return np.stack([np.sqrt(np.full(ms.shape[1], m0[oi].mean()) if sp == "const" else 0.5 * (ms[oi].mean() + ms[oi]))
                     for oi, (_, _, sp) in zip(OI, RULES)])


def renewal(A, t, Xl, Xt, corr):
    k = A.renew_timed(t, Xl, Xt, corr)
    k["all"] = A.last.copy()                                                  # mean square of every statistic per group
    return k


def three(u, w):
    """Per window and column: largest magnitude of the running sum, sum of squares, largest |z|."""
    a, b = e15m.window_mr(u, w)
    return np.minimum(np.stack([a, b, np.abs(u).reshape(-1, w, u.shape[1]).max(axis=1)], axis=-1), 6e4)     # the records hold 16-bit floats


def healthy_stats(A, X, S, k, q, w):
    c, s, cd, ck, _ = A.healthy(X, S, False)
    u = A.statistics(X, c, s, k, slice(None))
    return np.stack([three(u[oi] / q[ui], w) for ui, oi in enumerate(OI)]), cd, ck


def dev_job(bi, Wb, e, e15, e14, run_dir):
    """Window statistics of healthy development arrays at t0: arms x rules x chips x windows x K x 3."""
    out = []
    for d in range(e.dev_chips):
        P = np.load(run_dir / "partial" / f"dev_{d}.npz")
        Xp = np.load(run_dir / "partial" / "design.npz")[f"dev{bi}"] / 255.0
        A = Array(Wb, Xp, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([e.seed_base, 1, 0, bi, d]))
        one = []
        for _, src, corr in ARMS:
            A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 2, 0, bi, d, 0]))
            X1, X2 = (P[f"{r}_{'ideal' if src == 'ideal' else 0}_{bi}"] / 255.0 for r in ("store", "use"))
            k = renewal(A, 1.0, X1[:e15.n_learn], X1[e15.n_learn:], corr)
            one.append(healthy_stats(A, X2, A.read(1.0), k, spreads(k, k), e15.window)[0])
        out.append(one)
    return {"cal": np.moveaxis(np.array(out), 0, 2).astype(np.float32)}


def eval_job(bi, Wb, e, e15, e14, run_dir):
    K, w, nw = Wb.shape[1] // e14.m, e15.window, e15.eval_runs[0] * e15.eval_runs[1] // e15.window
    nT, nD, main = len(e.t), e.chips, [a[0] for a in ARMS].index(MAIN_ARM)
    H = np.zeros((len(ARMS), len(RULES), nT, nD, nw, K, 3), np.float16)
    F = np.zeros((len(FAULT_RULES), nT, nD, nw, len(FAULTS), 3), np.float16)
    G = np.zeros((len(ARMS), 2, nT, nD, nw, len(OTHER), 3), np.float16)
    ms = np.zeros((len(ARMS), nT, nD, len(ALL_OFFSETS), K))
    fr, two = [NAMES.index(r) for r in FAULT_RULES], [NAMES.index("none_const"), NAMES.index(MAIN)]
    Xp = np.load(run_dir / "partial" / "design.npz")[f"use{bi}"] / 255.0
    for d in range(nD):
        P = np.load(run_dir / "partial" / f"use_{d}.npz")
        A = Array(Wb, Xp, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([e.seed_base, 1, 1, bi, d]))
        fp = e142m.sites(bi, d, A.R, K, A.m, dataclasses.replace(E151Config(), seed_base=e.seed_base), dataclasses.replace(E142Config(), seed_base=e.seed_base))
        flip = np.arange(nw) * w + np.random.default_rng(np.random.SeedSequence([e.seed_base, 5, bi, d])).integers(0, w, nw)
        for ai, (_, src, corr) in enumerate(ARMS):
            k0 = None
            for ti, t in enumerate(e.t):
                A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 2, 1, bi, d, ti]))
                X1, X2 = (P[f"{r}_{'ideal' if src == 'ideal' else ti}_{bi}"] / 255.0 for r in ("store", "use"))
                k = renewal(A, max(t / 2.0, 1.0), X1[:e15.n_learn], X1[e15.n_learn:], corr)
                k0 = k0 or k
                q, S = spreads(k, k0), A.read(t)
                H[ai, :, ti, d], cd, ck = healthy_stats(A, X2, S, k, q, w)
                ms[ai, ti, d] = k["all"]
                for fi, f in enumerate(FAULTS if ai == main else OTHER):
                    X_, c, s = A.group(X2, S, f, fp, cd, ck, flip)
                    u = A.statistics(X_, c, s, k, slice(fp["g"], fp["g"] + 1))
                    v = {ui: three(u[OI[ui]] / q[ui, fp["g"]], w)[:, 0] for ui in (fr if ai == main else two)}
                    if ai == main:
                        for r, ui in enumerate(fr):
                            F[r, ti, d, :, fi] = v[ui]
                    if f in OTHER:
                        for r, ui in enumerate(two):
                            G[ai, r, ti, d, :, OTHER.index(f)] = v[ui]
    return {"healthy": H, "faulty": F, "arms": G, "ms": ms}


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

_D = None


def worker(arg):
    kind, i, e, e15, e14, run_dir, blocks = arg
    run_dir = Path(run_dir)
    out = run_dir / ("partial" if kind in ("dev", "use") else "records") / f"{kind}_{i}.npz"
    if out.exists():
        return f"{kind}_{i}", 0.0
    t0 = time.perf_counter()
    if kind in ("dev", "use"):
        rec = chip_job(kind, i, _D, blocks[kind], e, e15)
    else:
        b = blocks["dev" if kind == "cal" else "use"][i]
        Wb = _D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]]
        rec = (dev_job if kind == "cal" else eval_job)(i, Wb, e, e15, e14, run_dir)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{kind}_{i}", time.perf_counter() - t0


def unused_blocks(specs, e14, e15, e151c):
    """Up to four tiles per layer that no earlier experiment used, else those of E15.1."""
    seen, used = e151.unused_blocks(specs, e14, e15, e151c.seed_base)
    used = used | {b[:3] for b in seen}
    out = []
    for li, n in enumerate(net14.detection_layers(specs, e14)):
        rows, cols = specs[n][4], specs[n][5]
        cb = min(e14.tile, cols)
        free = [(n, r * e14.tile, c * cb, cb) for r in range(rows // e14.tile) for c in range(cols // cb) if (n, r * e14.tile, c * cb) not in used]
        if not free:
            out += [tuple(b) for b in seen if b[0] == n]
            continue
        rng = np.random.default_rng(np.random.SeedSequence([E17Config().seed_base, 2, li]))
        out += [free[i] for i in sorted(rng.choice(len(free), size=min(e14.blocks_per_layer, len(free)), replace=False))]
    return out, used


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def interval(v, level):
    """Value of the sample (entry 0) and percentile interval over the replicates."""
    lo, hi = np.quantile(v[1:], [(1 - level) / 2, (1 + level) / 2])
    return float(v[0]), float(lo), float(hi)


def p_value(v):
    b = v[1:]
    return float(max(2.0 / len(b), min(1.0, 2.0 * min((b <= 0).mean(), (b >= 0).mean()))))


def resamples(stage, n_boot, seq):
    """Weights of the blocks (1 + replicates x blocks), drawn within every stage; row 0 the sample."""
    rng = np.random.default_rng(np.random.SeedSequence(seq))
    W = np.ones((n_boot + 1, len(stage)), np.int64)
    for st in dict.fromkeys(stage):
        i = np.nonzero(stage == st)[0]
        W[1:, i] = np.stack([np.bincount(r, minlength=len(i)) for r in rng.integers(0, len(i), (n_boot, len(i)))])
    return W


def weighted_quantile(values, owner, W, q):
    """Smallest value whose cumulative weight reaches the share q, for every row of weights."""
    o = np.argsort(values, kind="stable")
    v, w = values[o], owner[o]
    out = np.empty(len(W))
    for r, wr in enumerate(W):
        c = np.cumsum(wr[w])
        out[r] = v[np.searchsorted(c, q * c[-1], side="left")]
    return out


class Tables:
    def __init__(self, run_dir, e, e15, blocks, tiles, checks):
        self.run_dir, self.e = run_dir, e
        self.sd = np.array([b[0].split(".")[0] for b in blocks["dev"]])
        self.su = np.array([b[0].split(".")[0] for b in blocks["use"]])
        self.stages = [s for s in STAGES if s in set(self.su)]
        self.Wd, self.Wu = resamples(self.sd, e.n_boot, [e.seed_base, 11, 0]), resamples(self.su, e.n_boot, [e.seed_base, 11, 1])
        self.cal = [np.load(run_dir / "records" / f"cal_{b}.npz")["cal"] for b in range(len(self.sd))]
        self.rec = [dict(np.load(run_dir / "records" / f"ev_{b}.npz")) for b in range(len(self.su))]
        layer = [b[0] for b in blocks["use"]]
        self.tile_w = np.array([tiles[n] / layer.count(n) for n in layer])    # tiles of the network per evaluated tile
        self.stage_w = np.array([checks[s] for s in self.stages], float)      # group checks per image
        self.stage_w /= self.stage_w.sum()
        self.lim, self.cache = {}, {}

    def limits(self, ai, ui, how):
        """Limits of the three window statistics per block of the evaluation (replicates x blocks x 3)."""
        key = (ai, ui, how)
        if key not in self.lim:
            out = np.empty((self.e.n_boot + 1, len(self.su), 3))
            for st in self.stages if how == "stage" else [None]:
                ids = [i for i in range(len(self.sd)) if st is None or self.sd[i] == st]
                own = np.concatenate([np.full(self.cal[i][ai, ui, ..., 0].size, i) for i in ids])
                for k, a in enumerate((self.e.alpha_pair, self.e.alpha_pair, self.e.alpha_one)):
                    v = np.concatenate([self.cal[i][ai, ui, ..., k].ravel() for i in ids])
                    out[:, (self.su == st) if st else slice(None), k] = weighted_quantile(v, own, self.Wd, 1.0 - a)[:, None]
            self.lim[key] = out
        return self.lim[key]

    def shares(self, stats, L, one=False):
        """Share of the windows of every block above the limits (replicates x blocks); stats: list over the
        blocks of windows x 3."""
        out = np.empty(L.shape[:2])
        for b, s in enumerate(stats):
            s = s.reshape(-1, 3).astype(np.float32)
            u, inv = np.unique(L[:, b].astype(np.float32), axis=0, return_inverse=True)
            hit = np.zeros(len(u))
            for i in range(0, len(u), 128):
                h = (s[:, None, 0] > u[None, i:i + 128, 0]) | (s[:, None, 1] > u[None, i:i + 128, 1])
                hit[i:i + 128] = (h | (s[:, None, 2] > u[None, i:i + 128, 2]) if one else h).mean(axis=0)
            out[:, b] = hit[inv.ravel()]
        return out

    def by_stage(self, share):
        """Mean over the blocks of a stage under the resampled weights (replicates x stages), blocks weighted
        by their windows; every block of a stage has the same number."""
        return np.stack([(share * self.Wu)[:, self.su == s].sum(axis=1) / self.Wu[:, self.su == s].sum(axis=1) for s in self.stages], axis=1)

    def average(self, share, how):
        w = self.Wu * (self.tile_w if how == "tiles" else 1.0)
        return (share * w).sum(axis=1) / w.sum(axis=1)

    def matched(self, ai, ui, ti, L):
        """Factor per stage on the two limits at which alpha_window of the healthy windows is reported."""
        key = (ai, ui, ti)
        if key not in self.cache:
            f = np.empty((self.e.n_boot + 1, len(self.su)))
            for s in self.stages:
                ids = np.nonzero(self.su == s)[0]
                v = [self.level(self.rec[b]["healthy"][ai, ui, ti], L[0, b]).ravel() for b in ids]
                own = np.concatenate([np.full(x.size, b) for x, b in zip(v, ids)])
                f[:, ids] = weighted_quantile(np.concatenate(v), own, self.Wu, 1.0 - self.e.alpha_window)[:, None]
            self.cache[key] = f
        return self.cache[key]

    @staticmethod
    def level(s, L):
        s = s.astype(np.float32)
        return np.maximum(s[..., 0] / np.float32(L[0]), np.sqrt(s[..., 1] / np.float32(L[1])))

    def faults(self, ai, ui, ti, f):
        if ARMS[ai][0] == MAIN_ARM and NAMES[ui] in FAULT_RULES:
            return [r["faulty"][FAULT_RULES.index(NAMES[ui]), ti, :, :, FAULTS.index(f)] for r in self.rec]
        return [r["arms"][ai, ("none_const", MAIN).index(NAMES[ui]), ti, :, :, OTHER.index(f)] for r in self.rec]


def accuracy_rows(run_dir, e, D):
    """Accuracy per chip, gain and age, and means with intervals over chips and images."""
    y = D.T["y"][D.images["use"][1]]
    P = [dict(np.load(run_dir / "partial" / f"use_{c}.npz")) for c in range(e.chips)]
    rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 11, 2]))
    ic, ii = rng.integers(0, e.chips, (e.n_boot, e.chips)), rng.integers(0, len(y), (e.n_boot, len(y)))
    rows, mean, V = [], [], {}
    for g in ("ideal",) + GAINS:
        for ti, t in enumerate(e.t):
            k = "pred_ideal" if g == "ideal" else f"pred_{g}_{ti}" if f"pred_{g}_{ti}" in P[0] else None
            if k is None or (g == "ideal" and ti):
                continue
            ok = np.stack([p[k] == y for p in P]).astype(float)
            rows += [{"gain": g, "t_rel": "" if g == "ideal" else t, "chip": c, "correct": int(ok[c].sum()), "images": len(y)} for c in range(e.chips)]
            V[g, t] = np.r_[ok.mean(), [ok[np.ix_(a, b)].mean() for a, b in zip(ic, ii)]]
            est, lo, hi = interval(V[g, t], e.level)
            mean.append({"gain": g, "t_rel": "" if g == "ideal" else t, "accuracy": est, "lo": lo, "hi": hi, "lowest_chip": float(ok.mean(axis=1).min()),
                         "highest_chip": float(ok.mean(axis=1).max())})
    return rows, mean, V


def tables(run_dir, e, e15, D, blocks, tiles, checks, log):
    T = Tables(run_dir, e, e15, blocks, tiles, checks)
    acc, acc_mean, VA = accuracy_rows(run_dir, e, D)
    windows = sum(checks.values()) / e15.window
    rows_l, rows_r, rows_d, rows_i, held, seen, nine = [], [], [], [], {}, {}, {}
    for ai, ui, how in np.ndindex(len(ARMS), len(RULES), len(LIMITS)):
        L = T.limits(ai, ui, LIMITS[how])
        base = {"arm": ARMS[ai][0], "rule": NAMES[ui], "limits": LIMITS[how]}
        for s in (["all"] if LIMITS[how] == "pool" else T.stages):
            b = 0 if s == "all" else int(np.nonzero(T.su == s)[0][0])
            rows_l.append({**base, "stage": s, "running_sum": float(L[0, b, 0]), "sum_of_squares": float(L[0, b, 1]), "one_inference": float(L[0, b, 2])})
        for ti, t in enumerate(e.t):
            H = [r["healthy"][ai, ui, ti] for r in T.rec]
            for one in (False, True) if (ai, ui) == ([a[0] for a in ARMS].index(MAIN_ARM), NAMES.index(MAIN)) else (False,):
                st = T.by_stage(T.shares(H, L, one))
                net = st @ T.stage_w
                held[ai, ui, how, ti, one] = net
                for part, v in [(s, st[:, i]) for i, s in enumerate(T.stages)] + [("network", net)]:
                    est, lo, hi = interval(v, e.level)
                    rows_r.append({**base, "with_one_inference": one, "t_rel": t, "part": part, "windows_reported": est, "lo": lo, "hi": hi})
                rows_i.append({**base, "with_one_inference": one, "t_rel": t, "windows_per_image": windows, "false_reports_per_image": float(net[0] * windows)})
            if ARMS[ai][0] != MAIN_ARM and NAMES[ui] not in ("none_const", MAIN) or NAMES[ui] not in FAULT_RULES:
                continue
            fac = T.matched(ai, ui, ti, L) if LIMITS[how] == "stage" else None
            for f in FAULTS if ARMS[ai][0] == MAIN_ARM else OTHER:
                X = T.faults(ai, ui, ti, f)
                sh = T.shares(X, L)
                tl, bl, stg = T.average(sh, "tiles"), T.average(sh, "blocks"), T.by_stage(sh)
                seen[ai, ui, how, ti, f] = tl
                est, lo, hi = interval(tl, e.level)
                row = {**base, "t_rel": t, "fault": f, "tiles": est, "tiles_lo": lo, "tiles_hi": hi, "blocks": float(bl[0]),
                       **{s: float(stg[0, i]) for i, s in enumerate(T.stages)}, "matched_tiles": "", "matched_lo": "", "matched_hi": "", "with_one_tiles": ""}
                if fac is not None:
                    m = np.stack([(T.level(x, L[0, b]).ravel()[None] > fac[:, [b]]).mean(axis=1) for b, x in enumerate(X)], axis=1)
                    seen[ai, ui, "matched", ti, f] = T.average(m, "tiles")
                    row["matched_tiles"], row["matched_lo"], row["matched_hi"] = interval(seen[ai, ui, "matched", ti, f], e.level)
                if ARMS[ai][0] == MAIN_ARM and NAMES[ui] == MAIN:
                    row["with_one_tiles"] = float(T.average(T.shares(X, L, True), "tiles")[0])
                rows_d.append(row)
            for h in (how, "matched") if fac is not None else (how,):
                nine[ai, ui, h, ti] = np.mean([seen[ai, ui, h, ti, f] for f in HARM], axis=0)
        log.info("tables: %s, %s, %s", *base.values())
    a, b, m, st, tp = [x[0] for x in ARMS].index(MAIN_ARM), [x[0] for x in ARMS].index("design"), NAMES.index(MAIN), LIMITS.index("stage"), e.t.index(e.t_primary)
    c, at = NAMES.index("none_const"), f"t/t0 = {e.t_primary:g}"
    claims = [
        ("P1", f"accuracy, gain of the probe minus gain of the summed current, {at}", VA["probe", e.t_primary] - VA["current", e.t_primary]),
        ("P2", f"windows of healthy groups reported over the network, {MAIN}, limits per stage, minus 0.01, {at}", held[a, m, st, tp, False] - 0.01),
        ("P3", f"the same, inputs from the chip minus inputs from the network without devices, {at}",
         held[[x[0] for x in ARMS].index("chip"), m, st, tp, False] - held[b, m, st, tp, False]),
        ("P4", f"data line open by tiles, {MAIN}, limits per stage minus one pair, {at}",
         seen[a, m, st, tp, "data_line_open"] - seen[a, m, LIMITS.index("pool"), tp, "data_line_open"]),
        ("P5", f"nine faults by tiles at 1 % of the healthy windows of every stage, {MAIN} minus none_const, {at}", nine[a, m, "matched", tp] - nine[a, c, "matched", tp]),
        ("P6", f"the same, dig_p1_shrunk minus {MAIN}, {at}", nine[a, NAMES.index("dig_p1_shrunk"), "matched", tp] - nine[a, m, "matched", tp])]
    p = [p_value(v) for _, _, v in claims]
    prim = []
    for (pid, what, v), p_, ph in zip(claims, p, net14.holm(p)):
        est, lo, hi = interval(v, e.level)
        prim.append({"id": pid, "claim": what, "estimate": est, "lo": lo, "hi": hi, "p_at_most": p_, "p_holm": ph})
    rows_9 = []
    for (ai, ui, h, ti), v in nine.items():
        est, lo, hi = interval(v, e.level)
        rows_9.append({"arm": ARMS[ai][0], "rule": NAMES[ui], "limits": h if h == "matched" else LIMITS[h], "t_rel": e.t[ti], "nine_tiles": est, "lo": lo, "hi": hi})
    for name, rows in (("accuracy_chips", acc), ("accuracy", acc_mean), ("limits", rows_l), ("rates", rows_r), ("load", rows_i), ("detection", rows_d),
                       ("nine", rows_9), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return acc_mean, rows_r, rows_9, prim


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    global _D
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, e15, e14 = E17Config(), E15Config(), E14Config()
    if args.smoke:                                                            # E14's tiles and images, other seeds
        e = dataclasses.replace(e, seed_base=20261248, t=(1.0, 1e4), chips=2, dev_chips=2, n_store=50, n_use=100, n_boot=200)
        e15 = dataclasses.replace(e15, eval_runs=(2, 1000))
        e14 = dataclasses.replace(e14, blocks_per_layer=1)
    inputs = [ROOT / "experiments" / n for n in (
        "E17/E17_running_network.py", "E17/E17_config.py", "E17/E17_protocol.md", "E17/independent/e17_check.py", "E14.2/E14_2_faults.py",
        "E14.2/E14_2_config.py", "E15.1/E15_1_group_spread.py", "E15.1/E15_1_config.py", "E15/E15_rule_design.py", "E15/E15_config.py",
        "E14.1/E14_1_probe_rules.py", "E14.1/E14_1_config.py", "E14/E14_workload.py", "E14/E14_config.py", "E11/E11_false_alarm_control.py",
        "E10/E10_detection_bound.py", "E9/E9_measured_statistics.py", "E9/E9_config.py", "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")]
    h0 = net14.file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    bad = [n for n, s in INPUT_SHA256.items()
           if not (DATA / n).exists() or hashlib.sha256((DATA / n).read_bytes()).hexdigest() != s]
    if (missing and not args.smoke) or bad:
        print("E17: inputs missing or changed: " + ", ".join(missing + bad), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17": dataclasses.asdict(e), "e15": dataclasses.asdict(e15), "e14": dataclasses.asdict(e14), "arms": ARMS,
                                  "rules": RULES, "faults": FAULTS, "main": [MAIN_ARM, MAIN], "smoke": args.smoke}))
    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        log = io_utils.get_logger(EXP, ROOT / "logs" / EXP / f"{EXP}_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            log.info("%s run %s: resume refused; plan or inputs differ from config.json", EXP, runstamp)
            return 1
        log.info("%s run %s resumed", EXP, runstamp)
    else:
        paths = io_utils.resolve_paths(args.out, exp=EXP, suffix="_smoke" if args.smoke else "")
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger(EXP, paths.logs / f"{EXP}_{runstamp}.log")
        log.info("%s run %s starting (smoke=%s, %d arms, %d rules, %d faults, %d ages, %d chips)", EXP, runstamp, args.smoke, len(ARMS), len(RULES),
                 len(FAULTS), len(e.t), e.chips)
        snap = io_utils.config_snapshot(e, vars(args), {"runstamp": runstamp, "plan": plan,
                                                        "pcm_drift_version": pcm_drift.__version__, "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    _D = D = Design(e, e14, e15)
    use, used = unused_blocks(D.specs, e14, e15, E151Config())
    blocks = {"dev": net14.choose_blocks(D.specs, e14)}
    blocks["use"] = blocks["dev"] if args.smoke else use
    tiles = {n: (sp[4] // 128) * max(1, sp[5] // 128) for n, sp in D.specs.items()}
    checks = dict.fromkeys(STAGES, 0)                                         # group checks per image; conv1 with stage 1, the classifier with stage 4
    for n, sp in D.specs.items():
        s = {"conv1": "layer1", "linear": "layer4"}.get(n, n.split(".")[0])
        ho, wo = D.hw.get(n, (1, 1))
        checks[s] += math.ceil(sp[4] / 128) * math.ceil(sp[5] / e14.m) * ho * wo
    if not (run_dir / "partial" / "design.npz").exists():
        des = {}
        for si, kind in enumerate(("dev", "use")):
            pos = positions(D, blocks[kind], (e.seed_base, 6, si), (e15.n_learn, 1), e.n_store)
            X, _ = run_images(D, D.cal[:e.n_store], blocks[kind], pos, None, None)
            des.update({f"{kind}{bi}": x for bi, x in enumerate(X)})
        np.savez_compressed(run_dir / "partial" / "design.npz", **des)
        io_utils.save_json({"blocks": blocks, "tiles": tiles, "checks": checks, "new_tiles": sum(tuple(b[:3]) not in used for b in blocks["use"])},
                           run_dir / "partial" / "blocks.json")
    log.info("design ready: %d development tiles, %d tiles for the evaluation, %d of them not used before (%.0f s)", len(blocks["dev"]), len(blocks["use"]),
             sum(tuple(b[:3]) not in used for b in blocks["use"]), time.perf_counter() - t0)
    jobs = [("dev", c) for c in range(e.dev_chips)] + [("use", c) for c in range(e.chips)], \
        [("cal", b) for b in range(len(blocks["dev"]))] + [("ev", b) for b in range(len(blocks["use"]))]
    for group in jobs:
        with mp.get_context("fork").Pool(e.workers, maxtasksperchild=1) as pool:
            for i, (tag, sec) in enumerate(pool.imap_unordered(worker, [(k_, j, e, e15, e14, str(run_dir), blocks) for k_, j in group])):
                if (i + 1) % 10 == 0 or i + 1 == len(group):
                    log.info("job %s done (%.0f s); %d of %d, %.0f s since the start", tag, sec, i + 1, len(group), time.perf_counter() - t0)
    acc, rates, nine, prim = tables(run_dir, e, e15, D, blocks, tiles, checks, log)
    b0 = blocks["use"][0]
    again = eval_job(0, D.V[b0[0]][b0[1]:b0[1] + 128, b0[2]:b0[2] + b0[3]], e, e15, e14, run_dir)
    old = np.load(run_dir / "records" / "ev_0.npz")
    log.info("R2: tile 0 computed again, every record equal: %s", all(np.array_equal(v, old[k_]) for k_, v in again.items()))
    for r in acc:
        log.info("accuracy, gain %s, t/t0 %s: %.4f (%.4f to %.4f)", r["gain"], r["t_rel"], r["accuracy"], r["lo"], r["hi"])
    for r in rates:
        if r["arm"] == MAIN_ARM and r["rule"] == MAIN and r["part"] == "network" and not r["with_one_inference"]:
            log.info("%s, limits %s, t/t0 %g: healthy windows reported over the network %.4f (%.4f to %.4f)", MAIN, r["limits"], r["t_rel"],
                     r["windows_reported"], r["lo"], r["hi"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("%s run %s finished (%.0f s)", EXP, runstamp, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
