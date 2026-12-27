#!/usr/bin/env python3
"""E18: false reports and detection of the check in a vision transformer on CIFAR-100 that runs on drifting devices.

Run from the project root:

    python experiments/E18/E18_second_network.py              (full run)
    python experiments/E18/E18_second_network.py --smoke      (pipeline check: few tiles, two chips, two ages, other seeds)
    python experiments/E18/E18_second_network.py --resume results/E18/<runstamp>

Network: experiments/E18/training/E18_train_vit.py; its frozen output in data/E18. Protocol: experiments/E18/E18_protocol.md.
Outputs per run: results/E18/<runstamp>/{config.json, network.csv, limits.csv, rates.csv, kept.csv, detection.csv, nine.csv, spread.csv, arrays.csv, transfer.csv,
accuracy.csv, primary.csv, partial/*.npz (with the steps of the output converters and the probe inputs in design.npz), records/*.npz}, logs/E18/E18_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import argparse  # noqa: E402
import csv  # noqa: E402
import ctypes  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import erf  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
from pcm_drift.devices import MODELS  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS, E11Config  # noqa: E402
from E11_false_alarm_control import build_laws  # noqa: E402
from E14_config import E14Config  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_2_config import E142Config  # noqa: E402
import E14_2_faults as e142m  # noqa: E402
from E14_4_costly_faults import base_inputs, pooled, start  # noqa: E402
from E15_config import FAULTS, E15Config  # noqa: E402
from E15_1_config import E151Config  # noqa: E402
import E17_running_network as e17  # noqa: E402
import E17_2_band_width as band  # noqa: E402
import E17_7_tile_median as e177  # noqa: E402
from E18_config import KINDS, LIMITS17, NETWORK, RULES, SHARES, E18Config  # noqa: E402

EXP = "E18"
DATA = ROOT / "data" / "E18"
SHA256 = {"weights_vit_hwa.npz": "e36a39e16cdcb8ea9961d1b9747172ad6706fdec9f2e508ac5d25bc49d665326", "reference_vit_hwa.npz": "8ef085901bc7ff59ea779a340f181e73dcafcc3124b442a952d697cb90a0d48a", "test_set.npz": "dbea45f680f184fa1e8a9d896c10a72e294064385e49db71ba8a60894b62104c"}
NINE = [i for i, f in enumerate(FAULTS) if f.startswith("adc_") or f == "data_line_open"]
DEPTH, WIDTH, HEADS, SIDE, PATCH = 12, 192, 3, 128, 16
CENTRES = ("probe", "zero", "projected")
_D = _LAW = _LIB = None


# ---------------------------------------------------------------------------
# the network
# ---------------------------------------------------------------------------

def enlarge(u8):
    """Pixels scaled to [-1, 1] and enlarged four times: bicubic interpolation with a = -0.75, edges repeated, as in the training."""
    n, k = u8.shape[-1], SIDE // u8.shape[-1]
    pos = (np.arange(SIDE) + 0.5) / k - 0.5
    i0, a, B = np.floor(pos).astype(int), -0.75, np.zeros((SIDE, n))
    for d in range(-1, 3):
        x = np.abs(pos - (i0 + d))
        w = np.where(x <= 1, ((a + 2) * x - (a + 3)) * x * x + 1, ((a * x - 5 * a) * x + 8 * a) * x - 4 * a)
        np.add.at(B, (np.arange(SIDE), np.clip(i0 + d, 0, n - 1)), w)
    B = B.astype(np.float32)
    return np.einsum("ai,ncij,bj->ncab", B, u8.astype(np.float32) / 127.5 - 1.0, B, optimize=True)


def compiled():
    """The functions of E18_layer.c."""
    with tempfile.TemporaryDirectory() as d:
        so = Path(d) / "layer.so"
        subprocess.run(["cc", "-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math", "-ffp-contract=fast", "-shared", "-fPIC", "-o", str(so), str(_HERE.parent / "E18_layer.c"), "-lm"], check=True)
        return ctypes.CDLL(str(so))


def ptr(a):
    assert a.dtype == np.float32 and a.flags.c_contiguous
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def product(v, a, M, q, scale, code=None):
    """Inputs (inferences x rows) through their converter with the full scale a, sums and conversion on every tile of M, addition of the tiles, times scale."""
    out = np.empty((len(v), M.shape[1]), np.float32)
    _LIB.product(ptr(v), ctypes.c_long(len(v)), M.shape[0], ctypes.c_float(a), ptr(M), M.shape[1], ptr(q), ptr(scale), ptr(out), None if code is None else ptr(code))
    return out


_G = np.arange(-512, 514) / 64.0
_TABLE = np.ascontiguousarray(np.stack([_G * 0.5 * (1.0 + erf(_G / math.sqrt(2.0))), (0.5 * (1.0 + erf(_G / math.sqrt(2.0))) + _G * np.exp(-_G * _G / 2.0) / math.sqrt(2.0 * math.pi)) / 64.0], axis=1), np.float32)


def gelu(h):
    h = np.ascontiguousarray(h)
    _LIB.gelu(ptr(h), ctypes.c_long(h.size), ptr(_TABLE))
    return h


def layer_norm(x, W, p):
    x = x - x.mean(axis=-1, keepdims=True)
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-6) * W[p + ".weight"] + W[p + ".bias"]


def run_network(x, W, lay, first=None, keep=None):
    """Class scores of images; lay(name, inputs) gives the product of the inputs (images x tokens x rows) with the matrix `name`, without its bias.
    With first, x is the input of that block; keep takes the inputs of the blocks."""
    f = lambda name, v: lay(name, v) + W[name + ".bias"]  # noqa: E731
    n, g = len(x), SIDE // PATCH
    if first is None:
        x = f("patch_embed.proj", x.reshape(n, 3, g, PATCH, g, PATCH).transpose(0, 2, 4, 1, 3, 5).reshape(n, g * g, -1))
        x = np.concatenate([np.broadcast_to(W["cls_token"], (n, 1, WIDTH)), x], axis=1) + W["pos_embed"]
    t = x.shape[1]
    for i in range(first or 0, DEPTH):
        if keep is not None:
            keep.append(x)
        p = f"blocks.{i}."
        q, k, v = f(p + "attn.qkv", layer_norm(x, W, p + "norm1")).reshape(n, t, 3, HEADS, WIDTH // HEADS).transpose(2, 0, 3, 1, 4)
        s = q @ k.transpose(0, 1, 3, 2) / np.float32(math.sqrt(WIDTH // HEADS))
        s = np.exp(s - s.max(axis=-1, keepdims=True))
        x = x + f(p + "attn.proj", ((s / s.sum(axis=-1, keepdims=True)) @ v).transpose(0, 2, 1, 3).reshape(n, t, WIDTH))
        h = f(p + "mlp.fc1", layer_norm(x, W, p + "norm2"))
        x = x + f(p + "mlp.fc2", gelu(h))
    return f("head", layer_norm(x[:, :1], W, "norm"))[:, 0]


def kind_of(name):
    return name.rsplit(".", 1)[1]


class Design:
    """What is known before the devices are programmed: stored values, ranges of the converters, one probe input per row of tiles."""

    def __init__(self, e, e14, e15):
        self.e, self.e14, self.e15 = e, e14, e15
        w = {k: v.astype(np.float32) for k, v in np.load(DATA / f"weights_{NETWORK}.npz").items()}
        self.W, self.aq = {k: v for k, v in w.items() if not k.endswith(".range")}, {k[:-6]: float(v) for k, v in w.items() if k.endswith(".range")}
        T = np.load(DATA / "test_set.npz")
        self.pixels, self.y = T["x"], T["y"].astype(np.int64)
        names = [k[:-7] for k, v in self.W.items() if k.endswith(".weight") and v.ndim > 1]
        self.M0 = {n: (self.W[n + ".weight"].reshape(WIDTH, -1).T if n == "patch_embed.proj" else self.W[n + ".weight"].T) for n in names}
        self.scale = {n: float(np.abs(m).max()) for n, m in self.M0.items()}
        self.V = {n: np.clip(m.astype(np.float64) / self.scale[n], -1.0, 1.0) for n, m in self.M0.items()}
        self.hw = {n: (SIDE // PATCH) ** 2 + (n.startswith("blocks")) if n != "head" else 1 for n in names}
        self.hw = {n: (h, 1) for n, h in self.hw.items()}                                            # inferences per image
        p, a = np.random.default_rng(np.random.SeedSequence([e.seed_base, 0])).permutation(len(self.y)), 0
        self.images = {}
        for part, n in (("cal", e.n_store), ("dev_store", e.n_store), ("dev_use", e.n_use), ("use_store", e.n_store), ("use", e.n_use)):
            self.images[part], a = p[a:a + n], a + n
        self._ranges()

    def x(self, idx):
        return enlarge(self.pixels[idx])

    def codes(self, name, v):
        """Inputs in units of the range of their converter: 127 levels per sign."""
        return np.rint(np.clip(v / np.float32(self.aq[name]), -1.0, 1.0) * np.float32(127.0)) / np.float32(127.0)

    def plain(self, name, v):
        """Product with the target weights, the inputs through their converters: the network as it was trained."""
        return (self.codes(name, v) * np.float32(self.aq[name])) @ self.M0[name]

    def _ranges(self):
        """Full scale of the output converters of every tile (E15's rule) and one probe input per row of tiles, the mean input."""
        idx, e = self.images["cal"], self.e
        g, peak, mean = 1.0 - self.e14.g_min, {}, {}

        def ranges(name, v):
            u = self.codes(name, v).reshape(-1, v.shape[-1])
            mean[name] = mean.get(name, 0.0) + u.sum(axis=0, dtype=np.float64)
            y = np.stack([np.abs(u[:, a:a + 128] @ (self.V[name][a:a + 128] * g).astype(np.float32)).max(axis=0) for a in range(0, u.shape[1], 128)])
            peak[name] = np.maximum(peak.get(name, 0.0), y)
            return self.plain(name, v)

        for i in range(0, len(idx), e.batch):
            run_network(self.x(idx[i:i + e.batch]), self.W, ranges)
        self.q, self.probe, self.k0 = {}, {}, {}
        for n, V in self.V.items():
            fs = np.stack([np.repeat([r[b:b + 128].max() for b in range(0, len(r), 128)], 128)[:len(r)] for r in peak[n]]) * self.e15.fs_margin
            self.q[n] = (fs / 2 ** (self.e15.adc_bits_data - 1)).astype(np.float32)
            p, k0 = np.zeros(len(V)), 0.0
            for a in range(0, len(V), 128):
                v = mean[n][a:a + 128] / np.abs(mean[n][a:a + 128]).max()
                y = np.abs(v @ (V[a:a + 128] * g))
                p[a:a + 128] = np.rint(127.0 * v * min(1.0, float((self.e15.probe_range * fs[a // 128] / np.maximum(y, 1e-12)).min()))) / 127.0
                k0 += float(np.abs(p[a:a + 128] @ (V[a:a + 128] * g)).sum())
            self.probe[n], self.k0[n] = p, k0

    def tiles(self):
        """Full tiles of the matrices of the blocks: development tiles, and others for the evaluation where a matrix has more."""
        dev, use = [], []
        for li, n in enumerate(k for k in self.M0 if k.startswith("blocks")):
            R, C = self.M0[n].shape
            full = [(n, r * 128, c * 128, 128) for r in range(R // 128) for c in range(C // 128)]
            order = np.random.default_rng(np.random.SeedSequence([self.e.seed_base, 1, li])).permutation(len(full))
            k = self.e.tiles_per_matrix
            dev += [full[i] for i in sorted(order[:k])]
            use += [full[i] for i in sorted(order[k:2 * k] if len(full) >= 2 * k else order[:k])]
        return [[b for b in v if not self.e.only or int(b[0].split(".")[1]) in self.e.only] for v in (dev, use)]


class Chip(e17.Chip):
    """The transformer on programmed devices; with `only`, one of its matrices."""

    def __init__(self, D, dev, seq, only=None):
        self.D, self.dev, self.seq, self.li, self.state, g = D, dev, seq, {n: i for i, n in enumerate(D.V)}, {}, D.e14.g_min
        for n in [only] if only else D.V:
            tp, tn = g + (1.0 - g) * np.maximum(D.V[n], 0.0), g + (1.0 - g) * np.maximum(-D.V[n], 0.0)
            xi = np.random.default_rng(np.random.SeedSequence([*seq, 0, self.li[n]])).standard_normal((4,) + tp.shape)
            self.state[n] = [v.astype(np.float32) for v in (dev.program(tp, xi[0]), dev.program(tn, xi[1]), dev.drift_nu(tp, xi[2]), dev.drift_nu(tn, xi[3]))]

    def noise(self, n, role):
        """Read state number role of a matrix."""
        return np.random.default_rng(np.random.SeedSequence([*self.seq, 1, self.li[n], role])).standard_normal((2,) + self.D.V[n].shape)

    def at(self, t, role):
        self.M = {}
        for n, (gp, gn, nup, nun) in self.state.items():
            ep, en = self.noise(n, role)
            self.M[n] = np.ascontiguousarray(self.dev.read(gp, self.dev.drifted(gp, nup, t), t, ep) - self.dev.read(gn, self.dev.drifted(gn, nun, t), t, en), np.float32)

    def product(self, name, v, gain):
        """Product of the inputs (images x tokens x rows) with a matrix on its tiles, rescaled."""
        D, M = self.D, self.M[name]
        k = np.full(M.shape[1], gain[name] * D.aq[name] * D.scale[name] / (1.0 - D.e14.g_min), np.float32)
        return product(np.ascontiguousarray(v.reshape(-1, v.shape[-1])), D.aq[name], M, D.q[name], k).reshape(v.shape[:-1] + (-1,))


class Tap:
    """Codes of the inputs of the tiles at the positions pos of a set of images (8 bits with sign)."""

    def __init__(self, D, blocks, pos):
        self.D, self.blocks, self.pos, self.i0, self.n, self.by = D, blocks, pos, 0, 0, {}
        self.X = [np.zeros((len(p), 128), np.int8) for p in pos]
        for bi, b in enumerate(blocks):
            self.by.setdefault(b[0], []).append(bi)

    def __call__(self, name, v):
        for bi in self.by.get(name, ()):
            p, r = self.pos[bi], self.blocks[bi][1]
            s = np.nonzero((p[:, 0] >= self.i0) & (p[:, 0] < self.i0 + self.n))[0]
            if s.size:
                self.X[bi][s] = np.rint(127.0 * self.D.codes(name, v[p[s, 0] - self.i0, p[s, 1], r:r + 128])).astype(np.int8)


def run_images(D, idx, blocks, pos, chip=None, gain=None):
    """Inputs of the tiles and predictions; chip None: the target weights."""
    tap, pred = Tap(D, blocks, pos), []

    def lay(name, v):
        tap(name, v)
        return D.plain(name, v) if chip is None else chip.product(name, v, gain)

    for i in range(0, len(idx), D.e.batch):
        tap.i0, tap.n = i, len(idx[i:i + D.e.batch])
        pred.append(run_network(D.x(idx[i:i + D.e.batch]), D.W, lay).argmax(axis=1))
    return tap.X, np.concatenate(pred).astype(np.int16)


class Array(e17.Array):
    """A tile of a chip with its checksum columns: E17's array with the data devices, the read states, the converter step and the probe input of the chip;
    the checksum devices and their read noise are its own. The probe is the mean input."""
    given = None

    def __init__(self, chip, block, e15, e14, e9, seq):
        name, r, c, n = block
        self.chip, self.name, self.at = chip, name, (slice(r, r + 128), slice(c, c + n))
        super().__init__(chip.D.V[name][self.at], np.ones((1, 128)), chip.dev, e15, e14, e9, seq)
        self.q, self.p = float(chip.D.q[name][r // 128, c]), chip.D.probe[name][self.at[0]]
        for k, v in zip(("gp", "gn", "nup", "nun"), chip.state[name]):
            self.arr[k][:, :n] = v[self.at]

    def state(self, role):
        self.given = self.chip.noise(self.name, role)[(slice(None),) + self.at]

    def read(self, t):
        a, dev, n = self.arr, self.dev, self.rng.standard_normal((2,) + self.arr["gp"].shape)
        if self.first is None:
            n[:, :, :self.C] = self.given
        else:                                                                                        # the test inferences, right after the probe
            n = self.corr * self.first + math.sqrt(1.0 - self.corr ** 2) * n
        if self.renewing:
            self.first = n
        return {"Rp": dev.read(a["gp"], dev.drifted(a["gp"], a["nup"], t), t, n[0]), "Rn": dev.read(a["gn"], dev.drifted(a["gn"], a["nun"], t), t, n[1]),
                "Gp": 0.0, "Gn": 0.0, "vp": 0.0, "vn": 0.0}

    def statistics(self, X, c, s, k, g):
        r = c - s
        return np.stack([r - factor(X, self.p, o)[:, None] * k["P"][g][None] for o in range(len(CENTRES))])

    def renew(self, t, _, Xt, white):
        """Residual of the probe and mean squares of the test inferences, which are read in a state of their own."""
        c, s, _ = self.probe(self.p, self.read(t), False)
        k = {"P": c - s}
        c, s, *_ = self.healthy(Xt, self.read(t), False)
        k["all"] = (self.statistics(Xt, c, s, k, slice(None)) ** 2).mean(axis=1)
        return k


def factor(X, p, o):
    """Factor of the residual of the probe p for the inputs X, per centre: sum_i sign(p_i) x_i / sum_i |p_i|, which is E15's factor when no input is
    negative; zero; the projection of the input on the probe."""
    return X @ np.sign(p) / np.abs(p).sum() if o == 0 else X @ p / (p @ p) if o == 2 else np.zeros(len(X))


class Law(band.Law):
    """E17.2's variance law with these factors."""

    def variance(self, X, ti, o):
        mu, va = self.rows[ti]
        a = factor(X, self.p, o)
        Z, a2 = X - a[:, None] * self.p[None], float((a * a).mean())
        return float(((Z @ mu) ** 2).mean() + ((Z * Z) @ va).mean()) + a2 * self.d2[ti] + self.q2 * (1.0 + a2)

    def factors(self, stores):
        """Width over that of t0, centre x age, with the inputs stored at every renewal."""
        v = np.array([[self.variance(X, ti, o) for ti, X in enumerate(stores)] for o in range(len(CENTRES))])
        return np.sqrt(v / v[:, :1])


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def positions(D, blocks, seq, plan, n_img):
    return e17.positions(D, blocks, (D.e.seed_base, *seq), plan, n_img)


def chip_job(kind, c, blocks, e, e15):
    """Inputs of the tiles from chip c at every renewal and in use, and the predictions."""
    D, si = _D, int(kind == "use")
    store, use = D.images["use_store" if si else "dev_store"], D.images["use" if si else "dev_use"]
    ps, pu = positions(D, blocks, (4, si, c), (e15.n_learn + e15.n_test, 1), len(store)), positions(D, blocks, (7, si, c), e15.eval_runs if si else e15.cal_runs, len(use))
    chip, out = Chip(D, MODELS[e.model], (e.seed_base, 9, si, c)), {}
    if si and c == 0:
        out["pred_plain"] = run_images(D, use, [], [])[1]
    for ti, t in enumerate(e.t if si else (1.0,)):
        chip.at(max(t / 2.0, 1.0), 1 + 2 * ti)
        gain = chip.gains("probe")
        out.update({f"store_{ti}_{b}": x for b, x in enumerate(run_images(D, store, blocks, ps, chip, gain)[0])})
        chip.at(t, 2 + 2 * ti)
        X, out[f"pred_{ti}"] = run_images(D, use, blocks, pu, chip, gain)
        out.update({f"use_{ti}_{b}": x for b, x in enumerate(X)})
        out[f"gain_{ti}"] = np.array(list(gain.values()))
    return out


def tile_job(kind, bi, blocks, e, e15, e14, run_dir):
    """Window sums with the width of t0 for both centres: healthy groups, and with every fault the group that holds it; mean squares of the test
    inferences; width of the law over that of t0."""
    D, si, b = _D, int(kind == "use"), blocks[bi]
    ages, chips, w = e.t if si else (1.0,), e.chips if si else e.dev_chips, e15.window
    nw, K, n = math.prod(e15.eval_runs if si else e15.cal_runs) // w, b[3] // e14.m, (len(CENTRES), len(ages), chips)
    H, F = np.zeros(n + (nw, K, 2), np.float32), np.zeros(n + (nw, len(FAULTS), 2), np.float32)
    ms, rho, scale, group, law = np.zeros(n + (K,)), np.ones(n), np.zeros(n[1:] + (2,)), np.zeros(chips, np.int32), None
    codes = np.zeros((4,) + n[1:], np.int64)
    seeds = [dataclasses.replace(c(), seed_base=e.seed_base) for c in (E151Config, E142Config)]
    for c in range(chips):
        P = np.load(run_dir / "partial" / f"{kind}_{c}.npz")
        chip = Chip(D, MODELS[e.model], (e.seed_base, 9, si, c), b[0])
        A = Array(chip, b, e15, e14, E9Config(), np.random.SeedSequence([e.seed_base, 8, si, bi, c, 0]))
        stores = [P[f"store_{ti}_{bi}"] / 127.0 for ti in range(len(ages))]
        if si:
            law = law or Law(D.V[b[0]][A.at], A.p, A.q, _LAW, ages, e.law_draws, e14, e15, E9Config(), (e.seed_base, 5, bi))
            rho[:, :, c] = law.factors(stores)
        fp, s0 = e142m.sites(bi, c, A.R, K, A.m, *seeds), None
        group[c] = g = fp["g"]
        for ti, t in enumerate(ages):
            A.rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 8, si, bi, c, 1 + ti]))
            X = P[f"use_{ti}_{bi}"] / 127.0
            A.state(1 + 2 * ti)
            k = A.renew_timed(max(t / 2.0, 1.0), None, stores[ti][e15.n_learn:], e.corr)
            A.state(2 + 2 * ti)
            chip.at(t, 2 + 2 * ti)
            S, ms[:, ti, c] = A.read(t), k["all"]
            s0 = band.shrunk(ms[:, 0, c]) if s0 is None else s0
            y, s, cd, ck, _ = A.healthy(X, S, False)
            in_net = np.empty((len(X), A.C), np.float32)
            product(np.ascontiguousarray(X, np.float32), 1.0, np.ascontiguousarray(chip.M[b[0]][A.at]), np.ascontiguousarray(D.q[b[0]][b[1] // 128, A.at[1]][None]), np.ones(A.C, np.float32), in_net)
            codes[:, ti, c] = (cd != in_net).sum(), cd.size, (np.abs(ck) >= 511).sum(), ck.size
            u, a = A.statistics(X, y, s, k, slice(None)), factor(X, A.p, 0)
            scale[ti, c] = float((a * a).mean()), float((X * X).sum(axis=1).mean())
            for o in range(len(CENTRES)):
                H[o, ti, c] = e17.three(u[o] / s0[o], w)[..., :2]
            for fi, f in enumerate(FAULTS if si else ()):
                X_, yg, sg = A.group(X, S, f, fp, cd, ck, None)
                u = A.statistics(X_, yg, sg, k, slice(g, g + 1))
                for o in range(len(CENTRES)):
                    F[o, ti, c, :, fi] = e17.three(u[o] / s0[o, g], w)[:, 0, :2]
    return {"healthy": H, "faulty": F, "ms": ms, "rho": rho, "group": group, "scale": scale, "codes": codes} if si else {"healthy": H, "ms": ms}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def worker(arg):
    what, kind, i, blocks, e, e15, e14, run_dir = arg
    out = run_dir / ("partial" if what == "chip" else "records") / f"{kind}_{i}.npz"
    if out.exists():
        return f"{what} {kind}_{i}", 0.0
    t0 = time.perf_counter()
    rec = chip_job(kind, i, blocks, e, e15) if what == "chip" else tile_job(kind, i, blocks, e, e15, e14, run_dir)
    tmp = out.with_name("tmp_" + out.name)
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)
    return f"{what} {kind}_{i}", time.perf_counter() - t0


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def over(L, a, b):
    """Share of the windows with a above the first or b above the second limit, for every row of L."""
    a, b = a.ravel(), b.ravel()
    on = (a > L[:, 0].min()) | (b > L[:, 1].min())
    u, inv = np.unique(L, axis=0, return_inverse=True)
    return (((a[on][:, None] > u[None, :, 0]) | (b[on][:, None] > u[None, :, 1])).sum(axis=0) / a.size)[inv.ravel()]


def inverse(width, ms, rho):
    """Width of t0 over the width in use (ages x chips x groups)."""
    if width == "constant":
        return np.ones(ms.shape)
    return np.stack([e177.inverse(width, m, ms[0], r) for m, r in zip(ms, rho)])


def limits_of(N, kd, kind, Wd, share):
    """Limits of a kind of matrix from the healthy windows of its development tiles at t0: replicates x centres x sums."""
    ids = np.nonzero(kd == kind)[0]
    own, q = np.concatenate([np.full(N[i][0, ..., 0].size, i) for i in ids]), np.empty((len(Wd), len(CENTRES), 2))
    for o, j in np.ndindex(len(CENTRES), 2):
        q[:, o, j] = e17.weighted_quantile(np.concatenate([N[i][o, ..., j].ravel() for i in ids]), own, Wd, 1.0 - share)
    return q


def tables(run_dir, D, dev, use, e, e15, e14):
    N, R = [np.load(run_dir / "records" / f"dev_{i}.npz")["healthy"] for i in range(len(dev))], [dict(np.load(run_dir / "records" / f"use_{i}.npz")) for i in range(len(use))]
    kd, ku, layer = np.array([kind_of(b[0]) for b in dev]), np.array([kind_of(b[0]) for b in use]), [b[0] for b in use]
    kinds = [k for k in KINDS if k in set(ku)]
    Wd, Wu = e17.resamples(kd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(ku, e.n_boot, [e.seed_base, 11, 1])
    tw = np.array([(D.M0[n].shape[0] // 128) * (D.M0[n].shape[1] // 128) / layer.count(n) for n in layer])       # full tiles of the network per evaluated tile
    checks = np.array([sum(math.ceil(D.M0[n].shape[0] / 128) * math.ceil(D.M0[n].shape[1] / e14.m) * D.hw[n][0] for n in D.M0 if n.startswith("blocks") and kind_of(n) == k) for k in kinds], float)
    rest, parts = checks * [k != "proj" for k in kinds], kinds + ["network", "network_without_proj"]             # the projections have the same tile for limits and evaluation
    put = lambda name, v: dict(zip((name, "lo", "hi"), e17.interval(v, e.level)))  # noqa: E731
    lim, rows_l = {}, []
    for k in kinds:
        for name, alpha in SHARES.items():
            q = lim[k, name] = limits_of(N, kd, k, Wd, alpha)
            for o, j in np.ndindex(len(CENTRES), 2):
                rows_l.append({"kind": k, "limits": name, "centre": CENTRES[o], "sum": ("running_sum", "sum_of_squares")[j], **put("limit", q[:, o, j])})
    rates, kept, seen, nine, arrays, V = [], [], [], [], [], {}
    for rule, centre, width in RULES:
        o = CENTRES.index(centre)
        inv = [inverse(width, r["ms"][o], r["rho"][o]) for r in R]
        for ti, t in enumerate(e.t):
            x = [r["healthy"][o, ti].astype(np.float64) * np.stack([q[ti], q[ti] ** 2], axis=-1)[:, None] for r, q in zip(R, inv)]
            y = [r["faulty"][o, ti].astype(np.float64) * np.stack([q[ti][np.arange(e.chips), r["group"]], q[ti][np.arange(e.chips), r["group"]] ** 2], axis=-1)[:, None, None] for r, q in zip(R, inv)]
            for limits in SHARES:
                h = np.stack([over(lim[k, limits][:, o], v[..., 0], v[..., 1]) for v, k in zip(x, ku)], axis=1)
                st = np.stack([(Wu * h)[:, ku == k].sum(axis=1) / Wu[:, ku == k].sum(axis=1) for k in kinds], axis=1)
                V[rule, limits, ti] = np.column_stack([st, st @ (checks / checks.sum()), st @ (rest / rest.sum())])
                key = {"rule": rule, "limits": limits, "t_rel": t}
                rates += [{**key, "part": p, **put("windows_reported", V[rule, limits, ti][:, i])} for i, p in enumerate(parts)]
                one = np.array([[over(lim[k, limits][:1, o], v[c, ..., 0], v[c, ..., 1])[0] for c in range(e.chips)] for v, k in zip(x, ku)])
                g = np.sort(one.ravel())[::-1]
                arrays.append({**key, "arrays": g.size, "without_a_report": float((g == 0).mean()), "above_one_percent": float((g > e.level_kept).mean()), "largest": float(g[0]),
                               "reports_from_top_tenth": float(g[:round(g.size / 10)].sum() / g.sum()) if g.any() else 0.0})
                d = np.stack([np.stack([over(lim[k, limits][:, o], v[..., fi, 0], v[..., fi, 1]) for v, k in zip(y, ku)], axis=1) for fi in range(len(FAULTS))])
                D_ = [(Wu * tw * v).sum(axis=1) / (Wu * tw).sum(axis=1) for v in d]
                seen += [{**key, "fault": f, **put("tiles", v)} for f, v in zip(FAULTS, D_)]
                V["nine", rule, limits, ti] = np.mean([D_[i] for i in NINE], axis=0)
                nine.append({**key, **put("nine", V["nine", rule, limits, ti])})
            # the limits of every kind scaled so that alpha_window of the healthy windows are reported at this age
            fac = np.empty((e.n_boot + 1, len(use)))
            level = lambda v, k: np.maximum(v[..., 0] / lim[k, "full"][0, o, 0], np.sqrt(v[..., 1] / lim[k, "full"][0, o, 1]))  # noqa: E731
            for k in kinds:
                ids = np.nonzero(ku == k)[0]
                z = [level(x[i], k).ravel() for i in ids]
                fac[:, ids] = e17.weighted_quantile(np.concatenate(z), np.concatenate([np.full(v.size, i) for v, i in zip(z, ids)]), Wu, 1.0 - e.alpha_window)[:, None]
            D_ = []
            for fi, f in enumerate(FAULTS):
                m = np.stack([(level(v[..., fi, :], k).ravel()[None] > fac[:, [i]]).mean(axis=1) for i, (v, k) in enumerate(zip(y, ku))], axis=1)
                D_.append((Wu * tw * m).sum(axis=1) / (Wu * tw).sum(axis=1))
                seen.append({"rule": rule, "limits": "matched", "t_rel": t, "fault": f, **put("tiles", D_[-1])})
            V["nine", rule, "matched", ti] = np.mean([D_[i] for i in NINE], axis=0)
            nine.append({"rule": rule, "limits": "matched", "t_rel": t, **put("nine", V["nine", rule, "matched", ti])})
        for limits in SHARES:
            for i, p in enumerate(parts):
                x = np.stack([V[rule, limits, ti][:, i] for ti in range(len(e.t))])
                at = ["kept" if hi <= e.level_kept else "exceeded" if lo > e.level_kept else "open" for _, lo, hi in (e17.interval(v, e.level) for v in x)]
                V["largest", rule, limits, p] = x.max(axis=0)
                kept.append({"rule": rule, "limits": limits, "part": p, **put("largest_rate", x.max(axis=0)), "median_of_replicates": float(np.median(x.max(axis=0)[1:])), "at_t_rel": e.t[int((x[:, 0] > x[:, 0].max() - 1e-9).argmax())],
                             "every_age": "exceeded" if "exceeded" in at else "open" if "open" in at else "kept"})
    # the limits of the ResNet-18 (E17, one pair per stage) on these windows
    old, moved = [r for r in read_csv(ROOT / LIMITS17) if (r["arm"], r["rule"], r["limits"]) == ("timed", "p1_shrunk", "stage")], []
    for r_ in old:
        L = np.array([[float(r_["running_sum"]), float(r_["sum_of_squares"])]])
        for ti, t in enumerate(e.t):
            q = [inverse("law", r["ms"][0], r["rho"][0])[ti] for r in R]
            h = np.stack([over(L, r["healthy"][0, ti][..., 0] * v[:, None], r["healthy"][0, ti][..., 1] * v[:, None] ** 2) for r, v in zip(R, q)], axis=1)
            st = np.stack([(Wu * h)[:, ku == k].sum(axis=1) / Wu[:, ku == k].sum(axis=1) for k in kinds], axis=1)
            moved.append({"rule": "law", "limits_of_stage": r_["stage"], "running_sum": L[0, 0], "sum_of_squares": L[0, 1], "t_rel": t, **put("windows_reported", st @ (checks / checks.sum()))})
    spread = []
    for o, centre in enumerate(CENTRES):
        for ti, t in enumerate(e.t):
            row = {"centre": centre, "t_rel": t}
            for p in kinds + ["network"]:
                sel = np.ones(len(ku), bool) if p == "network" else ku == p
                v = np.array([(np.sqrt(r["ms"][o, ti].mean(axis=-1) / r["ms"][o, 0].mean(axis=-1)) / r["rho"][o, ti]).mean() for r in R])
                q = (v * Wu)[:, sel].sum(axis=1) / Wu[:, sel].sum(axis=1)
                V["spread", centre, ti, p] = q
                row.update({f"measured_over_law_{p}": float(q[0])})
            row["lo"], row["hi"] = e17.interval(V["spread", centre, ti, "network"], e.level)[1:]
            row["measured_over_t0"] = float(np.mean([np.sqrt(r["ms"][o, ti].mean(axis=-1) / r["ms"][o, 0].mean(axis=-1)).mean() for r in R]))
            row["mean_square_of_a"] = float(np.mean([r["scale"][ti, :, 0].mean() for r in R]))
            spread.append(row)
    y, acc = D.y[D.images["use"]], []
    P = [np.load(run_dir / "partial" / f"use_{c}.npz") for c in range(e.chips)]
    rng = np.random.default_rng(np.random.SeedSequence([e.seed_base, 11, 2]))
    ic, ii = rng.integers(0, e.chips, (e.n_boot, e.chips)), rng.integers(0, len(y), (e.n_boot, len(y)))
    for ti, t in [("", "without devices")] + list(enumerate(e.t)):
        ok = (np.stack([P[0]["pred_plain"]] * e.chips if ti == "" else [p[f"pred_{ti}"] for p in P]) == y).astype(float)
        acc.append({"t_rel": t, **put("accuracy", np.r_[ok.mean(), [ok[np.ix_(a, b)].mean() for a, b in zip(ic, ii)]]), "lowest_chip": float(ok.mean(axis=1).min()), "highest_chip": float(ok.mean(axis=1).max())})
    net, tp, last, at = len(kinds), e.t.index(e.t_primary), len(e.t) - 1, f"t/t0 = {e.t_primary:g}"
    claims = [("P1", "healthy windows reported over the network, law, limits full, largest over the ages, minus 0.01", V["largest", "law", "full", "network"] - e.level_kept),
              ("P2", "the same, median, limits quarter", V["largest", "median", "quarter", "network"] - e.level_kept),
              ("P3", f"healthy windows reported over the network, limits full, constant minus law, t/t0 = {e.t[last]:g}", V["constant", "full", last][:, net] - V["law", "full", last][:, net]),
              ("P4", f"nine faults, limits full, law minus constant, {at}", V["nine", "law", "full", tp] - V["nine", "constant", "full", tp]),
              ("P5", f"nine faults at 1 % of the healthy windows of every kind of matrix, law minus constant, {at}", V["nine", "law", "matched", tp] - V["nine", "constant", "matched", tp]),
              ("P6", f"the same, law minus law_zero, {at}", V["nine", "law", "matched", tp] - V["nine", "law_zero", "matched", tp])]
    p, prim = [e17.p_value(v) for _, _, v in claims], []
    for (pid, what, v), p_, ph in zip(claims, p, net14.holm(p)):
        prim.append({"id": pid, "claim": what, **put("estimate", v), "p_at_most": p_, "p_holm": ph})
    for name, rows in (("limits", rows_l), ("rates", rates), ("kept", kept), ("arrays", arrays), ("detection", seen), ("nine", nine), ("spread", spread), ("transfer", moved), ("accuracy", acc), ("primary", prim)):
        net14.write_csv(run_dir / f"{name}.csv", rows)
    return rates, kept, nine, spread, acc, prim


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    global _D, _LAW, _LIB
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E18")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, e15, e14 = E18Config(), E15Config(), E14Config()
    if args.smoke:
        e, e15 = dataclasses.replace(e, seed_base=20261369, t=(1.0, 1e4), n_store=50, n_use=100, chips=2, dev_chips=2, n_boot=200, only=(0, 5, 11)), dataclasses.replace(e15, eval_runs=(2, 1000), cal_runs=(10, 100))
    h0 = net14.file_hashes(base_inputs(("E18/E18_second_network.py", "E18/E18_config.py", "E18/E18_protocol.md", "E18/training/E18_train_vit.py", "E18/independent/e18_check.py", "E17.2/E17_2_band_width.py",
                                        "E17.2/E17_2_config.py", "E17.7/E17_7_tile_median.py", "E17.7/E17_7_config.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py", "E18/E18_layer.c",
                                        "E11/E11_false_alarm_control.py", "E11/E11_config.py", "E9/E9_config.py")) + [ROOT / LIMITS17])
    bad = [n for n, s in SHA256.items() if not (DATA / n).exists() or hashlib.sha256((DATA / n).read_bytes()).hexdigest() != s]
    if (bad or None in h0.values()) and not args.smoke:
        print("E18: inputs missing or changed: " + ", ".join(bad + [k for k, v in h0.items() if v is None]), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e18": dataclasses.asdict(e), "e15": dataclasses.asdict(e15), "e14": dataclasses.asdict(e14), "rules": RULES, "shares": SHARES, "faults": FAULTS, "data": SHA256, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(RULES)} rules, {len(FAULTS)} faults, {len(e.t)} ages, {e.dev_chips} and {e.chips} chips")
    if run_dir is None:
        return 1
    t0 = time.perf_counter()
    for sub in ("partial", "records"):
        (run_dir / sub).mkdir(exist_ok=True)
    _LIB = compiled()
    _D = D = Design(e, e14, e15)
    dev, use = D.tiles()
    ref = np.load(DATA / f"reference_{NETWORK}.npz")
    y = np.concatenate([run_network(D.x(np.arange(i, i + 64)), D.W, D.plain) for i in range(0, len(ref["logits"]), 64)])
    log.info("R0: class scores of the first %d test images against the training script: largest relative difference %.1e, same class %d", len(y),
             float(np.abs(y - ref["logits"]).max() / np.abs(ref["logits"]).max()), int((y.argmax(1) == ref["logits"].argmax(1)).sum()))
    lw = build_laws(0, E11_VARIANTS[0], E9Config(), E11Config(), list(e.t))
    _LAW = {"v": lw["v"], "h": np.stack(lw["h"]), "ve": np.stack(lw["ve"])}
    np.savez(run_dir / "partial" / "design.npz", **{f"{n}.step": D.q[n] for n in D.V}, **{f"{n}.probe": np.rint(127.0 * D.probe[n]).astype(np.int8) for n in D.V})
    net14.write_csv(run_dir / "network.csv", [{"matrix": n, "rows": m.shape[0], "columns": m.shape[1], "inferences_per_image": D.hw[n][0], "full_tiles": (m.shape[0] // 128) * (m.shape[1] // 128),
                                               "largest_weight": D.scale[n], "std_over_largest": float(D.V[n].std()), "input_full_scale": D.aq[n], "gain_reference": D.k0[n],
                                               "development_tiles": sum(b[0] == n for b in dev), "evaluation_tiles": sum(b[0] == n for b in use), "tiles_in_both": len({b for b in dev if b[0] == n} & set(use))} for n, m in D.M0.items()])
    log.info("network and law ready: %d development tiles, %d evaluation tiles, %d in both (%.0f s)", len(dev), len(use), len(set(dev) & set(use)), time.perf_counter() - t0)
    c = (e, e15, e14, run_dir)
    pooled([("chip", "dev", i, dev, *c) for i in range(e.dev_chips)] + [("chip", "use", i, use, *c) for i in range(e.chips)], e, log, t0, worker)
    pooled([("tile", "dev", i, dev, *c) for i in range(len(dev))] + [("tile", "use", i, use, *c) for i in range(len(use))], e, log, t0, worker)
    rates, kept, nine, spread, acc, prim = tables(run_dir, D, dev, use, e, e15, e14)
    n = sum(np.load(run_dir / "records" / f"use_{i}.npz")["codes"].sum(axis=(1, 2)) for i in range(len(use)))
    log.info("codes of the data columns that differ from those in the network: %d of %d; checksum codes at the end of their range: %d of %d", *n)
    again, old = tile_job("use", 0, use, e, e15, e14, run_dir), np.load(run_dir / "records" / "use_0.npz")
    log.info("R2: first tile computed again, every record equal: %s", all(np.array_equal(v, old[k]) for k, v in again.items()))
    for r in acc:
        log.info("accuracy, %s: %.4f (%.4f to %.4f), chips %.4f to %.4f", r["t_rel"], r["accuracy"], r["lo"], r["hi"], r["lowest_chip"], r["highest_chip"])
    for r in kept:
        if r["part"] == "network":
            log.info("%s, limits %s: largest rate %.4f (%.4f to %.4f) at %g t0, 1 %% %s", r["rule"], r["limits"], r["largest_rate"], r["lo"], r["hi"], r["at_t_rel"], r["every_age"])
    for r in nine:
        if r["limits"] in ("full", "matched"):
            log.info("nine faults, %s, limits %s, t/t0 %g: %.4f (%.4f to %.4f)", r["rule"], r["limits"], r["t_rel"], r["nine"], r["lo"], r["hi"])
    for r in prim:
        log.info("%s %s: %+.4f (%+.4f to %+.4f), p at most %.4f, Holm %.4f", *r.values())
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
