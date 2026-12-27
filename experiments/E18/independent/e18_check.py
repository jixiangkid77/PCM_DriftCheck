#!/usr/bin/env python3
"""Independent check of an E18 run, written from experiments/E18/E18_protocol.md and the plan; the experiment code is not used.
Device formulas, fault sites and weights of the replicates are those of the check of E17, the moments of the law those of the check of E17.2.

  A  hashed inputs of the run, plan against the protocol, shape of the records, network.csv
     network with target weights and input converters: class scores of the first test images, predictions without devices
     steps of the converters and probe inputs from the calibration images against those that the run stores (design.npz). Rounding can move a
     sum at the edge between two codes, and every later layer passes the step on: what goes through the network is compared at the size of the
     difference between two orders of summation of this check, which is printed beside it
  B  --chips chips of the evaluation and one of the limits rebuilt from the draws, with the stored steps and probes: factors of the matrices,
     predictions, input codes of every tile, every age
  C  every array of every chip from the draws, the stored input codes, steps and probes, from which every record has to follow: mean squares,
     window sums of the three centres, every fault, codes; the law of every tile on every chip
  D  every table from the records, with intervals, claims and verdicts. A window within rounding of its limit can fall to either side

    python experiments/E18/independent/e18_check.py --run results/E18/<runstamp> [--chips 2] [--plant]

--plant changes records and tables in memory, one at a time, and shows that the check finds each change."""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["OPENBLAS_CORETYPE"] = "Haswell"                                  # one code path of the matrix library, as in the earlier checks

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import erf  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.2")]
from e17_check import GMIN, M, adc, draws, drift_exponent, read_state, s_prog, set_bit, site, ss, table  # noqa: E402
from e172_check import pair_moments  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

# ---- the protocol ----
KINDS, SETS, CENTRES, SUMS = ("qkv", "proj", "fc1", "fc2"), ("dev", "use"), ("probe", "zero", "projected"), ("running_sum", "sum_of_squares")
PROBE = CENTRES.index("probe")
GRID = np.linspace(-1, 1, 20001)                                             # stored values at which the moments of the law are integrated
RULES = {"law": (0, "law"), "median": (0, "median"), "measured": (0, "measured"), "law_zero": (1, "law"), "constant": (1, "constant"), "law_projected": (2, "law")}
SHARES = {"full": 0.005, "half": 0.0025, "quarter": 0.00125}
FAULTS = ["data_line_open", "data_pair_open", "data_group8_stuck", "checksum_line_open", "checksum_device_stuck"] + [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)]
NINE = [i for i, f in enumerate(FAULTS) if f == "data_line_open" or f.startswith("adc")]
FULL = {"seed_base": 20261360, "only": [], "t": [1.0, 1e2, 1e4, 1e6], "n_store": 128, "n_use": 500, "dev_chips": 8, "chips": 8, "n_boot": 1000, "t_primary": 1e4}
ALWAYS = {"model": "hermes1", "tiles_per_matrix": 2, "corr": 0.65, "law_draws": 16, "alpha_window": 0.01, "level_kept": 0.01, "level": 0.95}
RUNS = {"cal_runs": [40, 100], "eval_runs": [8, 1000]}
ROWS, K, LEVELS, TOKENS, STORED, TEST = 128, 8, 127, 65, 768, 256
LIMITS17, STAGES17 = REPO / "results" / "E17" / "20261224_2358" / "limits.csv", ("layer1", "layer2", "layer3", "layer4")      # arm timed, rule p1_shrunk

# ---- what may differ ----
EXACT, SINGLE = 1e-9, 1e-6        # 64 and 32 bits
EDGE, EDGE32 = 1e-9, 1e-5         # a sum is at the edge between two codes if it is less than this from it, in steps; sums of 32 bits
LIMIT = 3e-7                      # a window that is no further from its limit can fall to either side
LAW = 1e-4                        # width of the law: two integrations, as in the checks of E17.2 and E16.3
FLOAT_CODES = 1e-4                # share of the codes of an array that may differ from those of the network, which sums in single precision
TWICE = 2.0                       # what passes through the network may be this much further from the run than two orders of summation from each other


class Log:
    """Items of the check. While an error is planted they are only collected."""

    def __init__(self):
        self.file, self.bad, self.quiet = None, [], False

    def say(self, x):
        if not self.quiet:
            print(x, flush=True)
            if self.file:
                print(x, file=self.file, flush=True)

    def line(self, what, n, bad, note=""):
        self.say(f"{what:<112s} {n:>9d} values, {bad} differ {note + ' ' if note else ''}{'PASS' if bad == 0 else 'FAIL'}")
        if bad:
            self.bad.append(what)


LOG = Log()


def equal(what, mine, rec, tol, small=0.0, edge=False):
    """Values against those of the run, relative; a value that is not a number differs."""
    mine, rec = np.asarray(mine, float), np.asarray(rec, float)
    off = ~(np.abs(mine - rec) <= tol * np.abs(mine) + small)
    n = int((off & edge).sum())
    LOG.line(what, off.size, int(off.sum()) - n, f"[{n} from a sum at an edge]" if n else "")


def close(what, run, turned):
    """Departures of this check from the run beside those between its two orders of summation: the largest one, and the root mean square, which shows a
    departure that all values share."""
    a, b = np.abs(run), np.abs(turned)
    rms = [math.sqrt(np.mean(x ** 2)) for x in (a, b)]
    LOG.line(what, a.size, int((~(a <= max(TWICE * b.max(), SINGLE))).sum()) + int(not rms[0] <= max(TWICE * rms[1], SINGLE)),
             f"[root mean square, most: {rms[0]:.1e}, {a.max():.1e} (two orders {rms[1]:.1e}, {b.max():.1e}), {int((a < SINGLE).sum())} equal]")


class Run:
    """Files of the run; a value in `new` stands for the one in the file."""

    def __init__(self, path):
        self.path, self.new, self.files, self.kept = path, {}, {}, {}
        self.cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.plan, self.e = self.cfg["plan"], self.cfg["plan"]["e18"]
        self.T, self.seed, self.smoke = self.e["t"], self.e["seed_base"], self.plan["smoke"]
        self.chips = (self.e["dev_chips"], self.e["chips"])
        self.runs = (self.plan["e15"]["cal_runs"], self.plan["e15"]["eval_runs"])
        self.blocks = self.e["only"] or range(12)

    def ages(self, s):
        return self.T if s else self.T[:1]

    def table(self, name):
        return self.new.get(name) or self.kept.setdefault(name, table(self.path / f"{name}.csv"))

    def record(self, s, b):
        if (s, b) not in self.kept:
            with np.load(self.path / "records" / f"{SETS[s]}_{b}.npz") as z:
                self.kept[s, b] = {k: z[k] for k in z.files}
        return self.new.get((s, b), self.kept[s, b])

    def partial(self, s, c, key):
        if (s, c) not in self.files:
            self.files[s, c] = np.load(self.path / "partial" / f"{SETS[s]}_{c}.npz")
        return self.new[s, c, key] if (s, c, key) in self.new else self.files[s, c][key]

    def design(self):
        """Per matrix: steps of the converters, row of tiles x column, and the probe input."""
        if "design" not in self.kept:
            with np.load(self.path / "partial" / "design.npz") as z:
                self.kept["design"] = {k: z[k] for k in z.files}
        return self.new.get("design", self.kept["design"])

    def inputs(self, s, c, b, i, part):
        return self.partial(s, c, f"{part}_{i}_{b}") / float(LEVELS)


# ---- the network ----
def cubic(d, a=-0.75):
    d = abs(d)
    return (a + 2) * d ** 3 - (a + 3) * d ** 2 + 1 if d <= 1 else a * (d ** 3 - 5 * d ** 2 + 8 * d - 4) if d < 2 else 0.0


class Net:
    """Vision transformer with exchangeable matrix products."""

    def __init__(self, R):
        D = REPO / "data" / "E18"
        self.R, self.w = R, dict(np.load(D / "weights_vit_hwa.npz"))
        T = np.load(D / "test_set.npz")
        self.x, self.y, self.ref = T["x"], T["y"].astype(int), np.load(D / "reference_vit_hwa.npz")["logits"]
        self.names = [k[:-7] for k in self.w if k.endswith(".weight") and self.w[k].ndim > 1]
        self.W = {n: self.w[n + ".weight"].reshape(len(self.w[n + ".weight"]), -1).T for n in self.names}
        self.a, self.big = {n: float(self.w[n + ".range"]) for n in self.names}, {n: float(np.abs(v).max()) for n, v in self.W.items()}
        self.V = {n: np.clip(v.astype(float) / self.big[n], -1, 1) for n, v in self.W.items()}
        self.up = np.zeros((128, 32))
        for o in range(128):
            at = (o + 0.5) / 4 - 0.5
            for j in range(math.floor(at) - 1, math.floor(at) + 3):
                self.up[o, min(max(j, 0), 31)] += cubic(at - j)
        e, order = R.e, ss(R.seed, 0).permutation(len(self.y))
        cut = np.cumsum([e["n_store"], e["n_store"], e["n_use"], e["n_store"], e["n_use"]])
        self.cal, *self.images = np.split(order[:cut[-1]], cut[:-1])                                   # calibration; stored and in use, limits; the same, evaluation
        # tiles of the two sets: matrix, first row, first column
        self.tiles, self.count = ([], []), {}
        for m, n in enumerate(self.names[1:-1]):                                                      # the matrices of the blocks, counted among themselves
            r, c = self.V[n].shape
            at = [(i, j) for i in range(0, r - ROWS + 1, ROWS) for j in range(0, c - ROWS + 1, ROWS)]
            self.count[n] = len(at)
            if int(n.split(".")[1]) in R.blocks:
                p = ss(R.seed, 1, m).permutation(len(at))
                for s in (0, 1):
                    self.tiles[s].extend((n, *at[i]) for i in sorted(p[2 * s:2 * s + 2] if len(at) > 1 else p))
        self.last = None, None

    def run(self, idx, product):
        """Class scores of the images; product(matrix, inputs) gives the outputs without the bias."""
        out = []
        for i in range(0, len(idx), 50):
            x = np.einsum("oi,ncij,pj->ncop", self.up, self.x[idx[i:i + 50]] / 127.5 - 1.0, self.up, optimize=True).astype(np.float32)
            out.append(self.forward(x, product))
        return np.concatenate(out)

    def norm(self, x, n):
        x = x - x.mean(axis=-1, keepdims=True)
        return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + np.float32(1e-6)) * self.w[n + ".weight"] + self.w[n + ".bias"]

    def forward(self, x, product):
        n, w = len(x), self.w

        def lay(name, u):
            return product(name, u.reshape(-1, u.shape[-1])).reshape(*u.shape[:-1], -1) + w[name + ".bias"]
        x = lay("patch_embed.proj", x.reshape(n, 3, 8, 16, 8, 16).transpose(0, 2, 4, 1, 3, 5).reshape(n, 64, 768))
        x = np.concatenate([np.broadcast_to(w["cls_token"], (n, 1, 192)), x], axis=1) + w["pos_embed"]
        for b in range(12):
            p = f"blocks.{b}."
            q, k, v = lay(p + "attn.qkv", self.norm(x, p + "norm1")).reshape(n, TOKENS, 3, 3, 64).transpose(2, 0, 3, 1, 4)
            s = q @ k.swapaxes(-1, -2) / np.float32(8)
            s = np.exp(s - s.max(axis=-1, keepdims=True))
            x = x + lay(p + "attn.proj", (s / s.sum(axis=-1, keepdims=True) @ v).transpose(0, 2, 1, 3).reshape(n, TOKENS, 192))
            h = lay(p + "mlp.fc1", self.norm(x, p + "norm2"))
            x = x + lay(p + "mlp.fc2", h * (np.float32(0.5) * (1 + erf(h * np.float32(math.sqrt(0.5))))))
        return lay("head", self.norm(x[:, :1], "norm"))[:, 0]

    def codes(self, n, u):
        return np.rint(np.clip(u / np.float32(self.a[n]), -1, 1) * np.float32(LEVELS))

    def sums(self, u, G, turned):
        """Sums of every row of tiles; turned: rows in the opposite order."""
        for r, g in zip(range(0, u.shape[1], ROWS), G):
            v = u[:, r:r + ROWS]
            yield (np.ascontiguousarray(v[:, ::-1]) if turned else v) @ g

    def parts(self, A, turned, f=1.0):
        A = (A * f).astype(np.float32)
        return [np.ascontiguousarray(A[r:r + ROWS][::-1]) if turned else A[r:r + ROWS] for r in range(0, len(A), ROWS)]

    def target(self, turned=False, seen=None):
        G = {n: self.parts(v, turned, self.a[n] / LEVELS) for n, v in self.W.items()}

        def f(n, u):
            c = self.codes(n, u)
            if seen:
                seen(n, c)
            return sum(self.sums(c, G[n], turned))
        return f

    def calibrate(self, turned):
        """Per matrix: steps of the converters and probe input from the calibration images."""
        top, total, out = {}, {}, {}
        G = {n: self.parts(v, turned, (1 - GMIN) / LEVELS) for n, v in self.V.items()}

        def seen(n, c):
            total[n] = total.get(n, 0.0) + c.sum(axis=0, dtype=float)
            top[n] = np.maximum(top.get(n, 0.0), [np.abs(y).max(axis=0) for y in self.sums(c, G[n], turned)])
        self.run(self.cal, self.target(turned, seen))
        for n, y in top.items():
            q = np.array([[r[c // ROWS * ROWS:(c // ROWS + 1) * ROWS].max() for c in range(len(r))] for r in y]) * 1.1 / 128
            probe = []
            for i, r in enumerate(range(0, len(self.V[n]), ROWS)):
                A, v = self.V[n][r:r + ROWS] * (1 - GMIN), total[n][r:r + ROWS] / np.abs(total[n][r:r + ROWS]).max()
                probe.append(np.rint(LEVELS * v * min(1.0, float((0.9 * 128 * q[i] / np.maximum(np.abs(v @ A), 1e-12)).min()))))
            out[n] = {"q": q.astype(np.float32), "p": np.concatenate(probe) / LEVELS}
        return out

    def reference(self, n, p):
        """Summed magnitude of the outputs that the target weights give for the probe."""
        return sum(float(np.abs(p[r:r + ROWS] @ self.V[n][r:r + ROWS]).sum()) for r in range(0, len(p), ROWS)) * (1 - GMIN)

    # ---- a chip ----
    def devices(self, s, c, n):
        """Programmed conductances and drift exponents of a matrix on a chip."""
        if self.last[0] != (s, c, n):
            v = self.V[n]
            tp, tn = GMIN + (1 - GMIN) * np.maximum(v, 0), GMIN + (1 - GMIN) * np.maximum(-v, 0)
            z = ss(self.R.seed, 9, s, c, 0, self.names.index(n)).standard_normal((4,) + v.shape)
            self.last = (s, c, n), [x.astype(np.float32).astype(float) for x in
                                    (np.maximum(tp + s_prog(tp) * z[0], 0), np.maximum(tn + s_prog(tn) * z[1], 0), drift_exponent(tp, z[2]), drift_exponent(tn, z[3]))]
        return self.last[1]

    def noise(self, s, c, n, role):
        return ss(self.R.seed, 9, s, c, 1, self.names.index(n), role).standard_normal((2,) + self.V[n].shape)

    def chip(self, s, c, D):
        """Every age: factors of the matrices and the share by which sums at an edge can move them; for two orders of summation the predictions and the input codes of
        every tile. D: steps and probes."""
        R, e, G = self.R, self.R.e, {}
        for n in self.names:
            d = self.devices(s, c, n)
            for i, t in enumerate(R.ages(s)):
                for j, a in enumerate((max(t / 2, 1.0), t)):
                    z = self.noise(s, c, n, 1 + j + 2 * i)
                    G[i, j, n] = (read_state(d[0], d[2], a, z[0]) - read_state(d[1], d[3], a, z[1])).astype(np.float32)
        plans = (("store", 4, e["n_store"], STORED, 1), ("use", 7, e["n_use"], *R.runs[s]))
        pos = {part: [(ss(R.seed, k, s, c, b).integers(0, images * TOKENS - length + 1, (runs, 1)) + np.arange(length)).ravel() for b in range(len(self.tiles[s]))]
               for part, k, images, runs, length in plans}
        for i in range(len(R.ages(s))):
            gain, edge = {}, []
            for n in self.names:
                q, y = D[n]["q"].astype(float), np.array([D[n]["p"][r:r + ROWS] @ G[i, 0, n][r:r + ROWS] for r in range(0, len(self.V[n]), ROWS)])
                gain[n] = self.reference(n, D[n]["p"]) / float(np.abs(adc(y, q, 8) * q).sum())
                edge.append(at_edge(y, q, EDGE32).sum() * q.max() / float(np.abs(adc(y, q, 8) * q).sum()))
            out = {"gain": np.array([gain[n] for n in self.names]), "edge": np.array(edge), "pred": [], "codes": []}
            for turned in (False, True):
                got = {}
                for j, (part, *_) in enumerate(plans):
                    g, done = {n: self.parts(G[i, j, n], turned, 1 / LEVELS) for n in self.names}, dict.fromkeys(self.names, 0)
                    got.update({(part, b): np.zeros((len(p), ROWS), np.int8) for b, p in enumerate(pos[part])})

                    def f(n, u):
                        k, lo = self.codes(n, u), done[n]
                        done[n] = lo + len(k)
                        for b, (m, r, _) in enumerate(self.tiles[s]):
                            if m == n:
                                on = np.nonzero((pos[part][b] >= lo) & (pos[part][b] < lo + len(k)))[0]
                                got[part, b][on] = k[pos[part][b][on] - lo, r:r + ROWS]
                        y = 0.0
                        for x, q in zip(self.sums(k, g[n], turned), D[n]["q"]):
                            x /= q
                            y = y + np.clip(np.rint(x, out=x), -128, 127, out=x) * q
                        return y * np.float32(gain[n] * self.a[n] * self.big[n] / (1 - GMIN))
                    scores = self.run(self.images[2 * s + j], f)
                out["pred"].append(scores.argmax(axis=1))
                out["codes"].append(got)
            yield out


# ---- a tile ----
def three(z):
    """Per window: largest magnitude of the running sum, sum of squares, both over 100."""
    z = z.reshape(-1, 100, z.shape[1])
    return np.stack([np.abs(np.cumsum(z, axis=1)).max(axis=1), (z * z).sum(axis=1)], axis=-1) / 100


def own(ms):
    return np.sqrt((ms + ms.mean(axis=-1, keepdims=True)) / 2)


def at_edge(y, q, near=EDGE):
    x = y / q
    return np.abs(x - np.floor(x) - 0.5) < near


class Tile:
    """A tile of a chip with its checksum columns."""

    def __init__(self, net, s, b, c):
        R, (self.n, r, k) = net.R, net.tiles[s][b]
        self.net, self.R, self.key, self.at = net, R, (s, b, c), (slice(r, r + ROWS), slice(k, k + ROWS))
        v = net.V[self.n][self.at]
        self.V = np.concatenate([v, np.clip(v.reshape(ROWS, K, M).sum(axis=2) / M, -1, 1)], axis=1)
        tp, tn = GMIN + (1 - GMIN) * np.maximum(self.V, 0), GMIN + (1 - GMIN) * np.maximum(-self.V, 0)
        z = np.random.default_rng(np.random.SeedSequence([R.seed, 8, s, b, c, 0]).spawn(3)[0]).standard_normal((4,) + self.V.shape)
        self.tp, self.d = tp, [np.maximum(tp + s_prog(tp) * z[0], 0), np.maximum(tn + s_prog(tn) * z[1], 0), drift_exponent(tp, z[2]), drift_exponent(tn, z[3])]
        for x, y in zip(self.d, net.devices(s, c, self.n)):
            x[:, :ROWS] = y[self.at]

    def states(self, i, corr):
        """Read states of the probe, of the test inferences and in use. Every draw covers the whole array; the data columns of the probe and in use are the chip's."""
        s, b, c = self.key
        t, rng = self.R.T[i], ss(self.R.seed, 8, s, b, c, 1 + i)
        z = [rng.standard_normal((2,) + self.V.shape) for _ in range(3)]
        for j, x in ((1, z[0]), (2, z[2])):
            x[:, :, :ROWS] = self.net.noise(s, c, self.n, j + 2 * i)[(slice(None), *self.at)]
        z[1] = corr * z[0] + math.sqrt(1 - corr ** 2) * z[1]
        return [read_state(self.d[0], self.d[2], a, x[0]) - read_state(self.d[1], self.d[3], a, x[1]) for a, x in zip((max(t / 2, 1.0),) * 2 + (t,), z)], z[2]

    def whole(self, y, q):
        """Residuals in sixteenths of a step, codes, and where a sum lies at an edge."""
        cd, ck = adc(y[:, :ROWS], q, 8), adc(y[:, ROWS:], q / 4, 10)
        e = at_edge(y[:, :ROWS], q).reshape(-1, K, M).any(axis=2) | at_edge(y[:, ROWS:], q / 4)
        return 4 * ck - cd.reshape(-1, K, M).sum(axis=2), cd, ck, e

    def fault(self, X, t, z, f, at, cd, ck, q):
        """Residual of the group with the fault f, and where a changed sum lies at an edge."""
        cols = np.r_[at["g"] * M:(at["g"] + 1) * M, ROWS + at["g"]]
        cg, kg = cd[:, cols[:M]].copy(), ck[:, at["g"]]
        if f.startswith("adc"):
            cg[:, at["j1"]] = set_bit(cg[:, at["j1"]], int(f[4]), int(f[6]))
            return 4 * kg - cg.sum(axis=1), np.zeros(len(X), bool)
        i, j = slice(None), np.array([M if f.startswith("checksum") else at["j1"]])
        if f.endswith("stuck"):
            i, j = (at["i8"], at["j8"]) if f == "data_group8_stuck" else (at["i1"], j)
        on = np.unique(j)                                                                             # columns that change
        P, N = [read_state(self.d[k][:, cols[on]], self.d[2 + k][:, cols[on]], t, z[k][:, cols[on]]) for k in (0, 1)]
        if f.endswith("open"):
            for x in (P, N) if f == "data_pair_open" else ((P, N)[at["pol"]],):
                x[:] = 0
        else:
            x = self.tp[i, cols[j]]
            P[i, np.searchsorted(on, j)] = np.where(x - GMIN < 1 - x, 1.0, GMIN)                      # the end of the range that is further away
        x = X @ (P - N)
        if on[0] == M:
            return 4 * adc(x[:, 0], q / 4, 10) - cg.sum(axis=1), at_edge(x[:, 0], q / 4)
        cg[:, on] = adc(x, q, 8)
        return 4 * kg - cg.sum(axis=1), at_edge(x, q).any(axis=1)

    def rebuild(self, q, p, corr=None, signs=True):
        """Every record of the tile on this chip from the draws, the input codes, the step q and the probe p. corr, signs: other definitions, to plant an error."""
        (s, b, c), R = self.key, self.R
        T, at = R.ages(s), site(R.seed, b, c, ROWS, K)
        out = {k: [] for k in ("ms", "healthy", "faulty", "scale", "codes", "e_ms", "e_healthy", "e_faulty")}
        u = np.array([(np.sign(p) if signs else np.ones(ROWS)) / np.abs(p).sum(), np.zeros(ROWS), p / (p @ p)]).T          # a = x.u of the three centres
        for i, t in enumerate(T):
            (S1, S2, S3), z = self.states(i, R.e["corr"] if corr is None else corr)
            x, X = R.inputs(s, c, b, i, "store")[-TEST:], R.inputs(s, c, b, i, "use")
            P, *_, e1 = self.whole(p[None] @ S1, q)                                                   # residual of the probe
            n, *_, e = self.whole(x @ S2, q)
            out["ms"].append([((n - a[:, None] * P) ** 2).mean(axis=0) * (q / 16) ** 2 for a in (x @ u).T])
            out["e_ms"].append(bool(e.any() or e1.any()) or (i > 0 and out["e_ms"][0]))
            w, A = own(np.array(out["ms"][0])) * 16 / q, (X @ u).T
            y = X @ S3
            n, cd, ck, e = self.whole(y, q)
            out["healthy"].append([three((n - a[:, None] * P) / v) for a, v in zip(A, w)])
            out["e_healthy"].append(e.reshape(-1, 100, K).any(axis=1) | out["e_ms"][i] | out["e_ms"][0])
            out["scale"].append([np.mean(A[PROBE] ** 2), (X * X).sum(axis=1).mean()])
            out["codes"].append([cd.size, int(((ck == -512) | (ck == 511)).sum()), ck.size])
            if s:
                n, e = [np.stack(v, axis=1) for v in zip(*[self.fault(X, t, z, f, at, cd, ck, q) for f in FAULTS])]
                out["faulty"].append([three((n - a[:, None] * P[0, at["g"]]) / v[at["g"]]) for a, v in zip(A, w)])
                out["e_faulty"].append(e.reshape(-1, 100, len(FAULTS)).any(axis=1) | out["e_healthy"][-1][:, at["g"], None])
        return {k: np.array(v) for k, v in out.items()}


@lru_cache(maxsize=None)
def moments(t):
    """Mean and variance of the difference of two devices at the age t, for the stored values of GRID."""
    return pair_moments(GRID, t)


def law(net, b, chips, q, p):
    """Factor of the law of an evaluation tile: centre x age x chip."""
    R, (n, r, k) = net.R, net.tiles[1][b]
    v = net.V[n][r:r + ROWS, k:k + ROWS]
    V = np.concatenate([v, np.clip(v.reshape(ROWS, K, M).sum(axis=2) / M, -1, 1)], axis=1)
    move, out = np.zeros((len(R.T), R.e["law_draws"])), np.empty((len(CENTRES), len(R.T), len(chips)))
    tp, tn = GMIN + (1 - GMIN) * np.maximum(V, 0), GMIN + (1 - GMIN) * np.maximum(-V, 0)
    group = lambda y: y[..., ROWS:] - y[..., :ROWS].reshape(*y.shape[:-1], K, M).mean(axis=-1)  # noqa: E731
    for j in range(R.e["law_draws"]):
        r1, r2 = [np.random.default_rng(x) for x in np.random.SeedSequence([R.seed, 5, b, j]).spawn(2)]
        z = r1.standard_normal((4,) + V.shape)
        d = [(np.maximum(tp + s_prog(tp) * z[0], 0), drift_exponent(tp, z[2])), (np.maximum(tn + s_prog(tn) * z[1], 0), drift_exponent(tn, z[3]))]

        def residual(t):
            e = r2.standard_normal((2,) + V.shape)
            return group(p @ (read_state(*d[0], t, e[0]) - read_state(*d[1], t, e[1])))
        for i, t in enumerate(R.T):
            move[i, j] = np.mean((residual(t) - residual(max(t / 2, 1.0))) ** 2)
    for i, t in enumerate(R.T):
        m, x = [np.interp(V, GRID, y) for y in moments(t)]
        mu, va = group(m), x[:, ROWS:] + x[:, :ROWS].reshape(ROWS, K, M).sum(axis=2) / M ** 2
        for j, c in enumerate(chips):
            X = R.inputs(1, c, b, i, "store")
            for o, a in enumerate((X @ np.sign(p) / np.abs(p).sum(), np.zeros(len(X)), X @ p / (p @ p))):
                Z, a2 = X - np.outer(a, p), np.mean(a * a)
                G = Z.T @ Z / len(Z)
                out[o, i, j] = np.mean(((G @ mu) * mu).sum(axis=0) + np.diag(G) @ va) + a2 * move[i].mean() + (1 + a2) * q ** 2 / 96
    return np.sqrt(out / out[:, :1])


# ---- parts of the check ----
def check_plan(R, net):
    e, cfg = R.e, R.cfg
    if not R.smoke:
        LOG.line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
                 sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
        LOG.line("A hashes of the frozen network and the test images", len(R.plan["data"]),
                 sum(hashlib.sha256((REPO / "data" / "E18" / k).read_bytes()).hexdigest() != v for k, v in R.plan["data"].items()))
        LOG.line("A plan: seed, ages, images, chips, replicates, runs", len(FULL) + len(RUNS), sum(e[k] != v for k, v in FULL.items()) + sum(R.plan["e15"][k] != v for k, v in RUNS.items()))
    x = [[list(r) for r in R.plan["rules"]] == [[k, CENTRES[o], w] for k, (o, w) in RULES.items()], R.plan["shares"] == SHARES, R.plan["faults"] == FAULTS]
    LOG.line("A plan: device model, tiles, correlation, modelled arrays, levels; rules, shares, faults", len(ALWAYS) + 3, sum(e[k] != v for k, v in ALWAYS.items()) + x.count(False))
    bad = 0
    for s in (0, 1):
        shape = (len(CENTRES), len(R.ages(s)), R.chips[s])
        want = {"healthy": (*shape, R.runs[s][0] * R.runs[s][1] // 100, K, 2), "ms": (*shape, K)}
        if s:
            want |= {"faulty": (*shape, want["healthy"][3], len(FAULTS), 2), "rho": shape, "scale": (*shape[1:], 2), "codes": (4, *shape[1:]), "group": shape[2:]}
        for b in range(len(net.tiles[s])):
            z = R.record(s, b)
            bad += sum(z[k].shape != v or not np.isfinite(z[k]).all() for k, v in want.items())
            bad += s and [int(g) for g in z["group"]] != [site(R.seed, b, c, ROWS, K)["g"] for c in range(R.chips[1])]
    there = {x.name for x in (R.path / "records").iterdir()} ^ {f"{SETS[s]}_{b}.npz" for s in (0, 1) for b in range(len(net.tiles[s]))}
    LOG.line("A records: one of every tile, shapes, finite values, group with the fault", sum(map(len, net.tiles)), int(bad) + len(there))


def check_network(R, net, mine):
    """mine: scores of the first test images and predictions without devices, two orders of summation."""
    d, d2 = np.abs(mine["scores"][0] - net.ref), np.abs(mine["scores"][0] - mine["scores"][1])
    LOG.line("A class scores of the first test images against the training script", d.size, int((~(d <= TWICE * d2.max())).sum()) + int(np.median(d) > TWICE * np.median(d2)),
             f"[median, most: {np.median(d):.3f}, {d.max():.2f} (two orders of summation here {np.median(d2):.3f}, {d2.max():.2f})]")
    for what, a, rec in (("classes of the first test images against the training script", [x.argmax(axis=1) for x in mine["scores"]], net.ref.argmax(axis=1)),
                         ("predictions without devices, images in use", mine["plain"], R.partial(1, 0, "pred_plain"))):
        n, n2 = int((a[0] != rec).sum()), int((a[0] != a[1]).sum())
        LOG.line(f"A {what}", len(rec), n if n > TWICE * n2 + 0.02 * len(rec) else 0, f"[{n} changed by rounding (two orders {n2})]")
    x, on = {r["matrix"]: r for r in R.table("network")}, [[t[0] for t in net.tiles[s]] for s in (0, 1)]
    both = [t[0] for t in set(net.tiles[0]) & set(net.tiles[1])]
    want = {n: [*v.shape, 64 if n.startswith("patch") else 1 if n == "head" else TOKENS, (v.shape[0] // ROWS) * (v.shape[1] // ROWS), net.big[n], net.W[n].astype(float).std() / net.big[n], net.a[n],
                on[0].count(n), on[1].count(n), both.count(n)] for n, v in net.V.items()}
    keys = ("rows", "columns", "inferences_per_image", "full_tiles", "largest_weight", "std_over_largest", "input_full_scale", "development_tiles", "evaluation_tiles", "tiles_in_both")
    LOG.line("A network.csv: every matrix once, in the order of the file", len(want), int([r["matrix"] for r in R.table("network")] != net.names))
    equal("A network.csv: sizes, tiles, weights, full scales", [want[n] for n in net.names if n in x], [[float(x[n][k]) for k in keys] for n in net.names if n in x], SINGLE)


def check_design(R, net, C):
    """C: steps and probes from the calibration images, two orders of summation. Returns those of the run."""
    z, bad, q, p = R.design(), 0, [], []
    for n, v in net.V.items():
        a, b = z[n + ".step"], z[n + ".probe"]
        first = a[:, np.arange(v.shape[1]) // ROWS * ROWS]                                            # one step per tile
        bad += a.shape != C[0][n]["q"].shape or a.dtype != np.float32 or (a != first).any() or b.shape != (len(v),) or b.dtype != np.int8 or (np.abs(b.astype(int)) > LEVELS).any()
        q.append(np.array([x[:, ::ROWS].astype(float).ravel() for x in (a, C[0][n]["q"], C[1][n]["q"])]))
        p.append(np.array([b / LEVELS, C[0][n]["p"], C[1][n]["p"]]) * LEVELS)
    bad += len(set(z) ^ {n + x for n in net.names for x in (".step", ".probe")})
    LOG.line("A design.npz: steps and probe of every matrix, one step per tile, probes in whole steps of the input converter", len(net.names), int(bad))
    q, p = np.concatenate(q, axis=1), np.concatenate(p, axis=1)
    close("A design.npz: step of every tile against that from the calibration images", q[0] / q[1] - 1, q[2] / q[1] - 1)
    close("A design.npz: probe of every row, in steps, against that from the calibration images", p[0] - p[1], p[2] - p[1])
    D = {n: {"q": z[n + ".step"], "p": z[n + ".probe"] / float(LEVELS)} for n in net.names}
    equal("A network.csv: summed outputs of the targets for the stored probes", [net.reference(n, D[n]["p"]) for n in net.names], [float(r["gain_reference"]) for r in R.table("network")], EXACT)
    return D


def check_chip(R, net, s, c, i, mine):
    """mine: a chip at the age i from net.chip."""
    what = f"B chip {c} of {('the limits', 'the evaluation')[s]}, t/t0 {R.T[i]:g}"
    gain = R.partial(s, c, f"gain_{i}")
    equal(f"{what}: factors of the matrices", mine["gain"], gain, EXACT, 0, np.abs(gain / mine["gain"] - 1) <= 1.01 * mine["edge"])
    p = mine["pred"]
    a, b = int((p[0] != R.partial(s, c, f"pred_{i}")).sum()), int((p[0] != p[1]).sum())
    LOG.line(f"{what}: predictions", len(p[0]), a if a > TWICE * b + 0.02 * len(p[0]) else 0, f"[{a} changed by rounding (two orders {b})]")
    n, bad, x = 0, 0, []
    for (part, b), k in mine["codes"][0].items():
        d, d2 = np.abs(k.astype(int) - R.partial(s, c, f"{part}_{i}_{b}")), np.abs(k.astype(int) - mine["codes"][1][part, b])
        n, bad = n + d.size, bad + (int((d > 0).sum()) if d.mean() > TWICE * d2.mean() + 0.05 else 0)
        x.append((d.mean(), d2.mean()))
    x = np.array(x).max(axis=0)
    LOG.line(f"{what}: input codes of every tile", n, bad, f"[mean change of a tile at most {x[0]:.2f} of {LEVELS} steps (two orders {x[1]:.2f})]")


def check_tiles(R, net, D, which, with_law):
    """D: steps and probes of the run; which: set, tile, chip."""
    def stored(s, b):
        n, r, k = net.tiles[s][b]
        return float(D[n]["q"][r // ROWS, k]), D[n]["p"][r:r + ROWS]
    for s in sorted({w[0] for w in which}):
        n = {k: [0, 0, 0] for k in ("ms", "healthy", "faulty", "scale", "codes", "network")}
        for _, b, c in (w for w in which if w[0] == s):
            m, z = Tile(net, s, b, c).rebuild(*stored(s, b)), R.record(s, b)
            both = [("ms", m["ms"], np.moveaxis(z["ms"][:, :, c], 0, 1), EXACT, m["e_ms"][:, None, None]),
                    ("healthy", m["healthy"], np.moveaxis(z["healthy"][:, :, c], 0, 1), SINGLE, m["e_healthy"][:, None, ..., None])]
            if s:
                both += [("faulty", m["faulty"], np.moveaxis(z["faulty"][:, :, c], 0, 1), SINGLE, m["e_faulty"][:, None, ..., None]), ("scale", m["scale"], z["scale"][:, c], EXACT, False),
                         ("codes", m["codes"], z["codes"][1:, :, c].T, 0, bool(m["e_healthy"].any()))]
                x = z["codes"][0, :, c]
                n["network"] = [n["network"][0] + m["codes"][:, 0].sum(), n["network"][1] + x[x > FLOAT_CODES * m["codes"][:, 0]].sum(), n["network"][2] + x.sum()]
            for key, a, rec, tol, edge in both:
                off = ~(np.abs(a - rec) <= tol * np.abs(a) + tol * 1e-3)
                soft = int((off & edge).sum())
                n[key] = [n[key][0] + off.size, n[key][1] + int(off.sum()) - soft, n[key][2] + soft]
        arrays = [w for w in which if w[0] == s]
        what = f"C {('limits', 'evaluation')[s]}, {len({w[1] for w in arrays})} tiles, {len(arrays)} arrays"
        for key, name in (("ms", "mean squares, three centres"), ("healthy", "healthy windows, three centres"), ("faulty", "group with a fault, every fault, three centres"),
                          ("scale", "mean square of a and of the inputs in use"), ("codes", "number of codes, checksum codes at the end of the range"),
                          ("network", "codes that differ from the chip, at most 1 in 10000")):
            if n[key][0]:
                LOG.line(f"{what}: {name}", int(n[key][0]), int(n[key][1]), f"[{n[key][2]} {'differ' if key == 'network' else 'from a sum at an edge'}]" if n[key][2] else "")
    if with_law:
        a, r = [law(net, b, range(R.chips[1]), *stored(1, b)) for b in with_law], [R.record(1, b)["rho"] for b in with_law]
        equal(f"C {len(with_law)} evaluation tiles, every chip and age: factor of the law, three centres", a, r, LAW)
        LOG.say(f"  largest departure {np.abs(np.array(a) / np.array(r) - 1).max():.1e}")


# ---- tables ----
class Tables:
    """Every table from the records; near: all limits raised by this share."""

    def __init__(self, R, net, near=0.0):
        self.R, self.net, self.near, self.want, e = R, net, near, {}, R.e
        B, self.B = e["n_boot"], e["n_boot"]
        self.kind = [np.array([t[0].split(".")[-1] for t in net.tiles[s]]) for s in (0, 1)]
        self.Wd, self.Wu = [draws(list(self.kind[s]), B, R.seed, 11, s) for s in (0, 1)]
        self.U, self.nb = [R.record(1, b) for b in range(len(self.kind[1]))], len(self.kind[1])
        # groups checked per image, a tile that is not full counted with its groups; full tiles of the network over the tiles of a matrix
        chk = np.array([sum(math.ceil(v.shape[0] / ROWS) * v.shape[1] / M * TOKENS for n, v in net.V.items() if n.endswith("." + k) and n in net.count) for k in KINDS])
        self.share, layer = chk / chk.sum(), [t[0] for t in net.tiles[1]]
        self.full = np.array([net.count[n] / layer.count(n) for n in layer])
        self.on = {k: np.nonzero(self.kind[1] == k)[0] for k in KINDS}
        self.limits()
        self.rates()
        self.faults()
        self.others()

    def ends(self, v):
        return [float(v[0]), *np.quantile(v[1:], [(1 - self.R.e["level"]) / 2, (1 + self.R.e["level"]) / 2])]

    def limits(self):
        self.L, self.grid, x = {}, {}, {}
        for k in KINDS:
            on = np.nonzero(self.kind[0] == k)[0]
            for o, j in np.ndindex(len(CENTRES), 2):
                v = [self.R.record(0, b)["healthy"][o, 0, ..., j].astype(float).ravel() for b in on]
                of, v = np.repeat(on, [y.size for y in v]), np.concatenate(v)
                i = np.argsort(v, kind="stable")
                v, of = v[i], of[i]
                for r in range(self.B + 1):
                    c = np.cumsum(self.Wd[r][of])
                    for name, a in SHARES.items():                                                    # smallest value with at least 1 - a of the weight up to it
                        self.L.setdefault((name, k, o), np.empty((self.B + 1, 2)))[r, j] = v[np.searchsorted(c, (1 - a) * c[-1] - 1e-9)]
                for name in SHARES:
                    x[k, name, CENTRES[o], SUMS[j]] = self.ends(self.L[name, k, o][:, j])
        for r in table(LIMITS17):                                                                     # the pairs of the ResNet-18, the same for every kind and replicate
            if (r["arm"], r["rule"], r["limits"]) == ("timed", "p1_shrunk", "stage"):
                self.L[r["stage"], None, PROBE] = np.tile([float(r[k]) for k in SUMS], (self.B + 1, 1))
        for key, v in self.L.items():
            self.grid[key] = [np.unique(v[:, j] * (1 + self.near), return_inverse=True) for j in (0, 1)]
        self.want["limits"] = x

    def width(self, w, o, z):
        """Width in use over that of t0: age x chip x group."""
        m = z["ms"][o]
        if w == "median":
            return np.repeat(np.median(np.sqrt(m / m[:1]), axis=-1, keepdims=True), K, axis=-1)
        return own(m) / own(m[:1]) if w == "measured" else np.repeat(z["rho"][o][..., None], K, axis=-1) if w == "law" else np.ones(m.shape)

    def above(self, a, b, key):
        """Share of the windows above one of the two limits, for the limits of every replicate; a, b: groups of windows x windows."""
        (u, i), (v, j) = self.grid[key]
        n, k = (len(u) + 1) * (len(v) + 1), np.searchsorted(u, a) * (len(v) + 1) + np.searchsorted(v, b)
        k = np.bincount((k + np.arange(len(a))[:, None] * n).ravel(), minlength=n * len(a)).reshape(len(a), len(u) + 1, len(v) + 1)
        return 1 - k.cumsum(axis=1).cumsum(axis=2)[:, i, j] / a.shape[1]

    def parts(self, h):
        """Replicates of a share per tile: every kind, the network, the network without the projections."""
        v = {k: (self.Wu * h)[:, on].sum(axis=1) / self.Wu[:, on].sum(axis=1) for k, on in self.on.items()}
        some = [k != "proj" for k in KINDS]
        return v | {"network": sum(v[k] * s for k, s in zip(KINDS, self.share)),
                    "network_without_proj": sum(v[k] * s * o for k, s, o in zip(KINDS, self.share, some)) / self.share[some].sum()}

    def rates(self):
        T, R = self.R.T, self.R
        self.part, top, self.top, arrays, kept, every = {}, {}, {}, {}, {}, (*KINDS, "network", "network_without_proj")
        for rule, (o, w) in RULES.items():
            f = [self.width(w, o, z) for z in self.U]
            for name in SHARES:
                for i, t in enumerate(T):
                    h, one = np.empty((self.B + 1, self.nb)), np.empty((self.nb, R.chips[1]))
                    for b, z in enumerate(self.U):
                        y, key = z["healthy"][o, i].astype(float), (name, self.kind[1][b], o)
                        y0, y1 = [(y[..., j] / f[b][i][:, None] ** (1 + j)) for j in (0, 1)]
                        h[:, b] = self.above(y0.reshape(1, -1), y1.reshape(1, -1), key)[0]
                        q = self.L[key][0] * (1 + self.near)
                        one[b] = ((y0 > q[0]) | (y1 > q[1])).reshape(R.chips[1], -1).mean(axis=1)
                    y = np.sort(one.ravel())[::-1]
                    arrays[rule, name, t] = [y.size, (y == 0).mean(), (y > R.e["level_kept"]).mean(), y[0], y[:round(y.size / 10)].sum() / (y.sum() or 1.0)]
                    self.part.update({(rule, name, t, k): x for k, x in self.parts(h).items()})
                for k in every:
                    v = np.array([self.part[rule, name, t, k] for t in T])
                    self.top[rule, name, k], z, level = v.max(axis=0), [], R.e["level_kept"]
                    for x in map(self.ends, v):
                        z.append("exceeded" if x[1] > level else "kept" if x[2] <= level else "open")
                    top[rule, name, k] = "exceeded" if "exceeded" in z else "kept" if set(z) == {"kept"} else "open"
                    kept[rule, name, k] = [*self.ends(self.top[rule, name, k]), np.median(self.top[rule, name, k][1:]), T[int((v[:, 0] > v[:, 0].max() - 1e-9).argmax())]]
        f, x = [self.width("law", PROBE, z) for z in self.U], {}
        for stage in STAGES17:
            for i, t in enumerate(T):
                h = np.empty((self.B + 1, self.nb))
                for b, z in enumerate(self.U):
                    y = [(z["healthy"][PROBE, i, ..., j].astype(float) / f[b][i][:, None] ** (1 + j)).reshape(1, -1) for j in (0, 1)]
                    h[:, b] = self.above(*y, (stage, None, PROBE))[0]
                x["law", stage, t] = [*self.L[stage, None, PROBE][0], *self.ends(self.parts(h)["network"])]
        self.want["transfer"] = x
        self.want |= {"rates": {k: self.ends(v) for k, v in self.part.items()}, "arrays": arrays, "kept": kept, "verdict": top}

    def faults(self):
        """Tiles with a fault reported; `matched`: limits `full` of the sample, one factor per kind on both, set again in every replicate of the evaluation tiles."""
        R, self.nine, x, tiles = self.R, {}, {}, self.Wu * self.full
        g = [np.arange(R.chips[1]), None]
        for rule, (o, w) in RULES.items():
            f = [self.width(w, o, z) for z in self.U]
            for i, t in enumerate(R.T):
                h = {k: np.empty((len(FAULTS), self.B + 1, self.nb)) for k in (*SHARES, "matched")}
                for k, on in self.on.items():
                    q, level, bad = self.L["full", k, o][0], [], {}
                    for b in on:
                        z = self.U[b]
                        g[1] = z["group"]
                        y, s = z["healthy"][o, i].astype(float), z["faulty"][o, i].astype(float)
                        s = [np.moveaxis(s[..., j] / f[b][i][tuple(g)][:, None, None] ** (1 + j), -1, 0).reshape(len(FAULTS), -1) for j in (0, 1)]
                        for name in SHARES:
                            h[name][:, :, b] = self.above(*s, (name, k, o))
                        level.append(np.maximum(y[..., 0] / f[b][i][:, None] / q[0], np.sqrt(y[..., 1] / f[b][i][:, None] ** 2 / q[1])).ravel())
                        bad[b] = np.sort(np.maximum(s[0] / q[0], np.sqrt(s[1] / q[1])), axis=1)
                    of, v = np.repeat(on, [y.size for y in level]), np.concatenate(level)
                    j = np.argsort(v, kind="stable")[::-1]
                    v, of = v[j], of[j]
                    total, m = (self.Wu[:, on] * [y.size for y in level]).sum(axis=1), len(v) // 20
                    while True:                                                                       # the largest values are enough, unless a replicate leaves most of them out
                        W = self.Wu[:, of[:m]].cumsum(axis=1)                                         # weight of the values at least as large
                        j = (W <= R.e["alpha_window"] * total[:, None] + 1e-9).sum(axis=1)            # the first with more than 1 % at or above it
                        if j.max() < min(m, len(v)):
                            break
                        m *= 2
                    factor = v[j] * (1 + self.near)
                    for b in on:
                        for a in range(len(FAULTS)):
                            h["matched"][a, :, b] = 1 - np.searchsorted(bad[b][a], factor, side="right") / bad[b].shape[1]
                for name, y in h.items():
                    y = (y * tiles).sum(axis=2) / tiles.sum(axis=1)
                    x.update({(rule, name, t, a): self.ends(v) for a, v in zip(FAULTS, y)})
                    self.nine[rule, name, t] = y[NINE].mean(axis=0)
        self.want |= {"detection": x, "nine": {k: self.ends(v) for k, v in self.nine.items()}}

    def others(self):
        R, e, B, T = self.R, self.R.e, self.B, self.R.T
        x = {}
        for o, c in enumerate(CENTRES):
            m = np.array([np.sqrt(z["ms"][o].mean(axis=-1)) for z in self.U])                         # tile x age x chip
            r = m / m[:, :1] / [z["rho"][o] for z in self.U]
            for i, t in enumerate(T):
                y = r[:, i].mean(axis=1)
                v = (self.Wu * y).sum(axis=1) / self.Wu.sum(axis=1)                                   # tiles alike
                x[c, t] = [*[y[self.on[k]].mean() for k in KINDS], *self.ends(v), (m[:, i] / m[:, 0]).mean(), np.mean([z["scale"][i, :, 0] for z in self.U])]
        self.want["spread"] = x
        y, x, r = self.net.y[self.net.images[3]], {}, ss(R.seed, 11, 2)
        ic, im = r.integers(0, R.chips[1], (B, R.chips[1])), r.integers(0, len(y), (B, len(y)))
        for key in ("without devices", *T):
            ok = np.array([R.partial(1, c, "pred_plain" if key == "without devices" else f"pred_{T.index(key)}") == y for c in (range(R.chips[1]) if key in T else [0])], float)
            v = np.array([ok.mean()] + [ok[a if key in T else [0]][:, b].mean() for a, b in zip(ic, im)])
            x[key] = [*self.ends(v), ok.mean(axis=1).min(), ok.mean(axis=1).max()]
        self.want["accuracy"] = x
        t, level = e["t_primary"], e["level_kept"]
        est = {"P1": self.top["law", "full", "network"] - level, "P2": self.top["median", "quarter", "network"] - level,
               "P3": self.part["constant", "full", T[-1], "network"] - self.part["law", "full", T[-1], "network"],
               "P4": self.nine["law", "full", t] - self.nine["constant", "full", t], "P5": self.nine["law", "matched", t] - self.nine["constant", "matched", t],
               "P6": self.nine["law", "matched", t] - self.nine["law_zero", "matched", t]}
        p = {k: max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for k, v in est.items()}
        holm, h = {}, 0.0
        for n, k in enumerate(sorted(p, key=lambda k: p[k])):
            h = max(h, min(1.0, p[k] * (len(p) - n)))
            holm[k] = h
        self.want |= {"primary": {k: self.ends(v) for k, v in est.items()}, "p": {k: [p[k], holm[k]] for k in est}}


num = lambda x: x if x == "without devices" else float(x)  # noqa: E731
COLUMNS = {                                                                  # table: file, key, columns, what it says
    "limits": ("limits", lambda r: (r["kind"], r["limits"], r["centre"], r["sum"]), ("limit", "lo", "hi"), "limits with their intervals"),
    "rates": ("rates", lambda r: (r["rule"], r["limits"], num(r["t_rel"]), r["part"]), ("windows_reported", "lo", "hi"), "healthy windows reported with their intervals"),
    "transfer": ("transfer", lambda r: (r["rule"], r["limits_of_stage"], num(r["t_rel"])), (*SUMS, "windows_reported", "lo", "hi"),
                 "healthy windows above the limits of the ResNet-18 with their intervals"),
    "kept": ("kept", lambda r: (r["rule"], r["limits"], r["part"]), ("largest_rate", "lo", "hi", "median_of_replicates", "at_t_rel"),
             "largest rate over the ages with its interval, median of the replicates, its age"),
    "verdict": ("kept", lambda r: (r["rule"], r["limits"], r["part"]), ("every_age",), "kept, open or exceeded"),
    "arrays": ("arrays", lambda r: (r["rule"], r["limits"], num(r["t_rel"])), ("arrays", "without_a_report", "above_one_percent", "largest", "reports_from_top_tenth"), "spread over the arrays"),
    "detection": ("detection", lambda r: (r["rule"], r["limits"], num(r["t_rel"]), r["fault"]), ("tiles", "lo", "hi"), "faults reported with their intervals"),
    "nine": ("nine", lambda r: (r["rule"], r["limits"], num(r["t_rel"])), ("nine", "lo", "hi"), "nine faults with their intervals"),
    "spread": ("spread", lambda r: (r["centre"], num(r["t_rel"])),
               (*[f"measured_over_law_{k}" for k in (*KINDS, "network")], "lo", "hi", "measured_over_t0", "mean_square_of_a"), "measured spread over that of the law"),
    "accuracy": ("accuracy", lambda r: num(r["t_rel"]), ("accuracy", "lo", "hi", "lowest_chip", "highest_chip"), "accuracy with its intervals"),
    "primary": ("primary", lambda r: r["id"], ("estimate", "lo", "hi"), "claims with their intervals"),
    "p": ("primary", lambda r: r["id"], ("p_at_most", "p_holm"), "p values, Holm")}


def check_tables(R, net, own_tables):
    """own_tables: a list that starts with the tables of this check; those with every limit raised and lowered are added when a value differs."""
    for name, (file, key, cols, what) in COLUMNS.items():
        rows, want = R.table(file), own_tables[0].want[name]
        k = [key(r) for r in rows]
        lost = len(set(k) ^ set(want)) + len(k) - len(set(k))
        rows = [(want[i], r) for i, r in zip(k, rows) if i in want]
        if name == "verdict":
            bad, soft, n = sum(w != r[cols[0]] for w, r in rows), 0, len(rows)
        else:
            a, b = np.array([w for w, _ in rows], float), np.array([[float(r[c]) for c in cols] for _, r in rows])
            off, soft, n = ~(np.abs(a - b) <= EXACT), 0, a.size
            if off.any() and name in ("rates", "transfer", "kept", "arrays", "detection", "nine", "primary"):
                if len(own_tables) == 1:
                    own_tables += [Tables(own_tables[0].R, net, x) for x in (LIMIT, -LIMIT)]
                y = [np.array([t.want[name][i] for i in k if i in want], float) for t in own_tables]
                lo, hi = np.min(y, axis=0) - EXACT, np.max(y, axis=0) + EXACT
                if name == "primary":                                                                 # a difference of two shares
                    lo, hi = lo - (hi - lo), hi + (hi - lo)
                soft = int((off & (b >= lo) & (b <= hi)).sum())
            bad = int(off.sum()) - soft
        LOG.line(f"D {file}.csv: {what}", n, bad + lost, f"[{soft} from a window at its limit]" if soft else "")


# ---- planted errors ----
def plant(R, net, C, D, mine, chip, tables):
    """Changes in memory, one at a time, and the items that find them."""
    c, got = chip
    last, b, other = len(R.T) - 1, len(net.tiles[1]) // 2, (c + 1) % R.chips[1]
    at, z = (1, b, c), R.record(1, b)

    def rows(name, change):
        x = copy.deepcopy(R.table(name))
        change(x)
        return {name: x}

    def record(**new):
        return {(1, b): {**z, **{k: v.astype(z[k].dtype) for k, v in new.items()}}}

    def put(key, value):
        x = z[key].astype(float)
        x[:, :, c] = value
        return x

    def swap(x, a, b_, cols):
        for i, r in enumerate(x):
            if r["limits"] == a:
                o = next(o for o in x if o["limits"] == b_ and all(o[k] == r[k] for k in ("kind", "centre", "sum")))
                r.update({k: o[k] for k in cols}), o.update({k: v for k, v in copy.deepcopy(R.table("limits")[i]).items() if k in cols})

    def network(x):
        for r in x:
            if r["part"] == "network":
                r["windows_reported"] = str(np.mean([float(q["windows_reported"]) for q in x if q["part"] in KINDS and all(q[k] == r[k] for k in ("rule", "limits", "t_rel"))]))

    def verdict(x):
        r = next((r for r in x if r["every_age"] == "open"), x[0])
        r["every_age"] = "kept" if r["every_age"] == "open" else "open"

    def thirteen(x):
        r = x[0]
        r["nine"] = str(np.mean([float(q["tiles"]) for q in R.table("detection") if all(q[k] == r[k] for k in ("rule", "limits", "t_rel"))]))

    def holm(x):
        for r in x:
            r["p_holm"] = r["p_at_most"]

    def interval(x):
        r, y = x[-1], net.y[net.images[3]]
        ok, g = [R.partial(1, i, f"pred_{last}") == y for i in range(R.chips[1])], ss(R.seed, 11, 2)
        r["lo"], r["hi"] = map(str, np.quantile(np.mean(ok, axis=0)[g.integers(0, len(y), (R.e["n_boot"], len(y)))].mean(axis=1), [0.025, 0.975]))

    def design(change):
        return {"design": {k: change(k, v) for k, v in R.design().items()}}

    def sample(x):
        for r in x:
            r["median_of_replicates"] = r["largest_rate"]
    tile, steps = Tile(net, *at), [lambda: check_design(R, net, C)]
    q, p = float(D[tile.n]["q"][tile.at[0].start // ROWS, tile.at[1].start]), D[tile.n]["p"][tile.at[0]]
    independent, unsigned = tile.rebuild(q, p, corr=0.0), tile.rebuild(q, p, signs=False)
    faults = z["faulty"].copy()
    faults[:, :, c][..., [7, 8], :] = faults[:, :, c][..., [8, 7], :]
    store = R.inputs(1, c, b, last, "store")
    scale = z["scale"].copy()
    scale[last, c, 1] = (store ** 2).sum(axis=1).mean()
    chips, tiles, tab = [lambda: check_chip(R, net, 1, c, last, got)], [lambda: check_tiles(R, net, D, [at], [])], [lambda: check_tables(R, net, tables)]
    ref = net.ref
    for what, new, part in (
            ("class scores of two images exchanged", "ref", [lambda: check_network(R, net, mine)]),
            ("steps of the converters with a margin of 1.12 instead of 1.1", design(lambda k, v: (v * np.float32(1.12 / 1.1)) if k.endswith(".step") else v), steps),
            ("probe inputs without their signs", design(lambda k, v: np.abs(v)), steps),
            (f"predictions of chip {c} at the last age taken from chip {other}", {(1, c, f"pred_{last}"): R.partial(1, other, f"pred_{last}")}, chips),
            ("factors of the matrices at the last age taken from t0", {(1, c, f"gain_{last}"): R.partial(1, c, "gain_0")}, chips),
            (f"stored inputs of tile {b} moved by one position", {(1, c, f"store_{last}_{b}"): np.roll(R.partial(1, c, f"store_{last}_{b}"), 1, axis=0)}, chips),
            ("test inferences with read noise that is independent of the probe's", record(ms=put("ms", np.moveaxis(independent["ms"], 0, 1))), tiles),
            ("centre scaled without the signs of the probe", record(healthy=put("healthy", np.moveaxis(unsigned["healthy"], 0, 1))), tiles),
            ("converter bit 6 stuck at 0 and at 1 exchanged", record(faulty=faults), tiles),
            ("squared inputs of the stored images instead of those in use", record(scale=scale), tiles),
            (f"factor of the law of chip {c} taken from chip {other}", record(rho=put("rho", z["rho"][:, :, other])), [lambda: check_tiles(R, net, D, [], [b])]),
            ("limits.csv: `half` and `quarter` exchanged", rows("limits", lambda x: swap(x, "half", "quarter", ("limit", "lo", "hi"))), tab),
            ("rates.csv: the four kinds alike in the rate of the network", rows("rates", network), tab),
            ("kept.csv: one verdict changed", rows("kept", verdict), tab),
            ("kept.csv: the sample instead of the median of the replicates", rows("kept", sample), tab),
            ("nine.csv: one mean over the thirteen faults", rows("nine", thirteen), tab),
            ("accuracy.csv: interval over the images alone", rows("accuracy", interval), tab),
            ("primary.csv: p values without correction", rows("primary", holm), tab)):
        LOG.quiet, LOG.bad = True, []
        if new == "ref":
            net.ref = ref[np.r_[1, 0, 2:len(ref)]]
        else:
            R.new = new
        for f in part:
            f()
        R.new, net.ref, LOG.quiet = {}, ref, False
        by = LOG.bad
        LOG.say(f"planted: {what:<80s} {'found by: ' + '; '.join(by) if by else 'NOT FOUND'}")
        yield bool(by)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--chips", type=int, default=2, help="chips of the evaluation on which the network runs again")
    ap.add_argument("--plant", action="store_true", help="plant errors instead of writing the result")
    a, t0 = ap.parse_args(), time.time()
    R = Run(Path(a.run).resolve())
    if not a.plant:
        LOG.file = open(R.path / "independent_check.txt", "w", encoding="utf-8")
    net = Net(R)
    # A
    check_plan(R, net)
    mine = {k: [net.run(idx, net.target(turned)) for turned in (False, True)] for k, idx in (("scores", np.arange(len(net.ref))), ("plain", net.images[3]))}
    mine["plain"] = [x.argmax(axis=1) for x in mine["plain"]]
    check_network(R, net, mine)
    C = [net.calibrate(turned) for turned in (False, True)]
    D = check_design(R, net, C)
    LOG.say(f"  {time.time() - t0:.0f} s")
    # B
    k = min(a.chips, R.chips[1])
    for s, c in [(0, R.chips[0] // 2)] + [(1, (2 * i + 1) * R.chips[1] // (2 * k)) for i in range(k)]:
        for i, got in enumerate(net.chip(s, c, D)):
            check_chip(R, net, s, c, i, got)
    LOG.say(f"  {time.time() - t0:.0f} s")
    # C
    check_tiles(R, net, D, [(s, b, c) for s in (0, 1) for c in range(R.chips[s]) for b in range(len(net.tiles[s]))], range(len(net.tiles[1])))
    LOG.say(f"  {time.time() - t0:.0f} s")
    # D
    tables = [Tables(R, net)]
    check_tables(R, net, tables)
    bad, end = list(LOG.bad), ""
    if a.plant:
        seen = list(plant(R, net, C, D, mine, (c, got), tables))
        end, bad = f"; {sum(seen)} of {len(seen)} planted errors found", bad + ["planted"] * (not all(seen))
    LOG.say(f"R3 independent check: {'FAIL' if bad else 'PASS'}{end} ({time.time() - t0:.0f} s)")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
