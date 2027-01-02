#!/usr/bin/env python3
"""Independent check of an E17.21 run, written from experiments/E17.21/E17_21_protocol.md, that of E14.12 and the plan; the experiment code is not used. Networks,
devices, tiles, laws and limits are those of the checks of E14.12, E17, E17.2, E17.12, E18 and E18.4.

  A  plan against the protocol, hashed inputs, files, names, shapes and finite values of the records, number of arrays
  B  every array of the run, at every age, from the seeds and the inputs: mean squares of the test inferences, window sums for both centres, variance of the law
     of every tile. The first layer and the patch embedding see the images. The classifiers take the codes that E14.12 stored, and at 10^6 t0 those that the run
     kept in partial/; for the last chip of each network these codes are computed again by a pass through the network, for 50 stored images, 50 in use and 50 of
     the further ones
  C  limits of the sample from the development arrays of E14.12 and of the first stage (E17), against limits.csv and the log of E14.12; with limits.csv the
     records of E14.12 have to give the healthy windows of its table
  D  healthy.csv and primary.csv from the records, with intervals, p values and Holm

What rounding can move is counted apart. The inputs of the first layer and of the patch embedding, code over 127, enter the products as numbers of 32 bits; with 64 bits a
few windows would not meet the records. A sum within 1e-9 steps of the edge between two converter codes can fall to either side, in the first layer within 1e-5 steps, because
its inputs come from images and can differ by one rounding of 32 bits with the order of the operations. An input of the patch embedding
comes from an image in 32 bits: if it lies within 3e-5 of the edge between two codes and a value differs, the other code is tried, and it has to give the recorded
value. A window within rounding of its limit can fall to either side. In the pass through the network every layer hands such steps on, so its codes are compared by
their mean difference, which may be three times that between two orders of summation. Not rebuilt: the codes at 10^6 t0 of the other chips and images.

A short run may be older than the last change of the protocol and of this file; no other hash may differ.

    python -B experiments/E17.21/independent/e1721_check.py results/E17.21/<runstamp> [workers, 2 if not given]
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import json  # noqa: E402
import multiprocessing  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from itertools import combinations  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "E14.12" / "independent")]
import e1412_check as c1412  # noqa: E402  (first: it finds the other checks)
import e17_check as c17  # noqa: E402
import e18_check as c18  # noqa: E402
from e17_check import GMIN, adc, draws, read_state, ss  # noqa: E402
from e172_check import Law  # noqa: E402
from e1711_check import Log, between, compare, plan_of, rows_once, table  # noqa: E402
from e1712_check import NEAR, Differences, Law as Law1712, ends, own, top, windows  # noqa: E402
from e184_check import SignedLaw  # noqa: E402
from e1412_check import groups_of, holm, over, reported, tiles_of  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

# ---- the protocol ----
E17, E1412, E18 = REPO / "results" / "E17" / "20261224_2358", REPO / "results" / "E14.12" / "20261230_2304", REPO / "results" / "E18" / "20261228_0318"
LOG1412 = REPO / "logs" / "E14.12" / "E14.12_20261230_2304.log"
ALWAYS, FULL = {"seed_base": 20261521, "kept": 0.01, "level": 0.95}, {"t": [1.0, 1e4, 1e6], "n_boot": 1000}
SIZES, FIRST_SET, ARRAYS = [[0, 64, 8], [1, 8, 16], [2, 8, 6], [3, 8, 32]], 1000, [512, 512, 576, 512]
MATRICES = [["resnet", "conv1", "median"], ["resnet", "linear", "law"], ["vit", "patch_embed.proj", "law"], ["vit", "head", "law"]]
RULES, SHARES = [["constant", "zero", "t0"], ["law", "probe", "law"], ["median", "probe", "median"]], {"full": 0.005, "quarter": 0.00125}
NAMES = ["first layer", "classifier of the ResNet-18", "patch embedding", "classifier of the transformer"]
SETS = [range(FIRST_SET, FIRST_SET + 64), range(8, 16), range(8), range(8)]                            # numbers of the sets of inputs in the seeds
CENTRE, LAST = ("probe", "zero"), (1, 3)                                     # second axis of the records; classifiers
SEED, S1412, S1716 = ALWAYS["seed_base"], 20261590, 20261460                 # this experiment; laws and positions of E14.12; positions of the first layer
AGES = [1.0, 1e2, 1e4, 1e6]                                                  # ages of E17 and E18: read states 1 + 2i (renewal) and 2 + 2i (use) of a chip at the i-th one
ROWS, M, STORED, TEST, CORR, LAW_DRAWS = 128, 16, 768, 256, 0.65, 16
LEVELS = {"resnet": 255, "vit": 127}                                         # largest input code of the classifiers
N_STORED, N_FIRST, N_FURTHER, PART = 128, 500, 2000, 50                      # images: stored, in use, further ones in use; of each the first 50 pass through the network

# ---- what may differ ----
SINGLE = 1e-6                                                                # shares of windows kept in 32 bits; the other tables have 64 (1e-9)
ROUND, LAW_TOL = 1e-5, 2e-4                                                  # windows kept in 32 bits; two integrations of the law (check of E14.12)
EDGE, IN_EDGE, MOST = 1e-9, 3e-5, 12                                         # a sum and an input at the edge between two codes, in steps; inputs at an edge that are tried together
FIRST_EDGE = 1e-5                                                            # a sum of the first layer, whose inputs are rounded to 32 bits (check of E14.12)
THRICE = 3.0                                                                 # a pass through a network against two orders of summation (check of E17.17)


# ---- an array ----
class Array(c1412.Tile):
    """A tile of E14.12 whose devices and read states are all its own, after one of its renewals."""

    def outputs(self, x, S):
        """Residual of every group and the sums at the edge between two codes, inference x group."""
        y, C = x @ (S[0] - S[1]), self.C
        q = np.r_[np.full(C, self.q), np.full(C // M, self.q / 4)]
        e = np.abs(y / q % 1 - 0.5) < self.edge
        return self.residual(adc(y[:, :C], self.q, 8), adc(y[:, C:], self.q / 4, 10)), e[:, :C].reshape(len(x), -1, M).any(axis=2) | e[:, C:]

    def renew(self, k):
        self.S = self.reads(k)
        self.P, self.e = self.outputs(self.p[None], self.S[0])

    def squares(self, x):
        """Mean squares of the test inferences, centre x group, and which of them a sum at an edge can have moved."""
        r, e = self.outputs(x, self.S[1])
        e = e.any(axis=0)
        return np.array([((r - self.over(x)[:, None] * self.P) ** 2).mean(axis=0), (r ** 2).mean(axis=0)]), np.array([e | self.e[0], e])

    def windows(self, X, s):
        """Window sums over the spread s, centre x group x window x 2, and which of the windows a sum at an edge can have moved."""
        r, e = self.outputs(X, self.S[2])
        e = e.reshape(-1, 100, e.shape[1]).any(axis=1).T
        return np.array([windows((r - self.over(X)[:, None] * self.P) / s[0]), windows(r / s[1])]).transpose(0, 2, 1, 3), np.array([e | self.e[0][:, None], e])


def differ(mine, rec):
    return ~(np.abs(mine - rec) <= ROUND * np.maximum(np.abs(rec), 1e-3))


def other_codes(x, u, ok):
    """Inputs x with other codes where the value u lies at the edge between two, the fewest that make ok true; none if there are no such codes."""
    at = np.argwhere(np.abs(u % 1 - 0.5) < IN_EDGE)[:MOST]
    for n in range(1, len(at) + 1):
        for some in combinations(at, n):
            y = x.copy()
            for i, j in some:
                y[i, j] = np.float32(np.floor(u[i, j]) + np.ceil(u[i, j]) - np.rint(127 * y[i, j])) / np.float32(127)
            if ok(y):
                return y
    return None


# ---- the two networks, their tiles and inputs ----
class Setup:
    def __init__(self, run, T):
        self.run, self.T = run, T
        # ResNet-18: converter steps and probes from the calibration images, inputs of the first layer in 32 bits
        p17, self.net = plan_of(E17), c17.Net()
        order, e = ss(20261236, 1).permutation(len(self.net.y)), p17["e17"]
        a, self.seed17 = e["first_image"], e["seed_base"]
        self.R = c17.Ranges(self.net, order[:p17["e14"]["n_cal_img"]], e["n_store"])
        self.images = {"resnet": (order[a:a + N_STORED], order[a + N_STORED:a + N_STORED + N_FIRST], order[a + N_STORED + e["n_use"]:][:N_FURTHER])}
        self.seen = {0: [self.net.cols("conv1", self.R.dac("conv1", self.net.x(i)))[0] for i in self.images["resnet"][:2]]}
        # transformer: steps and probes of E18, patches of the images in units of the input code, in 32 bits
        r18 = c18.Run(E18)
        self.vit, self.D = c18.Net(r18), r18.design()
        order, a = ss(r18.seed, 0).permutation(len(self.vit.y)), 3 * N_STORED + 2 * N_FIRST                # after the images of the calibration, the limits and the chips in use
        self.images["vit"] = (*self.vit.images[2:], order[a:a + N_FURTHER])
        self.seen[2] = [np.concatenate([self.patches(i[j:j + 50]) for j in range(0, len(i), 50)]) for i in self.images["vit"][:2]]
        self.kept = self.in_partial()
        self.laws = [[self.law(i, b) for b in range(len(tiles_of(i)))] for i in range(len(MATRICES))]

    def patches(self, idx):
        up, x = self.vit.up.astype(np.float32), self.vit.x[idx].astype(np.float32) / np.float32(127.5) - np.float32(1)
        y = np.einsum("oi,ncij,pj->ncop", up, x, up, optimize=True).reshape(-1, 3, 8, 16, 8, 16).transpose(0, 2, 4, 1, 3, 5).reshape(-1, 768)
        return np.clip(y / np.float32(self.vit.a["patch_embed.proj"]), -1, 1) * np.float32(127)

    def in_partial(self):
        """Codes of the classifiers that the run computed: network, chip: file. The protocol does not name these files: they are known by their shape, images x inputs, and
        the chip is the number in the name that runs through the chips. Of several files of a chip the one with the largest numbers counts, the latest age."""
        out, files = {}, {"resnet": [], "vit": []}
        for p in sorted((self.run / "partial").glob("*.npz")):
            with np.load(p) as z:
                n = {z[k].shape for k in z.files}
            for net, width in (("resnet", 512), ("vit", 192)):
                if {(N_STORED, width), (N_FIRST + N_FURTHER, width)} <= n:
                    files[net].append(p)
        for net, chips in (("resnet", SETS[1]), ("vit", SETS[3])):
            name = sorted(([int(x) for x in re.findall(r"\d+", p.stem)], p) for p in files[net])
            for j in range(min((len(x) for x, _ in name), default=0)):
                if {x[j] for x, _ in name} == set(chips):
                    out |= {(net, x[j]): p for x, p in name}
        return out

    def codes(self, net, c, k):
        """Input codes of a classifier on the chip c at the k-th age: of the stored images and of those in use."""
        if (net, c) not in self.kept and self.T[k] > 1e4:
            return None
        p = E1412 / "partial" / f"free_{net}_1_{c}_{k}.npz" if self.T[k] <= 1e4 else self.kept[net, c]
        with np.load(p) as z:
            by = {len(z[x]): z[x] for x in z.files if z[x].ndim == 2 and z[x].shape[1] == {"resnet": 512, "vit": 192}[net]}
        return by[N_STORED], by[N_FIRST + N_FURTHER]

    def array(self, i, b, seq, seeds):
        r, c, nr, nc = tiles_of(i)[b]
        n, t = MATRICES[i][1], r // ROWS
        if i < 2:
            V, q, p = self.net.V[n], self.R.q[n][t][c], self.R.p[n]
        else:
            V, q, p = self.vit.V[n], self.D[n + ".step"][t, c], self.D[n + ".probe"] / 127.0
        A = Array(V[r:r + nr, c:c + nc], None, None, float(q), p[r:r + nr], seq, seeds, i != 1, self.T)
        A.edge = EDGE if i else FIRST_EDGE
        return A

    def law(self, i, b):
        """Variance law of a tile, over the ages of the run."""
        A, seq = self.array(i, b, (0,), None), (S1412, 5, i, b)              # the devices of A are not used
        if i < 2:
            return Law(A.V, SimpleNamespace(tp=A.tp, tn=A.tn, p=A.p, q=A.q, C=A.C), self.T, LAW_DRAWS, seq)
        L, V = SignedLaw.__new__(SignedLaw), np.concatenate([A.V, np.clip(A.V.reshape(ROWS, -1, M).mean(axis=2), -1, 1)], axis=1)
        Law1712.__init__(L, SimpleNamespace(V=V, tp=A.tp, m=M, C=A.C, q=A.q, p=A.p), [(t, max(t / 2, 1.0)) for t in self.T], seq, LAW_DRAWS)
        return L

    def inputs(self, i, c, k):
        """Inputs of the whole matrix for the set c: the 768 stored ones and the 8 runs of 1000 in use; none if the codes are missing."""
        four, seven = ((S1716, 4, c, 0), (S1716, 7, c, 0)) if i == 0 else ((S1412, 4, i, 1, c), (S1412, 7, i, 1, c))
        x = self.codes(MATRICES[i][0], c, k) if i in LAST else self.seen[i]
        if x is None:
            return None
        at, rng = ss(*four).integers(0, len(x[0]), STORED), ss(*seven)
        if i in LAST:
            use = np.concatenate([rng.permutation(len(x[1]))[:1000] for _ in range(8)])
        else:
            use = (rng.integers(0, len(x[1]) - 1000 + 1, (8, 1)) + np.arange(1000)).ravel()
        return x[0][at], x[1][use]


SET = None                                                                   # the Setup, shared by the workers


def rebuild(job):
    """Every array of a matrix on one set of inputs, at every age, against the record."""
    i, c = job
    S, seen, z, tile, name = SET, Differences(), np.load(SET.run / "records" / f"m{i}_{c}.npz"), groups_of(i), NAMES[i]
    level = 127.0 if i == 2 else 1.0 if i == 0 else float(LEVELS[MATRICES[i][0]])
    U = [S.inputs(i, c, k) if k == 0 or i in LAST else None for k in range(len(S.T))]                  # the first matrices have the same inputs at every age
    moved = tried = 0
    for b, (r, _, nr, _) in enumerate(tiles_of(i)):
        g, X = np.nonzero(tile == b)[0], []
        pad = lambda v: np.concatenate([v, np.zeros((len(v), ROWS - nr))], axis=1).astype(float)  # noqa: E731,B023
        for u in U:
            X.append(None if u is None else [pad((np.rint(v[:, r:r + nr]) if i == 2 else v[:, r:r + nr]) / level) for v in u])
        if i not in LAST:
            X = X[:1] * len(S.T)
        if i == 2:                                                           # inputs at the edge between two codes
            u, first_codes = [pad(v[:, r:r + nr]) for v in U[0]], [np.rint(127 * v) for v in X[0]]
            tried += sum(int((np.abs(v % 1 - 0.5) < IN_EDGE).sum()) for v in (u[0][-TEST:], u[1]))
        for k in range(len(S.T)):
            if X[k] is not None:
                L = S.laws[i][b]
                seen.add(f"B {name}: variance of the law", L.var(X[k][0], k, 1) if i < 2 else L.variance(X[k][0], k), z["law"][k, b], LAW_TOL)
        for d in range(z["healthy"].shape[2]):
            A, s = S.array(i, b, (SEED, 1, i, c, b, d), lambda k: (SEED, 2, i, c, b, d, k)), None  # noqa: B023
            for k in range(len(S.T)):
                if X[k] is None:
                    continue
                (x, V), ms, healthy = X[k], z["ms"][k, :, d][:, g], z["healthy"][k, :, d][:, g].astype(float)
                A.renew(k)
                mine, e = A.squares(x[-TEST:])
                if i == 2 and (differ(mine, ms) & ~e).any():
                    y = other_codes(x[-TEST:], u[0][-TEST:], lambda y: not (differ(A.squares(y)[0], ms) & ~e).any())  # noqa: B023
                    if y is not None:
                        x[-TEST:] = y                                        # kept for the other arrays and ages
                        mine, e = A.squares(y)
                seen.add(f"B {name}: mean squares of the test inferences", mine, ms, ROUND, e)
                if s is None:
                    s, soft = own(mine), e.any(axis=1)[:, None, None]
                w, e = A.windows(V, s)
                if i == 2:
                    for j in np.nonzero((differ(w, healthy).any(axis=3) & ~(e | soft)).any(axis=(0, 1)))[0]:
                        on = slice(100 * j, 100 * (j + 1))
                        y = other_codes(V[on], u[1][on], lambda y: not differ(A.windows(y, s)[0][:, :, 0], healthy[:, :, j]).any())  # noqa: B023
                        if y is not None:
                            V[on] = y
                            w[:, :, [j]] = A.windows(y, s)[0]
                seen.add(f"B {name}: window sums of the healthy groups, both centres", w, healthy, ROUND, (e | soft)[..., None])
        if i == 2:
            moved += sum(int((np.rint(127 * v) != n).sum()) for v, n in zip(X[0], first_codes))
    return seen.seen, (moved, tried) if i == 2 else None, sum(u is None for u in U) if i in LAST else 0


def network(net):
    """Input codes of the classifier on the last chip at the largest age, for some images, by a pass through the network in two orders of summation: the line of the log.
    The stored images meet the read state of the renewal, the others that in use."""
    S, c, k = SET, max(sets_of(SET.run, LAST[net == "vit"])), len(SET.T) - 1
    t, rec = S.T[k], S.codes(net, c, k)
    before, role, what = max(t / 2, 1.0), 1 + 2 * AGES.index(t), f"B {'ResNet-18' if net == 'resnet' else 'transformer'}, chip {c}, {t:g} t0: input codes of the classifier by a pass through the network"
    if rec is None:
        return what, 3, 3, None, "no codes in partial/"
    rec = [rec[0][:PART], rec[1][:PART], rec[1][N_FIRST:N_FIRST + PART]]
    parts, got = [(idx[:PART], state) for idx, state in zip(S.images[net], (0, 1, 1))], ([], [])
    if net == "resnet":
        seq = (S.seed17, 9, 1, c)
        chip = c1412.Chip(S.net, S.R, seq, t, role)
        G = c17.chip_state(S.net, seq, before, role), chip.G
        for o, order in enumerate((None, 1)):
            for idx, state in parts:
                chip.G = G[state]

                def product(n, inp):
                    if n == "linear":
                        got[o].append(np.rint(S.R.dac(n, inp) * 255))        # noqa: B023
                    return chip.layer(n, inp, None, order)                   # noqa: B023
                S.net.run(S.net.x(idx), product)
    else:
        N, G, gain = S.vit, ({}, {}), {}
        for n in N.names:
            d, q, p = N.devices(1, c, n), S.D[n + ".step"].astype(float), S.D[n + ".probe"] / 127.0
            for j, a in enumerate((before, t)):
                x = N.noise(1, c, n, role + j)
                G[j][n] = (read_state(d[0], d[2], a, x[0]) - read_state(d[1], d[3], a, x[1])).astype(np.float32)
            y = np.array([p[r:r + ROWS] @ G[0][n][r:r + ROWS] for r in range(0, len(p), ROWS)])
            gain[n] = N.reference(n, p) / float(np.abs(adc(y, q, 8) * q).sum())                       # factor of the matrix from the probe read of the renewal
        for o in (0, 1):
            g = [{n: N.parts(v, bool(o), 1 / 127) for n, v in x.items()} for x in G]
            for idx, state in parts:
                def layer(n, u):
                    v = N.codes(n, u)
                    if n == "head":
                        got[o].append(v)                                     # noqa: B023
                    y = sum(np.clip(np.rint(x / q), -128, 127) * q for x, q in zip(N.sums(v, g[state][n], bool(o)), S.D[n + ".step"]))           # noqa: B023
                    return y * np.float32(gain[n] * N.a[n] * N.big[n] / (1 - GMIN))
                N.run(idx, layer)
    d = [[float(np.abs(x - y).mean()) for x, y in zip(got[0], v)] for v in (rec, got[1], [v[:PART] for v in (*S.codes(net, c, 0), S.codes(net, c, 0)[1][N_FIRST:])])]
    bad = sum(a > max(THRICE * b, 1e-3) for a, b in zip(*d[:2]))
    return (what, 3, bad, None, f"three times {PART} images, {sum(v.size for v in rec)} codes; mean difference for stored, used and further images " + ", ".join(f"{x:.2f}" for x in d[0]) + " codes; two orders of summation "
            + ", ".join(f"{x:.2f}" for x in d[1]) + "; the codes of t0 " + ", ".join(f"{x:.2f}" for x in d[2]))


def sets_of(run, i):
    """Sets of inputs of a matrix in the records."""
    return sorted(int(p.stem.split("_")[1]) for p in (run / "records").glob(f"m{i}_*.npz"))


def work(job):
    return network(job) if isinstance(job, str) else rebuild(job)


# ---- limits and rates ----
def first_stage():
    """Numbers of the development tiles in the first stage of the ResNet-18."""
    J = json.loads((E17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    return [b for b, x in enumerate(J["blocks"]["dev"]) if x[0].startswith("layer1.")]


def limits(i, B):
    """Limits of a matrix in the sample and in every replicate, centre, share: replicate x 2, and the number of development windows."""
    if i == 0:                                                               # arrays of the first stage of the ResNet-18
        p17 = plan_of(E17)
        arm, rule = [a[0] for a in p17["arms"]].index("timed"), [r[0] for r in p17["rules"]]
        rec = [[np.load(E17 / "records" / f"cal_{b}.npz")["cal"][arm, rule.index(n)][..., :2] for b in first_stage()] for n in ("p1_shrunk", "none_shrunk")]
    else:
        rec = [[np.load(E1412 / "records" / f"dev_{i}_{c}.npz")["healthy"][o] for c in range(8)] for o in (0, 1)]
    W, out = draws(["one"] * len(rec[0]), B, SEED, 11, i), {}
    for o, name in enumerate(CENTRE):
        v = [x.reshape(-1, 2).astype(float) for x in rec[o]]
        owner = np.repeat(np.arange(len(v)), [len(x) for x in v])
        out |= {(name, s): np.stack([top(np.concatenate([x[:, a] for x in v]), owner, W, q) for a in (0, 1)], axis=1) for s, q in SHARES.items()}
    return out, len(owner)


def width(kind, ms, law, tile, k):
    """Width in use over that of t0 of every group. ms: age x group, centre at the probe; law: age x tile."""
    if kind == "t0":
        return np.ones(len(tile))
    if kind == "law":
        return np.sqrt(law[k] / law[0])[tile]
    g = np.sqrt(ms[k] / ms[0])
    return np.array([np.median(g[tile == b]) for b in range(tile.max() + 1)])[tile]


def rates(Z, i, L, B):
    """Share of the healthy windows reported, rule, share, age or `largest`: (limits raised, as they are, lowered) x replicate."""
    tile, (T, _, nd), out = groups_of(i), Z[0]["healthy"].shape[:3], {}
    rng, sets, arrays = ss(SEED, 12, i), np.empty((B, len(Z)), int), np.empty((B, len(Z), nd), int)
    for r in range(B):                                                       # one replicate after another: the sets, then the arrays within every drawn set
        sets[r], arrays[r] = rng.integers(0, len(Z), len(Z)), rng.integers(0, nd, (len(Z), nd))
    for rule, centre, kind in RULES:
        o = CENTRE.index(centre)
        for s in SHARES:
            h = np.empty((3, T, len(Z), nd, B + 1))
            for c, z in enumerate(Z):
                for k in range(T):
                    x = np.stack([over(z["healthy"][k, o, d].astype(float), width(kind, z["ms"][:, 0, d], z["law"], tile, k)[:, None]) for d in range(nd)])
                    for a, near in enumerate(NEAR):
                        h[a, k, c] = reported(x.reshape(-1, *x.shape[2:]), L[centre, s], near, 1).reshape(nd, len(tile), B + 1).mean(axis=1)
            v = np.empty((3, T, B + 1))
            v[..., 0] = h[..., 0].mean(axis=(2, 3))
            for r in range(B):
                v[..., r + 1] = h[..., r + 1][:, :, sets[r][:, None], arrays[r]].mean(axis=(2, 3))
            out |= {(rule, s, k): v[:, k] for k in range(T)} | {(rule, s, "largest"): v.max(axis=1)}
    return out


def main():
    global SET
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    run, workers, log = Path(sys.argv[1]).resolve(), int(sys.argv[2]) if len(sys.argv) == 3 else 2, Log()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke = P["e17_21"], P["smoke"]
    T, B = e["t"], e["n_boot"]
    # A
    want = ALWAYS | ({} if smoke else FULL)
    log.item("A plan: seed, ages, replicates, level, arrays, matrices, rules, shares, correlation, runs", len(want) + 8, sum(e[k] != v for k, v in want.items()) + (T != FULL["t"][:len(T)]) + (P["sizes"] != SIZES)
             + (P["first_set"] != FIRST_SET) + (P["matrices"] != MATRICES) + (P["rules"] != RULES) + (P["shares"] != SHARES) + (P["corr"] != CORR) + (P["runs"] != [str(x.relative_to(REPO)) for x in (E17, E1412)]))
    log.item("A arrays of the plan: sets x arrays per tile and set x tiles", 4, sum(n * d * len(tiles_of(i)) != a for (i, n, d), a in zip(P["sizes"], ARRAYS)))
    H, here = cfg["input_sha256"], [f"experiments/E17.21/{x}" for x in ("E17_21_protocol.md", "independent/e1721_check.py", "E17_21_config.py", "E17_21_first_and_last.py")]
    bad = {k for k, v in H.items() if not same_version(REPO, k, v)}
    later = bad & set(here[:2]) if smoke else set()
    log.item("A hashed inputs of the run equal the files or a version of them in the history", len(H), len(bad - later), None, f"short run: {len(later)} of protocol and check written since" if later else "")
    sets = [sets_of(run, i) for i in range(len(MATRICES))]
    need = [E17 / "config.json", E1412 / "config.json"] + [E17 / "records" / f"cal_{b}.npz" for b in first_stage()] + [E1412 / "records" / f"dev_{i}_{c}.npz" for i in (1, 2, 3) for c in range(8)]
    need += [E1412 / "partial" / f"free_{MATRICES[i][0]}_1_{c}_{k}.npz" for i in LAST for c in SETS[i] for k in (0, 1)]
    need = here + [str(x.relative_to(REPO)) for x in need]
    log.item("A the plan, the development arrays and the codes of E14.12 are among the hashed inputs", len(need), len(set(need) - set(H)))
    log.item("A sets of inputs in the records", sum(map(len, sets)), sum(x != list(r)[:len(x) if smoke else None] or not x for x, r in zip(sets, SETS)) + abs(len(list((run / "records").iterdir())) - sum(map(len, sets))))
    Z, bad = [[dict(np.load(run / "records" / f"m{i}_{c}.npz")) for c in x] for i, x in enumerate(sets)], 0
    for i, x in enumerate(Z):
        nd, tile = x[0]["healthy"].shape[2] if smoke else SIZES[i][2], groups_of(i)
        shape = {"healthy": (len(T), 2, nd, len(tile), 80, 2), "ms": (len(T), 2, nd, len(tile)), "law": (len(T), tile.max() + 1)}
        bad += sum(set(z) != set(shape) or any(z[k].shape != v or not np.isfinite(z[k]).all() for k, v in shape.items()) for z in x)
    log.item("A records: names, shapes (age, centre, array, group, window, sum), finite values", sum(map(len, Z)), bad)
    # B
    SET = Setup(run, T)
    if max(T) > 1e4:
        log.item("A input codes of the classifiers after 10^4 t0 in partial/: one file per chip", 16, 16 - len(SET.kept))
    jobs = ["resnet", "vit"] + [(i, c) for i, x in enumerate(sets) for c in x]
    if workers > 1:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            done = pool.map(work, jobs, chunksize=1)
    else:
        done = [work(j) for j in jobs]
    for x in done[:2]:
        log.item(*x)
    seen = Differences()
    for x, *_ in done[2:]:
        for what, (n, bad, soft, most) in x.items():
            v = seen.seen.setdefault(what, [0, 0, 0, 0.0])
            seen.seen[what] = [v[0] + n, v[1] + bad, v[2] + soft, max(v[3], most)]
    seen.report(log)
    log.say(f"  inputs of the patch embedding at the edge between two codes, all tiles and sets: {sum(x[1][1] for x in done[2:] if x[1])}; the run has the other code in {sum(x[1][0] for x in done[2:] if x[1])}")
    missing = sum(x[2] for x in done[2:])
    log.item("B classifiers: sets and ages without input codes, not rebuilt", sum(len(sets[i]) for i in LAST) * len(T), missing)
    # C
    lim, R = [limits(i, B) for i in range(len(MATRICES))], table(run / "limits.csv")
    want = {(*MATRICES[i][:2], *k): (v[0], n) for i, (x, n) in enumerate(lim) for k, v in x.items()}
    key = lambda y: (y["network"], y["matrix"], y["centre"], y["limits"])  # noqa: E731
    rows_once(log, "C limits.csv: every row once", [key(y) for y in R], want)
    R = [y for y in R if key(y) in want]
    compare(log, "C limits.csv: limits and number of windows from the development records of E14.12 and of the first stage", [[*want[key(y)][0], want[key(y)][1]] for y in R],
            [[float(y[c]) for c in ("running_sum", "sum_of_squares", "windows")] for y in R])
    old = re.findall(r"limits of (\S+): (\d+) windows .* probe, quarter: ([\d.]+) and ([\d.]+)", LOG1412.read_text(encoding="utf-8"))
    mine = {y["matrix"]: [float(y[c]) for c in ("windows", "running_sum", "sum_of_squares")] for y in R if y["centre"] == "probe" and y["limits"] == "quarter"}
    log.item("C limits.csv: limits `quarter`, centre at the probe, in the log of E14.12", 12, abs(len(old) - 4) + sum(abs(float(a) - b) > 0.00051 for x in old for a, b in zip(x[1:], mine.get(x[0], [np.nan] * 3))))
    L = [{(y["centre"], y["limits"]): np.array([[float(y["running_sum"]), float(y["sum_of_squares"])]]) for y in R if y["matrix"] == m[1]} for m in MATRICES]
    rate, old = {}, table(E1412 / "healthy.csv")
    for i, (net, name, _) in enumerate(MATRICES):
        z = [np.load(E1412 / "records" / f"tile_{i}_{c}.npz") for c in range(*((8, 16) if net == "resnet" else (0, 8)))]
        for k, t in enumerate((1.0, 1e4)):
            for rule, centre, kind in RULES:
                wide = [width(kind, [y["ms_0"][0], y[f"ms_{k}"][0]], [y["law_0"], y[f"law_{k}"]], groups_of(i), 1)[:, None] for y in z]
                x = np.concatenate([over(y[f"healthy_{k}"][CENTRE.index(centre)].astype(float), w) for y, w in zip(z, wide)])
                rate |= {(net, name, t, rule, s): [float(reported(x, L[i][centre, s], near, 1).mean()) for near in NEAR] for s in SHARES}
    old = [y for y in old if (y["network"], y["matrix"], float(y["t_rel"]), y["rule"], y["limits"]) in rate and y["inferences"] == "100"]
    log.item("C rows of the table of E14.12, windows of 100 inferences", len(rate), abs(len(old) - len(rate)))
    mine = [rate[y["network"], y["matrix"], float(y["t_rel"]), y["rule"], y["limits"]] for y in old]
    between(log, "C records of E14.12 with the limits of limits.csv: healthy windows as in its table", np.array(mine).T, [float(y["reported"]) for y in old], SINGLE)
    # D
    val, size = {}, {}
    for i, (net, name, _) in enumerate(MATRICES):
        n = len(Z[i]) * Z[i][0]["healthy"].shape[2] * len(tiles_of(i))
        size[name] = [n, n // len(tiles_of(i)) * len(groups_of(i))]
        val |= {(net, name, k if k == "largest" else T[k], rule, s): v for (rule, s, k), v in rates(Z[i], i, lim[i][0], B).items()}
    R = table(run / "healthy.csv")
    key = lambda y: (y["network"], y["matrix"], y["t_rel"] if y["t_rel"] == "largest" else float(y["t_rel"]), y["rule"], y["limits"])  # noqa: E731
    rows_once(log, "D healthy.csv: every row once", [key(y) for y in R], val)
    R = [y for y in R if key(y) in val]
    compare(log, "D healthy.csv: arrays and groups", [size[y["matrix"]] for y in R], [[float(y["arrays"]), float(y["groups"])] for y in R])
    if not smoke:
        log.item("D arrays of every matrix as in the protocol", 4, sum(size[m[1]][0] != a for m, a in zip(MATRICES, ARRAYS)))
    between(log, "D healthy.csv: healthy windows reported with their intervals", np.moveaxis(np.array([ends(val[key(y)], e["level"]) for y in R]), 1, 0), [[float(y[c]) for c in ("reported", "lo", "hi")] for y in R], SINGLE)
    est, R = {f"P{i + 1}": val[net, name, "largest", best, "quarter"] - e["kept"] for i, (net, name, best) in enumerate(MATRICES)}, table(run / "primary.csv")
    bad = sum(any(w not in y["claim"] for w in (net, name, f"width {best}", "limits quarter", "largest")) for y, (net, name, best) in zip(R, MATRICES))
    log.item("D primary.csv: every claim once, in order, with its matrix, width, limits and ages", len(est), int([y["id"] for y in R] != list(est)) + bad)
    if [y["id"] for y in R] == list(est):
        pv = np.array([[max(2 / B, min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) for d in np.round(v[:, 1:], 9)] for v in est.values()])          # shares that differ by less than 1e-9 are equal
        between(log, "D primary.csv: estimates and intervals", np.moveaxis(np.array([ends(v, e["level"]) for v in est.values()]), 1, 0), [[float(y[c]) for c in ("estimate", "lo", "hi")] for y in R], SINGLE)
        between(log, "D primary.csv: p values, Holm", np.stack([np.stack([p, holm(p)], axis=1) for p in (pv.min(axis=1), pv[:, 1], pv.max(axis=1))]), [[float(y[c]) for c in ("p_at_most", "p_holm")] for y in R])
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
