#!/usr/bin/env python3
"""Independent check of an E17.17 run, written from experiments/E17.17/E17_17_protocol.md and the plan; the experiment code is not used. Networks, devices,
arrays and laws are those of the checks of E17, E17.12, E17.16, E18 and E18.4.

  A  plan against the protocol, hashed inputs, the tiles drawn again and their share of the group checks, files, names and shape of the records, group with
     the fault, inputs of the design (a sum of single precision at the edge between two input codes can give the next code)
  B  the first layer of the ResNet-18, whose inputs are the images, on every chip at every renewal from the seeds: mean squares of the 32 and of the 256 test
     inferences, comparison with the products without and with every fault, windows at the three positions without and with every fault for both centres,
     the laws. The inputs are kept in single precision: a sum within 1e-5 steps of the edge between two codes can fall to either side, and every value that
     differs has to come from such a sum
  C  one chip of each network through a network of its own at one renewal and position, in two orders of summation: images classified right, and every
     record of every third tile (of every tile in a short run) from the inputs computed here. Rounding moves a sum at an edge and every later layer passes
     the step on, so these are compared by size, per stage or depth: the median departure from the run may be three times that between the two orders, or
     the precision of single values where the orders agree
  D  every table from the records, with intervals, p values and Holm. A window within rounding of its limit can fall to either side, and so can a summed
     weight that reaches the share of the matched limits

    python experiments/E17.17/independent/e1717_check.py results/E17.17/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.10", "E17.11", "E17.12", "E17.16", "E18", "E18.4")]
import e17_check as c17  # noqa: E402
import e1716_check as c1716  # noqa: E402
from e17_check import GMIN, adc, draws, drift_exponent, read_state, s_prog, set_bit, ss  # noqa: E402
from e1711_check import LIMIT, Log, between, compare, hashes, plan_of, rows_once, table  # noqa: E402
from e1712_check import Differences, Law, ends, own, top  # noqa: E402
from e1716_check import shapes  # noqa: E402
from e184_check import SignedLaw  # noqa: E402

# ---- the protocol ----
RUNS = {"E17": "results/E17/20261224_2358", "E18": "results/E18/20261228_0318", "E18.6": "results/E18.6/20261230_0035", "E17.15": "results/E17.15/20261230_0054"}
FULL = {"chips_resnet": 8, "chips_first": 32, "chips_vit": 8, "n_boot": 1000}
ALWAYS = {"seed_base": 20261470, "first_chip_resnet": 24, "first_chip_vit": 8, "per_matrix_resnet": 4, "per_matrix_vit": 2, "first_image_resnet": 9628, "first_image_vit": 3384,
          "alpha_window": 0.01, "alpha_check": 0.001, "level_kept": 0.01, "claim": 0.9, "t_primary": 1e4, "level": 0.95}
RENEWALS, POSITIONS, POLICIES, CORR = [1.0, 5e3, 5e5], [1.0, 1.5, 2.0], ["recommended", "median", "fixed", "constant"], 0.65
SHARES = {"full": [0.005, 0.005, 0.001], "quarter": [0.00125, 0.00125, 0.00025]}                     # running sum, sum of squares, largest single inference
NINE = ["data_line_open"] + [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)]
THIRTEEN = ["data_line_open", "data_pair_open", "data_group8_stuck", "checksum_line_open", "checksum_device_stuck"] + NINE[1:]          # those of E17.15, in its order
NUMBERS = [256, 128, 64, 32, 16, 8]                                          # test inferences in the records of E17.15
ROWS, M, STORED, TEST, FEW, WINDOW, DRAWS = 128, 16, 768, 256, 32, 100, 16   # DRAWS: of a law, as in E17.2 and E18
FIRST, SEED14 = "conv1", 20261236                                            # first layer of the ResNet-18; seed of the permutation of its images
AGAIN = {"resnet": (27, 2, 1), "vit": (12, 1, 2)}                            # chip, renewal and position of part C in a formal run
SOME = 3                                                                     # of its tiles every third

# ---- what may differ ----
SINGLE = 1e-5                     # values from inputs and sums of 32 bits; tables of 64 bits are compared as in the check of E17.11
EDGE = 1e-5                       # a sum of 32 bits is at the edge between two codes if it is less than this from it, in steps
LAW = 1e-4                        # width of a law: two integrations, as in the checks of E17.2 and E17.12
CODES = 1e-4                      # share of the input codes of a tile that a sum of single precision at an edge may move by a step, as in the check of E18
THRICE, TIE = 3.0, 1e-9           # part C: departure from the run over that between two orders of summation; part D: a summed weight this close to its share


# ---- an array ----
def three(z):
    """Per window of 100 inferences: largest magnitude of the running sum and sum of squares, both over 100, and the largest magnitude: window x column x 3."""
    z = z.reshape(-1, WINDOW, z.shape[1])
    return np.stack([np.abs(np.cumsum(z, axis=1)).max(axis=1) / WINDOW, (z * z).sum(axis=1) / WINDOW, np.abs(z).max(axis=1)], axis=-1)


def at_edge(y, q):
    x = y / q
    return np.abs(x - np.floor(x) - 0.5) < EDGE


class Renewed:
    """An array at a renewal and after it. V: stored values with the checksum columns, d: devices of both polarities (programmed value, exponent), tp: targets of
    the positive ones, q: converter step, p: probe, over: input over that of the probe, z: draws of the reads of the probe, of the test inferences and in use."""

    def __init__(self, V, d, tp, q, p, over, z):
        self.V, self.d, self.tp, self.q, self.p, self.over = V, d, tp, q, p, over
        self.K = V.shape[1] // (M + 1)
        self.C, self.z = self.K * M, [z[0], CORR * z[0] + math.sqrt(1 - CORR ** 2) * z[1], z[2]]

    def state(self, t, e):
        return [read_state(*self.d[k], t, e[k]) for k in (0, 1)]

    def codes(self, y):
        """Codes of the data columns and of the checksum columns, and the groups of every inference with a sum at an edge."""
        C = y.shape[1] - y.shape[1] // (M + 1)
        return adc(y[:, :C], self.q, 8), adc(y[:, C:], self.q / 4, 10), at_edge(y[:, :C], self.q).reshape(len(y), -1, M).any(axis=2) | at_edge(y[:, C:], self.q / 4)

    def residual(self, cd, ck):
        """Checksum output minus the mean of the group."""
        return (ck / 4 - cd.reshape(len(cd), -1, M).mean(axis=2)) * self.q

    def broken(self, x, S, f, at, cd, ck):
        """Codes of the 16 data columns and of the checksum column of the group with the fault f, and the inferences in which a changed sum lies at an edge."""
        g, j1 = at["g"], at["j1"]
        cols, cg, kg = np.r_[g * M:(g + 1) * M, self.C + g], cd[:, g * M:(g + 1) * M].copy(), ck[:, [g]].copy()
        if f.startswith("adc"):
            cg[:, j1] = set_bit(cg[:, j1], int(f[4]), int(f[6]))
            return cg, kg, np.zeros(len(x), bool)
        i, j = slice(None), np.array([M if f.startswith("checksum") else j1])
        if f.endswith("stuck"):
            i, j = (at["i8"], at["j8"]) if f == "data_group8_stuck" else (np.array([at["i1"]]), j)
        on = np.unique(j)                                                    # columns of the group that change
        G = [s[:, cols[on]].copy() for s in S]
        if f.endswith("open"):
            for k in (0, 1) if f == "data_pair_open" else (at["pol"],):
                G[k][:] = 0
        else:
            v = self.tp[i, cols[j]]
            G[0][i, np.searchsorted(on, j)] = np.where(v - GMIN < 1 - v, 1.0, GMIN)                    # the end of the range that is further away
        y = x @ (G[0] - G[1])
        if on[0] == M:
            return cg, adc(y, self.q / 4, 10), at_edge(y[:, 0], self.q / 4)
        cg[:, on] = adc(y, self.q, 8)
        return cg, kg, at_edge(y, self.q).any(axis=1)

    def renewal(self, r, x, at):
        """x: the 256 test inferences. Mean squares of the first 32 around the probe and of all around zero; largest error of a column of every group in the
        comparison of the first 32 with their products, over the median of the columns of its kind, and that of the group with every fault. soft: what a sum at
        an edge can have moved."""
        S0, S1, C, K, g = self.state(r, self.z[0]), self.state(r, self.z[1]), self.C, self.K, at["g"]
        pd, pk, ep = self.codes(self.p[None] @ (S0[0] - S0[1]))
        td, tk, et = self.codes(x @ (S1[0] - S1[1]))
        self.P = self.residual(pd, pk)
        res, a = self.residual(td, tk), self.over(x)
        out = {"ms": ((res - a[:, None] * self.P) ** 2)[:FEW].mean(axis=0), "ms_zero": (res ** 2).mean(axis=0)}
        W = self.V[:, :C] * (1 - GMIN)
        W = np.concatenate([W, W.reshape(ROWS, K, M).mean(axis=2)], axis=1)
        exact, ref = x[:FEW] @ W, np.abs(self.p @ W[:, :C]).sum()

        def level(pd, cd, ck):
            err = np.sqrt(((ref / np.abs(pd * self.q).sum() * self.q * np.concatenate([cd, ck / 4], axis=1)[:FEW] - exact) ** 2).mean(axis=0))
            err = np.concatenate([err[:C] / np.median(err[:C]), err[C:] / np.median(err[C:])])
            return np.maximum(err[:C].reshape(K, M).max(axis=1), err[C:])
        put = lambda whole, part, m: np.concatenate([whole[:, :g * m], part, whole[:, (g + 1) * m:]], axis=1)  # noqa: E731
        out["level"], F, e = level(pd, td, tk), [], []
        for f in THIRTEEN:
            bp, bt = self.broken(self.p[None], S0, f, at, pd, pk), self.broken(x, S1, f, at, td, tk)
            F.append(level(put(pd, bp[0], M), put(td, bt[0], M), put(tk, bt[1], 1))[g])
            e.append(bool(bp[2].any() or bt[2][:FEW].any()))
        out["level_f"], few = np.array(F), bool(ep.any() or et[:FEW].any())
        self.soft = {"ms": few, "ms_zero": bool(et.any()), "level": few, "level_f": few | np.array(e)}
        return out

    def use(self, t, X, at, s, s_zero):
        """Windows at the age t over the widths s (centre at the probe) and s_zero (centre zero): the healthy groups, and the group with every fault; and the
        windows that a sum at an edge can have moved."""
        S, g = self.state(t, self.z[2]), at["g"]
        cd, ck, e = self.codes(X @ (S[0] - S[1]))
        res, a, B = self.residual(cd, ck), self.over(X)[:, None], [self.broken(X, S, f, at, cd, ck) for f in NINE]
        F = np.concatenate([self.residual(b[0], b[1]) for b in B], axis=1)
        out = {"healthy": three((res - a * self.P) / s), "zero": three(res / s_zero)[..., :2], "faulty": three((F - a * self.P[:, [g]]) / s[g]), "faulty_zero": three(F / s_zero[g])[..., :2]}
        e, ef = [v.reshape(-1, WINDOW, v.shape[1]).any(axis=1) for v in (e, np.stack([b[2] for b in B], axis=1))]
        ef = ef | e[:, [g]]
        return out, {"healthy": e | self.soft["ms"], "zero": e | self.soft["ms_zero"], "faulty": ef | self.soft["ms"], "faulty_zero": ef | self.soft["ms_zero"]}

    def every(self, r, t, x, X, at, laws, i):
        """Every record of the array at the i-th renewal with the inputs in use at one position."""
        out = self.renewal(r, x[-TEST:], at)
        out |= self.use(t, X, at, own(out["ms"]), own(out["ms_zero"]))[0]
        return out | {"law": np.array([laws[0].variance(v, i) for v in (x[-TEST:][:FEW], x)]), "law_t0": np.array([laws[1].variance(v, 0) for v in (x[-TEST:][:FEW], x)])}


# ---- the networks ----
class ResNet(c1716.ResNet):
    """The ResNet-18 of E17 with the images, tiles and renewals of this experiment."""

    def __init__(self, run, tiles, e, renewals):
        super().__init__(run, tiles, e, None)
        order, a = ss(SEED14, 1).permutation(len(self.net.y)), e["first_image_resnet"]
        self.images, self.renewals, self.first = (order[a:a + self.n], order[a + self.n:]), renewals, [x[0] for x in tiles].index(FIRST)
        self.runs, self.long = self.p17["e15"]["eval_runs"]
        self.old = [{tuple(x[:3]) for x in self.J["blocks"][k]} for k in ("dev", "use")]
        self.names = [(n, v.shape) for n, v in self.net.V.items() if n != "linear"]

    def positions(self, c, b):
        """Of the stored inputs and of those in use, counted through the images."""
        k, seed = math.prod(self.hw[self.tiles[b][0]]), self.e["seed_base"]
        return ss(seed, 4, c, b).integers(0, self.n * k, STORED), (ss(seed, 7, c, b).integers(0, len(self.images[1]) * k - self.long + 1, (self.runs, 1)) + np.arange(self.long)).ravel()

    def of_images(self):
        """Inputs of the first layer for all stored images and all images in use: no chip is needed."""
        nr = self.tiles[self.first][3]
        return [np.concatenate([self.net.cols(FIRST, self.ranges.dac(FIRST, self.net.x(idx[lo:lo + 50])))[0][:, :nr] for lo in range(0, len(idx), 50)]) for idx in self.images]

    def through(self, c, i, j, on, turned):
        """Inputs of the tiles `on` on chip c, stored at the i-th renewal and in use at the j-th position after it, and the classes of the images in use.
        turned: the rows of every tile are summed in the opposite order."""
        net, R, seq, out = self.net, self.ranges, (self.p17["e17"]["seed_base"], 9, 1, c), []
        G = c17.chip_state(net, seq, self.renewals[i], 1 + 2 * i)
        gain = c17.gain_of(R, G)
        for u, idx in enumerate(self.images):
            if u:
                G = c17.chip_state(net, seq, self.renewals[i] * POSITIONS[j], 2 + 2 * i)
            pos, lo, scores = {b: self.positions(c, b)[u] for b in on}, [0], []
            X = {b: np.zeros((len(pos[b]), ROWS), np.float32) for b in on}
            parts = {n: [np.ascontiguousarray(g[r:r + ROWS][::-1]) if turned else g[r:r + ROWS] for r in range(0, len(g), ROWS)] for n, g in G.items()}

            def product(n, inp):
                v, h, w = net.cols(n, R.dac(n, inp))
                for b in on:
                    if self.tiles[b][0] == n:
                        k, (r, nr) = pos[b] - lo[0] * h * w, (self.tiles[b][1], self.tiles[b][3])     # noqa: B023
                        at = np.nonzero((k >= 0) & (k < len(v)))[0]
                        X[b][at, :nr] = v[k[at], r:r + nr]                    # noqa: B023
                y = sum(adc((np.ascontiguousarray(v[:, r:r + ROWS][:, ::-1]) if turned else v[:, r:r + ROWS]) @ g, R.q[n][m], 8) * R.q[n][m]
                        for m, (r, g) in enumerate(zip(range(0, v.shape[1], ROWS), parts[n])))        # noqa: B023
                return (y * (gain[n] * R.a[n] * net.big[n] / (1 - GMIN))).astype(np.float32), h, w
            for lo[0] in range(0, len(idx), 50):
                scores.append(net.run(net.x(idx[lo[0]:lo[0] + 50]), product))
            out.append(X)
        return out[0], out[1], np.concatenate(scores).argmax(axis=1)

    def renewed(self, b, c, i):
        A, rng = self.array(b, c), ss(self.e["seed_base"], 2, 0, b, c, i)
        return Renewed(A.V, A.d, A.tp, A.q, A.p, lambda x: x.sum(axis=1) / A.p.sum(), [rng.standard_normal((2,) + A.tp.shape) for _ in range(3)])

    def law(self, b):
        """Laws of a tile for the end of every interval, and at the renewals, of which the first is t0."""
        if b not in self.laws:
            self.laws[b] = [Law(self.array(b, 0), [(p * r, r) for r in self.renewals], (self.e["seed_base"], 5, 0, b), DRAWS) for p in (POSITIONS[-1], POSITIONS[0])]
        return self.laws[b]

    def depth(self, b):
        return "first layer" if self.tiles[b][0] == FIRST else self.tiles[b][0].split(".")[0]

    def labels(self):
        return self.net.y[self.images[1]]

    def drawn(self, per, blocks=None):
        """The tiles of the plan: full ones, the first of a permutation of those of a matrix that are left, then every tile that is not full."""
        full, rest, seed = [], [], self.e["seed_base"]
        for m, (n, (R, C)) in enumerate(self.names[1:]):                     # counted without the first layer
            full += chosen(n, R, C, "resnet", self.old, per, ss(seed, 0, m))
        for n, (R, C) in self.names:
            rest += [(n, *t) for t, whole in zip(*shapes("resnet", R, C)) if not whole]
        return full + rest


class Transformer(c1716.Transformer):
    """The transformer of E18 with the images, tiles and renewals of this experiment."""

    def __init__(self, run, tiles, e, renewals):
        super().__init__(run, tiles, e, None)
        order, a, n = ss(self.R.seed, 0).permutation(len(self.net.y)), e["first_image_vit"], self.R.e["n_store"]
        self.images, self.renewals = (order[a:a + n], order[a + n:a + n + self.R.e["n_use"]]), renewals
        self.old = [set(self.net.tiles[0]), set(self.net.tiles[1])]

    def through(self, c, i, j, on, turned):
        """As that of the ResNet-18; the inputs are codes of the input converter."""
        net, r, G, gain, seed, out = self.net, self.renewals[i], {}, {}, self.e["seed_base"], []
        for n in net.names:
            d = net.devices(1, c, n)
            G[n] = [(read_state(d[0], d[2], a, z[0]) - read_state(d[1], d[3], a, z[1])).astype(np.float32) for a, z in ((r, net.noise(1, c, n, 1 + 2 * i)), (r * POSITIONS[j], net.noise(1, c, n, 2 + 2 * i)))]
            q, p = self.D[n]["q"].astype(float), self.D[n]["p"]
            y = adc(np.array([p[k:k + ROWS] @ G[n][0][k:k + ROWS] for k in range(0, len(p), ROWS)]), q, 8) * q
            gain[n] = net.reference(n, p) / float(np.abs(y).sum())           # factor of the matrix from the probe read of the renewal
        runs, long = self.R.runs[1]
        for u, (key, some, size) in enumerate(((4, STORED, 1), (7, runs, long))):
            pos = {b: (ss(seed, key, c, b).integers(0, len(self.images[u]) * 65 - size + 1, (some, 1)) + np.arange(size)).ravel() for b in on}
            g, done, X = {n: net.parts(G[n][u], turned, 1 / 127) for n in net.names}, dict.fromkeys(net.names, 0), {b: np.zeros((len(pos[b]), ROWS), np.int8) for b in on}

            def layer(n, v):
                k, lo = net.codes(n, v), done[n]                              # noqa: B023
                done[n] = lo + len(k)                                         # noqa: B023
                for b in on:
                    m, r0, _, nr, _ = self.tiles[b]
                    if m == n:
                        at = np.nonzero((pos[b] >= lo) & (pos[b] < lo + len(k)))[0]                    # noqa: B023
                        X[b][at, :nr] = k[pos[b][at] - lo, r0:r0 + nr]        # noqa: B023
                y = sum(np.clip(np.rint(x / q), -128, 127) * q for x, q in zip(net.sums(k, g[n], turned), self.D[n]["q"]))                       # noqa: B023
                return y * np.float32(gain[n] * net.a[n] * net.big[n] / (1 - GMIN))
            scores = net.run(self.images[u], layer)
            out.append({b: v / 127.0 for b, v in X.items()})
        return out[0], out[1], scores.argmax(axis=1)

    def whole(self, b):
        """Stored values of a tile with its checksum columns, converter step and probe; rows that are missing hold no value."""
        V, q, p = self.values(b)
        return np.concatenate([V, np.clip(V.reshape(ROWS, -1, M).mean(axis=2), -1, 1)], axis=1), q, p

    def renewed(self, b, c, i):
        (n, r, k, nr, nc), (A, q, p), seed = self.tiles[b], self.whole(b), self.e["seed_base"]
        tp, tn = GMIN + (1 - GMIN) * np.maximum(A, 0), GMIN + (1 - GMIN) * np.maximum(-A, 0)
        z = np.random.default_rng(np.random.SeedSequence([seed, 1, 1, b, c]).spawn(3)[0]).standard_normal((4,) + A.shape)
        d = [[np.maximum(g + s_prog(g) * z[u], 0), drift_exponent(g, z[2 + u])] for u, g in enumerate((tp, tn))]
        of, at, rng = self.net.devices(1, c, n), (slice(r, r + nr), slice(k, k + nc)), ss(seed, 2, 1, b, c, i)
        for u in (0, 1):                                                     # the data columns are the devices of the chip
            for w in (0, 1):
                d[u][w][:nr, :nc] = of[u + 2 * w][at]
        z = [rng.standard_normal((2,) + A.shape) for _ in range(3)]
        for role, x in ((1, z[0]), (2, z[2])):                                # and have its read states; rows that are missing have none
            x[:, :, :nc] = 0
            x[:, :nr, :nc] = self.net.noise(1, c, n, role + 2 * i)[(slice(None), *at)]
        return Renewed(A, [tuple(x) for x in d], tp, q, p, lambda x: x @ np.sign(p) / np.abs(p).sum(), z)

    def law(self, b):
        if b not in self.laws:
            (A, q, p), self.laws[b] = self.whole(b), []
            for pos in (POSITIONS[-1], POSITIONS[0]):
                L = SignedLaw.__new__(SignedLaw)
                Law.__init__(L, SimpleNamespace(V=A, tp=GMIN + (1 - GMIN) * np.maximum(A, 0), m=M, C=A.shape[1] - A.shape[1] // (M + 1), q=q, p=p), [(pos * r, r) for r in self.renewals],
                             (self.e["seed_base"], 5, 1, b), DRAWS)
                self.laws[b].append(L)
        return self.laws[b]

    def labels(self):
        return self.net.y[self.images[1]]

    def drawn(self, per, blocks=None):
        """Full tiles as in the ResNet-18, then one tile of every other shape of every matrix, drawn for the matrix and the shape."""
        full, rest, seed = [], [], self.e["seed_base"]
        for m, n in enumerate(self.net.names[1:-1]):                         # the matrices of the blocks, counted among themselves
            if blocks and n.split(".")[1] not in blocks:
                continue
            R, C = self.net.V[n].shape
            full += chosen(n, R, C, "vit", self.old, per, ss(seed, 0, m))
            for shape in ((ROWS, 64), (64, ROWS), (64, 64)):
                some = [t for t in shapes("vit", R, C)[0] if t[2:] == shape]
                rest += [(n, *some[int(ss(seed, 0, m, *shape).integers(len(some)))])] if some else []
        return full + rest


def chosen(n, R, C, net, old, per, rng):
    """Full tiles of a matrix: from those that neither the development arrays nor the earlier evaluation had; if they are too few, from those that the development
    arrays did not have, else from all."""
    pool = [t for t, whole in zip(*shapes(net, R, C)) if whole]
    for used in (old[0] | old[1], old[0], set()):
        left = [t for t in pool if (n, *t[:2]) not in used]
        if len(left) >= min(per, len(pool)):
            return [(n, *t) for t in sorted(left[i] for i in rng.permutation(len(left))[:per])]


# ---- records ----
def kinds(K):
    return {"healthy": (3, 80, K, 3), "zero": (3, 80, K, 2), "faulty": (3, 80, 9, 3), "faulty_zero": (3, 80, 9, 2), "ms": (K,), "ms_zero": (K,), "level": (K,), "level_f": (13,),
            "law": (2,), "law_t0": (2,), "group": ()}


def load(run, name, chips, ages, tiles, on, wide=None):
    """Records of the tiles `on`: key: tile: renewal x chip x ..; images classified right: renewal x chip x position; names, shapes and values that are not as
    the protocol has them. ages: numbers of the renewals; wide: the tiles whose windows are kept, if not all."""
    rec, right, bad = {k: {} for k in kinds(1)}, np.zeros((len(ages), len(chips), 3), int), 0
    for a, i in enumerate(ages):
        for ci, c in enumerate(chips):
            with np.load(run / "records" / f"{name}_{c}_{i}.npz") as z:
                if set(z.files) != {f"{k}_{b}" for b in on for k in kinds(1)} | {"right"}:
                    return None, None, 1
                right[a, ci] = z["right"]
                for b in on:
                    for k, shape in kinds(tiles[b][4] // M).items():
                        v = z[f"{k}_{b}"]
                        if v.shape != shape or not np.isfinite(v).all():
                            bad += 1
                            continue
                        if v.ndim < 3 or wide is None or b in wide:
                            rec[k].setdefault(b, np.zeros((len(ages), len(chips), *shape), v.dtype))[a, ci] = v
    return rec, right, bad


# ---- tables ----
class Side:
    """A network in the tables: part, shape and weights of its tiles, group checks per image of every part and shape, replicates of the development tiles,
    of the tiles in use within every part and shape, and of the chips."""

    def __init__(self, k, name, X, tiles, chips, e, smoke):
        self.k, self.name, self.X, self.tiles, self.chips, self.B, seed = k, name, X, tiles, chips, e["n_boot"], e["seed_base"]
        self.blocks = {x[0].split(".")[1] for x in tiles} if smoke and name == "vit" else None        # a short run has some blocks of the transformer
        self.checks, of = {}, {}
        for m, ((R, C), part, places) in X.matrices.items():
            if self.blocks and m.split(".")[1] not in self.blocks:
                continue
            for t, whole in zip(*shapes(name, R, C)):
                q = (part, "full" if whole else f"{t[2]}x{t[3]}")
                self.checks[q], of[m, t[2:]] = self.checks.get(q, 0) + math.ceil(t[3] / M) * places, of.get((m, t[2:]), 0) + 1
        self.label = [(X.matrices[x[0]][1], "full" if x[3] == ROWS and (name == "resnet" or x[4] == ROWS) else f"{x[3]}x{x[4]}") for x in tiles]
        same = [(x[0], x[3:]) for x in tiles]
        self.tw = np.array([of[x] / same.count(x) for x in same])            # tiles of the matrix and shape over those measured
        self.parts, self.K = list(dict.fromkeys(p for p, _ in self.label)), np.array([x[4] // M for x in tiles])
        self.on = {p: [b for b, x in enumerate(self.label) if x[0] == p] for p in self.parts}
        self.dev = development(name, X)
        self.Wd, self.Wt, self.Wc = [draws(v, self.B, seed, 11, k, j) for j, v in enumerate(([x[0] for x in self.dev], [f"{p} {s}" for p, s in self.label], ["chip"] * len(chips)))]
        self.L = {}
        for p in self.parts:
            at = [b for b, v in enumerate(self.dev) if v[0] == p]
            for centre, j in (("probe", 1), ("zero", 2)):
                owner = np.repeat(at, [self.dev[b][j][..., 0].size for b in at])
                for lim, shares in SHARES.items():                               # replicate x sums
                    self.L[centre, lim, p] = np.stack([top(np.concatenate([self.dev[b][j][..., s].ravel() for b in at]), owner, self.Wd, a) for s, a in zip(range(self.dev[at[0]][j].shape[-1]), shares)], axis=1)
            self.L["check", p] = top(np.concatenate([self.dev[b][3].ravel() for b in at]), np.repeat(at, [self.dev[b][3].size for b in at]), self.Wd, e["alpha_check"])

    def over_chips(self, v, W=None):
        """replicate x .. x chip: mean over the chips of every replicate."""
        W = self.Wc if W is None else W
        return (v * W.reshape(len(W), *[1] * (v.ndim - 2), -1)).sum(axis=-1) / W.sum(axis=1).reshape(-1, *[1] * (v.ndim - 2))

    def healthy(self, h, W=None):
        """Rates from the shares of the tiles (.. x replicate x tile): every part and shape, all tiles of a part, the network over its full tiles and over all;
        shapes and parts with their group checks per image."""
        W, out = self.Wt if W is None else W, {}
        for key in dict.fromkeys(self.label):
            at = np.array([x == key for x in self.label])
            out[key] = (h * W)[..., at].sum(axis=-1) / W[:, at].sum(axis=1)
        for p in self.parts:
            some = [k for k in self.checks if k[0] == p]
            out[p, "all"] = sum(out[k] * self.checks[k] for k in some) / sum(self.checks[k] for k in some)
        for q in ("full", "all"):
            w = {p: sum(v for k, v in self.checks.items() if k[0] == p and q in ("all", k[1])) for p in self.parts}
            out["network", q] = sum(out[p, q] * w[p] for p in self.parts) / sum(w.values())
        return out

    def faulty(self, f):
        """Mean over the tiles (.. x replicate x tile), each with the tiles of its matrix and shape that it stands for."""
        W = self.Wt * self.tw
        return (f * W).sum(axis=-1) / W.sum(axis=1)


def development(name, X):
    """Per development tile: part; windows at t0 around the probe over widths from 32 test inferences (chip x window x group x 3); windows around zero over
    widths from 256 (.. x 2); errors of the comparison of 32 test inferences with their products (chip x group)."""
    out, m = [], NUMBERS.index(FEW)
    if name == "resnet":
        r, rules = REPO / RUNS["E17"], [a[0] for a in X.p17["rules"]]
        arm = [a[0] for a in X.p17["arms"]].index("timed")
        for b, x in enumerate(X.J["blocks"]["dev"]):
            cal = np.load(r / "records" / f"cal_{b}.npz")["cal"][arm]
            out.append([x[0].split(".")[0], cal[rules.index("p1_shrunk")].astype(float), cal[rules.index("none_shrunk")][..., :2].astype(float)])
    else:
        for b, x in enumerate(X.net.tiles[0]):
            with np.load(REPO / RUNS["E18.6"] / "records" / f"dev_{b}.npz") as z:
                out.append([x[0].split(".")[-1], z["cal_probe"].astype(float), z["cal_zero"][..., :2].astype(float)])
    for b, v in enumerate(out):
        with np.load(REPO / RUNS["E17.15"] / "records" / f"{name}_dev_{b}.npz") as z:
            r = own(z["ms"][0, :, 0]) / own(z["ms"][0, :, m])                 # width from 256 test inferences over that from 32
            v[1] = v[1] * np.stack([r, r * r, r], axis=-1)[:, None]
            v.append(z["level"][0, :, m])
    return out


def above(x, ids, n, L):
    """Windows above one of their limits, counted per owner for the limits of every replicate, with the two sums and with the single inference as well:
    number of limits: [every limit raised by a few roundings, as it is, lowered], each replicate x owner. x: window x 2 or 3, ids: owner,
    L: replicate x 2 or 3. A window is above the limits of a replicate if one of its values has more limits below it than the rank of that replicate's."""
    u = [np.unique(L[:, j], return_inverse=True) for j in range(L.shape[1])]
    of_rank = [np.packbits(v.ravel()[None] < np.arange(len(q) + 1)[:, None], axis=1) for q, v in u]    # per number of limits below a value: the replicates, as bits
    rank = lambda y, near: np.stack([np.searchsorted(q * (1 + near), y[:, j]) for j, (q, _) in enumerate(u)], axis=1)  # noqa: E731
    r, near = rank(x, 0.0), np.zeros(len(x), bool)
    for j, (q, _) in enumerate(u):                                           # values within rounding of a limit
        near |= ((r[:, j] > 0) & (x[:, j] <= q[np.maximum(r[:, j] - 1, 0)] * (1 + LIMIT))) | ((r[:, j] < len(q)) & (x[:, j] > q[np.minimum(r[:, j], len(q) - 1)] * (1 - LIMIT)))
    near = np.nonzero(near)[0]

    def count(r, of):
        """Number of limits: owner x replicate."""
        every = (r[:, 0] == len(u[0][0])) | (r[:, 1] == len(u[1][0]))        # above every limit of one of the two sums
        some = np.nonzero(~every & (r > 0).any(axis=1))[0]
        out = {k: np.zeros((n, len(L)), np.int32) + np.bincount(of[every], minlength=n).astype(np.int32)[:, None] for k in range(2, len(u) + 1)}
        for a in range(0, len(some), 16000):
            s = some[a:a + 16000]
            owner, bits = csr_matrix((np.ones(len(s), np.uint16), (of[s], np.arange(len(s)))), shape=(n, len(s))), of_rank[0][r[s, 0]] | of_rank[1][r[s, 1]]
            for k in out:
                bits = bits | of_rank[2][r[s, 2]] if k == 3 else bits
                out[k] += owner @ np.unpackbits(bits, axis=1, count=len(L)).astype(np.uint16)                # at most 640 windows per owner
        return out
    base = count(r, ids)
    out = {k: [v.T] * 3 for k, v in base.items()}
    if len(near):
        less = count(r[near], ids[near])
        for m, lim in ((0, LIMIT), (2, -LIMIT)):
            for k, v in count(rank(x[near], lim), ids[near]).items():
                out[k][m] = (base[k] - less[k] + v).T
    return out


def each(v, f):
    """f of the three versions of a count; versions that are one array are computed once."""
    a = f(v[1])
    return [a if w is v[1] else f(w) for w in v]


def factor(v, owner, W, share):
    """Value that at most this share of the summed weight exceeds, per replicate: [a sum that reaches the share within rounding counted as above it, as it is,
    as below it]. v: values, owner: of every value, W: replicate x owner."""
    k = np.argsort(v, kind="stable")[::-1]
    v, b, total, n = v[k], owner[k], W @ np.bincount(owner, minlength=W.shape[1]), max(int(2 * share * len(v)), 200)
    while True:
        c = np.cumsum(W[:, b[:n]], axis=1)
        i = [(c <= share * total[:, None] * (1 + tie)).sum(axis=1) for tie in (-TIE, 0.0, TIE)]
        if i[2].max() < min(n, len(v)):
            return [v[x] for x in i]
        n *= 2


def scaled(v, u):
    """Windows over other widths: chip x window x column x sums; u: width over that of the record, chip x column."""
    u = u[:, None, :, None]
    return v.astype(float) / np.concatenate([u, u * u, u], axis=-1)[..., :v.shape[-1]]


def width(rec, b, pol, i, first):
    """Width of a policy over that of the records of the i-th renewal: chip x group. The records are over the root of the mean of the mean square of the group
    and that of its array, of this renewal."""
    if pol == "constant":
        return own(rec["ms_zero"][b][0]) / own(rec["ms_zero"][b][i])
    ms, m0 = rec["ms"][b][i], rec["ms"][b][0]
    u = own(m0) / own(ms)
    if pol == "fixed":
        return u
    if pol == "median" or first:
        return u * np.median(np.sqrt(ms / m0), axis=1)[:, None]
    return u * np.sqrt(rec["law"][b][i][:, 0] / rec["law_t0"][b][0][:, 0])[:, None]                  # law for the end of the interval over that of t0, each from its 32 inputs


def tables(S, rec, windows, renewals, alpha):
    """Every share of the windows of a network; windows: those of the tiles at a renewal, read when it is its turn. Keys: policy, renewal, age, limits, number of limits, then part and tiles (rates) or fault (found); policy,
    renewal, age, number of limits (chips: tile x chip, limits `quarter` of the sample). Values: [fewest, as it is, most] x replicate."""
    B, n, nc, rates, found, chips, win = S.B, len(S.tiles), len(S.chips), {}, {}, {}, None
    Wf = S.Wt * S.tw / (S.Wt * S.tw).sum(axis=1)[:, None]                    # faults: every tile with the tiles of its matrix and shape that it stands for
    ids = {p: np.concatenate([np.repeat(np.arange(nc) + m * nc, 80 * S.K[b]) for m, b in enumerate(tb)]) for p, tb in S.on.items()}
    idf = {p: np.repeat(np.arange(len(tb) * nc * 9), 80) for p, tb in S.on.items()}                    # tile, chip, fault
    g = np.array([S.checks[x] / (k * S.label.count(x)) for x, k in zip(S.label, S.K)])                # weight of a window: the group checks that it stands for
    for (i, r), (j, pos) in ((x, y) for x in enumerate(renewals) for y in enumerate(POSITIONS)):
        win = windows(i) if j == 0 else win
        for pol in POLICIES:
            zero, u = pol == "constant", [width(rec, b, pol, i, S.tiles[b][0] == FIRST) for b in range(n)]
            H = [scaled(win["zero" if zero else "healthy"][b][0, :, j], u[b]) for b in range(n)]
            F = [np.moveaxis(scaled(win["faulty_zero" if zero else "faulty"][b][0, :, j], u[b][np.arange(nc), rec["group"][b][i]][:, None]), 2, 1) for b in range(n)]     # chip x fault x window x sums
            key, centre, some = (pol, r, r * pos), "zero" if zero else "probe", [(lim, k) for lim in SHARES for k in ((2,) if zero else (2, 3))]
            h, f = {q: np.empty((3, B + 1, n)) for q in some}, {q: np.zeros((3, 9, B + 1)) for q in [*some, ("matched", 2)]}         # f: summed over the tiles with their weights
            chips |= {(*key, k): np.empty((n, nc)) for lim, k in some if lim == "quarter"}
            for p, tb in S.on.items():
                x, y, size = np.concatenate([H[b].reshape(-1, H[b].shape[-1]) for b in tb]), np.concatenate([F[b].reshape(-1, F[b].shape[-1]) for b in tb]), np.repeat(80 * S.K[tb], nc)
                for lim in SHARES:
                    L = S.L[centre, lim, p]
                    for k, v in above(x, ids[p], len(tb) * nc, L).items():
                        for m, w in enumerate(each(v, lambda w: S.over_chips((w / size).reshape(B + 1, len(tb), nc)))):  # noqa: B023
                            h[lim, k][m][:, tb] = w
                        if lim == "quarter":
                            chips[(*key, k)][tb] = (v[1][0] / size).reshape(len(tb), nc)
                    for k, v in above(y, idf[p], len(tb) * nc * 9, L).items():
                        for m, w in enumerate(each(v, lambda w: (w.reshape(B + 1, len(tb), nc, 9) * S.Wc[:, None, :, None]).sum(axis=2) / (80 * S.Wc.sum(axis=1))[:, None, None])):  # noqa: B023
                            f[lim, k][m] += (w * Wf[:, tb, None]).sum(axis=1).T
                q = S.L[centre, "full", p][0, :2]                            # matched: one factor on the two limits `full` of the sample
                fac = factor(np.maximum(x[:, 0] / q[0], np.sqrt(x[:, 1] / q[1])), ids[p], (S.Wt[:, tb, None] * S.Wc[:, None, :] * g[tb][None, :, None]).reshape(B + 1, -1), alpha)
                uf, inv = np.unique(np.concatenate([v * (1 + near) for v, near in zip(fac, (LIMIT, 0.0, -LIMIT))]), return_inverse=True)
                for b in tb:
                    lev = np.maximum(F[b][..., 0] / q[0], np.sqrt(F[b][..., 1] / q[1])).reshape(-1, 80)                # chip and fault x window
                    hist = np.bincount((np.searchsorted(uf, lev) + np.arange(len(lev))[:, None] * (len(uf) + 1)).ravel(), minlength=len(lev) * (len(uf) + 1)).reshape(len(lev), -1)
                    share = (hist[:, ::-1].cumsum(axis=1)[:, ::-1][:, 1:][:, inv.ravel()] / 80).reshape(nc, 9, 3, B + 1)                         # windows above every factor
                    f["matched", 2] += np.einsum("cfmr,rc->mfr", share, S.Wc) / S.Wc.sum(axis=1) * Wf[:, b]
            for (lim, k), d in f.items():                                    # version x fault x replicate
                found |= {(*key, lim, k, x): d[:, a] for a, x in enumerate(NINE)} | {(*key, lim, k, "nine"): d.mean(axis=1)}
            for (lim, k), v in h.items():
                rates |= {(*key, lim, k, *q): w for q, w in S.healthy(v).items()}
    return rates, found, chips


def judge(log, run, name, key, val, columns, level):
    """A table with its intervals: every row once, every value. val: key: [fewest, as it is, most] x replicate, or x estimate and ends of the interval."""
    R = table(run / f"{name}.csv")
    rows_once(log, f"D {name}.csv: every row once", [key(x) for x in R], val)
    R = [x for x in R if key(x) in val]
    between(log, f"D {name}.csv with its intervals", np.moveaxis(np.array([v if v.shape == (3, 3) else ends(v, level) for v in (np.asarray(val[key(x)]) for x in R)]), 1, 0), [[float(x[c]) for c in columns] for x in R])
    return R


def claims(log, run, est, level):
    """primary.csv: estimates with intervals, two-sided p values of at least 2 over the replicates, Holm. est: id: [fewest, as it is, most] x replicate."""
    R, B = table(run / "primary.csv"), len(next(iter(est.values()))[1]) - 1
    log.item("D primary.csv: every claim once, in order", len(est), int([x["id"] for x in R] != list(est)))
    d = {k: np.round(v[1][1:], 12) for k, v in est.items()}                  # equal shares differ by nothing
    p = {k: max(2 / B, min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))) for k, v in d.items()}
    holm, h = {}, 0.0
    for n, k in enumerate(sorted(p, key=lambda k: p[k])):
        h = max(h, min(1.0, p[k] * (len(p) - n)))
        holm[k] = h
    R = [x for x in R if x["id"] in est]
    between(log, "D primary.csv: estimates and intervals", np.moveaxis(np.array([ends(np.asarray(est[x["id"]]), level) for x in R]), 1, 0), [[float(x[c]) for c in ("estimate", "lo", "hi")] for x in R])
    compare(log, "D primary.csv: p values, Holm", [[p[x["id"]], holm[x["id"]]] for x in R], [[float(x[c]) for c in ("p_at_most", "p_holm")] for x in R])


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log = Path(sys.argv[1]).resolve(), Log()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke, renewals, seed = P["e17_17"], P["smoke"], P["renewals"], P["e17_17"]["seed_base"]
    level, kept = e["level"], e["level_kept"]
    # A
    want = ALWAYS | ({} if smoke else FULL)
    log.item("A plan: numbers, renewals, positions, policies, shares, test inferences, faults, correlation, runs, plan of E18", len(want) + 9, sum(e[k] != v for k, v in want.items())
             + (renewals != RENEWALS[:len(renewals)] or len(renewals) < 2 if smoke else renewals != RENEWALS) + (P["positions"] != POSITIONS) + (P["policies"] != POLICIES) + (P["shares"] != SHARES)
             + (P["test_inferences"] != [FEW, TEST]) + (P["faults"] != NINE) + (P["corr"] != CORR) + (P["runs"] != list(RUNS.values())) + (P["e18"] != plan_of(REPO / RUNS["E18"])["e18"]))
    hashes(log, cfg, smoke)
    tiles = {n: [tuple(x) for x in v] for n, v in P["tiles"].items()}
    nets = {"resnet": ResNet(run, tiles["resnet"], e, renewals), "vit": Transformer(run, tiles["vit"], e, renewals)}
    chips = {n: [e[f"first_chip_{n}"] + d for d in range(e[f"chips_{n}"])] for n in nets}
    layer = chips["resnet"] + [chips["resnet"][-1] + 1 + d for d in range(e["chips_first"])]          # chips of the first layer: those of the network, then the further ones
    sides = {n: Side(k, n, X, tiles[n], chips[n], e, smoke) for k, (n, X) in enumerate(nets.items())}
    for n, X in nets.items():
        mine = X.drawn(e[f"per_matrix_{n}"], sides[n].blocks)
        log.item(f"A {n}: tiles of the plan drawn again, in their order", len(mine), len(set(mine) ^ set(tiles[n])) + int(mine != tiles[n]))
    T = table(run / "tiles.csv")
    mine = {(n, *q): [S.label.count(q), len(S.chips), v / sum(S.checks.values())] for n, S in sides.items() for q, v in S.checks.items()}
    rows_once(log, "A tiles.csv: every part and shape once", [(x["network"], x["part"], x["shape"]) for x in T], mine)
    compare(log, "A tiles.csv: tiles measured, chips, share of the group checks", [mine.get((x["network"], x["part"], x["shape"]), [0, 0, 0]) for x in T], [[float(x[k]) for k in ("tiles_measured", "chips", "share_of_the_group_checks")] for x in T])
    first = nets["resnet"].first
    files = {f"{n}_{c}_{i}.npz" for n in nets for c in chips[n] for i in range(len(renewals))} | {f"resnet_{c}_{i}.npz" for c in layer for i in range(len(renewals))} | {"design.npz"}
    there = {x.name for x in (run / "records").iterdir()}
    log.item("A records: one file per chip and renewal, and the design", len(files), len(files ^ there))
    if files - there:
        return log.end(run)
    rec, right, bad = {}, {}, 0
    for n in nets:
        rec[n], right[n], b = load(run, n, chips[n], range(len(renewals)), tiles[n], range(len(tiles[n])), [first] if n == "resnet" else [])       # the windows are read again where they are needed
        bad += b
    alone, zero, b = load(run, "resnet", layer[len(chips["resnet"]):], range(len(renewals)), tiles["resnet"], [first])
    log.item("A records: names, shapes, finite values", len(files) - 1, int(bad + b))
    if bad + b:
        return log.end(run)
    images = {n: len(X.images[1]) for n, X in nets.items()}
    log.item("A records: images classified right at most all, none on the chips of the first layer alone", sum(v.size for v in right.values()) + zero.size, int(sum((v < 0).sum() + (v > images[n]).sum() for n, v in right.items()) + (zero != 0).sum()))
    bad = sum(int(rec[n]["group"][b][i, ci]) != X.site(b, c)["g"] for n, X in nets.items() for b in range(len(tiles[n])) for ci, c in enumerate(chips[n]) for i in range(len(renewals)))
    bad += sum(int(alone["group"][first][i, ci]) != nets["resnet"].site(first, c)["g"] for ci, c in enumerate(layer[len(chips["resnet"]):]) for i in range(len(renewals)))
    log.item("A records: group with the fault", sum(len(tiles[n]) * len(chips[n]) for n in nets) * len(renewals) + alone["group"][first].size, int(bad))
    X = nets["resnet"]
    with np.load(run / "records" / "design.npz") as z:
        stored, Xd = [z[f"inputs_{b}"] if f"inputs_{b}" in z.files else None for b in range(len(tiles["resnet"]))], X.prepare()
    d = [np.abs(a - b) * (127 if x[0] == FIRST else 255) if a is not None and a.shape == b.shape else np.full(b.shape, 9.0) for a, b, x in zip(stored, Xd, tiles["resnet"])]      # in steps of the input converter
    moved = sum(int((v > 1e-3).sum()) for v in d)
    log.item("A inputs of the calibration images at the tiles of the ResNet-18", sum(v.size for v in d), sum(int((v > 1 + 1e-3).sum()) + (int((v > 1e-3).sum()) if (v > 1e-3).mean() > CODES else 0) for v in d), None,
             f"{moved} by one step of the input converter (a sum at an edge), up to {CODES:g} of a tile allowed")
    if all(v is not None for v in stored):
        X.Xd = stored                                                        # steps and probes of the arrays from the inputs that the run stores, which have just been compared
    # B
    seen, (store, use) = Differences(), X.of_images()
    for ci, c in enumerate(layer):
        z = rec["resnet"] if ci < len(chips["resnet"]) else alone
        cj, ps, at = ci if ci < len(chips["resnet"]) else ci - len(chips["resnet"]), X.positions(c, first), X.site(first, c)
        x, U = [np.zeros((len(p), ROWS)) for p in ps]
        x[:, :store.shape[1]], U[:, :use.shape[1]] = store[ps[0]], use[ps[1]]
        for i, r in enumerate(renewals):
            A = X.renewed(first, c, i)
            got = A.renewal(r, x[-TEST:], at)
            for k, v in got.items():
                seen.add(f"B first layer, every chip and renewal: {k}", v, z[k][first][i, cj], SINGLE, A.soft[k])
            for j, p in enumerate(POSITIONS):
                w, soft = A.use(r * p, U, at, own(got["ms"]), own(got["ms_zero"]))
                for k, v in w.items():
                    seen.add(f"B first layer, every chip and renewal, three positions: {k}", v, z[k][first][i, cj, j], SINGLE, soft[k][..., None])
            for k, v in (("law", [X.law(first)[0].variance(q, i) for q in (x[-TEST:][:FEW], x)]), ("law_t0", [X.law(first)[1].variance(q, 0) for q in (x[-TEST:][:FEW], x)])):
                seen.add(f"B first layer, every chip and renewal: root of {k}, from 32 and from all stored inputs", np.sqrt(v), np.sqrt(z[k][first][i, cj]), LAW)
    seen.report(log)
    del store, use
    # C
    for n, X in nets.items():
        c, i, j = (chips[n][0], len(renewals) - 1, 2) if smoke else AGAIN[n]
        ci, r, on = chips[n].index(c), renewals[i], list(range(len(tiles[n]))) if smoke else list(range(len(tiles[n])))[c % SOME::SOME]
        name, both, pred = f"C {n}, chip {c}, renewal at {r:g} t0, in use at {r * POSITIONS[j]:g} t0", [], []
        for turned in (False, True):                                         # one order after the other: the inputs of both do not fit
            x, U, p = X.through(c, i, j, on, turned)
            pred.append(p)
            both.append({b: X.renewed(b, c, i).every(r, r * POSITIONS[j], np.asarray(x[b], float), np.asarray(U[b], float), X.site(b, c), X.law(b), i) for b in on})
            del x, U
        ok, orders = [int((p == X.labels()).sum()) for p in pred], int((pred[0] != pred[1]).sum())
        log.item(f"{name}: images classified right", len(pred[0]), int(abs(ok[0] - right[n][i, ci, j]) > 2 * orders + 0.02 * len(pred[0])), None,
                 f"{ok[0]} here, {int(right[n][i, ci, j])} in the run; {orders} classes differ between two orders of summation, twice as many and 2 % allowed")
        size, z = {}, np.load(run / "records" / f"{n}_{c}_{i}.npz")
        what = {"ms": "mean squares", "ms_zero": "mean squares", "level": "comparison with the products", "level_f": "comparison with the products", "healthy": "windows", "zero": "windows", "faulty": "windows",
                "faulty_zero": "windows", "law": "laws", "law_t0": "laws"}
        for b in on:
            for k, v in both[0][b].items():
                w = z[f"{k}_{b}"]
                w = np.asarray(w[j] if w.ndim >= 3 else w, float)
                v, o = (np.sqrt(v), np.sqrt(both[1][b][k])) if k.startswith("law") else (v, both[1][b][k])
                w = np.sqrt(w) if k.startswith("law") else w
                size.setdefault((what[k], X.depth(b)), []).append([((q - w) / np.maximum(np.abs(w), 1e-9)).ravel() for q in (v, o)])
        for (k, d), v in size.items():
            a, o = float(np.median(np.concatenate([np.abs(q) for q, _ in v]))), float(np.median(np.concatenate([np.abs(q - w) for q, w in v])))                  # to the run, and between the two orders
            floor = LAW if k == "laws" else SINGLE
            log.item(f"{name}: {k}, {d}", sum(q.size for q, _ in v), int(not a <= max(THRICE * o, floor)), None, f"median relative departure from the run {a:.0e}, between two orders of summation {o:.0e}; {floor:g} where they agree")
        del both
    # D
    val, est, top_, t_p = {k: {} for k in ("rates", "found", "chips", "check", "first", "accuracy")}, {}, {}, e["t_primary"]
    del nets, X                                                              # the networks are no longer needed
    for S in sides.values():
        S.X = None
    verdict = lambda v: "exceeded" if v[1] > kept else "kept" if v[2] <= kept else "open"  # noqa: E731
    ages, words, three_ = [(r, r * p) for r in renewals for p in POSITIONS], {}, lambda v: np.repeat(np.asarray(v)[None], 3, axis=0)  # noqa: E731
    r_p = [r for r, t in ages if t == t_p][-1]
    S, both = sides["resnet"], {k: np.concatenate([rec["resnet"][k][first], alone[k][first]], axis=1) for k in ("healthy", "zero", "ms", "ms_zero")}     # the first layer on all its chips
    for n, S in sides.items():
        rates, found, per_chip = tables(S, rec[n], lambda i: load(run, n, chips[n], [i], tiles[n], range(len(tiles[n])))[0], renewals, e["alpha_window"])  # noqa: B023
        val["rates"] |= {(n, *k): ends(v, level) for k, v in rates.items()}
        val["found"] |= {(n, *k): ends(v, level) for k, v in found.items()}
        one = np.ones((1, len(S.tiles)))
        val["chips"] |= {(n, *k, c): S.healthy(v[None, :, ci], one)["network", "all"][0] for k, v in per_chip.items() for ci, c in enumerate(S.chips)}
        for pol, lim, k in {(q[0], q[3], q[4]) for q in rates}:
            v = np.array([rates[pol, r, t, lim, k, "network", "all"] for r, t in ages])               # age x version x replicate
            top_[n, pol, lim, k] = v.max(axis=0)
            words[n, pol, lim, k] = (len(ages), ages[int(v[:, 1, 0].argmax())][1], verdict(ends(v.max(axis=0), level)[1]), [verdict(ends(x, level)[1]) for x in v])
        del v
        for i, r in enumerate(renewals):                                     # comparison of the 32 test inferences with their products
            h = np.stack([(rec[n]["level"][b][i][None] > S.L["check", S.label[b][0]][:, None, None]).mean(axis=2) for b in range(len(S.tiles))], axis=1)      # replicate x tile x chip
            f = np.stack([rec[n]["level_f"][b][i][None] > S.L["check", S.label[b][0]][:, None, None] for b in range(len(S.tiles))], axis=1).astype(float)     # .. x fault
            f, part = S.over_chips(np.moveaxis(f, 3, 1)), np.array([s != "full" for _, s in S.label])
            mine = {("healthy", q): S.healthy(S.over_chips(h))["network", q] for q in ("full", "all")} | {(x, "all"): S.faulty(f[:, a]) for a, x in enumerate(THIRTEEN)}
            mine["nine", "all"] = np.mean([mine[x, "all"] for x in NINE], axis=0)
            mine["nine", "not full"] = np.mean([(f[:, THIRTEEN.index(x)] * S.Wt)[:, part].sum(axis=1) / S.Wt[:, part].sum(axis=1) for x in NINE], axis=0)                 # tiles alike
            val["check"] |= {(n, r, *q): three_(v) for q, v in mine.items()}
        val["accuracy"] |= {(n, r, r * p): [float(np.mean(right[n][i, :, j] / images[n])), float((right[n][i, :, j] / images[n]).min()), float((right[n][i, :, j] / images[n]).max())]
                            for i, r in enumerate(renewals) for j, p in enumerate(POSITIONS)}
        est[n] = [top_[n, "recommended", "quarter", 2] - kept, found["recommended", r_p, t_p, "matched", 2, "nine"] - found["constant", r_p, t_p, "matched", 2, "nine"][::-1],
                  val["check"][n, r_p, "nine", "all"] - e["claim"], top_[n, "constant", "quarter", 2] - kept]
        del rates, found, per_chip
    S = sides["resnet"]
    W1, ids = draws(["chip"] * len(layer), S.B, seed, 11, 0, 3), np.repeat(np.arange(len(layer)), 80 * S.K[first])
    for pol in ("recommended", "fixed", "constant"):
        for (i, r), (j, p) in ((x, y) for x in enumerate(renewals) for y in enumerate(POSITIONS)):
            H = scaled(both["zero" if pol == "constant" else "healthy"][i, :, j], width({k: {0: v} for k, v in both.items()}, 0, pol, i, True))
            for lim in SHARES:
                for k, v in above(H.reshape(-1, H.shape[-1]), ids, len(layer), S.L["zero" if pol == "constant" else "probe", lim, "layer1"]).items():
                    val["first"][pol, lim, k, str(r), str(r * p)] = np.stack(each(v, lambda w: (w / (80 * S.K[first]) * W1).sum(axis=1) / W1.sum(axis=1)))
    for pol, lim, k in {q[:3] for q in val["first"]}:
        val["first"][pol, lim, k, "", "largest"] = np.max([v for q, v in val["first"].items() if q[:3] == (pol, lim, k)], axis=0)
    where = lambda x: (x["network"], x["policy"], float(x["renewal"]), float(x["t_rel"]), x["limits"], int(x["sums_and_single"]))  # noqa: E731
    judge(log, run, "rates", lambda x: (*where(x), x["part"], x["tiles"]), val["rates"], ("windows_reported", "lo", "hi"), level)
    judge(log, run, "detection", lambda x: (*where(x), x["fault"]), {k: v for k, v in val["found"].items() if k[-1] != "nine"}, ("windows_reported", "lo", "hi"), level)
    judge(log, run, "nine", lambda x: (*where(x), "nine"), {k: v for k, v in val["found"].items() if k[-1] == "nine"}, ("windows_reported", "lo", "hi"), level)
    judge(log, run, "check", lambda x: (x["network"], float(x["renewal"]), x["groups"], x["tiles"]), val["check"], ("failed", "lo", "hi"), level)
    judge(log, run, "first_layer", lambda x: (x["policy"], x["limits"], int(x["sums_and_single"]), x["renewal"], x["t_rel"]), val["first"], ("windows_reported", "lo", "hi"), level)
    T = table(run / "first_layer.csv")
    log.item("D first_layer.csv: network, chips", 2 * len(T), sum((x["network"] != "resnet") + (int(x["chips"]) != len(layer)) for x in T))
    key = lambda x: (x["network"], x["policy"], x["limits"], int(x["sums_and_single"]))  # noqa: E731
    T = judge(log, run, "kept", key, top_, ("largest_rate", "lo", "hi"), level)
    log.item("D kept.csv: number of ages, age of the largest rate, verdict of the largest rate", 3 * len(T), sum((int(x["ages"]) != w[0]) + (float(x["at_t_rel"]) != w[1]) + (x["largest_is"] != w[2]) for x in T for w in [words[key(x)]]), None,
             f"{sum(w[2] != ('exceeded' if 'exceeded' in w[3] else 'open' if 'open' in w[3] else 'kept') for w in words.values())} rows in which the verdicts of the single ages say another word")
    T = table(run / "chips.csv")
    key = lambda x: (x["network"], x["policy"], float(x["renewal"]), float(x["t_rel"]), int(x["sums_and_single"]), int(x["chip"]))  # noqa: E731
    rows_once(log, "D chips.csv: every row once, limits `quarter`", [key(x) for x in T if x["limits"] == "quarter"], val["chips"])
    compare(log, "D chips.csv: rate of the network on every chip", [val["chips"].get(key(x), np.nan) for x in T], [float(x["windows_reported"]) for x in T], LIMIT)
    T = table(run / "accuracy.csv")
    key = lambda x: (x["network"], float(x["renewal"]), float(x["t_rel"]))  # noqa: E731
    rows_once(log, "D accuracy.csv: every row once", [key(x) for x in T], val["accuracy"])
    compare(log, "D accuracy.csv: images, accuracy, lowest and highest chip", [[images[x["network"]], *val["accuracy"].get(key(x), [np.nan] * 3)] for x in T], [[float(x[k]) for k in ("images", "accuracy", "lowest_chip", "highest_chip")] for x in T])
    r, v = est["resnet"], est["vit"]
    claims(log, run, {"P1": r[0], "P2": v[0], "P3": r[1], "P4": v[1], "P5": r[2], "P6": v[2], "P7": r[3], "P8": val["first"]["recommended", "quarter", 2, "", "largest"] - kept}, level)
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
