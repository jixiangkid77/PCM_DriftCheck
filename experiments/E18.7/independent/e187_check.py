#!/usr/bin/env python3
"""Independent check of an E18.7 run, written from experiments/E18.7/E18_7_protocol.md, the protocols of E16, E16.1, E16.2, E16.5 and E18 and the plan; the experiment
code is not used. Network, chips and fault sites are those of the checks of E17 and E18, the device models those of the check of E9. The departures follow the
arrays of the checks of E16 and E16.2 and are written here for the array of E18, as are the averages of the tables.

  A  plan against the protocol, hashed inputs of the run, files and shape of the records, group with the fault; every tile and chip: `base` against the records
     of E18 (windows within the rounding to 16 bits, mean squares) and the renewals that a condition leaves as they are
  B  from the draws and the stored input codes: development arrays of both other device models (every tile, two chips in turn); arrays of the evaluation under
     every condition and age (32 of a formal run, tiles spread over the network, chips in turn): mean squares at t0 and at the last renewal, windows of the
     healthy groups and of the group with every fault, both centres; width of the law of both models (every fourth tile, every chip and age)
  C  one chip at one age through a network of this check, with the unchanged images and with every change of them: classes and windows. The order of summation
     moves a sum at the edge between two codes and every later block passes the step on, so the windows of the unchanged images differ from those of E18 as
     well. That difference is the measure: a changed image has to be ten times closer to its record than the record is to that of `base`, or no further away
     than twice the difference of the unchanged images and half of that to `base`
  D  every table from the records, with intervals, verdicts, p values and Holm, and the replicates that the run keeps. A window within rounding of its limit can
     fall to either side: a value between those with every limit raised and lowered is accepted and counted

    python experiments/E18.7/independent/e187_check.py results/E18.7/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"                                  # one code path of the matrix library, as in E18

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E9", "E17", "E17.2", "E17.11", "E17.12", "E18")]
import e18_check as c18  # noqa: E402
from e9_check import Device  # noqa: E402
from e17_check import GMIN, M, adc, draws, read_state, set_bit, site, ss  # noqa: E402
from e1711_check import LIMIT, Above, Log, compare, hashes, rows_once, table  # noqa: E402
from e1712_check import Differences, ends  # noqa: E402

# ---- the protocol ----
RUNS = ["results/E17/20261224_2358", "results/E18/20261228_0318"]
HOT = {"dT": 20.0, "rescale": True, "renew": True}
CONDITIONS = [["E16.1", k, v] for k, v in (
    ("base", {}), ("hermes2", {"model": "hermes2"}), ("pcmlike", {"model": "pcmlike"}), ("shared", {"shared": 0.2}), ("gain", {"gain": 0.01}), ("offset_05", {"offset": 0.5}),
    ("offset_05_zero", {"offset": 0.5, "zero": True}), ("warm_10_rescaled", {"dT": 10.0, "rescale": True}), ("warm_20_renewed", HOT), ("cold_20_renewed", HOT | {"dT": -20.0}),
    ("together", {"model": "hermes2", "unconverged": 0.005, "shared": 0.2, "gain": 0.01, "compress": 0.02, "offset": 0.5, "zero": True} | HOT))]
CONDITIONS += [["E16.2", k, v] for k, v in (
    ("noise_05", {"out_noise": 0.5}), ("noise_1", {"out_noise": 1.0}), ("line_5", {"line": 0.05}), ("line_10", {"line": 0.1}),
    ("together", {"out_noise": 0.5, "noise_white": 0.5, "line": 0.05, "gain": 0.01, "compress": 0.02, "offset": 0.5, "zero": True, "zero_reads": 16}))]
IMAGES, FACTOR, NOISE = ["dim", "bright", "noisy"], {"dim": 0.7, "bright": 1.3}, 25.0
SHARES, WIDTHS, OWN_WIDTHS, MODELS = {"full": 0.005, "quarter": 0.00125}, ["law", "median", "constant"], ["law_own", "median", "constant"], ["hermes2", "pcmlike"]
OWN = [["E16.1", "hermes2", "hermes2"], ["E16.1", "pcmlike", "pcmlike"], ["E16.1", "together", "hermes2"]]
CLAIMS = [["E16.1", "hermes2"], ["E16.1", "shared"], ["E16.1", "warm_20_renewed"], ["E16.1", "cold_20_renewed"], ["E16.2", "noise_05"], ["E16.1", "offset_05_zero"]]
FULL = {"t": [1.0, 1e2, 1e4, 1e6], "dev_chips": 8, "chips": 8, "law_draws": 64, "n_boot": 1000}
ALWAYS = {"seed_base": 20261507, "level_kept": 0.01, "alpha_window": 0.01, "t_primary": 1e4, "level": 0.95}
HEAT = {"ea_amorphous": 0.21, "ea_crystalline": 0.08, "ea_spread": 0.015, "T0": 300.0}        # activation energies of E16 (eV, K)
BOLTZMANN = 8.617333e-5                                                      # eV / K
CORR = (0.65, 0.0)                                                           # read noise of the test inferences and in use with that of the probe
FAULTS, NINE, KINDS, CENTRES, SUMS = c18.FAULTS, c18.NINE, c18.KINDS, ["probe", "zero"], ["running_sum", "sum_of_squares"]
ROWS, K, LEVELS, TOKENS, TEST, WINDOW = 128, 8, 127, 65, 256, 100
GRID = np.linspace(-1, 1, 20001)                                             # stored values at which the moments of a law are integrated
ARRAYS, LAWS, SOME = 32, 4, 3                                                # of a formal run: arrays rebuilt under every condition; every fourth tile for the laws; every third in part C
DEPTH = ("blocks 0 to 3", "blocks 4 to 7", "blocks 8 to 11")

# ---- what may differ ----
EXACT, SINGLE = 1e-9, 1e-6        # 64 and 32 bits
HALF = 4.9e-4                     # half a step of a 16-bit float is at most 2^-11 of the value; values below 1e-3 are compared as if they were 1e-3
TOP = 6e4                         # the records end the sums here
LAW = 1e-4                        # width of a law: two integrations, as in the checks of E17.2, E16.3 and E18
EDGE = 1e-9                       # a sum is at the edge between two codes if it is less than this from it, in steps
# LIMIT, of the check of E17.11: four roundings to 32 bits; a window that is no further from its limit can fall to either side


def three(z):
    """Largest magnitude of the running sum and sum of the squares of every window, both over 100: window x column x 2."""
    z = z.reshape(-1, WINDOW, z.shape[1])
    return np.stack([np.abs(np.cumsum(z, axis=1)).max(axis=1), (z * z).sum(axis=1)], axis=-1) / WINDOW


def own(ms):
    """Width of a group: half its own mean square, half that of its array."""
    return np.sqrt((ms + ms.mean(axis=-1, keepdims=True)) / 2)


# ---- an array ----
class Place:
    """A tile on a chip of E18: stored values, standard normal draws of its devices, step, probe, site of the faults, read noise and inputs of an age."""

    def __init__(self, net, D, s, b, c):
        R, (n, r, k) = net.R, net.tiles[s][b]
        self.net, self.R, self.key, self.n, self.at, self.kept = net, R, (s, b, c), n, (slice(r, r + ROWS), slice(k, k + ROWS)), {}
        v = net.V[n][self.at]
        self.V = np.concatenate([v, np.clip(v.reshape(ROWS, K, M).sum(axis=2) / M, -1, 1)], axis=1)
        self.z = np.random.default_rng(np.random.SeedSequence([R.seed, 8, s, b, c, 0]).spawn(3)[0]).standard_normal((4,) + self.V.shape)
        self.z[:, :, :ROWS] = ss(R.seed, 9, s, c, 0, net.names.index(n)).standard_normal((4,) + net.V[n].shape)[(slice(None), *self.at)]      # the data columns are the chip's
        self.q, self.p, self.site = float(D[n]["q"][r // ROWS, k]), D[n]["p"][r:r + ROWS], site(R.seed, b, c, ROWS, K)

    def noise(self, i):
        """The three draws of the i-th age of E18: probe, test inferences, use. The test inferences keep a part of the probe's."""
        if i not in self.kept:
            (s, b, c), rng = self.key, ss(self.R.seed, 8, *self.key, 1 + i)
            z = [rng.standard_normal((2,) + self.V.shape) for _ in range(3)]
            for j, x in ((1, z[0]), (2, z[2])):
                x[:, :, :ROWS] = self.net.noise(s, c, self.n, j + 2 * i)[(slice(None), *self.at)]
            z[1] = CORR[0] * z[0] + math.sqrt(1 - CORR[0] ** 2) * z[1]
            self.kept[i] = z, self.R.inputs(s, c, b, i, "store")[-TEST:], self.R.inputs(s, c, b, i, "use")
        return self.kept[i]


class Array:
    """The array of a place under a condition. rng: the generator of everything that E18 does not draw."""

    def __init__(self, place, cond, rng):
        self.A, self.c, self.x, self.q, self.p = place, cond, rng, place.q, place.p
        V, c, n = place.V, cond, ROWS + K
        self.dev = dev = Device(c.get("model", "hermes1"))
        self.t = [GMIN + (1 - GMIN) * np.maximum(V, 0), GMIN + (1 - GMIN) * np.maximum(-V, 0)]
        self.g, self.nu = [dev.program(t, place.z[j]) for j, t in enumerate(self.t)], [dev.drift_nu(t, place.z[2 + j]) for j, t in enumerate(self.t)]
        for y in (*self.g, *self.nu):                                        # a chip of E18 holds its devices in single precision
            y[:, :ROWS] = y[:, :ROWS].astype(np.float32)
        if "shared" in c:                                                    # a part of the variance is common to a column
            a, b = math.sqrt(1 - c["shared"]), math.sqrt(c["shared"])
            for j, t in enumerate(self.t):
                z, (mu, sd) = rng.standard_normal((2, n)), dev.nu_params(t)
                self.g[j], self.nu[j] = np.maximum(a * self.g[j] + (1 - a) * t + b * dev.sigma_p(t) * z[0], 0), np.abs(a * self.nu[j] + (1 - a) * mu + b * sd * z[1])
        if "unconverged" in c:                                               # anywhere in the range instead of the target
            for j in (0, 1):
                lost = rng.random(V.shape) < c["unconverged"]
                self.g[j] = np.where(lost, rng.random(V.shape), self.g[j])
        self.gain = 1 + c.get("gain", 0) * rng.standard_normal(n)            # drawn under every condition
        if "dT" in c:
            self.Ea = [HEAT["ea_amorphous"] * (1 - t) + HEAT["ea_crystalline"] * t + HEAT["ea_spread"] * rng.standard_normal(V.shape) for t in self.t]
        self.step, self.ends = np.r_[np.full(ROWS, self.q), np.full(K, self.q / 4)], np.r_[np.full(ROWS, 128), np.full(K, 512)]
        self.dT, self.sc, self.near = 0.0, 1.0, False
        self.offsets()

    def offsets(self):
        """New offsets of the converters, in data steps, and the read of the zero input."""
        c = self.c
        self.o = c["offset"] * self.q * self.x.standard_normal(ROWS + K) if "offset" in c else np.zeros(ROWS + K)
        self.zero = np.zeros(K)
        if c.get("zero"):
            self.zero = self.residual(np.zeros((c.get("zero_reads", 1), ROWS + K))).mean(axis=0)
            self.near |= bool(self.edge.any())

    def codes(self, y, cols=None):
        """Codes of the sums y of every column, or of the columns cols; where a sum lies at an edge."""
        c, q = self.c, self.q
        if "out_noise" in c:
            if cols is None:
                self.noise = np.hstack([self.x.standard_normal((len(y), ROWS)), self.x.standard_normal((len(y), K))])
            y = y + c["out_noise"] * q * (self.noise if cols is None else self.noise[:, cols])
        v = y * (self.sc * (self.gain if cols is None else self.gain[cols]))
        if "compress" in c:
            v = v * (1 - c["compress"] * (v / (128 * q)) ** 2)
        on = slice(None) if cols is None else cols
        x = (v + self.o[on]) / self.step[on]                                 # data columns in steps of 8 bits, checksum columns in quarters of them, 10 bits
        k = np.rint(x)
        return np.clip(k, -self.ends[on], self.ends[on] - 1), np.abs(x - k) > 0.5 - EDGE

    def residual(self, y):
        """Checksum code minus the sum of its group in sixteenths of a data step, less the read of the zero input."""
        self.cd, e = self.codes(y)
        self.edge = e[:, :ROWS].reshape(-1, K, M).any(axis=2) | e[:, ROWS:]
        return 4 * self.cd[:, ROWS:] - self.cd[:, :ROWS].reshape(-1, K, M).sum(axis=2) - self.zero

    def state(self, t, e):
        """Conductances of both polarities read at the age t, and the variance of the part of their read noise that is new in every inference."""
        c, w, out = self.c, self.c.get("noise_white", 0.0), []
        for j in (0, 1):
            d, s = self.dev.drift(self.g[j], self.nu[j], t), np.nan_to_num(self.dev.q(self.g[j])) * self.dev.F(t)
            h = np.exp(-self.Ea[j] / BOLTZMANN * (1 / (HEAT["T0"] + self.dT) - 1 / HEAT["T0"])) if self.dT else 1.0
            out.append([np.maximum(d * (1 + math.sqrt(1 - w) * s * e[j]), 0) * h, w * (d * s * h) ** 2])
        if "line" in c:                                                      # row k, counted from the converter, loses the share r sum_i min(i, k) G_i
            k = np.arange(1, ROWS + 1)[:, None]
            r = c["line"] / ((self.g[0].mean() + self.g[1].mean()) / 2 * ROWS * (ROWS + 1) / 2)
            for x in out:
                f = 1 - r * (np.cumsum(k * x[0], axis=0) + k * (x[0].sum(axis=0) - np.cumsum(x[0], axis=0)))
                x[0], x[1] = x[0] * f, x[1] * f * f
        return out

    def sums(self, X, S):
        y = X @ (S[0][0] - S[1][0])
        self.white = None
        if "noise_white" in self.c:
            self.white = self.x.standard_normal(y.shape)
            y = y + np.sqrt((X * X) @ (S[0][1] + S[1][1])) * self.white
        return y

    def level(self, t):
        """Summed magnitude of the data codes of the probe in a read state of its own."""
        self.residual(self.sums(self.p[None], self.state(t, self.x.standard_normal((2,) + self.A.V.shape))))
        self.near |= bool(self.edge.any())
        return np.abs(self.cd[:, :ROWS]).sum()

    def renewal(self, t, draw, x, u):
        """Residual of the probe and mean squares of the test inferences around both centres. draw: read noise of the probe and of the test inferences."""
        self.offsets()
        P = self.residual(self.sums(self.p[None], self.state(t, draw(0))))
        self.near |= bool(self.edge.any())
        n = self.residual(self.sums(x, self.state(t, draw(1))))
        self.near |= bool(self.edge.any())
        return P, np.array([((n - a[:, None] * P) ** 2).mean(axis=0) * (self.q / 16) ** 2 for a in (x @ u).T])

    def fault(self, X, S, f):
        """Residual of the group with the fault f, and where a changed sum lies at an edge."""
        at = self.A.site
        g = at["g"]
        cols = np.r_[g * M:(g + 1) * M, ROWS + g]
        cg = self.cd[:, cols].copy()
        if f.startswith("adc"):
            cg[:, at["j1"]], e = set_bit(cg[:, at["j1"]], int(f[4]), int(f[6])), np.zeros(len(X), bool)
        else:
            i, j = slice(None), np.array([M if f.startswith("checksum") else at["j1"]])
            if f.endswith("stuck"):
                i, j = (at["i8"], at["j8"]) if f == "data_group8_stuck" else (at["i1"], j)
            on = np.unique(j)                                                # columns that change
            (P, VP), (N, VN) = [[x[:, cols[on]].copy() for x in s] for s in S]
            if f.endswith("open"):
                for x in (P, VP, N, VN) if f == "data_pair_open" else ((P, VP), (N, VN))[at["pol"]]:
                    x[:] = 0
            else:
                x = self.t[0][i, cols[j]]
                P[i, np.searchsorted(on, j)], VP[i, np.searchsorted(on, j)] = np.where(x - GMIN < 1 - x, 1.0, GMIN), 0       # the end of the range that is further away
            y = X @ (P - N)
            if self.white is not None:
                y = y + np.sqrt((X * X) @ (VP + VN)) * self.white[:, cols[on]]
            cg[:, on], e = self.codes(y, cols[on])
            e = e.any(axis=1)
        return 4 * cg[:, M] - cg[:, :M].sum(axis=1) - self.zero[g], e

    def rebuild(self, ages, use=None, faults=True):
        """Per age (index of E18): mean squares at the last renewal (centre x group), windows of the healthy groups (centre x window x group x 2) and of the group
        with every fault over the width of t0, and where a sum at an edge can have moved them. first: the mean squares at t0. use: other inputs in use."""
        c, p, q, rng, g = self.c, self.p, self.q, self.x, self.A.site["g"]
        u, shape = np.array([np.sign(p) / np.abs(p).sum(), np.zeros(ROWS)]).T, (2,) + self.A.V.shape
        out = {k: [] for k in ("ms", "healthy", "faulty", "e_ms", "e_healthy", "e_faulty")}
        for i in ages:
            t, (z, x, X) = self.A.R.T[i], self.A.noise(i)
            X, before = X if use is None else use(i, X), max(t / 2, 1.0)
            self.dT, self.sc, self.near = 0.0, 1.0, False
            P, ms = self.renewal(before, lambda k: z[k], x, u)
            if not out["ms"]:
                first, soft = ms, self.near
            self.offsets()
            self.dT = c.get("dT", 0.0)
            S = self.state(t, z[2])
            if c.get("rescale"):                                             # the probe gets the summed magnitude that it had at the renewal
                self.dT = 0.0
                ref = self.level(before)
                self.dT = c["dT"]
                for _ in range(3):
                    self.sc = self.sc * ref / self.level(t)
            if c.get("renew"):
                kept = []

                def draw(k):
                    kept.append(rng.standard_normal(shape))
                    return kept[0] if k == 0 else CORR[0] * kept[0] + math.sqrt(1 - CORR[0] ** 2) * kept[1]
                P, ms = self.renewal(t, draw, x, u)
                self.offsets()
            w, A, soft_now = own(first) * 16 / q, (X @ u).T, self.near or soft
            n = self.residual(self.sums(X, S))
            e = self.edge.reshape(-1, WINDOW, K).any(axis=1) | soft_now
            out["ms"].append(ms)
            out["e_ms"].append(soft_now)
            out["healthy"].append(np.array([three((n - a[:, None] * P) / v) for a, v in zip(A, w)]))
            out["e_healthy"].append(e)
            if faults:
                n, ef = [np.stack(v, axis=1) for v in zip(*[self.fault(X, S, f) for f in FAULTS])]
                out["faulty"].append(np.array([three((n - a[:, None] * P[0, g]) / v[g]) for a, v in zip(A, w)]))
                out["e_faulty"].append(ef.reshape(-1, WINDOW, len(FAULTS)).any(axis=1) | e[:, g, None])
        return out | {"first": first}


# ---- the law of another device model ----
def moments(dev, t, n=801):
    """Mean and variance of the difference of the two devices that store the values of GRID, read at the age t."""
    x = np.linspace(-8.0, 8.0, n)
    w = np.exp(-x * x / 2)
    w /= w.sum()
    mean, var = 0.0, 0.0
    for sign in (1, -1):
        a, b = [], []
        for h in np.array_split((GMIN + (1 - GMIN) * np.maximum(sign * GRID, 0))[:, None], 10):
            gp, nu = dev.program(h, x), dev.drift_nu(h, x[None])
            a.append((gp @ w) * (t ** -nu @ w))
            b.append(((gp ** 2 * (1 + (dev.F(t) * np.nan_to_num(dev.q(gp))) ** 2)) @ w) * (t ** (-2 * nu) @ w))
        a, b = np.concatenate(a), np.concatenate(b)
        mean, var = mean + sign * a, var + b - a ** 2
    return mean, var


def law_widths(dev, grid, place, T, stores, n, seq):
    """Width of the law of a device model over that of t0, centre at the probe with its signs: age x chip. grid: age: moments; stores: chip, age: inputs kept
    at the renewal; n, seq: modelled arrays and their seed."""
    V, p, q = place.V, place.p, place.q
    tp, tn = GMIN + (1 - GMIN) * np.maximum(V, 0), GMIN + (1 - GMIN) * np.maximum(-V, 0)
    group = lambda y: y[..., ROWS:] - y[..., :ROWS].reshape(*y.shape[:-1], K, M).mean(axis=-1)  # noqa: E731
    move, out = np.zeros((len(T), n)), np.empty((len(T), len(stores)))
    for d in range(n):                                                       # modelled arrays: what the probe moves between the renewal and the use
        r1, r2 = [np.random.default_rng(x) for x in np.random.SeedSequence([*seq, d]).spawn(2)]
        z = r1.standard_normal((4,) + V.shape)
        cells = [(dev.program(g, z[j]), dev.drift_nu(g, z[2 + j])) for j, g in enumerate((tp, tn))]

        def probe(t):
            e = r2.standard_normal((2,) + V.shape)
            a, b = [dev.read(g, dev.drift(g, nu, t), t, e[j]) for j, (g, nu) in enumerate(cells)]  # noqa: B023
            return group(p @ (a - b))
        for i, t in enumerate(T):
            move[i, d] = np.mean((probe(t) - probe(max(t / 2, 1.0))) ** 2)
    for i, t in enumerate(T):
        m, v = [np.interp(V, GRID, y) for y in grid[t]]
        mu, va = group(m), v[:, ROWS:] + v[:, :ROWS].reshape(ROWS, K, M).sum(axis=2) / M ** 2
        for c, X in enumerate(stores):
            a = X[i] @ np.sign(p) / np.abs(p).sum()
            Z, a2 = X[i] - np.outer(a, p), np.mean(a * a)
            G = Z.T @ Z / len(Z)
            out[i, c] = np.mean(((G @ mu) * mu).sum(axis=0) + np.diag(G) @ va) + a2 * move[i].mean() + (1 + a2) * q ** 2 / 96
    return np.sqrt(out / out[0])


# ---- the network on a chip ----
def changed(net, idx, kind, seed):
    """Pixel values of the images idx of the test set under a change; none: as they are."""
    x = net.x[idx].astype(np.float32)
    if kind in FACTOR:
        x = x * np.float32(FACTOR[kind])
    if kind == "noisy":
        x = x + np.float32(NOISE) * np.array([ss(seed, 8, int(i)).standard_normal(x.shape[1:]) for i in idx], np.float32)
    return np.clip(x, 0, 255)


def through(net, D, c, i, kind, seed, keep):
    """Input codes in use of the tiles `keep` of chip c at the i-th age of E18 and the classes of the images in use."""
    R, G, gain = net.R, {}, {}
    t, (runs, long) = R.T[i], R.runs[1]
    for n in net.names:
        d, z = net.devices(1, c, n), [net.noise(1, c, n, j + 2 * i) for j in (1, 2)]
        before, G[n] = [(read_state(d[0], d[2], a, e[0]) - read_state(d[1], d[3], a, e[1])).astype(np.float32) for a, e in zip((max(t / 2, 1.0), t), z)]
        q, p = D[n]["q"].astype(float), D[n]["p"]
        y = adc(np.array([p[r:r + ROWS] @ before[r:r + ROWS] for r in range(0, len(p), ROWS)]), q, 8) * q
        gain[n] = net.reference(n, p) / float(np.abs(y).sum())               # factor of the matrix from the probe read of the renewal
    idx = net.images[3]
    pos = {b: (ss(R.seed, 7, 1, c, b).integers(0, len(idx) * TOKENS - long + 1, (runs, 1)) + np.arange(long)).ravel() for b in keep}
    g, done, codes, scores = {n: net.parts(G[n], False, 1 / LEVELS) for n in net.names}, dict.fromkeys(net.names, 0), {b: np.zeros((len(p), ROWS), np.int8) for b, p in pos.items()}, []

    def layer(n, u):
        k, lo = net.codes(n, u), done[n]
        done[n] = lo + len(k)
        for b in keep:
            if net.tiles[1][b][0] == n:
                on, r = np.nonzero((pos[b] >= lo) & (pos[b] < lo + len(k)))[0], net.tiles[1][b][1]
                codes[b][on] = k[pos[b][on] - lo, r:r + ROWS]
        y = sum(np.clip(np.rint(x / q), -128, 127) * q for x, q in zip(net.sums(k, g[n], False), D[n]["q"]))
        return y * np.float32(gain[n] * net.a[n] * net.big[n] / (1 - GMIN))
    for lo in range(0, len(idx), 50):
        x = changed(net, idx[lo:lo + 50], kind, seed)
        scores.append(net.forward(np.einsum("oi,ncij,pj->ncop", net.up, x / 127.5 - 1.0, net.up, optimize=True).astype(np.float32), layer))
    return codes, np.concatenate(scores).argmax(axis=1)


# ---- tables ----
def top(values, owner, W, share):
    """Smallest value that at most this share of the weight exceeds, for every row of the weights W of the owners."""
    k, ids = np.argsort(values, kind="stable")[::-1], np.unique(owner)
    total, n = W @ np.bincount(owner, minlength=W.shape[1]), max(int(4 * share * len(values)), 200)
    while True:
        count = np.cumsum(owner[k[:n]] == ids[:, None], axis=1, dtype=float)                           # values of every owner among the n largest
        i = (W[:, ids] @ count <= share * total[:, None] + 1e-9).sum(axis=1)
        if i.max() < min(n, len(values)):
            return values[k[i]]
        n *= 2


class Tables:
    """Every average of the protocol from the records. kind: of the development tiles and of those of the evaluation; weight: full tiles that a tile stands for;
    checks: group checks per image of every kind; T: ages; verdict: level that is kept, level of the intervals; alpha: share of `matched`."""

    def __init__(self, kind, weight, checks, seed, B, T, verdict, alpha):
        self.kind, self.W = [np.array(k) for k in kind], [draws(list(k), B, seed, 11, j).astype(float) for j, k in enumerate(kind)]
        self.parts = [k for k in checks if k in kind[1]]
        self.on, self.tiles = {k: np.nonzero(self.kind[1] == k)[0] for k in self.parts}, self.W[1] * np.asarray(weight, float)
        self.checks = np.array([checks[k] for k in self.parts]) / sum(checks[k] for k in self.parts)
        self.T, (self.kept, self.level), self.alpha, self.above, self.done = T, verdict, alpha, {}, {}

    def limits(self, cal, share):
        """cal: windows x 2 of every development tile. Kind: replicate x 2."""
        out = {}
        for k in self.parts:
            on = np.nonzero(self.kind[0] == k)[0]
            of = np.repeat(on, [len(cal[b]) for b in on])
            out[k] = np.stack([top(np.concatenate([cal[b][:, j] for b in on]).astype(float), of, self.W[0], share) for j in (0, 1)], axis=1)
        return out

    def network(self, h):
        """Shares of the tiles (replicate x tile): every kind, tiles alike, and the network."""
        out = {k: (h * self.W[1])[:, on].sum(axis=1) / self.W[1][:, on].sum(axis=1) for k, on in self.on.items()}
        return out | {"network": sum(out[k] * c for k, c in zip(self.parts, self.checks))}

    def age(self, H, F, wide, name, lim, near):
        """One age. H, F: of every tile the sums of the windows of the healthy groups and of the group with every fault, chip x window x column x 2; wide: of
        every tile the width over that of t0, one per chip; lim: share: kind: replicate x 2, kept under name; near: every limit raised by this share.
        Share: replicates of every part; share or matched: fault x replicate."""
        n, R = len(H), len(self.W[1])
        rate, det, level, bad = {s: np.empty((R, n)) for s in lim}, {s: np.empty((len(FAULTS), R, n)) for s in (*lim, "matched")}, [], []
        for m in range(n):
            f, k = wide[m][:, None, None], self.kind[1][m]
            h, g = [(x[..., 0].astype(float) / f, x[..., 1].astype(float) / f ** 2) for x in (H[m], F[m])]
            for s, v in lim.items():
                if (name, s, k) not in self.above:
                    self.above[name, s, k] = Above(v[k])
                rate[s][:, m] = self.above[name, s, k](*h, near)
                det[s][:, :, m] = ((g[0] > v[k][0, 0] * (1 + near)) | (g[1] > v[k][0, 1] * (1 + near))).mean(axis=(0, 1))[:, None]         # the limits of the sample
            q = lim["full"][k][0]
            level.append(np.maximum(h[0] / q[0], np.sqrt(h[1] / q[1])).ravel())
            bad.append(np.sort(np.maximum(g[0] / q[0], np.sqrt(g[1] / q[1])).reshape(-1, len(FAULTS)), axis=0))
        for on in self.on.values():                                          # one factor per kind on both limits leaves the share alpha of the healthy windows
            factor = top(np.concatenate([level[m] for m in on]), np.repeat(on, [level[m].size for m in on]), self.W[1], self.alpha) * (1 + near)
            for m in on:
                for j in range(len(FAULTS)):
                    det["matched"][j, :, m] = 1 - np.searchsorted(bad[m][:, j], factor, side="right") / len(bad[m])
        return {s: self.network(h) for s, h in rate.items()}, {s: (d * self.tiles).sum(axis=-1) / self.tiles.sum(axis=1) for s, d in det.items()}

    def all(self, key, get, near=0.0):
        """Every table value of a condition, a width and the limits of a device model. get: age: arguments of `age`."""
        if (key, near) not in self.done:
            out = {"rates": {}, "detection": {}, "nine": {}, "kept": {}, "verdict": {}}
            for i, t in enumerate(self.T):
                rate, det = self.age(*get(i), near)
                out["rates"] |= {(s, t, k): x for s, v in rate.items() for k, x in v.items()}
                out["detection"] |= {(s, t, f): ends(x, self.level) for s, v in det.items() for f, x in zip(FAULTS, v)}
                out["nine"] |= {(s, t): v[NINE].mean(axis=0) for s, v in det.items()}
            for s, k in {(s, k) for s, _, k in out["rates"]}:
                v = np.array([out["rates"][s, t, k] for t in self.T])
                z = ["exceeded" if x[1] > self.kept else "kept" if x[2] <= self.kept else "open" for x in ends(v, self.level)]
                out["kept"][s, k] = v.max(axis=0), self.T[int(np.argmax(v[:, 0]))]
                out["verdict"][s, k] = ["exceeded" if "exceeded" in z else "kept" if set(z) == {"kept"} else "open", *z]
            self.done[key, near] = out
        return self.done[key, near]


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files if k != "rows"}


def holm(est):
    """Two-sided p values from the replicates, at least two over their number, and Holm over the claims."""
    p = {k: max(2 / len(v), min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))) for k, v in ((k, np.round(v[1:], 12)) for k, v in est.items())}
    out, h = {}, 0.0
    for n, k in enumerate(sorted(p, key=lambda k: p[k])):
        h = max(h, min(1.0, p[k] * (len(p) - n)))
        out[k] = [p[k], h]
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log = Path(sys.argv[1]).resolve(), Log()
    lap = lambda: log.say(f"  ({time.time() - log.t0:.0f} s, processor {time.process_time():.0f} s)")  # noqa: E731
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke = P["e18_7"], P["smoke"]
    T, B, nc, nd, seed = e["t"], e["n_boot"], e["chips"], e["dev_chips"], e["seed_base"]
    R18 = c18.Run(REPO / RUNS[1])
    net, i18, nt = c18.Net(R18), [R18.T.index(t) for t in T], len(T)
    D = {n: {"q": R18.design()[n + ".step"], "p": R18.design()[n + ".probe"] / float(LEVELS)} for n in net.names}
    dev_tiles, cases = range(len(net.tiles[0])), [x[:2] for x in CONDITIONS] + [["images", k] for k in IMAGES]
    # A
    want = ALWAYS | ({} if smoke else FULL)
    log.item("A plan: numbers, conditions, images, widths, shares, own devices, claims, faults, runs, plans of E18 and E16", len(want) + 10, sum(e[k] != v for k, v in want.items())
             + (P["conditions"] != [[r, k, {"noise_corr": list(CORR)} | v] for r, k, v in CONDITIONS]) + (P["images"] != IMAGES) + (P["widths"] != WIDTHS) + (P["shares"] != SHARES) + (P["own"] != OWN)
             + (P["claims"] != CLAIMS) + (P["faults"] != FAULTS) + (P["runs"] != RUNS) + (P["e18"] != R18.e) + sum(P["e16"][k] != v for k, v in HEAT.items()) + (R18.e["corr"] != CORR[0]))
    hashes(log, cfg, smoke)
    tiles = sorted(int(x.stem[5:]) for x in (run / "records").glob("tile_*.npz"))
    names = {f"tile_{b}.npz" for b in tiles} | {f"{m}_{b}.npz" for m in MODELS for b in dev_tiles} | {f"{k}_{c}.npz" for k in IMAGES for c in range(nc)}
    names |= {f"case_{k}.npz" for k in range(len(cases))} | {"limits.npz"}
    log.item("A records: the files of the tiles, development arrays, images, cases and limits, and no others" + ("" if smoke else "; every tile"), len(names),
             len(names ^ {x.name for x in (run / "records").iterdir()}) + (not smoke and tiles != list(range(len(net.tiles[1])))))
    tile, image = lambda b: load(run / "records" / f"tile_{b}.npz"), lambda k, c: load(run / "records" / f"{k}_{c}.npz")  # noqa: E731
    Zd = {m: [load(run / "records" / f"{m}_{b}.npz")["healthy"] for b in dev_tiles] for m in MODELS}
    lead, bad = (len(CONDITIONS), nt, nc), sum(x.shape != (2, nd, 40, K, 2) or not np.isfinite(x).all() for v in Zd.values() for x in v)
    shape = {"healthy": (nt, len(tiles), 80, K, 2, 2), "faulty": (nt, len(tiles), 80, len(FAULTS), 2, 2), "pred": (nt, len(net.images[3]))}
    bad += sum(z[k].shape != v or not np.isfinite(z[k]).all() for z in (image(k, c) for k in IMAGES for c in range(nc)) for k, v in shape.items())
    shape = {"healthy": (*lead, 80, K, 2, 2), "faulty": (*lead, 80, len(FAULTS), 2, 2), "ms": (*lead, 2, K), "first": (lead[0], nc, 2, K), "group": (nc,), "law_own": (len(MODELS), nt, nc)}
    seen, rho, cal, widths = Differences(), {}, {"hermes1": []} | {m: [x.reshape(2, -1, 2) for x in v] for m, v in Zd.items()}, {}
    still = [k for k, (_, _, v) in enumerate(CONDITIONS) if "renew" not in v]
    cold = [k for k, (_, _, v) in enumerate(CONDITIONS) if set(v) <= set(HOT)]                                 # nothing but the temperature changes, after the renewal of t0
    for b in tiles:                                                          # one record at a time; all of them are held for the tables only
        z = tile(b)
        bad += sum(z[k].shape != v or not np.isfinite(z[k]).all() for k, v in shape.items()) + ([int(g) for g in z["group"]] != [site(R18.seed, b, c, ROWS, K)["g"] for c in range(nc)])
        widths[b] = z["law_own"]
        with np.load(R18.path / "records" / f"use_{b}.npz") as w:
            rho[b] = w["rho"][0][i18][:, :nc]
            for k, what in (("healthy", "the healthy groups"), ("faulty", "the group with every fault")):
                seen.add(f"A `base`, every tile and chip: windows of {what}, those of E18 within the rounding to 16 bits", np.minimum(np.moveaxis(w[k][:2, i18, :nc], 0, -2), TOP), z[k][0], HALF)
            seen.add("A `base`, every tile and chip: mean squares at the renewals and at t0, those of E18", [*np.moveaxis(w["ms"][:2, i18, :nc], 0, -2), w["ms"][:2, 0, :nc].swapaxes(0, 1)], [*z["ms"][0], z["first"][0]], EXACT)
        seen.add("A every tile and chip: mean squares of t0 at t0 without a second renewal, and those of `base` where only the temperature changes", np.concatenate([z["ms"][still, T.index(1.0)], z["first"][[0] * len(cold)]]),
                 np.concatenate([z["first"][still], z["first"][cold]]), EXACT)
    for b in dev_tiles:                                                      # the limits of the devices of E18 come from all its development arrays, in a short run as well
        with np.load(R18.path / "records" / f"dev_{b}.npz") as w:
            cal["hermes1"].append(w["healthy"][:2, 0].reshape(2, -1, 2))
    log.item("A records: shapes, finite values, group with the fault", len(tiles) + len(IMAGES) * nc + sum(map(len, Zd.values())), int(bad))
    seen.report(log)
    lap()
    # B
    seen = Differences()
    for b in dev_tiles:
        for c in sorted({b % nd, (b + nd // 2) % nd}):
            place = Place(net, D, 0, b, c)
            for m in MODELS:
                got = Array(place, {"model": m}, ss(0)).rebuild([0], faults=False)
                seen.add(f"B development arrays of {m}, every tile, chips in turn: windows at t0, both centres", got["healthy"][0], Zd[m][b][:, c], SINGLE, got["e_healthy"][0][..., None])
    seen.report(log)
    lap()
    n = len(tiles) * nc if smoke else ARRAYS
    seen, some = Differences(), sorted({(tiles[(2 * k + 1) * len(tiles) // (2 * n)], k % nc) for k in range(n)})
    for b, c in some:
        place, z = Place(net, D, 1, b, c), tile(b)
        for ci, (r, name, cond) in enumerate(CONDITIONS):
            got, what = Array(place, cond, ss(seed, 1, b, c, ci)).rebuild(i18), f"B {name} of {r}, {len(some)} of {len(tiles) * nc} arrays, every age"
            em, eh, ef = np.array(got["e_ms"]), np.array(got["e_healthy"]), np.array(got["e_faulty"])
            seen.add(f"{what}: mean squares at the last renewal and at t0", np.array(got["ms"] + [got["first"]]), [*z["ms"][ci, :, c], z["first"][ci, c]], EXACT, np.r_[em, em[0]][:, None, None])
            for k, edge in (("healthy", eh), ("faulty", ef)):
                seen.add(f"{what}: windows of {'the healthy groups' if k == 'healthy' else 'the group with every fault'}", np.minimum(np.moveaxis(np.array(got[k]), 1, -2), TOP), z[k][ci, :, c], HALF, edge[..., None, None])
    seen.report(log)
    lap()
    grid, mine, part = {m: {t: moments(Device(m), t) for t in T} for m in MODELS}, [], tiles[::1 if smoke else LAWS]
    for b in part:
        place = Place(net, D, 1, b, 0)
        stores = [[R18.inputs(1, c, b, i, "store") for i in i18] for c in range(nc)]
        mine.append([law_widths(Device(m), grid[m], place, T, stores, e["law_draws"], (seed, 5, b, k)) for k, m in enumerate(MODELS)])
    compare(log, f"B width of the law of {' and '.join(MODELS)}, {len(part)} tiles, every chip and age", mine, [widths[b] for b in part], LAW, True)
    lap()
    # C
    c, a, part = nc // 2, T.index(e["t_primary"]), list(enumerate(tiles))[::1 if smoke else SOME]
    codes, pred = zip(*[through(net, D, c, i18[a], k, seed, [b for _, b in part]) for k in (None, *IMAGES)])
    truth, old, name, size, Zc = net.y[net.images[3]], R18.partial(1, c, f"pred_{i18[a]}"), f"C chip {c}, {T[a]:g} t0", {}, {k: image(k, c) for k in IMAGES}
    far, orders = [float(np.abs(codes[0][b].astype(int) - R18.partial(1, c, f"use_{i18[a]}_{b}")).mean()) for _, b in part], int((pred[0] != old).sum())
    log.say(f"{name}, unchanged images: {orders} of {len(old)} classes differ from E18, the input codes of a tile by at most {max(far):.2f} of {LEVELS} steps in the mean")
    for k, p in zip(IMAGES, pred[1:]):
        rec = Zc[k]["pred"][a]
        n, moved = int((p != rec).sum()), int((rec != old).sum())
        log.item(f"{name}, {k}: classes of the images in use", len(rec), n if n > min(2 * orders + 0.02 * len(rec), 0.5 * moved) else 0, None,
                 f"{n} differ, unchanged images {orders}; the record differs from that of the unchanged images in {moved}; right {np.mean(p == truth):.3f}, record {np.mean(rec == truth):.3f}")
    for m, b in part:
        ages = [0, i18[a]][-1 - (a > 0):]
        got = Array(Place(net, D, 1, b, c), {}, ss(0)).rebuild(ages, lambda i, X: np.concatenate([x[b] for x in codes]) / float(LEVELS) if i == ages[-1] else X[:WINDOW])    # noqa: B023
        depth, z = DEPTH[int(net.tiles[1][b][0].split(".")[1]) // 4], tile(b)
        for key in ("healthy", "faulty"):
            v, base = np.minimum(np.moveaxis(got[key][-1], 0, -2), TOP).reshape(1 + len(IMAGES), 80, -1, 2, 2), z[key][0, a, c].astype(float)
            gap = lambda x, y, ref: (np.abs(x - y) / np.maximum(np.abs(ref), 1e-3)).ravel()  # noqa: E731
            for j, k in enumerate(IMAGES):
                rec = Zc[k][key][a, m].astype(float)
                size.setdefault((k, key, depth), []).append((gap(v[1 + j], rec, rec), gap(v[0], base, rec), gap(base, rec, rec)))
    for (k, key, depth), v in size.items():
        x, o, g = [float(np.median(np.concatenate(y))) for y in zip(*v)]
        log.item(f"{name}, {k}: windows of {'the healthy groups' if key == 'healthy' else 'the group with every fault'} from the inputs computed here, {depth}", len(v), int(not x <= min(max(0.1 * g, 2 * o), 0.5 * g)), None,
                 f"median relative difference {x:.0e}, of the unchanged images to E18 {o:.0e}, of the record to `base` {g:.0e}")
    codes = Zc = None
    lap()
    # D
    Z, Zi = {b: tile(b) for b in tiles}, {(k, c): image(k, c) for k in IMAGES for c in range(nc)}
    layer = [x[0] for x in net.tiles[1]]                                     # a tile stands for the full tiles of its matrix over those of them that E18 evaluates
    checks = {k: sum(math.ceil(v.shape[0] / ROWS) * v.shape[1] / M * TOKENS for n, v in net.V.items() if n in net.count and n.endswith("." + k)) for k in KINDS}
    S = Tables([[x[0].split(".")[-1] for x in net.tiles[0]], [layer[b].split(".")[-1] for b in tiles]], [net.count[layer[b]] / layer.count(layer[b]) for b in tiles], checks, seed, B, T,
               (e["level_kept"], e["level"]), e["alpha_window"])
    L = {(m, o): {k: S.limits([x[o] for x in v], a) for k, a in SHARES.items()} for m, v in cal.items() for o in (0, 1)}       # device model, centre: share: kind: replicate x 2
    X = table(run / "limits.csv")
    key = lambda x: (x["devices"], CENTRES.index(x["centre"]), x["limits"], x["kind"], SUMS.index(x["sum"]))  # noqa: E731
    rows_once(log, "D limits.csv: every row once", [key(x) for x in X], [(m, o, s, p, j) for (m, o), w in L.items() for s, v in w.items() for p in v for j in (0, 1)])
    compare(log, "D limits.csv with its intervals", [ends(L[m, o][s][p][:, j], e["level"]) for m, o, s, p, j in map(key, X)], [[float(x[k]) for k in ("limit", "lo", "hi")] for x in X])
    kept = load(run / "records" / "limits.npz")
    compare(log, "D limits of every replicate that the run keeps", [[[[L[m, o][s][p] for o in (0, 1)] for p in S.kind[1]] for s in SHARES] for m in cal],
            [[np.moveaxis(kept[f"{'limits' if m == 'hermes1' else m}|{s}"], 0, 2) for s in SHARES] for m in cal])
    X = [x for x in table(R18.path / "limits.csv") if x["centre"] in CENTRES and x["limits"] in SHARES and x["kind"] in S.parts]
    compare(log, "D limits of the devices of E18: those of E18", [L["hermes1", CENTRES.index(x["centre"])][x["limits"]][x["kind"]][0, SUMS.index(x["sum"])] for x in X], [float(x["limit"]) for x in X])

    def mine(r, name, w, limits, near=0.0):
        """Every table value of a condition with a width and the limits of the devices of E18 or of its own."""
        model, o, own_ = next((m for x, k, m in OWN if (x, k) == (r, name)), None), int(w == "constant"), limits.endswith("_own")
        if [r, name] not in cases or w not in (OWN_WIDTHS if own_ else WIDTHS) or (own_ and not model):
            return None
        ci = cases.index([r, name])
        if r == "images":                                                    # the arrays of `base` with other inputs in use
            get = lambda k, b, i: np.stack([Zi[name, c][k][i, tiles.index(b)] for c in range(nc)])  # noqa: E731
        else:
            get = lambda k, b, i: Z[b][k][ci, i]  # noqa: E731
        base = 0 if r == "images" else ci

        def of(i):
            if w == "median":
                wide = [np.median(np.sqrt(Z[b]["ms"][base, i, :, 0] / Z[b]["first"][base, :, 0]), axis=-1) for b in tiles]
            else:
                wide = [rho[b][i] if w == "law" else Z[b]["law_own"][MODELS.index(model), i] if w == "law_own" else np.ones(nc) for b in tiles]
            return [get("healthy", b, i)[..., o, :] for b in tiles], [get("faulty", b, i)[..., o, :] for b in tiles], wide, (model if own_ else "hermes1", o), L[model if own_ else "hermes1", o]
        return S.all((r, name, w, own_), of, near)

    def agree(what, rows, value, cols):
        """Rows of a table against this check; value(row, near): its values with every limit raised by the share near, none if the row does not belong there.
        A row that differs has to lie between the values with the limits raised and lowered."""
        rows = [(x, value(x, 0.0)) for x in rows]
        rows, lost = [(x, v) for x, v in rows if v is not None], sum(v is None for _, v in rows)
        if not rows:
            return log.item(what, 0, max(lost, 1))
        old, new = np.array([[float(x[k]) for k in cols] for x, _ in rows]), np.array([v for _, v in rows], float)
        off, soft = ~(np.abs(old - new) <= EXACT), np.zeros(old.shape, bool)
        for k in np.nonzero(off.any(axis=1))[0]:
            y = np.sort([new[k], value(rows[k][0], LIMIT), value(rows[k][0], -LIMIT)], axis=0)
            soft[k] = off[k] & (old[k] >= y[0] - EXACT) & (old[k] <= y[-1] + EXACT)
        log.item(what, old.size, int((off & ~soft).sum()) + lost, float(np.abs(old - new).max()) if old.size else None, f"{int(soft.sum())} from a window at its limit" if soft.any() else "")
    at = lambda x: (x["run"], x["condition"], x["width"], x["limits"].replace("matched", "full"))  # noqa: E731
    every = [(*x, w, s + "_own" * o) for x in cases for o in (0, 1) for w in (WIDTHS, OWN_WIDTHS)[o] for s in SHARES if not o or x in [y[:2] for y in OWN]]
    lim = lambda x: x["limits"].split("_")[0]  # noqa: E731
    for name, rows, col, value in (
            ("rates", [(*k, t, p) for k in every for t in T for p in (*S.parts, "network")], lambda x: (*at(x), float(x["t_rel"]), x["part"]),
             lambda x, near: (lambda v: v and ends(v["rates"][lim(x), float(x["t_rel"]), x["part"]], e["level"]))(mine(*at(x), near))),
            ("detection", [(*k[:3], k[3].replace("full", s), t, f) for k in every for s in ("full", "matched")[:1 + k[3].startswith("full")] for t in T for f in FAULTS],
             lambda x: (*at(x)[:3], x["limits"], float(x["t_rel"]), x["fault"]), lambda x, near: (lambda v: v and v["detection"][lim(x), float(x["t_rel"]), x["fault"]])(mine(*at(x), near))),
            ("nine", [(*k[:3], k[3].replace("full", s), t) for k in every for s in ("full", "matched")[:1 + k[3].startswith("full")] for t in T],
             lambda x: (*at(x)[:3], x["limits"], float(x["t_rel"])), lambda x, near: (lambda v: v and ends(v["nine"][lim(x), float(x["t_rel"])], e["level"]))(mine(*at(x), near))),
            ("kept", [(*k, p) for k in every for p in (*S.parts, "network")], lambda x: (*at(x), x["part"]),
             lambda x, near: (lambda v: v and [*ends(v["kept"][lim(x), x["part"]][0], e["level"]), v["kept"][lim(x), x["part"]][1]])(mine(*at(x), near)))):
        X = table(run / f"{name}.csv")
        rows_once(log, f"D {name}.csv: every row once", [col(x) for x in X], rows)
        agree(f"D {name}.csv with its intervals" + ", age of the largest rate" * (name == "kept"), X, value, [*{"rates": ["windows_reported"], "detection": ["tiles"], "nine": ["nine_tiles"], "kept": ["largest_rate"]}[name], "lo", "hi", *["at_t_rel"] * (name == "kept")])
    ages = [next((k for k in X[0] if k.startswith("at_") and k.endswith("_t0") and float(k[3:-3]) == t), None) for t in T] if X else []
    n = [0, 0]
    for x in X:
        said, v = [x["every_age"], *[x.get(k) for k in ages]], mine(*at(x))
        if v is None or said != v["verdict"][lim(x), x["part"]]:
            n[v is not None and any(said == mine(*at(x), near)["verdict"][lim(x), x["part"]] for near in (LIMIT, -LIMIT))] += 1
    log.item("D kept.csv: what holds over every age and at each of them", len(X) * (1 + nt), n[0], None, f"{n[1]} from a window at its limit" if n[1] else "")
    new, old = [], []
    for ci, (r, name) in enumerate(cases):
        for k, v in load(run / "records" / f"case_{ci}.npz").items():
            what, w, s, *i = k.split("|")
            got = mine(r, name, w, s.replace("matched", "full"))
            new.append(got["kept"][lim({"limits": s}), "network"][0] if what == "largest" else got["nine"][lim({"limits": s}), T[int(i[0])]])
            old.append(v)
    compare(log, "D replicates that the run keeps: largest rate over the network, nine faults", new, old)
    truth, X = net.y[net.images[3]], table(run / "accuracy.csv")
    right = {(k, t): [float(np.mean((R18.partial(1, c, f"pred_{i18[i]}") if k == "unchanged" else Zi[k, c]["pred"][i]) == truth)) for c in range(nc)] for k in ("unchanged", *IMAGES) for i, t in enumerate(T)}
    key = lambda x: (x["images"], float(x["t_rel"]))  # noqa: E731
    rows_once(log, "D accuracy.csv: every row once", [key(x) for x in X], right)
    X = [x for x in X if key(x) in right]
    compare(log, "D accuracy.csv", [[np.mean(right[key(x)]), min(right[key(x)]), max(right[key(x)])] for x in X], [[float(x[k]) for k in ("accuracy", "lowest_chip", "highest_chip")] for x in X])
    X, est = table(run / "primary.csv"), {f"P{k + 1}": (r, name) for k, (r, name) in enumerate(CLAIMS)}
    said = [f"{name} of {r}, width median, limits quarter" for r, name in CLAIMS]
    log.item("D primary.csv: every claim once, in order, with its condition, width and limits", len(est), int([x["id"] for x in X] != list(est)) + sum(not x["claim"].endswith(" " + y) for x, y in zip(X, said)))
    value = lambda k, near=0.0: mine(*est[k], "median", "quarter", near)["kept"]["quarter", "network"][0] - e["level_kept"]  # noqa: E731
    agree("D primary.csv: estimates and intervals", [x for x in X if x["id"] in est], lambda x, near: ends(value(x["id"], near), e["level"]), ["estimate", "lo", "hi"])
    p = holm({k: value(k) for k in est})
    compare(log, "D primary.csv: p values, Holm", [p[x["id"]] for x in X if x["id"] in est], [[float(x[k]) for k in ("p_at_most", "p_holm")] for x in X if x["id"] in est])
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
