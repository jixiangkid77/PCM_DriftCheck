#!/usr/bin/env python3
"""Independent check of an E17.16 run, written from experiments/E17.16/E17_16_protocol.md and the plan; the experiment code is not used. Networks, devices and
averages are those of the checks of E17, E17.12, E18 and E18.4.

  A  plan against the protocol, the tiles that are not full and their share of the group checks, shape of the records, inputs of the design
  B  one chip of each network carried through a network of its own at two ages (one in a pipeline check), its tiles rebuilt: mean squares, windows without and
     with every fault, variance of the law. In the ResNet-18 some inputs of the later layers have another code at an edge: a hundredth of the difference to
     another age is allowed. In the transformer the order of summation moves sums at an edge between two codes and every later block
     passes the step on, so its values are compared by size, per depth, with those of two orders of summation
  C  every table from the records, with intervals, p values and Holm

    python experiments/E17.16/independent/e1716_check.py results/E17.16/<runstamp>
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

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.10", "E17.11", "E17.12", "E18", "E18.4")]
import e17_check as c17  # noqa: E402
import e18_check as c18  # noqa: E402
from e17_check import GMIN, adc, draws, drift_exponent, read_state, s_prog, set_bit, site, ss  # noqa: E402
from e1711_check import Log, compare, hashes, plan_of, table  # noqa: E402
from e1712_check import FAULTS as FAULTS_13, NEAR, Array, Law, check_table, claims, ends, own, top, windows  # noqa: E402
from e184_check import SignedLaw  # noqa: E402

# ---- the protocol ----
RUNS = {"E17": "results/E17/20261224_2358", "E17.2": "results/E17.2/20261225_1413", "E17.6": "results/E17.6/20261225_1704", "E18": "results/E18/20261228_0318"}
FULL = {"t": [1.0, 1e2, 1e4, 1e6], "chips_resnet": 16, "chips_vit": 6, "n_boot": 1000}
ALWAYS = {"seed_base": 20261460, "first_chip": 8, "level_kept": 0.01, "t_primary": 1e4, "level": 0.95}
QUARTERS, WIDTHS, CORR = {"full": 0.005, "quarter": 0.00125}, ["law", "median"], 0.65
FAULTS = ["data_line_open"] + [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)]
ROWS, M, STORED, TEST = 128, 16, 768, 256
AGAIN = {"resnet": (11, (0, 3)), "vit": (2, (0, 2))}                          # chip and ages of part B


def shapes(net, R, C):
    """Every tile of a matrix of R rows and C columns: first row, first column, rows, columns; whether it is a full one."""
    out = [(r, c, min(ROWS, R - r), min(ROWS, C - c)) for r in range(0, R, ROWS) for c in range(0, C, ROWS)]
    return out, [t[2] == ROWS and (net == "resnet" or t[3] == ROWS) for t in out]


class Part:
    """A tile whose empty rows get no input: devices, converter step, probe; the read states of an age."""

    def __init__(self, V, d, tp, q, p, over, rng, given=None):
        self.V, self.d, self.tp, self.q, self.p, self.over, self.rng, self.given = V, d, tp, q, p, over, rng, given
        self.C = V.shape[1]

    def codes(self, y):
        return adc(y[:, :self.C], self.q, 8), adc(y[:, self.C:], self.q / 4, 10)

    def residual(self, cg, kg):
        return (kg / 4 - cg.reshape(len(cg), -1, M).mean(axis=2)) * self.q

    def rebuild(self, i, t, x, X, at):
        x, X = x.astype(float), X.astype(float)
        z = [self.rng.standard_normal((2,) + self.tp.shape) for _ in range(3)]
        if self.given:
            for j, e in ((1, z[0]), (2, z[2])):
                self.given(e, j + 2 * i)
        z[1] = CORR * z[0] + math.sqrt(1 - CORR ** 2) * z[1]
        S = [[read_state(*self.d[p], a, e[p]) for p in (0, 1)] for a, e in zip((max(t / 2, 1.0),) * 2 + (t,), z)]
        P, a = self.residual(*self.codes(self.p[None] @ (S[0][0] - S[0][1]))), self.over(x[-TEST:])
        ms = ((self.residual(*self.codes(x[-TEST:] @ (S[1][0] - S[1][1]))) - a[:, None] * P) ** 2).mean(axis=0)
        s, a, G, g = own(ms), self.over(X)[:, None], S[2], at["g"]
        cd, ck = self.codes(X @ (G[0] - G[1]))
        out, F = {"ms": ms, "healthy": windows((self.residual(cd, ck) - a * P) / s)}, []
        cols = slice(g * M, (g + 1) * M)
        for f in FAULTS:
            cg, j = cd[:, cols].copy(), at["j1"]
            if f == "data_line_open":
                k, keep = g * M + j, 1 - at["pol"]
                cg[:, j] = adc((X @ G[keep][:, k] * (1 if keep == 0 else -1))[:, None], self.q, 8)[:, 0]
            else:
                cg[:, j] = set_bit(cg[:, j], int(f[4]), int(f[6]))
            F.append((self.residual(cg, ck[:, [g]]) - a * P[:, [g]]) / s[g])
        out["faulty"] = windows(np.concatenate(F, axis=1))
        return out


class ResNet:
    def __init__(self, run, tiles, e, ages):
        self.p17, self.J, self.net = plan_of(REPO / RUNS["E17"]), json.loads((REPO / RUNS["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8")), c17.Net()
        s, order = self.p17["e17"], ss(20261236, 1).permutation(len(self.net.y))
        a, self.cal, self.e, self.tiles, self.ages = s["first_image"], order[:self.p17["e14"]["n_cal_img"]], e, tiles, ages
        self.images, self.n = (order[a:a + s["n_store"]], order[a + s["n_store"]:a + s["n_store"] + s["n_use"]]), s["n_store"]
        self.hw = {}
        self.net.run(self.net.x(self.cal[:1]), self.net.plain(lambda n, v: self.hw.setdefault(n, self.net.cols(n, v)[1:])))
        self.matrices = {n: (v.shape, "layer1" if n == "conv1" else n.split(".")[0], self.hw[n][0] * self.hw[n][1]) for n, v in self.net.V.items() if n != "linear"}
        self.ranges, self.laws = None, {}

    def gather(self, idx, pos, run):
        """Inputs of the tiles at the positions; run: the pass of the network with a tap."""
        out, lo = [np.zeros((len(p), ROWS), np.float32) for p in pos], [0]

        def tap(n, inp):
            for b in [b for b, x in enumerate(self.tiles) if x[0] == n]:
                u, h, w = self.net.cols(n, self.ranges.dac(n, inp))
                k = pos[b] - lo[0] * h * w
                i = np.nonzero((k >= 0) & (k < len(inp) * h * w))[0]
                r, nr = self.tiles[b][1], self.tiles[b][3]
                out[b][i, :nr] = u[k[i], r:r + nr]
        for lo[0] in range(0, len(idx), 50):
            self.net.run(self.net.x(idx[lo[0]:lo[0] + 50]), run(tap))
        return out

    def prepare(self):
        self.ranges = c17.Ranges(self.net, self.cal, self.n)
        self.Xd = self.gather(self.cal[:self.n], [ss(self.e["seed_base"], 6, b).integers(0, self.n * math.prod(self.hw[x[0]]), 512) for b, x in enumerate(self.tiles)], self.net.plain)
        return self.Xd

    def through(self, c, i, turned):
        t, seq, seed = self.ages[i], (self.p17["e17"]["seed_base"], 9, 1, c), self.e["seed_base"]
        runs, long = self.p17["e15"]["eval_runs"]
        places = [math.prod(self.hw[x[0]]) for x in self.tiles]
        ps = [ss(seed, 4, c, b).integers(0, self.n * k, STORED) for b, k in enumerate(places)]
        pu = [(ss(seed, 7, c, b).integers(0, len(self.images[1]) * k - long + 1, (runs, 1)) + np.arange(long)).ravel() for b, k in enumerate(places)]
        G = c17.chip_state(self.net, seq, max(t / 2, 1.0), 1 + 2 * i)
        gain = c17.gain_of(self.ranges, G)
        store = self.gather(self.images[0], ps, lambda tap: c17.analog(self.net, self.ranges, G, gain, tap))
        H = c17.chip_state(self.net, seq, t, 2 + 2 * i)
        return store, self.gather(self.images[1], pu, lambda tap: c17.analog(self.net, self.ranges, H, gain, tap))

    def array(self, b, c):
        n, r, k, nr, nc = self.tiles[b]
        V = np.zeros((ROWS, nc))
        V[:nr] = self.net.V[n][r:r + nr, k:k + nc]
        return Array(V, self.Xd[b], M, (self.e["seed_base"], 1, 0, b, c))

    def part(self, b, c, i):
        A = self.array(b, c)
        return Part(A.V[:, :A.C], A.d, A.tp, A.q, A.p, lambda x: x.sum(axis=1) / A.p.sum(), ss(self.e["seed_base"], 2, 0, b, c, i))

    def site(self, b, c):
        return site(self.e["seed_base"], b, c, self.tiles[b][3], self.tiles[b][4] // M)

    def law(self, b, x, i):
        if b not in self.laws:
            self.laws[b] = Law(self.array(b, 0), [(t, max(t / 2, 1.0)) for t in self.ages], (self.e["seed_base"], 5, 0, b), plan_of(REPO / RUNS["E17.2"])["e17_2"]["law_draws"])
        return self.laws[b].variance(x, i)

    def depth(self, b):
        return "conv1" if self.tiles[b][0] == "conv1" else self.tiles[b][0].split(".")[0]

    def full(self):
        """Development windows and full tiles: part, windows, mean squares, factor of the law, tiles of the matrix that it stands for."""
        r, use = REPO / RUNS["E17"], self.J["blocks"]["use"]
        arm, rule = [a[0] for a in self.p17["arms"]].index("timed"), [a[0] for a in self.p17["rules"]].index("p1_shrunk")
        dev = [(x[0].split(".")[0], np.load(r / "records" / f"cal_{b}.npz")["cal"][arm, rule][..., :2].reshape(-1, 2)) for b, x in enumerate(self.J["blocks"]["dev"])]
        layer, out, names = [x[0] for x in use], [], FAULTS_13
        for b, x in enumerate(use):
            Z = [np.load(REPO / RUNS[k] / "records" / f"tile_{b}.npz") for k in ("E17.2", "E17.6")]
            get = lambda k, at: np.concatenate([z[k][at] for z in Z], axis=1)  # noqa: E731,B023
            out.append((x[0].split(".")[0], get("healthy", 1)[..., :2], get("faulty", 1)[..., [names.index(f) for f in FAULTS], :][..., :2], get("ms", 1), get("rho", (1, 1)), self.J["tiles"][x[0]] / layer.count(x[0])))
        return dev, out


class Transformer:
    def __init__(self, run, tiles, e, ages):
        self.R = c18.Run(REPO / RUNS["E18"])
        self.net, self.e, self.tiles, self.ages, self.laws = c18.Net(self.R), e, tiles, ages, {}
        self.D = {n: {"q": self.R.design()[n + ".step"], "p": self.R.design()[n + ".probe"] / 127.0} for n in self.net.names}
        self.matrices = {n: (v.shape, n.split(".")[-1], 65) for n, v in self.net.V.items() if n.startswith("blocks")}

    def prepare(self):
        return []

    def through(self, c, i, turned):
        """Inputs of the tiles; turned: the rows of every tile are summed in the opposite order."""
        net, t, G, gain, seed, out = self.net, self.ages[i], {}, {}, self.e["seed_base"], []
        for n in net.names:
            d = net.devices(1, c, n)
            G[n] = [(read_state(d[0], d[2], a, z[0]) - read_state(d[1], d[3], a, z[1])).astype(np.float32) for a, z in ((max(t / 2, 1.0), net.noise(1, c, n, 1 + 2 * i)), (t, net.noise(1, c, n, 2 + 2 * i)))]
            q, p = self.D[n]["q"].astype(float), self.D[n]["p"]
            y = adc(np.array([p[r:r + ROWS] @ G[n][0][r:r + ROWS] for r in range(0, len(p), ROWS)]), q, 8) * q
            gain[n] = net.reference(n, p) / float(np.abs(y).sum())
        runs, long = self.R.runs[1]
        for j, (key, images, some, size) in enumerate(((4, self.R.e["n_store"], STORED, 1), (7, self.R.e["n_use"], runs, long))):
            pos = [(ss(seed, key, c, b).integers(0, images * 65 - size + 1, (some, 1)) + np.arange(size)).ravel() for b in range(len(self.tiles))]
            g, done, X = {n: net.parts(G[n][j], turned, 1 / 127) for n in net.names}, dict.fromkeys(net.names, 0), [np.zeros((len(p), ROWS), np.float32) for p in pos]

            def layer(n, u):
                k, lo = net.codes(n, u), done[n]                              # noqa: B023
                done[n] = lo + len(k)                                         # noqa: B023
                for b, (m, r, _, nr, _) in enumerate(self.tiles):
                    if m == n:
                        on = np.nonzero((pos[b] >= lo) & (pos[b] < lo + len(k)))[0]                    # noqa: B023
                        X[b][on, :nr] = k[pos[b][on] - lo, r:r + nr] / 127.0  # noqa: B023
                y = sum(np.clip(np.rint(x / q), -128, 127) * q for x, q in zip(net.sums(k, g[n], turned), self.D[n]["q"]))                       # noqa: B023
                return y * np.float32(gain[n] * net.a[n] * net.big[n] / (1 - GMIN))
            net.run(net.images[2 + j], layer)
            out.append(X)
        return out

    def values(self, b):
        n, r, k, nr, nc = self.tiles[b]
        V = np.zeros((ROWS, nc))
        V[:nr] = self.net.V[n][r:r + nr, k:k + nc]
        return V, float(self.D[n]["q"][r // ROWS, k]), np.r_[self.D[n]["p"][r:r + nr], np.zeros(ROWS - nr)]

    def part(self, b, c, i):
        (n, r, k, nr, nc), (V, q, p) = self.tiles[b], self.values(b)
        A = np.concatenate([V, np.clip(V.reshape(ROWS, -1, M).mean(axis=2), -1, 1)], axis=1)
        tp, tn = GMIN + (1 - GMIN) * np.maximum(A, 0), GMIN + (1 - GMIN) * np.maximum(-A, 0)
        z = np.random.default_rng(np.random.SeedSequence([self.e["seed_base"], 1, 1, b, c]).spawn(3)[0]).standard_normal((4,) + A.shape)
        d = [[np.maximum(g + s_prog(g) * z[j], 0), drift_exponent(g, z[2 + j])] for j, g in enumerate((tp, tn))]
        of, at = self.net.devices(1, c, n), (slice(r, r + nr), slice(k, k + nc))
        for j in (0, 1):
            for w in (0, 1):
                d[j][w][:nr, :nc] = of[j + 2 * w][at]

        def given(e, role):
            e[:, :, :nc] = 0
            e[:, :nr, :nc] = self.net.noise(1, c, n, role)[(slice(None), *at)]
        return Part(V, [tuple(x) for x in d], tp, q, p, lambda x: x @ np.sign(p) / np.abs(p).sum(), ss(self.e["seed_base"], 2, 1, b, c, i), given)

    def site(self, b, c):
        return site(self.e["seed_base"] + 1, b, c, self.tiles[b][3], self.tiles[b][4] // M)

    def law(self, b, x, i):
        if b not in self.laws:
            V, q, p = self.values(b)
            A = np.concatenate([V, np.clip(V.reshape(ROWS, -1, M).mean(axis=2), -1, 1)], axis=1)
            L = SignedLaw.__new__(SignedLaw)
            Law.__init__(L, SimpleNamespace(V=A, tp=GMIN + (1 - GMIN) * np.maximum(A, 0), m=M, C=V.shape[1], q=q, p=p), [(t, max(t / 2, 1.0)) for t in self.ages], (self.e["seed_base"], 5, 1, b), self.R.e["law_draws"])
            self.laws[b] = L
        return self.laws[b].variance(x, i)

    def depth(self, b):
        return ("blocks 0 to 3", "blocks 4 to 7", "blocks 8 to 11")[int(self.tiles[b][0].split(".")[1]) // 4]

    def full(self):
        T, on = self.net.tiles, [c18.FAULTS.index(f) for f in FAULTS]
        dev = [(x[0].split(".")[-1], self.R.record(0, b)["healthy"][c18.PROBE, 0].reshape(-1, 2)) for b, x in enumerate(T[0])]
        layer, out = [x[0] for x in T[1]], []
        for b, x in enumerate(T[1]):
            z = {k: self.R.record(1, b)[k][c18.PROBE] for k in ("healthy", "faulty", "ms", "rho")}
            out.append((x[0].split(".")[-1], z["healthy"], z["faulty"][..., on, :], z["ms"], z["rho"], self.net.count[x[0]] / layer.count(x[0])))
        return dev, out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log = Path(sys.argv[1]).resolve(), Log()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke, T = P["e17_16"], P["smoke"], P["e17_16"]["t"]
    want = ALWAYS | ({} if smoke else FULL)
    log.item("A plan: numbers, widths, shares, faults, correlation, runs", len(want) + 5, sum(e[k] != v for k, v in want.items()) + (P["widths"] != WIDTHS) + (P["shares"] != QUARTERS) + (P["faults"] != FAULTS) + (P["corr"] != CORR) + (P["runs"] != list(RUNS.values())))
    hashes(log, cfg, smoke)
    tiles = {n: [tuple(x) for x in v] for n, v in P["tiles"].items()}
    nets = {"resnet": ResNet(run, tiles["resnet"], e, T), "vit": Transformer(run, tiles["vit"], e, T)}
    chips = {"resnet": [e["first_chip"] + d for d in range(e["chips_resnet"])], "vit": list(range(e["chips_vit"]))}
    checks, bad = {}, 0
    for n, X in nets.items():
        have, checks[n] = {}, {}
        for b in tiles[n]:
            have.setdefault((b[0], b[3:]), []).append(b[1:])
        blocks = {b[0].split(".")[1] for b in tiles[n]} if smoke and n == "vit" else None
        for m, ((R, C), part, places) in X.matrices.items():
            if blocks and m.split(".")[1] not in blocks:
                continue
            for t, whole in zip(*shapes(n, R, C)):
                q = "full" if whole else f"{t[2]}x{t[3]}"
                checks[n][part, q] = checks[n].get((part, q), 0) + math.ceil(t[3] / M) * places
                if not whole:
                    v = have.get((m, t[2:]), [])
                    bad += (t not in v) if n == "resnet" else (len(v) != 1)
            bad += sum(m == k[0] and any(t not in shapes(n, R, C)[0] for t in v) for k, v in have.items())
    log.item("A tiles that are not full: every one of the ResNet-18, one of every shape of every matrix of the transformer", sum(map(len, tiles.values())), int(bad))
    Z = {(n, c, i): dict(np.load(run / "records" / f"{n}_{c}_{i}.npz")) for n in nets for c in chips[n] for i in range(len(T))}
    bad = 0
    for (n, c, _), z in Z.items():
        for b, x in enumerate(tiles[n]):
            K = x[4] // M
            bad += sum(z[f"{k}_{b}"].shape != v or not np.isfinite(z[f"{k}_{b}"]).all() for k, v in (("healthy", (80, K, 2)), ("faulty", (80, 9, 2)), ("ms", (K,)), ("law", ()))) + (int(z[f"group_{b}"]) != nets[n].site(b, c)["g"])
    log.item("A records: shapes, finite values, group with the fault", len(Z), int(bad))
    with np.load(run / "records" / "design.npz") as z:
        Xd = nets["resnet"].prepare()
        d = [float(np.abs(z[f"inputs_{b}"] - x).max()) for b, x in enumerate(Xd)]
    log.item("A inputs of the calibration images at the tiles of the ResNet-18", len(d), int((np.array(d) > 1e-6).sum()), None, f"largest difference {max(d):.0e}")
    # B
    for n, X in nets.items():
        c, ages = (chips[n][0], (len(T) - 1,)) if smoke else AGAIN[n]
        for i in ages:
            size = {}
            both = []
            for turned in (False,) if n == "resnet" else (False, True):       # one order after the other, the inputs of both do not fit
                v = X.through(c, i, turned)
                both.append([X.part(b, c, i).rebuild(i, T[i], v[0][b], v[1][b], X.site(b, c)) | {"law": X.law(b, v[0][b].astype(float), i)} for b in range(len(tiles[n]))])
            for b in range(len(tiles[n])):
                rec, got = {k: Z[n, c, i][f"{k}_{b}"] for k in ("ms", "healthy", "faulty", "law")}, [v[b] for v in both]
                for k, v in rec.items():
                    gap = lambda x, y: (np.abs(np.asarray(x, float) - np.asarray(y, float)) / np.maximum(np.abs(np.asarray(v, float)), 1e-9)).ravel()  # noqa: E731,B023
                    size.setdefault((k, X.depth(b)), []).append((gap(got[0][k], v), gap(got[0][k], got[-1][k]), gap(Z[n, c, 0 if i else len(T) - 1][f"{k}_{b}"], v)))
            name = f"B {n}, chip {c}, {T[i]:g} t0"
            for (k, d), v in size.items():
                a, o, far = [np.concatenate(q) for q in zip(*v)]                                      # to the run, between two orders of summation, and of the same tiles at another age to the run
                if n == "resnet":                                             # the image is the same everywhere; later inputs have some codes at an edge, one of which moves a whole window
                    tol = 1e-4 if k == "law" else 1e-5                       # the inputs are kept in single precision
                    off = int((a > tol).sum())
                    log.item(f"{name}: {k}, {d}", a.size, off if d == "conv1" else int(not np.median(a) <= max(tol, 0.01 * np.median(far)) or a.max() > 0.2), None,
                             f"median relative difference {np.median(a):.0e}, to another age {np.median(far):.0e}; largest {a.max():.0e}, {off} above {tol:g}")
                else:
                    log.item(f"{name}: {k}, {d}", a.size, int(not np.median(a) <= max(3 * np.median(o), 1e-3)), None, f"median relative difference {np.median(a):.0e}, between two orders of summation {np.median(o):.0e}")
    # C
    rates, nine, kinds, V = {}, {}, {}, {}
    for j, (n, X) in enumerate(nets.items()):
        dev, full = X.full()
        sd, su, B = [p for p, _ in dev], [x[0] for x in full], e["n_boot"]
        part = [X.matrices[x[0]][1] for x in tiles[n]]
        label = [f"{p} {x[3]}x{x[4]}" for p, x in zip(part, tiles[n])]
        Wd, Wf, Wp = [draws(v, B, e["seed_base"], 11, j, k) for k, v in enumerate((sd, su, label))]
        parts, total = list(dict.fromkeys(sd)), sum(checks[n].values())
        for (p, q), v in checks[n].items():
            kinds[n, p, q] = [su.count(p) if q == "full" else label.count(f"{p} {q}"), 16 if (n, q) == ("resnet", "full") else 8 if q == "full" else len(chips[n]), v / total]
        L = {}
        for p in parts:
            at = [b for b, x in enumerate(sd) if x == p]
            for s, a in QUARTERS.items():
                L[p, s] = np.stack([top(np.concatenate([dev[b][1][:, k] for b in at]).astype(float), np.repeat(at, [len(dev[b][1]) for b in at]), Wd, a) for k in (0, 1)], axis=1)

        def above(x, lim):
            """Share of the windows above one of the limits: every limit raised by a few roundings, as it is, lowered; per replicate."""
            u, back = np.unique(lim, axis=0, return_inverse=True)
            a, b = x[..., 0].ravel(), x[..., 1].ravel()
            return np.array([[((a > q[0] * (1 + near)) | (b > q[1] * (1 + near))).mean() for q in u] for near in NEAR])[:, back.ravel()]
        old = [c18.Run(REPO / RUNS["E18"]).T.index(t) for t in T]
        mean = lambda W, v, on: (v * W)[..., on].sum(axis=-1) / W[:, on].sum(axis=1)  # noqa: E731
        for i, t in enumerate(T):
            z, z0 = [[Z[n, c, k] for c in chips[n]] for k in (i, 0)]
            for w in WIDTHS:
                H, F = [], []
                for b in range(len(tiles[n])):
                    ms, m0 = [np.stack([q[f"ms_{b}"] for q in v]) for v in (z, z0)]
                    grow = np.sqrt([float(q[f"law_{b}"]) / float(r[f"law_{b}"]) for q, r in zip(z, z0)]) if w == "law" else np.median(np.sqrt(ms / m0), axis=1)
                    u, g = own(m0) * grow[:, None] / own(ms), [int(q[f"group_{b}"]) for q in z]
                    h, f = [np.stack([q[f"{k}_{b}"].astype(float) for q in z]) for k in ("healthy", "faulty")]
                    H.append(np.stack([h[..., 0] / u[:, None], h[..., 1] / u[:, None] ** 2], axis=-1))
                    u = u[np.arange(len(g)), g][:, None, None]
                    F.append(np.stack([f[..., 0] / u, f[..., 1] / u ** 2], axis=-1))
                Hf, Ff = [], []
                for _, h, f, ms, rho, _ in full:
                    u = (rho[old[i]] if w == "law" else np.median(np.sqrt(ms[old[i]] / ms[0]), axis=1))[:, None, None]
                    for v, x in ((Hf, h[old[i]].astype(float)), (Ff, f[old[i]].astype(float))):
                        v.append(np.stack([x[..., 0] / u, x[..., 1] / u ** 2], axis=-1))
                for s in QUARTERS:
                    a, b = [np.stack([above(x, L[p, s]) for x, p in zip(v, q)], axis=-1) for v, q in ((H, part), (Hf, su))]
                    na, nb = [np.stack([np.mean([above(x[..., k, :], L[p, s]) for k in range(9)], axis=0) for x, p in zip(v, q)], axis=-1) for v, q in ((F, part), (Ff, su))]
                    r = {(p, "full"): mean(Wf, b, [x == p for x in su]) for p in parts} | {(p, q): mean(Wp, a, [x == f"{p} {q}" for x in label]) for p, q in checks[n] if q != "full" and f"{p} {q}" in label}
                    key, some = (n, w, s, t), {p for p, q in r if q != "full"}
                    weight = {k: checks[n][k] for k in r}
                    every = {p: sum(r[k] * v for k, v in weight.items() if k[0] == p) / sum(v for k, v in weight.items() if k[0] == p) for p in parts}
                    rates |= {(*key, *k): v for k, v in r.items()} | {(*key, p, "all"): every[p] for p in some}
                    size = {p: sum(v for k, v in checks[n].items() if k[0] == p) for p in parts}
                    v = [sum(q[p] * size[p] for p in parts) / sum(size.values()) for q in ({p: r[p, "full"] for p in parts}, every)]
                    rates |= {(*key, "network", "full"): v[0], (*key, "network", "all"): v[1], (*key, "network", "all minus full"): v[1] - v[0]}
                    V[n, w, s, t] = v[1]
                    tw = np.array([x[5] for x in full])
                    nine |= {(*key, "partial"): mean(Wp, na, [True] * len(label)), (*key, "full, the same parts"): mean(Wf * tw, nb, [x in part for x in su])}
    X = table(run / "tiles.csv")
    log.item("C tiles.csv: every row once", len(kinds), len({(x["network"], x["part"], x["shape"]) for x in X} ^ set(kinds)) + abs(len(X) - len(kinds)))
    compare(log, "C tiles.csv", [kinds[x["network"], x["part"], x["shape"]] for x in X], [[float(x[k]) for k in ("tiles_measured", "chips", "share_of_the_group_checks")] for x in X])
    where = lambda x: (x["network"], x["width"], x["limits"], float(x["t_rel"]))  # noqa: E731
    check_table(log, run, "rates", lambda x: (*where(x), x["part"], x["tiles"]), rates, ("windows_reported", "lo", "hi"), level=e["level"])
    check_table(log, run, "nine", lambda x: (*where(x), x["tiles"]), nine, ("nine_tiles", "lo", "hi"), level=e["level"])
    p = e["t_primary"]
    est = [rates[n, "law", "quarter", p, "network", "all minus full"] for n in nets] + [np.max([V[n, "law", "quarter", t] for t in T], axis=0) - e["level_kept"] for n in nets]
    est += [nine[n, "law", "quarter", p, "partial"] - nine[n, "law", "quarter", p, "full, the same parts"][::-1] for n in nets]
    claims(log, run / "primary.csv", {f"P{k + 1}": v for k, v in enumerate(est)}, e["level"])
    log.item("C primary.csv: finite", 6, int(not np.isfinite([ends(v)[1] for v in est]).all()))
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
