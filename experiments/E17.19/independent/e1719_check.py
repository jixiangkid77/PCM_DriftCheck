#!/usr/bin/env python3
"""Independent check of an E17.19 run, written from experiments/E17.19/E17_19_protocol.md and the plan; the experiment code is not used. Networks, tiles, draws
and sites are those of the check of E17.15, device formulas those of the check of E17, window sums and averages those of the check of E17.12, the tables of a
pair of devices and the items those of the check of E17.18.

  A  plan against the protocol, hashed inputs, shape of the records, group with the fault
  B  arrays rebuilt from the draws and the stored input codes: every tile of the development arrays and of the evaluation on one of its chips with one
     scale, the chips and the scales in turn, every age: clipped values, range of the checksum converter, codes at the ends of its range, mean squares,
     healthy windows, windows with every fault, factor of the law. A sum at the edge between two codes can fall to either side: values of an array with
     such a sum are counted apart. The range of a tile of the transformer is taken from the record here
  C  the transformer without devices on the calibration images, in two orders of summation: design inputs and range of the checksum converter of every tile
     and scale. The records of the scale 1 against those of E17, E17.2, E17.6 and E18, every array
  D  every table from the records, with intervals, p values and Holm

    python experiments/E17.19/independent/e1719_check.py results/E17.19/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import copy  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.11", "E17.12", "E17.15", "E17.18", "E18")]
import e18_check as c18  # noqa: E402
from e17_check import GMIN, adc, draws, drift_exponent, read_state, s_prog, set_bit, site, ss  # noqa: E402
from e1711_check import Log, between, compare, hashes, plan_of, rows_once, table  # noqa: E402
from e1712_check import FAULTS as FAULTS_13, ends, evaluate, own, top, windows  # noqa: E402
from e1715_check import ResNet, Transformer  # noqa: E402
from e1718_check import GRID, Seen, claims, moments  # noqa: E402

# ---- the protocol ----
RUNS = {"E17": "results/E17/20261224_2358", "E17.2": "results/E17.2/20261225_1413", "E17.6": "results/E17.6/20261225_1704", "E18": "results/E18/20261228_0318"}
FULL = {"t": [1.0, 1e4, 1e6], "n_boot": 1000}
ALWAYS = {"seed_base": 20261519, "margin": 1.1, "probe_range": 0.9, "alpha_window": 0.01, "t_primary": 1e4, "level_kept": 0.01, "level": 0.95}
SCALES, WIDTHS, SHARES, CORR = [1, 2, 3, 4], ["law", "median"], {"full": 0.005, "quarter": 0.00125}, 0.65
FAULTS = FAULTS_13 + ["data_device_stuck", "checksum_pair_open"] + [f"ckadc_{b}_1" for b in (9, 8, 7, 6)]
ROWS, M, TEST, DESIGN, DRAWS, TOKENS = 128, 16, 256, 512, 16, 65
T172 = [1.0, 1e2, 1e4, 1e6]                                                  # ages of E17.2 and E18: read states, stored inputs and the modelled arrays of the law follow them

# ---- what may differ ----
EXACT, SINGLE = 1e-9, 1e-6        # 64 and 32 bits
EDGE = 1e-9                       # a sum is at the edge between two codes if it is less than this from it, in steps
TWICE = 2.0                       # the range from the network of this check may be this much further from the run than its two orders of summation from each other


def normal_draws(X, net, s, b, d, shape):
    """Normal draws of the devices of the array of tile b on chip d: programmed values and exponents of both polarities."""
    seq = (X.seed, 1, s, b, d + 8 * s) if net == "resnet" else (X.seed, 8, s, b, d, 0)
    return np.random.default_rng(np.random.SeedSequence([int(i) for i in seq]).spawn(3)[0]).standard_normal((4,) + shape)


def stored(V, c):
    """Stored values of the data columns and of the checksum columns with the scale c."""
    return np.concatenate([V, np.clip(c / M * V.reshape(ROWS, -1, M).sum(axis=2), -1, 1)], axis=1)


def needed(V, c, q, p, Xd, e):
    """Range that the checksum columns need over that of the data columns: their outputs with the target values for the design inputs and for the probe."""
    U = (1 - GMIN) * stored(V, c)[:, V.shape[1]:]
    return max(e["margin"] * float(np.abs(Xd @ U).max()) / (128 * q), float(np.abs(p @ U).max()) / (e["probe_range"] * 128 * q))


def wider(*a):
    """Factor on the range and the step of the checksum converter."""
    return max(1.0, needed(*a))


class Scaled:
    """The array of a tile on a chip (a tile of the check of E17.15, scale 1) with the scale c: devices of the data columns, read noise and normal draws as they
    are, other targets of the checksum devices, the range of the checksum converter times `wide`."""

    def __init__(self, A, z, c, wide):
        self.A, self.c, self.C, self.K, self.q, self.step, self.edge = copy.copy(A), c, A.C, A.C // M, A.q, wide * A.q / 4, False
        C, V = A.C, stored(A.V, c)
        self.V, self.clipped = V, float((np.abs(c / M * A.V.reshape(ROWS, -1, M).sum(axis=2)) > 1).mean())
        self.tp = np.concatenate([A.tp[:, :C], GMIN + (1 - GMIN) * np.maximum(V[:, C:], 0)], axis=1)
        tn = GMIN + (1 - GMIN) * np.maximum(-V[:, C:], 0)
        new = [(np.maximum(g + s_prog(g) * z[k][:, C:], 0), drift_exponent(g, z[2 + k][:, C:])) for k, g in enumerate((self.tp[:, C:], tn))]
        self.A.tp, self.A.d = self.tp, [tuple(np.concatenate([old[:, :C], x], axis=1) for old, x in zip(pair, mine)) for pair, mine in zip(A.d, new)]

    def conv(self, y, q, bits):
        x = y / q
        self.edge |= bool((np.abs(x - np.floor(x) - 0.5) < EDGE).any())
        return adc(y, q, bits)

    def codes(self, y):
        return self.conv(y[:, :self.C], self.q, 8), self.conv(y[:, self.C:], self.step, 10)

    def residual(self, cd, ck):
        """Output of the checksum column minus c / 16 times the sum of the outputs of its data columns."""
        return ck * self.step - self.c / M * self.q * cd.reshape(len(cd), -1, M).sum(axis=-1)

    def fault(self, X, state, f, cd, ck):
        """Residual of the group of the site with the fault f, new after the renewal."""
        at, C = self.A.at, self.C
        g, j1 = at["g"], at["j1"]
        cols, cg, kg = np.r_[g * M:(g + 1) * M, C + g], cd[:, g * M:(g + 1) * M].copy(), ck[:, [g]]
        kind, *v = f.split("_")
        if kind == "adc":
            cg[:, j1] = set_bit(cg[:, j1], int(v[0]), int(v[1]))
        elif kind == "ckadc":
            kg = set_bit(kg, int(v[0]), int(v[1]), 10)
        else:
            P, N = [s[:, cols].copy() for s in state]
            j = M if kind == "checksum" else j1
            if f.endswith("pair_open"):
                P[:, j] = N[:, j] = 0
            elif f.endswith("line_open"):
                (N if at["pol"] else P)[:, j] = 0
            else:
                i, j = (at["i8"], at["j8"]) if f == "data_group8_stuck" else (np.array([at["i1"]]), np.array([j]))
                t = self.tp[i, cols[j]]
                P[i, j] = np.where(t - GMIN < 1 - t, 1.0, GMIN)                                         # the end of the range that is further away
            y = X @ (P - N)
            cg, kg = self.conv(y[:, :M], self.q, 8), self.conv(y[:, M:], self.step, 10)
        return self.residual(cg, kg)[:, 0]


class Law:
    """Variance law of a tile with the scale c: clipped checksum values, rounding of its checksum converter, modelled arrays with the draws of the scale 1."""

    def __init__(self, V, p, q, step, c, over, seq):
        C, self.p, self.over, self.parts = V.shape[1] * M // (M + 1), p, over, []
        group = lambda y: y[..., C:] - c / M * y[..., :C].reshape(*y.shape[:-1], -1, M).sum(axis=-1)  # noqa: E731
        tp, tn, move = GMIN + (1 - GMIN) * np.maximum(V, 0), GMIN + (1 - GMIN) * np.maximum(-V, 0), np.zeros((len(T172), DRAWS))
        for j in range(DRAWS):
            r1, r2 = [np.random.default_rng(x) for x in np.random.SeedSequence([*seq, j]).spawn(2)]
            z = r1.standard_normal((4,) + V.shape)
            d = [(np.maximum(g + s_prog(g) * z[k], 0), drift_exponent(g, z[2 + k])) for k, g in enumerate((tp, tn))]

            def probed(t):
                e = r2.standard_normal((2,) + V.shape)
                return group(p @ (read_state(*d[0], t, e[0]) - read_state(*d[1], t, e[1])))  # noqa: B023
            for i, t in enumerate(T172):
                move[i, j] = np.mean((probed(t) - probed(max(t / 2, 1.0))) ** 2)                      # drift and noise of the probe since the renewal
        for t, x in zip(T172, move.mean(axis=1)):
            mean, var = [np.interp(V, GRID, y) for y in moments(t)]
            self.parts.append((group(mean), var[:, C:] + (c / M) ** 2 * var[:, :C].reshape(ROWS, -1, M).sum(axis=2), x))
        self.rounding = (step ** 2 + (c / M) ** 2 * M * q ** 2) / 12

    def variance(self, X, i):
        """Mean over the inputs X and the groups at the i-th age, centre at the probe."""
        mu, va, move = self.parts[i]
        a = self.over(X)
        Z, a2 = X - np.outer(a, self.p), np.mean(a * a)
        G = Z.T @ Z / len(Z)
        return np.mean(((G @ mu) * mu).sum(axis=0) + np.diag(G) @ va) + a2 * move + (1 + a2) * self.rounding


def inputs(X, net, A, s, b, d, i, part):
    """Input codes of the array over the largest code: the stored inferences of a renewal or those in use at the i-th age of E17.2 and E18."""
    if net == "vit":
        return A.inputs(i, part)
    run, name = (REPO / RUNS["E17"], f"dev_{d}") if s == 0 else (REPO / RUNS["E17.2" if d < 8 else "E17.6"], f"chip_{8 + d}")
    with np.load(run / "partial" / f"{name}.npz") as z:
        return z[f"{part}_{i}_{b}"] / 255.0


def rebuild(X, net, A, s, b, d, c, wide, ages, law=None):
    """Every record of the array A of tile b on chip d with the scale c, and the ages at which a sum lies at an edge."""
    R = Scaled(A, normal_draws(X, net, s, b, d, A.tp.shape), c, wide)
    out, edge, g, var = {k: [] for k in ("ends", "healthy", "faulty", "ms")}, [], A.at["g"], []
    for t in ages:
        i, R.edge = T172.index(t), False
        S = R.A.reads(i)
        G, x, Xu = [u[0] - u[1] for u in S], inputs(X, net, A, s, b, d, i, "store"), inputs(X, net, A, s, b, d, i, "use")
        a, au = A.over(x[-TEST:])[:, None], A.over(Xu)[:, None]
        probe, test, use = R.codes(A.p[None] @ G[0]), R.codes(x[-TEST:] @ G[1]), R.codes(Xu @ G[2])
        P = R.residual(*probe)
        out["ms"].append(((R.residual(*test) - a * P) ** 2).mean(axis=0))
        s0 = own(out["ms"][0])
        out["ends"].append([[int(((k == -512) | (k == 511)).sum()), k.size] for _, k in (probe, test, use)])
        out["healthy"].append(windows((R.residual(*use) - au * P) / s0))
        if s:
            r = np.stack([R.fault(Xu, S[2], f, *use) for f in FAULTS], axis=1)
            out["faulty"].append(windows((r - au * P[0, g]) / s0[g]))
            var.append(law.variance(x, i))
        edge.append(R.edge)
    return {k: np.array(v) for k, v in out.items()} | {"clipped": R.clipped, "rho": np.sqrt(np.array(var) / var[0]) if s else None}, np.array(edge)


def design_inputs(X, seed, turned):
    """Input codes of 512 single tokens of the calibration images for every tile of both sets, from the transformer without devices."""
    net = X.net
    pos = [[ss(seed, 6, s, b).integers(0, len(net.cal) * TOKENS, (DESIGN, 1)).ravel() for b in range(len(net.tiles[s]))] for s in (0, 1)]
    out, done = [[np.zeros((DESIGN, ROWS)) for _ in v] for v in pos], dict.fromkeys(net.names, 0)

    def seen(n, k):
        lo = done[n]
        done[n] = lo + len(k)
        for s in (0, 1):
            for b, (m, r, _) in enumerate(net.tiles[s]):
                if m == n:
                    on = np.nonzero((pos[s][b] >= lo) & (pos[s][b] < lo + len(k)))[0]
                    out[s][b][on] = k[pos[s][b][on] - lo, r:r + ROWS] / 127.0
    net.run(net.cal, net.target(turned, seen))
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log = Path(sys.argv[1]).resolve(), Log()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke = P["e17_19"], P["smoke"]
    seed, B, T, lvl = e["seed_base"], e["n_boot"], e["t"], e["level"]
    load = lambda n, c, s, b: dict(np.load(run / "records" / f"{n}_c{c}_{s}_{b}.npz"))  # noqa: E731
    # A
    want = ALWAYS | ({} if smoke else FULL)
    log.item("A plan: seed, ages, margins of the range, shares, replicates; scales, widths, shares of the limits, faults, correlation, runs", len(want) + 6,
             sum(e[k] != v for k, v in want.items()) + (P["scales"] != SCALES) + (P["widths"] != WIDTHS) + (P["shares"] != SHARES) + (P["faults"] != FAULTS) + (P["corr"] != CORR) + (sorted(P["runs"]) != sorted(RUNS.values())))
    hashes(log, cfg, smoke)
    nets = {"resnet": ResNet(), "vit": Transformer()}
    have = {(n, c, s): sorted(int(p.stem.split("_")[3]) for p in (run / "records").glob(f"{n}_c{c}_{s}_*.npz")) for n in nets for c in SCALES for s in ("dev", "use")}
    tiles = {n: have[n, 1, "use"] for n in nets}
    log.item("A records: tiles of every scale", len(have), sum(v != (list(range(len(nets[n].bl[0]))) if s == "dev" else tiles[n]) for (n, c, s), v in have.items()) + (0 if smoke else sum(tiles[n] != list(range(len(X.bl[1]))) for n, X in nets.items())))
    groups = {n: [[x[3] // M if n == "resnet" else c18.K for x in X.bl[s]] for s in (0, 1)] for n, X in nets.items()}
    nc = {n: [load(n, 1, s, 0)["wide"].size for s in ("dev", "use")] for n in nets}
    bad = n_ = wrong = 0
    for (n, c, s), ids in have.items():
        for b in ids:
            z, u = load(n, c, s, b), s == "use"
            K, k, a = groups[n][u][b], nc[n][u], len(T) if u else 1
            shape = {"wide": (k,), "clipped": (k,), "ends": (a, k, 3, 2), "healthy": (a, k, 80 if u else 40, K, 2)} | ({"faulty": (a, k, 80, len(FAULTS), 2), "ms": (a, k, K), "rho": (a, k), "group": (k,)} if u else {})
            bad, n_ = bad + int(set(z) != set(shape)) + sum(z[q].shape != v or not np.isfinite(z[q]).all() for q, v in shape.items() if q in z), n_ + 1
            if u:
                wrong += sum(int(g) != site(nets[n].seed, b, d + (8 if n == "resnet" else 0), ROWS, K)["g"] for d, g in enumerate(z["group"]))
    log.item("A records: names, shapes, finite values", n_, int(bad))
    log.item("A group with the fault of every array and scale", sum(len(tiles[n]) * nc[n][1] for n in nets) * len(SCALES), int(wrong))
    if not smoke:
        log.item("A chips", 4, int(nc != {"resnet": [8, 16], "vit": [8, 8]}))
    # B
    seen, e172 = Seen(), plan_of(REPO / RUNS["E17.2"])["e17_2"]

    def against(what, got, z, d, edge, use):
        soft = bool(edge.any())
        seen.add(f"{what}: share of clipped checksum values", got["clipped"], z["clipped"][d], EXACT)
        seen.add(f"{what}: checksum codes at the ends of the range, number of codes", got["ends"], z["ends"][:, d], 0, soft)
        seen.add(f"{what}: healthy windows", got["healthy"], z["healthy"][:, d], SINGLE, soft)
        if use:
            seen.add(f"{what}: mean squares of the test inferences", got["ms"], z["ms"][:, d], EXACT, soft)
            seen.add(f"{what}: windows with every fault", got["faulty"], z["faulty"][:, d], SINGLE, soft)
            seen.add(f"{what}: factor of the law", got["rho"], z["rho"][:, d], EXACT)
    for n, X in nets.items():
        over = (lambda x, p: x.sum(axis=1) / p.sum()) if n == "resnet" else (lambda x, p: x @ np.sign(p) / np.abs(p).sum())
        for u, name in enumerate(("dev", "use")):
            for m, b in enumerate(have[n, 1, name]):
                d = m % nc[n][u]
                A = X.tile(X, u, b, d)
                c = SCALES[m % len(SCALES)]
                z = load(n, c, name, b)
                wide = wider(A.V, c, A.q, A.p, X.des[f"{name}{b}"] / 255.0, e) if n == "resnet" else float(z["wide"][d])
                if n == "resnet":
                    seen.add(f"B {n}, {('development arrays', 'arrays of the evaluation')[u]}: range of the checksum converter over that of the data columns", wide, z["wide"][d], EXACT)
                law = Law(stored(A.V, c), A.p, A.q, wide * A.q / 4, c, lambda x: over(x, A.p), ((e172["seed_base"] if n == "resnet" else X.seed), 5, b)) if u else None  # noqa: B023
                got, edge = rebuild(X, n, A, u, b, d, c, wide, T if u else T[:1], law)
                against(f"B {n}, {('development arrays', 'arrays of the evaluation')[u]}", got, z, d, edge, u)
    seen.report(log)
    # C
    X = nets["vit"]
    both = [design_inputs(X, seed, turned) for turned in (False, True)]
    mine, rec = [], []
    for s, name in enumerate(("dev", "use")):
        for b, (m, r, k) in enumerate(X.net.tiles[s]):
            if b in have["vit", 1, name]:
                q, p, V = float(X.R.design()[m + ".step"][r // ROWS, k]), X.R.design()[m + ".probe"][r:r + ROWS] / 127.0, X.net.V[m][r:r + ROWS, k:k + ROWS]
                for c in SCALES:
                    w = load("vit", c, name, b)["wide"]
                    mine.append([needed(V, c, q, p, v[s][b], e) for v in both])
                    rec.append([w[0], w.min(), w.max()])
    mine, rec = np.array(mine), np.array(rec)
    # scatter of the needed range before it is raised to 1: at 1 the two orders agree, whatever the inputs
    a, o = np.abs(np.maximum(mine[:, 0], 1) / rec[:, 0] - 1), np.abs(mine[:, 0] / mine[:, 1] - 1)
    log.item("C vit: range of the checksum converter of every tile and scale from the network without devices", a.size, int((~(a <= max(TWICE * o.max(), EXACT))).sum()) + int((rec[:, 1] != rec[:, 2]).sum()), float(a.max()),
             f"{int((rec[:, 0] > 1).sum())} wider than that of the data columns, the most that a tile needs {mine[:, 0].max():.3f} of it; between two orders of summation {o.max():.1e}, design inputs {np.mean([np.abs(x - y).max() > 0 for u, v in zip(*both) for x, y in zip(u, v)]):.2f} of the tiles")
    i172 = [T172.index(t) for t in T]
    for n, X in nets.items():
        d = {k: [] for k in ("healthy", "faulty", "ms", "rho", "dev")}
        for b in tiles[n]:
            z = load(n, 1, "use", b)
            if n == "resnet":
                Z = [np.load(REPO / RUNS[k] / "records" / f"tile_{b}.npz") for k in ("E17.2", "E17.6")]
                old = {k: np.concatenate([o[k][at] for o in Z], axis=1)[i172, :nc[n][1]] for k, at in (("healthy", 1), ("faulty", 1), ("ms", 1), ("rho", (1, 1)))}
            else:
                with np.load(REPO / RUNS["E18"] / "records" / f"use_{b}.npz") as o:
                    old = {k: o[k][c18.PROBE][i172, :nc[n][1]] for k in ("healthy", "faulty", "ms", "rho")}
            d["healthy"].append(np.abs(z["healthy"] - old["healthy"][..., :2]).ravel() / np.maximum(np.abs(old["healthy"][..., :2]).ravel(), 1e-12))
            d["faulty"].append((np.abs(z["faulty"][..., :len(FAULTS_13), :] - old["faulty"][..., :2]) / np.maximum(np.abs(old["faulty"][..., :2]), 1e-12)).ravel())
            d["ms"].append(np.abs(z["ms"] / old["ms"] - 1).ravel())
            d["rho"].append(np.abs(z["rho"] / old["rho"] - 1).ravel())
        cal = X.cal()
        for b in have[n, 1, "dev"]:
            z = load(n, 1, "dev", b)["healthy"][0]
            d["dev"].append((np.abs(z - cal[b][:len(z)]) / np.maximum(np.abs(cal[b][:len(z)]), 1e-12)).ravel())
        for k, what, tol in (("healthy", "healthy windows", SINGLE), ("faulty", "windows with the 13 faults of E15", SINGLE), ("ms", "mean squares", EXACT), ("rho", "factor of the law", EXACT), ("dev", "windows of the development arrays", SINGLE)):
            v = np.concatenate(d[k])
            log.item(f"C {n}, scale 1: {what} against the records of {'E17, E17.2 and E17.6' if n == 'resnet' else 'E18'}", v.size, int((~(v <= tol)).sum()), float(v.max()), f"{tol:g} allowed")
    # D
    val, limits, ranges = {}, {}, {}
    for k, (n, X) in enumerate(nets.items()):
        stage, weight, checks = X.sample(seed, 2)
        on = tiles[n]
        S = SimpleSample(stage[0], np.array(stage[1])[on], np.asarray(weight, float)[on], checks, [draws(list(q), B, seed, 11, k, j) for j, q in enumerate((stage[0], np.array(stage[1])[on]))])
        for c in SCALES:
            N0, N1 = [load(n, c, "dev", b) for b in have[n, c, "dev"]], [load(n, c, "use", b) for b in on]
            L = {name: S.limits([z["healthy"][0].reshape(-1, 2) for z in N0], share) for name, share in SHARES.items()}
            limits |= {(n, c, name, s): v[0] for name, x in L.items() for s, v in x.items()}
            for i, t in enumerate(T):
                recs = [(z["healthy"][i], z["faulty"][i]) for z in N1]
                for w in WIDTHS:
                    wide = [z["rho"][i] if w == "law" else np.median(np.sqrt(z["ms"][i] / z["ms"][0]), axis=-1) for z in N1]
                    val |= {(n, c, w, t, *key): v for key, v in evaluate(S, recs, L, wide, e["alpha_window"], FAULTS).items()}
            for s in S.parts:
                Z = [z for z, x in zip(N1, S.stage[1]) if x == s]
                clip, wide, last = np.array([z["clipped"][0] for z in Z]), np.array([z["wide"][0] for z in Z]), np.sum([z["ends"].sum(axis=1) for z in Z], axis=0)
                ranges[n, c, s] = [len(Z), clip.mean(), clip.max(), (wide > 1).mean(), wide.max(), *(last[..., 0] / last[..., 1]).ravel()]
    R = table(run / "limits.csv")
    key = lambda x: (x["network"], int(x["scale"]), x["limits"], x["part"])  # noqa: E731
    rows_once(log, "D limits.csv: every row once", [key(x) for x in R], limits)
    R = [x for x in R if key(x) in limits]
    compare(log, "D limits.csv", [limits[key(x)] for x in R], [[float(x[c]) for c in ("running_sum", "sum_of_squares")] for x in R], SINGLE, True)
    R = table(run / "range.csv")
    key = lambda x: (x["network"], int(x["scale"]), x["part"])  # noqa: E731
    rows_once(log, "D range.csv: every row once", [key(x) for x in R], ranges)
    R = [x for x in R if key(x) in ranges]
    names = ["tiles", "checksum_values_clipped", "largest_tile", "tiles_with_wider_range", "largest_full_scale_over_data"]
    log.item("D range.csv: columns", len(names) + 3 * len(T), int(list(R[0])[3:3 + len(names)] != names) + sum(not c.startswith(f"codes_at_end_{u}_") for c, u in zip(list(R[0])[3 + len(names):], ("probe", "test", "use") * len(T))) + abs(len(R[0]) - 3 - len(names) - 3 * len(T)))
    compare(log, "D range.csv", [ranges[key(x)] for x in R], [[float(v) for v in list(x.values())[3:]] for x in R])
    where = lambda x: (x["network"], int(x["scale"]), x["width"], float(x["t_rel"]), x["limits"])  # noqa: E731
    parts = {k[-1] for k in val} - {"nine", *FAULTS}
    for name, last, some, col in (("rates", lambda x: x["part"], parts, "windows_reported"), ("detection", lambda x: x["fault"], FAULTS, "tiles"), ("nine", lambda x: "nine", ["nine"], "nine_tiles")):
        R = table(run / f"{name}.csv")
        mine = {k: v for k, v in val.items() if k[-1] in some}
        rows_once(log, f"D {name}.csv: every row once", [(*where(x), last(x)) for x in R], mine)
        R = [x for x in R if (*where(x), last(x)) in mine]
        between(log, f"D {name}.csv with its intervals", np.moveaxis(np.array([ends(mine[(*where(x), last(x))], lvl) for x in R]), 1, 0), [[float(x[c]) for c in (col, "lo", "hi")] for x in R])
    p = e["t_primary"]
    est = [val[n, c, "law", p, "matched", "nine"] - val[n, 1, "law", p, "matched", "nine"][::-1] for c in (2, 3) for n in nets]
    est += [np.max([val[n, 3, "law", t, "quarter", "network"] for t in T], axis=0) - e["level_kept"] for n in nets]
    est += [val[n, 2, "law", p, "matched", "checksum_device_stuck"] - val[n, 1, "law", p, "matched", "checksum_device_stuck"][::-1] for n in nets]
    claims(log, run / "primary.csv", {f"P{i + 1}": v for i, v in enumerate(est)}, lvl)
    return log.end(run)


class SimpleSample:
    """Stages (or kinds of matrices) and weights of the tiles in the sample and in every replicate, with the averages of the protocol; the names are those that
    the averages of the check of E17.12 use."""

    def __init__(self, dev, use, weight, checks, W):
        self.stage, self.W, self.tw, self.B = [np.array(dev), np.array(use)], W, weight, len(W[0]) - 1
        self.parts = [s for s in checks if s in use]
        self.checks = np.array([checks[s] for s in self.parts], float) / sum(checks[s] for s in self.parts)

    def limits(self, cal, share):
        """cal: windows x 2 of every development tile. Stage: replicate x 2."""
        out = {}
        for s in self.parts:
            on = np.nonzero(self.stage[0] == s)[0]
            out[s] = np.stack([top(np.concatenate([cal[b][:, j] for b in on]).astype(float), np.repeat(on, [len(cal[b]) for b in on]), self.W[0], share) for j in (0, 1)], axis=1)
        return out

    def factor(self, level, share):
        """level: windows of every tile over the limits of the sample. Tile x replicate."""
        out = np.empty((len(level), self.B + 1))
        for s in self.parts:
            on = np.nonzero(self.stage[1] == s)[0]
            out[on] = top(np.concatenate([level[b].ravel() for b in on]), np.repeat(on, [level[b].size for b in on]), self.W[1], share)
        return out

    def rates(self, h):
        """Shares of the healthy windows (.. x replicate x tile): every part, tiles alike, and the network."""
        W, out = self.W[1], {}
        for s in self.parts:
            on = self.stage[1] == s
            out[s] = (h * W)[..., on].sum(axis=-1) / W[:, on].sum(axis=1)
        return out | {"network": sum(out[s] * c for s, c in zip(self.parts, self.checks))}

    def tiles(self, h):
        """Shares of the windows with a fault (.. x replicate x tile), tiles weighted by the tiles of their layer or matrix."""
        W = self.W[1] * self.tw
        return (h * W).sum(axis=-1) / W.sum(axis=1)


if __name__ == "__main__":
    sys.exit(main())
