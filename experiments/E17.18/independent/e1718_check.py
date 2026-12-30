#!/usr/bin/env python3
"""Independent check of an E17.18 run, written from experiments/E17.18/E17_18_protocol.md and the plan; the experiment code is not used. Networks, devices, draws
and sites are those of the check of E17.15, window sums and quantiles those of the checks of E17.11 and E17.12. The mean and the variance of a pair of devices are
integrated as in the check of E17.2, on the table that the protocol of E10 gives (4001 stored values, 1601 points for a device).

  A  plan against the protocol, hashed inputs, shape of the records, group with the fault
  B  renewals rebuilt from the draws and the stored input codes: every tile of the development arrays and of the evaluation on one of its chips, the chips
     in turn, every age: errors of the columns, their medians, the error of the variance law, the levels of the three forms without a fault, with every
     fault of one group and of a shared converter, there before the renewal and since t0, and with the converter in some groups; mean squares and reported
     windows of the band with every shared converter. A sum at the edge between two codes can fall to either side: values of an array that has such a sum
     are counted apart. The width of the law in the band is that of the records of E17.2, E17.6 and E18
  C  the experiment runs no network. The records against those of the earlier runs, every array: levels of E17.15, mean squares of E17.8, reported
     windows of E17.13
  D  every table from the records, with intervals, p values and Holm

    python experiments/E17.18/independent/e1718_check.py results/E17.18/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import json  # noqa: E402
import sys  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.2", "E17.11", "E17.12", "E17.15", "E18")]
import e18_check as c18  # noqa: E402
from e17_check import GMIN, adc, draws, set_bit, site  # noqa: E402
from e1711_check import LIMIT, Log, between, compare, hashes, rows_once, smallest, table  # noqa: E402
from e172_check import pair_moments  # noqa: E402
from e1712_check import FAULTS, ends, own, top, windows  # noqa: E402
from e1715_check import ResNet, Transformer  # noqa: E402

# ---- the protocol ----
RUNS = {"E17": "results/E17/20261224_2358", "E17.2": "results/E17.2/20261225_1413", "E17.6": "results/E17.6/20261225_1704", "E17.8": "results/E17.8/20261227_1406", "E17.9": "results/E17.9/20261229_0121",
        "E17.13": "results/E17.13/20261229_2102", "E17.15": "results/E17.15/20261230_0054", "E18": "results/E18/20261228_0318"}
FULL = {"n_boot": 1000}
ALWAYS = {"seed_base": 20261518, "t": [1.0, 1e2, 1e4, 1e6], "alpha_check": 0.001, "n_few": 32, "t_primary": 1e4, "found": 0.9, "failed": 0.05, "level": 0.95}
NUMBERS, FORMS, WHEN, WIDTHS, SHARE, CORR = [256, 32], ["tile", "first", "law"], ["before", "since_t0"], ["law", "median"], 0.00125, 0.65
BITS, CHECK = [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)], [f"ckadc_{b}_1" for b in (9, 8, 7, 6)]
SHARED = [[c, f] for c in ("across", "tile") for f in [*BITS, "offset_8", "gain_20", "data_dead"]] + [["checksum", f] for f in CHECK]
CASES = [["one", f] for f in FAULTS] + SHARED
MEANS = {("one", "nine"): [f for f in FAULTS if f == "data_line_open" or f.startswith("adc_")], ("across", "bits"): BITS, ("tile", "bits"): BITS, ("checksum", "bits"): CHECK}
KEPT = {("tile", "before"): 0, ("tile", "since_t0"): 0, ("first", "before"): 1, ("first", "since_t0"): 2, ("law", "before"): 3, ("law", "since_t0"): 3}    # first axis of `level_f`
BAND = ["after", "before", "since_t0"]
ROWS, M, WINDOWS = 128, 16, 80
T = ALWAYS["t"]
T15 = [256, 128, 64, 32, 16, 8]                                              # numbers of test inferences in the records of E17.15
GRID, POINTS = np.linspace(-1, 1, 4001), 1601                                # device tables of E10: stored values of the table, points of the integration over a device

# ---- what may differ ----
EXACT, SINGLE = 1e-9, 1e-6        # 64 and 32 bits
EDGE = 1e-9                       # a sum is at the edge between two codes if it is less than this from it, in steps
NEAR = (LIMIT, 0.0, -LIMIT)       # a level or a window that is no further than a few roundings to 32 bits from its limit can fall to either side


@lru_cache(maxsize=None)
def moments(age):
    """Mean and variance of the difference of the two read conductances of a pair at this age, for the stored values of the table."""
    return pair_moments(GRID, age, POINTS)


class Renewals:
    """An array of a tile on a chip (a tile of the check of E17.15): codes with a fault, errors of the columns, error of the law, levels."""

    def __init__(self, A):
        self.A, self.C, self.K, self.q, self.edge = A, A.C, A.C // M, A.q, False
        self.V = np.concatenate([A.V, A.V.reshape(ROWS, self.K, M).mean(axis=2)], axis=1)              # stored values; a checksum column has the mean of its group
        self.W = (1 - GMIN) * self.V
        self.ref = float(np.abs(A.p @ self.W[:, :self.C]).sum())

    def conv(self, y, q, bits):
        x = y / q
        self.edge |= bool((np.abs(x - np.floor(x) - 0.5) < EDGE).any())
        return adc(y, q, bits)

    def codes(self, y):
        return self.conv(y[:, :self.C], self.q, 8), self.conv(y[:, self.C:], self.q / 4, 10)

    def one(self, x, state, f, cd, ck):
        """Codes with the fault f in the group of the site."""
        at, C = self.A.at, self.C
        g, j1 = at["g"], at["j1"]
        cd, ck, cols = cd.copy(), ck.copy(), np.r_[g * M:(g + 1) * M, C + g]
        if f.startswith("adc"):
            cd[:, cols[j1]] = set_bit(cd[:, cols[j1]], int(f[4]), int(f[6]))
            return cd, ck
        P, N = [s[:, cols].copy() for s in state]
        j = M if f.startswith("checksum") else j1
        if f == "data_pair_open":
            P[:, j] = N[:, j] = 0
        elif f.endswith("line_open"):
            (N if at["pol"] else P)[:, j] = 0
        else:
            i, j = (at["i8"], at["j8"]) if f == "data_group8_stuck" else (np.array([at["i1"]]), np.array([j]))
            v = self.A.tp[i, cols[j]]
            P[i, j] = np.where(v - GMIN < 1 - v, 1.0, GMIN)                                             # the end of the range that is further away
        y = x @ (P - N)
        cd[:, cols[:M]], ck[:, g] = self.conv(y[:, :M], self.q, 8), self.conv(y[:, M], self.q / 4, 10)
        return cd, ck

    def shared(self, y, cd, ck, columns, f, groups=None):
        """Codes with the fault f of the converter that serves the columns, in every group or in some."""
        kind, *v = f.split("_")
        if kind == "ckadc":
            return cd, set_bit(ck, int(v[0]), int(v[1]), 10)
        if groups is None:
            d = slice(self.A.at["j1"], None, M) if columns == "across" else slice(None)
        else:
            d = groups * M + self.A.at["j1"] if columns == "across" else (groups[:, None] * M + np.arange(M)).ravel()
        cd = cd.copy()
        if kind == "adc":
            cd[:, d] = set_bit(cd[:, d], int(v[0]), int(v[1]))
        elif kind == "offset":
            cd[:, d] = self.conv(y[:, :self.C][:, d] + int(v[0]) * self.q, self.q, 8)
        elif kind == "gain":
            cd[:, d] = self.conv(y[:, :self.C][:, d] * (1 - int(v[0]) / 100), self.q, 8)
        else:
            cd[:, d] = 0
        return cd, ck

    def residual(self, cd, ck):
        """Checksum output minus the mean of the group, in units of the stored range."""
        return (ck / 4 - cd.reshape(len(cd), self.K, M).mean(axis=2)) * self.q

    def errors(self, exact, probe, test):
        """Root mean square over the first n test inferences of the output times the factor of the tile minus the product: number x column."""
        s = float(np.abs(probe[0]).sum()) * self.q
        k = self.ref / s if s > 0 else 1.0
        d = (k * self.q * np.concatenate([test[0], test[1] / 4], axis=1) - exact) ** 2
        return np.sqrt([d[:n].mean(axis=0) for n in NUMBERS])

    def middle(self, e):
        """Median of the errors of the data columns and of the checksum columns: number x kind."""
        return np.stack([np.median(e[:, :self.C], axis=1), np.median(e[:, self.C:], axis=1)], axis=1)

    def law(self, age, x):
        """Error that the variance law gives for the test inferences x of a renewal at this age: number x kind."""
        h, w = [np.interp(self.V, GRID, y) for y in moments(age)]
        C = self.C
        k = self.ref / float(np.abs(self.A.p @ h[:, :C]).sum())
        d = (k * (x @ h) - x @ self.W) ** 2 + k * k * ((x * x) @ w)
        return np.sqrt([[d[:n, cols].mean() + (k * s) ** 2 / 12 for cols, s in ((slice(0, C), self.q), (slice(C, None), self.q / 4))] for n in NUMBERS])

    def level(self, e, S):
        """Largest error of a group over the size of its kind: number x group."""
        z, C = np.concatenate([e[:, :self.C] / S[:, :1], e[:, self.C:] / S[:, 1:]], axis=1), self.C
        return np.maximum(z[:, :C].reshape(len(e), self.K, M).max(axis=2), z[:, C:])


def rebuild(X, net, s, b, d, ages, rho=None, lim=None):
    """Every record of the array of tile b on chip d (s: 0 development, 1 evaluation), and the ages at which a sum lies at an edge.
    rho: width of the law of the band over that of t0 per age; lim: the two limits of the band."""
    A = X.tile(X, s, b, d)
    R, K, at = Renewals(A), A.C // M, A.at
    out, edge = {k: [] for k in ("level", "size", "level_f", "ms_f")}, []
    rep = np.zeros((3, len(WIDTHS), len(BAND), len(ages) - 1, len(SHARED), 2), int) if s else None
    for i, t in enumerate(ages):
        R.edge = False
        S, x = A.reads(i), A.x[i]
        G = [u[0] - u[1] for u in S]
        yp, yt, exact, a = A.p[None] @ G[0], x @ G[1], x @ R.W, A.over(x)
        P, Q = R.codes(yp), R.codes(yt)
        e, L = R.errors(exact, P, Q), R.law(max(t / 2, 1.0), x)
        m = R.middle(e)
        if i == 0:
            m0, L0, m0f = m, L, []
        first = m0 * L / L0
        out["size"].append([m, L])
        out["level"].append([R.level(e, m), R.level(e, first), R.level(e, L)])
        edge.append(R.edge)
        if not s:
            break
        ms = ((R.residual(*Q) - a[:, None] * R.residual(*P)[0]) ** 2).mean(axis=0)
        if i == 0:
            ms0 = ms
        lf, msf, Pf = [], [], []
        for c, (columns, f) in enumerate(CASES):
            if columns == "one":
                p, q = R.one(A.p[None], S[0], f, *P), R.one(x, S[1], f, *Q)
            else:
                p, q = R.shared(yp, *P, columns, f), R.shared(yt, *Q, columns, f)
                Pf.append(R.residual(*p)[0])
                msf.append(((R.residual(*q) - a[:, None] * Pf[-1]) ** 2).mean(axis=0))
            ef = R.errors(exact, p, q)
            if i == 0:
                m0f.append(R.middle(ef))
            lf.append([R.level(ef, R.middle(ef)), R.level(ef, first), R.level(ef, m0f[c] * L / L0), R.level(ef, L)])
        out["level_f"].append(lf)
        out["ms_f"].append(msf)
        if i == 0:
            ms0f = msf
        if t == ALWAYS["t_primary"]:                                           # the converter in n of the K groups, from the group of the site on
            lg = []
            for columns in ("across", "tile"):
                for f in BITS:
                    for n in range(1, K + 1):
                        some = (at["g"] + np.arange(n)) % K
                        ef = R.errors(exact, R.shared(yp, *P, columns, f, some), R.shared(yt, *Q, columns, f, some))
                        lg.append([R.level(ef, R.middle(ef)), R.level(ef, first), R.level(ef, L)])
            out["level_g"] = np.moveaxis(np.array(lg).reshape(2, len(BITS), K, 3, len(NUMBERS), K), (3, 4), (0, 1))   # form x number x columns x bit x n x group
        if i:
            Xu = in_use(net, A, b, d, i)
            au, yu = A.over(Xu)[:, None], Xu @ G[2]
            U = R.codes(yu)
            for c, (columns, f) in enumerate(SHARED):
                r = R.residual(*R.shared(yu, *U, columns, f))
                # centre, width of t0 and growth of the mean squares of the groups: fault after the renewal, before it, since t0
                for wi, (centre, s0, grown) in enumerate(((R.residual(*P)[0], own(ms0), ms / ms0), (Pf[c], own(ms0), msf[c] / ms0), (Pf[c], own(ms0f[c]), msf[c] / ms0f[c]))):
                    w = windows((r - au * centre) / s0)
                    for vi, k in enumerate((rho[i], np.median(np.sqrt(grown)))):
                        for ni, near in enumerate(NEAR):
                            hit = (w[..., 0] / k > lim[0] * (1 + near)) | (w[..., 1] / k ** 2 > lim[1] * (1 + near))
                            rep[ni, vi, wi, i - 1, c] = hit.sum(), hit.any(axis=1).sum()
        edge[-1] = R.edge
    out = {k: np.array(v) for k, v in out.items()}
    out["level"], out["size"] = np.moveaxis(out["level"], 1, 0), np.moveaxis(out["size"], 1, 0)       # form x age x number x group; (median, law) x age x number x kind
    if s:
        out["level_f"] = np.moveaxis(out["level_f"], (2, 1), (0, 3))                                  # kept x age x number x case x group
        out["reported"] = rep
    return out, np.array(edge)


class Seen:
    """Rebuilt values against the records, collected over the arrays of an item."""

    def __init__(self):
        self.n = {}

    def add(self, what, mine, rec, tol, soft=False):
        mine, rec = np.asarray(mine, float), np.asarray(rec, float)
        v = self.n.setdefault(what, [0, 0, 0, 0.0, tol])
        if mine.shape != rec.shape:
            v[0], v[1] = v[0] + mine.size, v[1] + max(mine.size, 1)
            return
        d = np.abs(mine - rec) / (np.maximum(np.abs(mine), 1e-12) if tol else 1.0)                    # relative, counts as they are
        off = ~(d <= tol)
        soft = off & soft
        v[0], v[1], v[2], v[3] = v[0] + d.size, v[1] + int((off & ~soft).sum()), v[2] + int(soft.sum()), max(v[3], float(np.max(np.where(soft, 0.0, d), initial=0.0)))

    def counts(self, what, three, rec, soft=False):
        """Counts of reported windows: every limit raised by a few roundings, as it is, lowered (first axis)."""
        v = self.n.setdefault(what, [0, 0, 0, 0.0, 0])
        off = np.asarray(rec) != three[1]
        soft = off & (((rec >= three[0]) & (rec <= three[2])) | soft)
        v[0], v[1], v[2], v[3] = v[0] + off.size, v[1] + int((off & ~soft).sum()), v[2] + int(soft.sum()), max(v[3], float(np.abs(np.where(soft, 0, rec - three[1])).max(initial=0)))

    def report(self, log):
        for what, (n, bad, soft, most, tol) in self.n.items():
            log.item(what, n, bad, most, f"{f'{tol:g} allowed' if tol else 'counts'}{f'; {soft} from a sum at an edge or a window at its limit' if soft else ''}")


def in_use(net, A, b, d, i):
    """Inputs of the inferences in use of the array of tile b on chip d of the evaluation at the i-th age."""
    if net == "vit":
        return A.inputs(i, "use")
    with np.load(REPO / RUNS["E17.2" if d < 8 else "E17.6"] / "partial" / f"chip_{8 + d}.npz") as z:
        return z[f"use_{i}_{b}"] / 255.0


def band_of(net, X, b):
    """Width of the law over that of t0 in the records of the band, age x chip."""
    if net == "vit":
        return np.load(REPO / RUNS["E18"] / "records" / f"use_{b}.npz")["rho"][c18.PROBE]
    return np.concatenate([np.load(REPO / RUNS[k] / "records" / f"tile_{b}.npz")["rho"][1, 1] for k in ("E17.2", "E17.6")], axis=1)


def failing(lev, tol, on=None):
    """Share of the groups with the fault and of the arrays that fail. lev: .. x chip x group; tol: one tolerance per replicate; on: chip x group, the groups
    with the fault (all of them if None). Each .. x 3 x replicate: the tolerance raised by a few roundings, as it is, lowered."""
    u, back = np.unique(tol, return_inverse=True)
    g, a = [], []
    for near in NEAR:
        hit = lev[..., None] > u * (1 + near)
        some = hit if on is None else hit & on[..., None]
        g.append(some.sum(axis=(-3, -2)) / (lev.shape[-1] * lev.shape[-2] if on is None else on.sum()))
        a.append(hit.any(axis=-2).mean(axis=-2))
    return np.stack(g, axis=-2)[..., back.ravel()], np.stack(a, axis=-2)[..., back.ravel()]


def with_fault(lev, tol, own_group):
    """The same for every case (chip x case x group): the group of the site for a fault of one group, every group for a shared converter.
    (groups, arrays) x case x 3 x replicate."""
    lev = lev.swapaxes(0, 1)
    a, b = failing(lev[:len(FAULTS)], tol, own_group), failing(lev[len(FAULTS):], tol)
    return np.stack([np.concatenate([a[u], b[u]]) for u in (0, 1)])


def three(v):
    """A value that has no limit to raise or to lower."""
    return np.repeat(np.asarray(v)[None], 3, axis=0)


def tabled(log, run, name, key, val, cols):
    """A table with its intervals: every row once, every value. val: row: for every column with an interval, estimate and ends of the interval with every
    limit raised, as it is, and lowered (3 x 3)."""
    R = table(run / f"{name}.csv")
    rows_once(log, f"D {name}.csv: every row once", [key(x) for x in R], val)
    R = [x for x in R if key(x) in val]
    mine = np.moveaxis(np.array([val[key(x)] for x in R]), 2, 0).reshape(3, len(R), -1)
    between(log, f"D {name}.csv with its intervals", mine, [[float(x[c + s]) for c in cols for s in ("", "_lo", "_hi")] for x in R])


def claims(log, path, est, level):
    """primary.csv: estimates with intervals, two-sided p values of at least 2 / replicates, Holm. est: id: (tolerance raised, as it is, lowered) x replicate."""
    R, B = table(path), len(next(iter(est.values()))[1]) - 1
    log.item("D primary.csv: every claim once, in order", len(est), int([x["id"] for x in R] != list(est)))
    d = {k: np.round(v[1][1:], 12) for k, v in est.items()}                  # equal shares differ by nothing
    p = {k: max(2 / B, min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))) for k, v in d.items()}
    holm, h = {}, 0.0
    for n, k in enumerate(sorted(p, key=lambda k: p[k])):
        h = max(h, min(1.0, p[k] * (len(p) - n)))
        holm[k] = h
    R = [x for x in R if x["id"] in est]
    between(log, "D primary.csv: estimates and intervals", np.moveaxis(np.array([ends(est[x["id"]], level) for x in R]), 1, 0), [[float(x[c]) for c in ("estimate", "lo", "hi")] for x in R])
    compare(log, "D primary.csv: p values, Holm", [[p[x["id"]], holm[x["id"]]] for x in R], [[float(x[c]) for c in ("p_at_most", "p_holm")] for x in R])


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log = Path(sys.argv[1]).resolve(), Log()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke = P["e17_18"], P["smoke"]
    seed, B, few, prim = e["seed_base"], e["n_boot"], e["n_few"], e["t_primary"]
    # A
    want = ALWAYS | ({} if smoke else FULL)
    log.item("A plan: seed, ages, shares, claims, replicates; numbers, forms, faults present, widths, share of the band, correlation, cases, runs", len(want) + 8,
             sum(e[k] != v for k, v in want.items()) + (P["numbers"] != NUMBERS) + (P["forms"] != FORMS) + (P["when"] != WHEN) + (P["widths"] != WIDTHS) + (P["share"] != SHARE) + (P["corr"] != CORR)
             + (P["cases"] != CASES) + (sorted(P["runs"]) != sorted(RUNS.values())))
    hashes(log, cfg, smoke)
    nets = {"resnet": ResNet(), "vit": Transformer()}
    Z = {(n, s, b): dict(np.load(run / "records" / f"{n}_{s}_{b}.npz")) for n in nets for s in ("dev", "use") for b in sorted(int(p.stem.split("_")[2]) for p in (run / "records").glob(f"{n}_{s}_*.npz"))}
    tiles = {n: [b for m, s, b in Z if m == n and s == "use"] for n in nets}
    log.item("A records: tiles", 4, sum([b for m, s, b in Z if m == n and s == "dev"] != list(range(len(X.bl[0]))) for n, X in nets.items()) + (0 if smoke else sum(tiles[n] != list(range(len(X.bl[1]))) for n, X in nets.items())))
    nc = {n: Z[n, "use", tiles[n][0]]["level"].shape[2] for n in nets}
    groups = {n: {b: (X.bl[1][b][3] // M if n == "resnet" else c18.K) for b in tiles[n]} for n, X in nets.items()}
    bad = 0
    for (n, s, b), z in Z.items():
        K = nets[n].bl[0][b][3] // M if (n, s) == ("resnet", "dev") else c18.K if n == "vit" else groups[n][b]
        c, a, two = (nc[n], len(T), len(NUMBERS)) if s == "use" else (nets[n].chips[0], 1, len(NUMBERS))
        shape = {"level": (3, a, c, two, K), "size": (2, a, c, two, 2)}
        if s == "use":
            shape |= {"level_f": (4, a, c, two, len(CASES), K), "level_g": (3, c, two, 2, len(BITS), K, K), "ms_f": (a, c, len(SHARED), K), "reported": (len(WIDTHS), len(BAND), a - 1, c, len(SHARED), 2), "group": (c,)}
        bad += int(set(z) != set(shape)) + sum(z[k].shape != v or not np.isfinite(z[k]).all() for k, v in shape.items() if k in z)
    log.item("A records: names, shapes, finite values", len(Z), int(bad))
    bad = [int(g) != site(X.seed, b, d + (8 if n == "resnet" else 0), ROWS, groups[n][b])["g"] for n, X in nets.items() for b in tiles[n] for d, g in enumerate(Z[n, "use", b]["group"])]
    log.item("A group with the fault of every array", len(bad), sum(bad))
    if not smoke:
        log.item("A chips", 2, int(nc != {"resnet": 16, "vit": 8}))
    # B
    seen = Seen()
    for k, (n, X) in enumerate(nets.items()):
        stage = X.sample(seed, 2)[0]
        cal = X.cal()
        lim = {s: [float(top(np.concatenate([cal[b][..., j].ravel() for b in at]).astype(float), np.repeat(at, [cal[b][..., j].size for b in at]), np.ones((1, len(cal)), int), SHARE)[0]) for j in (0, 1)]
               for s in dict.fromkeys(stage[0]) for at in [np.nonzero(np.array(stage[0]) == s)[0]]}
        for b in range(len(X.bl[0])):
            d = b % X.chips[0]
            got, edge = rebuild(X, n, 0, b, d, T[:1])
            z = Z[n, "dev", b]
            seen.add(f"B {n}, development arrays: median of the errors", got["size"][0], z["size"][0, :, d], EXACT, edge[0])
            seen.add(f"B {n}, development arrays: error of the law", got["size"][1], z["size"][1, :, d], EXACT)
            for j, form in enumerate(FORMS):
                seen.add(f"B {n}, development arrays: levels, {form}", got["level"][j], z["level"][j, :, d], EXACT, edge[0])
        for m, b in enumerate(tiles[n]):
            d, z = m % nc[n], Z[n, "use", b]
            got, edge = rebuild(X, n, 1, b, d, T, band_of(n, X, b)[:, d], lim[stage[1][b]])
            e4 = edge[:, None, None]
            seen.add(f"B {n}: median of the errors", got["size"][0], z["size"][0, :, d], EXACT, e4)
            seen.add(f"B {n}: error of the law", got["size"][1], z["size"][1, :, d], EXACT)
            for j, form in enumerate(FORMS):
                seen.add(f"B {n}: levels without a fault, {form}", got["level"][j], z["level"][j, :, d], EXACT, e4 | edge[0])
            for j, what in enumerate(("tile", "first, the fault there before the renewal", "first, the fault there since t0", "law")):
                seen.add(f"B {n}: levels with every fault, {what}", got["level_f"][j], z["level_f"][j, :, d], SINGLE, e4[..., None] | edge[0])
            i = T.index(prim)
            for j, form in enumerate(FORMS):
                seen.add(f"B {n}: levels with a shared converter in some groups, {form}", got["level_g"][j], z["level_g"][j, d], SINGLE, bool(edge[i] or edge[0]))
            seen.add(f"B {n}: mean squares of the test inferences with a shared converter", got["ms_f"], z["ms_f"][:, d], EXACT, e4)
            seen.counts(f"B {n}: reported windows of the band with a shared converter", got["reported"], z["reported"][:, :, :, d], (edge[1:] | edge[0])[None, None, :, None, None])
    seen.report(log)
    # C
    r15, r8, r13 = (REPO / RUNS[k] / "records" for k in ("E17.15", "E17.8", "E17.13"))
    i15 = [T15.index(v) for v in NUMBERS]
    for n in nets:
        a, b_ = [], []
        for (m, s, b), z in Z.items():
            if m == n:
                o = np.load(r15 / f"{n}_{s}_{b}.npz")
                c = z["level"].shape[2]
                a.append((z["level"][0] / o["level"][:, :c][:, :, i15] - 1).ravel())
                if s == "use":
                    mine = np.stack([z["level_f"][0, :, d, :, :len(FAULTS), g] for d, g in enumerate(z["group"])], axis=1)
                    b_.append((mine / o["level_f"][:, :c][:, :, i15] - 1).ravel())
        for what, v, tol in (("without a fault", a, EXACT), ("with a fault in one group", b_, SINGLE)):
            v = np.abs(np.concatenate(v))
            log.item(f"C {n}: levels of the form tile {what} against E17.15", v.size, int((~(v <= tol)).sum()), float(v.max()), f"{tol:g} allowed")
    a, off, n13 = [], 0, 0
    w13 = json.loads((REPO / RUNS["E17.13"] / "config.json").read_text(encoding="utf-8"))["plan"]["widths_shared"]
    for b in tiles["resnet"]:
        z, c = Z["resnet", "use", b], min(nc["resnet"], 8)
        a.append((z["ms_f"][1:, :c] / np.load(r8 / f"tile_{b}.npz")["ms"][:, :c] - 1).ravel())
        with np.load(r13 / f"shared_{b}.npz") as o:
            hit = np.unpackbits(o["hit"], count=int(np.prod(o["shape"]))).reshape(o["shape"]).astype(bool)[[w13.index(w) for w in WIDTHS]][:, :, :, :nc["resnet"]]
        old = np.stack([hit.sum(axis=(4, 6)), hit.any(axis=6).sum(axis=4)], axis=-1)                    # width x (after, before) x age x chip x case x (groups, tiles)
        off, n13 = off + int((old != z["reported"][:, :2]).sum()), n13 + old.size
    a = np.abs(np.concatenate(a))
    log.item("C resnet, chips 8 to 15: mean squares with a shared converter against E17.8", a.size, int((~(a <= EXACT)).sum()), float(a.max()), f"{EXACT:g} allowed")
    log.item("C resnet: reported windows, fault after and before the renewal, against E17.13", n13, off)
    # D
    checked, some, size, band, whole, lvl = {}, {}, {}, {}, {}, e["level"]
    for k, (n, X) in enumerate(nets.items()):
        stage, weight, checks = X.sample(seed, 2)
        on = tiles[n]
        sd, su, tw = np.array(stage[0]), np.array(stage[1])[on], np.asarray(weight, float)[on]
        parts = [s for s in checks if s in su]
        cw = np.array([checks[s] for s in parts], float) / sum(checks[s] for s in parts)
        Wd, Wu = [draws(list(q), B, seed, 11, k, j) for j, q in enumerate((sd, su))]
        Wt = Wu * tw
        N0, N1, K = [Z[n, "dev", b] for b in range(len(sd))], [Z[n, "use", b] for b in on], np.array([groups[n][b] for b in on])
        there = [np.arange(K_)[None] == z["group"][:, None] for z, K_ in zip(N1, K)]                     # chip x group: the group of the site

        def rates(h):
            """Tiles alike within a stage or kind, these by their group checks per image. h: one array (.. x replicate) per tile."""
            return sum(c * sum(v * Wu[:, b] for b, v in enumerate(h) if su[b] == s) / Wu[:, su == s].sum(axis=1) for s, c in zip(parts, cw))  # noqa: B023

        def tiled(h, ids=None):
            """Tiles (all, or those of ids) weighted by the tiles of their layer or matrix. h: one array (.. x replicate) per tile, one after the other."""
            ids = range(len(su)) if ids is None else ids  # noqa: B023
            return sum(v * Wt[:, b] for b, v in zip(ids, h)) / Wt[:, list(ids)].sum(axis=1)  # noqa: B023
        for m, number in enumerate(NUMBERS):
            tol = {}
            for j, form in enumerate(FORMS):                                   # at t0 `first` is `tile`
                for s in parts:
                    at = np.nonzero(sd == s)[0]
                    tol[form, s] = top(np.concatenate([N0[b]["level"][j, 0, :, m].ravel() for b in at]), np.repeat(at, [N0[b]["level"][j, 0, :, m].size for b in at]), Wd, e["alpha_check"])
            for i, t in enumerate(T):
                done = {}
                for j, form in enumerate(FORMS):
                    h = [failing(z["level"][j, i, :, m], tol[form, s]) for z, s in zip(N1, su)]
                    v = [rates([x[u] for x in h]) for u in (0, 1)]
                    whole[n, form, number, "none", t, "none", "none"] = v
                    checked[n, form, number, "none", t, "none", "none"] = [ends(x, lvl) for x in v]
                    for when in WHEN[0 if i else 1:]:
                        if (form, KEPT[form, when]) not in done:                # with `tile` and `law` both times give the same comparison
                            v = tiled(with_fault(z["level_f"][KEPT[form, when], i, :, m], tol[form, s], o) for z, s, o in zip(N1, su, there))
                            done[form, KEPT[form, when]] = {tuple(c): v[:, ci] for ci, c in enumerate(CASES)}
                            done[form, KEPT[form, when]] |= {c: np.mean([v[:, CASES.index([c[0], f])] for f in fs], axis=0) for c, fs in MEANS.items()}
                        for c, v in done[form, KEPT[form, when]].items():
                            checked[n, form, number, when, t, *c] = [ends(x, lvl) for x in v]
                            if c in (("checksum", "bits"),):
                                whole[n, form, number, when, t, *c] = v
            for j, form in enumerate(FORMS):
                for ci, columns in enumerate(("across", "tile")):
                    for K_ in dict.fromkeys(K):
                        ids = np.nonzero(K == K_)[0]
                        for ng in range(1, K_ + 1):                            # mean over the bits
                            v = tiled((np.stack(failing(N1[b]["level_g"][j, :, m, ci, :, ng - 1].swapaxes(0, 1), tol[form, su[b]], ((np.arange(K_)[None] - N1[b]["group"][:, None]) % K_) < ng)).mean(axis=1)
                                       for b in ids), ids)
                            some[n, form, number, columns, int(K_), ng] = [ends(x, lvl) for x in v]
            S = np.stack([z["size"][:, :, :, m] for z in N1], axis=2).reshape(2, len(T), -1, 2)          # (median, law) x age x array x kind
            for i, t in enumerate(T):
                for q, kind in enumerate(("data", "checksum")):
                    r = S[0, i, :, q] / S[0, 0, :, q]
                    size[n, number, t, kind] = np.concatenate([[smallest(v, 1 - a) for a in (0.05, 0.5, 0.95)] for v in (r, r / (S[1, i, :, q] / S[1, 0, :, q]), S[0, i, :, q] / S[1, i, :, q])])
        # reported windows over the windows of the groups and of the tile: (groups, tiles) x width x when x age x case x replicate
        v = tiled(np.stack([z["reported"][..., u].sum(axis=3) / (nc[n] * WINDOWS * (k_ if u == 0 else 1)) for u in (0, 1)])[..., None] for z, k_ in zip(N1, K))
        for vi, width in enumerate(WIDTHS):
            for wi, when in enumerate(BAND):
                for i, t in enumerate(T[1:]):
                    x = v[:, vi, wi, i]
                    band |= {(n, width, when, t, *c): [three(ends(x[u, ci], lvl)) for u in (0, 1)] for ci, c in enumerate(SHARED)}
                    band |= {(n, width, when, t, *c): [three(ends(np.mean([x[u, SHARED.index([c[0], f])] for f in fs], axis=0), lvl)) for u in (0, 1)] for c, fs in MEANS.items() if c[0] != "one"}
    where = lambda x: (x["network"], x["form"], int(x["inferences"]))  # noqa: E731
    tabled(log, run, "check", lambda x: (*where(x), x["fault_present"], float(x["t_rel"]), x["columns"], x["fault"]), checked, ("groups", "tiles"))
    tabled(log, run, "groups", lambda x: (*where(x), x["columns"], int(x["groups_per_tile"]), int(x["groups_with_fault"])), some, ("groups", "tiles"))
    tabled(log, run, "band", lambda x: (x["network"], x["width"], x["fault_present"], float(x["t_rel"]), x["columns"], x["fault"]), band, ("group_windows", "tile_windows"))
    X = table(run / "size.csv")
    key = lambda x: (x["network"], int(x["inferences"]), float(x["t_rel"]), x["columns"])  # noqa: E731
    rows_once(log, "D size.csv: every row once", [key(x) for x in X], size)
    X = [x for x in X if key(x) in size]
    compare(log, "D size.csv", [size[key(x)] for x in X], [[float(x[f"{c}_{q}"]) for c in ("over_t0", "over_t0_and_law", "over_law") for q in (5, 50, 95)] for x in X])
    est = [whole[n, "first", few, "before", prim, "checksum", "bits"][0] - e["found"] for n in nets] + [whole[n, "law", few, "since_t0", prim, "checksum", "bits"][0] - e["found"] for n in nets]
    est += [whole[n, "law", few, "none", prim, "none", "none"][1] - e["failed"] for n in nets]
    claims(log, run / "primary.csv", {f"P{i + 1}": v for i, v in enumerate(est)}, e["level"])
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
