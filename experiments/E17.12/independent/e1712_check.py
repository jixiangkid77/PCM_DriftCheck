#!/usr/bin/env python3
"""Independent check of an E17.12 run, written from experiments/E17.12/E17_12_protocol.md and the plan; the experiment code is not used.
Device formulas, converters and weights of the replicates are those of the check of E17, the moments of the law those of the check of E17.2.

  A  plan against the protocol, hashed inputs of the run, shape of the records, group with the fault of every array
  B  arrays rebuilt from the draws and the stored input codes at every group size: development arrays (every tile on one chip), arrays in use (every tile
     on --chips of its chips, not the same for every tile), every age and fault; the width of the law of every rebuilt array.
     A sum at the edge between two codes can fall to either side; every window that differs has to come from such a sum
  C  limits.csv, rates.csv, detection.csv, nine.csv and primary.csv from the records, with intervals, p values and Holm. A window within rounding of
     its limit can fall to either side

    python experiments/E17.12/independent/e1712_check.py results/E17.12/<runstamp> [--chips 3]
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.2", "E17.11")]
from e17_check import GMIN, Net, adc, draws, drift_exponent, read_state, s_prog, set_bit, ss  # noqa: E402
from e172_check import pair_moments  # noqa: E402
from e1711_check import LIMIT, Above, Log, between, compare, hashes, plan_of, rows_once, table  # noqa: E402

# ---- the protocol ----
RUNS = {"E17": "results/E17/20261224_2358", "E17.2": "results/E17.2/20261225_1413", "E17.6": "results/E17.6/20261225_1704"}
SIZES, WIDTHS, SHARES, STAGES = [8, 16, 32], ["law", "median"], {"full": 0.005, "quarter": 0.00125}, ("layer1", "layer2", "layer3", "layer4")
FAULTS = ["data_line_open", "data_pair_open", "data_group8_stuck", "checksum_line_open", "checksum_device_stuck"] + [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)]
FULL = {"seed_base": 20261375, "t": [1.0, 1e2, 1e4, 1e6], "dev_chips": 8, "first_chip": 8, "chips": 9, "n_boot": 1000}
ALWAYS = {"corr": 0.65, "law_draws": 16, "alpha_window": 0.01, "t_primary": 1e4, "level": 0.95}
SITES, T172, ROWS, TEST, WINDOW = 20261378, [1.0, 1e2, 1e4, 1e6], 128, 256, 100       # sites: seed of the run + 3, also with the other seed of a short run
TILE = {8: 0.005, 16: 0.01, 32: 0.02}                                        # healthy windows reported with `matched_tile`: as many per tile and image at every size
GRID = np.linspace(-1, 1, 20001)                                             # stored values at which the moments of the law are integrated
EXACT, SINGLE = 1e-9, 1e-6                                                   # 64 and 32 bits
LAW = 1e-4                                                                   # width of the law: two integrations, as in the check of E17.2
EDGE = 1e-9                                                                  # a sum is at the edge between two codes if it is less than this from it, in steps


# ---- an array ----
def own(ms):
    """Spread of a group: half its own mean square, half that of the array."""
    return np.sqrt((ms + ms.mean(axis=-1, keepdims=True)) / 2)


def windows(z):
    """Largest magnitude of the running sum and sum of the squares of every window, both over 100: window x column x 2."""
    z = z.reshape(-1, WINDOW, z.shape[1])
    return np.stack([np.abs(np.cumsum(z, axis=1)).max(axis=1), (z * z).sum(axis=1)], axis=-1) / WINDOW


def at_edge(y, q):
    x = y / q
    return np.abs(x - np.floor(x) - 0.5) < EDGE


def site(seed, b, c, groups, m):
    """Group, row, column, eight cells and polarity of the faults in the array of tile b on chip c."""
    r = ss(seed, 3, 1, b, c)
    at = {"g": int(r.integers(groups)), "i1": int(r.integers(ROWS)), "j1": int(r.integers(m))}
    cells = r.choice(ROWS * m, size=8, replace=False)
    return at | {"i8": cells // m, "j8": cells % m, "pol": (b + c) % 2}


class Array:
    """A tile with one checksum column per m data columns. V: stored values, Xd: inputs of the design, seed: devices."""

    def __init__(self, V, Xd, m, seed):
        self.m, self.C = m, V.shape[1]
        self.K, U = self.C // m, np.clip(V.reshape(ROWS, -1, m).sum(axis=2) / m, -1, 1)
        self.V = np.concatenate([V, U], axis=1)
        self.tp, tn = GMIN + (1 - GMIN) * np.maximum(self.V, 0), GMIN + (1 - GMIN) * np.maximum(-self.V, 0)
        z = np.random.default_rng(np.random.SeedSequence([int(i) for i in seed]).spawn(3)[0]).standard_normal((4,) + self.V.shape)
        self.d = [(np.maximum(g + s_prog(g) * a, 0), drift_exponent(g, n)) for g, a, n in ((self.tp, z[0], z[2]), (tn, z[1], z[3]))]
        target, v = self.V * (1 - GMIN), Xd.mean(axis=0) / Xd.mean(axis=0).max()
        self.q = 1.1 * float(np.abs(Xd @ target).max()) / 128
        self.p = np.rint(255 * v * min(1.0, 0.9 * 128 * self.q / float(np.abs(v @ target).max()))) / 255

    def pair(self, t, e, cols=slice(None)):
        return [read_state(g[:, cols], nu[:, cols], t, x[:, cols]) for (g, nu), x in zip(self.d, e)]

    def residual(self, y):
        """Checksum output minus the group sum over m, codes, and where a sum lies at an edge."""
        cd, ck = adc(y[:, :self.C], self.q, 8), adc(y[:, self.C:], self.q / 4, 10)
        e = at_edge(y[:, :self.C], self.q).reshape(-1, self.K, self.m).any(axis=2) | at_edge(y[:, self.C:], self.q / 4)
        return (self.m // 4 * ck - cd.reshape(-1, self.K, self.m).sum(axis=2)) * (self.q / self.m), cd, ck, e

    def faulty(self, X, f, at, state, cd, ck):
        """Residual of the group with the fault f, and where a changed sum lies at an edge."""
        m, g, j1 = self.m, at["g"], at["j1"]
        cols, cg, kg = np.r_[g * m:(g + 1) * m, self.C + g], cd[:, g * m:(g + 1) * m].copy(), ck[:, g]
        if f.startswith("adc"):
            cg[:, j1] = set_bit(cg[:, j1], int(f[4]), int(f[6]))
            return (m // 4 * kg - cg.sum(axis=1)) * (self.q / m), np.zeros(len(X), bool)
        P, N = [x[:, cols].copy() for x in state]
        j = m if f.startswith("checksum") else j1
        if f == "data_pair_open":
            P[:, j] = N[:, j] = 0
        elif f.endswith("line_open"):
            (N if at["pol"] else P)[:, j] = 0
        else:
            i, j = (at["i8"], at["j8"]) if f == "data_group8_stuck" else (np.array([at["i1"]]), np.array([j]))
            x = self.tp[i, cols[j]]
            P[i, j] = np.where(x - GMIN < 1 - x, 1.0, GMIN)                                           # the end of the range that is further away
        y = X @ (P - N)
        cg, kg = adc(y[:, :m], self.q, 8), adc(y[:, m], self.q / 4, 10)
        return (m // 4 * kg - cg.sum(axis=1)) * (self.q / m), at_edge(y[:, :m], self.q).any(axis=1) | at_edge(y[:, m], self.q / 4)

    def rebuild(self, pairs, inputs, reads, corr, at=None, first=None):
        """Mean squares of the test inferences (age x group), windows over the spread of t0 (age x window x group x 2), those of the group with every fault
        (age x window x fault x 2), and which of them a sum at an edge can have moved. pairs: age in use and age of the last renewal. inputs, reads: codes
        over 255 and generator of the i-th pair. first: mean squares at t0, if the first pair is another."""
        out = {k: [] for k in ("ms", "healthy", "faulty", "e_ms", "e_healthy", "e_faulty")}
        for i, (t, before) in enumerate(pairs):
            rng, (x, X) = reads(i), inputs(i)
            z = [rng.standard_normal((2,) + self.V.shape) for _ in range(3)]
            S = [np.subtract(*self.pair(a, e)) for a, e in ((before, z[0]), (before, corr * z[0] + math.sqrt(1 - corr ** 2) * z[1]))]
            use = self.pair(t, z[2])
            P, *_, e1 = self.residual(self.p[None] @ S[0])
            r, *_, e2 = self.residual(x[-TEST:] @ S[1])
            out["ms"].append(((r - x[-TEST:].sum(axis=1, keepdims=True) / self.p.sum() * P) ** 2).mean(axis=0))
            out["e_ms"].append(bool(e1.any() or e2.any()))
            s0, a, soft = own(out["ms"][0] if first is None else first), X.sum(axis=1, keepdims=True) / self.p.sum(), out["e_ms"][0] or bool(e1.any())
            r, cd, ck, e = self.residual(X @ np.subtract(*use))
            out["healthy"].append(windows((r - a * P) / s0))
            out["e_healthy"].append(e.reshape(-1, WINDOW, self.K).any(axis=1) | soft)
            if at:
                r, e = [np.stack(v, axis=1) for v in zip(*[self.faulty(X, f, at, use, cd, ck) for f in FAULTS])]
                out["faulty"].append(windows((r - a * P[0, at["g"]]) / s0[at["g"]]))
                out["e_faulty"].append(e.reshape(-1, WINDOW, len(FAULTS)).any(axis=1) | out["e_healthy"][-1][:, at["g"], None])
        return {k: np.array(v) for k, v in out.items()}


@lru_cache(maxsize=None)
def moments(t):
    """Mean and variance of the difference of two devices at the age t, for the stored values of GRID."""
    return pair_moments(GRID, t)


class Law:
    """Variance law of a tile. pairs: age in use and age of the last renewal, in the order in which the read states are drawn."""

    def __init__(self, A, pairs, seq, n):
        self.A, self.parts, m, C = A, [], A.m, A.C
        group = lambda y: y[..., C:] - y[..., :C].reshape(*y.shape[:-1], -1, m).mean(axis=-1)  # noqa: E731
        tn, move = GMIN + (1 - GMIN) * np.maximum(-A.V, 0), np.zeros((len(pairs), n))
        for j in range(n):
            r1, r2 = [np.random.default_rng(x) for x in np.random.SeedSequence([*seq, j]).spawn(2)]
            z = r1.standard_normal((4,) + A.V.shape)
            d = [(np.maximum(g + s_prog(g) * z[k], 0), drift_exponent(g, z[2 + k])) for k, g in enumerate((A.tp, tn))]

            def probed(t):
                e = r2.standard_normal((2,) + A.V.shape)
                return group(A.p @ (read_state(*d[0], t, e[0]) - read_state(*d[1], t, e[1])))
            for i, (t, before) in enumerate(pairs):
                move[i, j] = np.mean((probed(t) - probed(before)) ** 2)                               # drift and noise of the probe since the renewal
        for (t, _), x in zip(pairs, move.mean(axis=1)):
            mean, var = [np.interp(A.V, GRID, y) for y in moments(t)]
            self.parts.append((group(mean), var[:, C:] + var[:, :C].reshape(ROWS, -1, m).sum(axis=2) / m ** 2, x))

    def variance(self, X, i):
        """Mean over the inputs X and the groups at the i-th pair of ages, centre at the probe."""
        mu, va, move = self.parts[i]
        a = X.sum(axis=1) / self.A.p.sum()
        Z, a2 = X - np.outer(a, self.A.p), np.mean(a * a)
        G = Z.T @ Z / len(Z)
        return np.mean(((G @ mu) * mu).sum(axis=0) + np.diag(G) @ va) + a2 * move + (1 + a2) * self.A.q ** 2 * (1 / (12 * self.A.m) + 1 / 192)


class Differences:
    """Rebuilt values against the records, collected over the arrays of an item."""

    def __init__(self):
        self.seen = {}

    def add(self, what, mine, rec, tol, edge=False):
        mine, rec = np.asarray(mine, float), np.asarray(rec, float)
        n = self.seen.setdefault(what, [0, 0, 0, 0.0])
        if mine.shape != rec.shape:
            n[0], n[1] = n[0] + mine.size, n[1] + mine.size
            return
        d = np.abs(mine - rec) / np.maximum(np.abs(mine), 1e-3)
        off = ~(d <= tol)
        soft = off & edge
        n[0], n[1], n[2], n[3] = n[0] + d.size, n[1] + int((off & ~soft).sum()), n[2] + int(soft.sum()), max(n[3], float(np.nanmax(np.where(soft, 0, d))))

    def report(self, log):
        for what, (n, bad, soft, most) in self.seen.items():
            log.item(what, n, bad, most, f"{soft} from a sum at an edge" if soft else "")


# ---- tables ----
def top(values, owner, W, share):
    """Smallest value that at most this share of the weight exceeds, for every row of the weights W of the owners."""
    k = np.argsort(values, kind="stable")[::-1]
    v, b, total, n = values[k], owner[k], W @ np.bincount(owner, minlength=W.shape[1]), max(int(4 * share * len(values)), 200)
    while True:
        i = (np.cumsum(W[:, b[:n]], axis=1) <= share * total[:, None] + 1e-9).sum(axis=1)
        if i.max() < min(n, len(v)):
            return v[i]
        n *= 2


def exceed(x, q):
    """Share of the values x above every limit of the array q."""
    lo, hi, x = q.min(), q.max(), x.ravel()
    y = np.sort(x[(x > lo) & (x <= hi)])
    return (np.count_nonzero(x > hi) + y.size - np.searchsorted(y, q, side="right")) / x.size


def ends(v, level=0.95):
    """Estimate and percentile interval; the last axis holds the sample and its replicates."""
    return np.concatenate([v[..., :1], np.moveaxis(np.quantile(v[..., 1:], [(1 - level) / 2, (1 + level) / 2], axis=-1), 0, -1)], axis=-1)


class Sample:
    """Stages (or kinds of matrices) and weights of the tiles, in the sample (first row) and in every replicate, and the averages of the protocol.
    stage: of the development tiles and of those in use; weight: of the tiles with a fault; checks: group checks per image of every stage."""

    def __init__(self, stage, weight, checks, seed, B):
        self.stage, self.W = [np.array(s) for s in stage], [draws(list(s), B, seed, 11, k) for k, s in enumerate(stage)]
        self.parts = [s for s in checks if s in stage[1]]
        self.B, self.tw, checks = B, np.asarray(weight, float), np.array([checks[s] for s in self.parts], float)
        self.checks = checks / checks.sum()

    def limits(self, cal, share):
        """cal: windows x 2 of every development tile. Stage: replicate x 2."""
        out = {}
        for s in self.parts:
            on = np.nonzero(self.stage[0] == s)[0]
            own_ = np.repeat(on, [len(cal[b]) for b in on])
            out[s] = np.stack([top(np.concatenate([cal[b][:, j] for b in on]).astype(float), own_, self.W[0], share) for j in (0, 1)], axis=1)
        return out

    def factor(self, level, share):
        """level: windows of every tile over the limits of the sample. Tile x replicate."""
        out = np.empty((len(level), self.B + 1))
        for s in self.parts:
            on = np.nonzero(self.stage[1] == s)[0]
            out[on] = top(np.concatenate([level[b].ravel() for b in on]), np.repeat(on, [level[b].size for b in on]), self.W[1], share)
        return out

    def rates(self, h):
        """Shares of the healthy windows (.. x replicate x tile): every stage, tiles alike, and the network."""
        W, out = self.W[1], {}
        for s in self.parts:
            on = self.stage[1] == s
            out[s] = (h * W)[..., on].sum(axis=-1) / W[:, on].sum(axis=1)
        return out | {"network": sum(out[s] * c for s, c in zip(self.parts, self.checks))}

    def tiles(self, h):
        """Shares of the windows with a fault (.. x replicate x tile), tiles weighted by the tiles of their layer."""
        W = self.W[1] * self.tw
        return (h * W).sum(axis=-1) / W.sum(axis=1)


def resnet_sample(J, seed, B):
    """The tiles of E17: stages, tiles of the layer over those of it that are here, checks per image of the stages."""
    layer = [x[0] for x in J["blocks"]["use"]]
    return Sample([[x[0].split(".")[0] for x in J["blocks"][s]] for s in ("dev", "use")], [J["tiles"][x] / layer.count(x) for x in layer], {s: J["checks"][s] for s in STAGES}, seed, B)


NEAR = (LIMIT, 0.0, -LIMIT)                                                  # every limit raised by a few roundings, as it is, lowered


def evaluate(S, recs, limits, widths, alpha, faults=FAULTS):
    """Every average of one condition. recs: of every tile, windows of the healthy groups (chip x window x group x 2) and of the group with every fault
    (chip x window x fault x 2) over the spread of t0. widths: width in use over that of t0, of every tile: one per chip, or two arrays, chip x group for
    the healthy groups and chip x fault for the group with the fault. limits: share: stage: replicate x 2. alpha: share of the healthy windows that one
    factor per stage on the limits `full` of the sample leaves, or name: share for several.
    Keys (share or matched, part or fault or nine), values (raised, as it is, lowered) x replicate."""
    out, n, B, x = {}, len(recs), S.B + 1, []
    for r, k in zip(recs, widths):
        k = k if isinstance(k, tuple) else (np.asarray(k, float)[:, None],) * 2
        x.append([np.stack([v[..., 0].astype(float) / w[:, None], v[..., 1].astype(float) / w[:, None] ** 2], axis=-1) for v, w in zip(r, k)])
    for name, L in limits.items():
        above = {s: Above(v) for s, v in L.items()}
        h, f = np.empty((3, B, n)), np.empty((len(faults), 3, B, n))
        for b, (y, z) in enumerate(x):
            for m, near in enumerate(NEAR):
                h[m, :, b] = above[S.stage[1][b]](y[..., 0], y[..., 1], near)
                for j in range(len(faults)):
                    f[j, m, :, b] = above[S.stage[1][b]](z[:, :, j, 0], z[:, :, j, 1], near)
        out |= {(name, k): v for k, v in S.rates(h).items()} | {(name, k): v for k, v in zip(faults, S.tiles(f))}
    if "full" in limits and faults:
        level = [[np.maximum(v[..., 0] / q[0], np.sqrt(v[..., 1] / q[1])) for v in w] for w, q in ((w, limits["full"][s][0]) for w, s in zip(x, S.stage[1]))]
        raised = np.array([1 + near for near in NEAR])[:, None]
        for name, share in (alpha if isinstance(alpha, dict) else {"matched": alpha}).items():
            factor, f = S.factor([v[0] for v in level], share), np.empty((len(faults), 3, B, n))
            for b, (_, z) in enumerate(level):
                for j in range(len(faults)):
                    f[j, :, :, b] = exceed(z[:, :, j], raised * factor[b])
            out |= {(name, k): v for k, v in zip(faults, S.tiles(f))}
    for name in {k[0] for k in out} if faults else ():
        out[name, "nine"] = np.mean([out[name, f] for f in faults if f == "data_line_open" or f.startswith("adc_")], axis=0)
    return out


def claims(log, path, est, level=0.95):
    """primary.csv: estimates with intervals, two-sided p values of at least 2 / replicates, Holm. est: id: (raised, as it is, lowered) x replicate."""
    R, B = table(path), len(next(iter(est.values()))[1]) - 1
    log.item("C primary.csv: every claim once, in order", len(est), int([x["id"] for x in R] != list(est)))
    d = {k: np.round(v[1][1:], 12) for k, v in est.items()}                  # equal shares differ by nothing
    p = {k: max(2 / B, min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))) for k, v in d.items()}
    holm, h = {}, 0.0
    for n, k in enumerate(sorted(p, key=lambda k: p[k])):
        h = max(h, min(1.0, p[k] * (len(p) - n)))
        holm[k] = h
    R = [x for x in R if x["id"] in est]
    between(log, "C primary.csv: estimates and intervals", np.moveaxis(np.array([ends(est[x["id"]], level) for x in R]), 1, 0), [[float(x[c]) for c in ("estimate", "lo", "hi")] for x in R])
    compare(log, "C primary.csv: p values, Holm", [[p[x["id"]], holm[x["id"]]] for x in R], [[float(x[c]) for c in ("p_at_most", "p_holm")] for x in R])


def check_table(log, run, name, key, val, columns, want=None, level=0.95):
    """A table with its intervals: every row once, every value."""
    R = table(run / f"{name}.csv")
    rows_once(log, f"C {name}.csv: every row once", [key(x) for x in R], want if want is not None else val)
    R = [x for x in R if key(x) in val]
    between(log, f"C {name}.csv with its intervals", np.moveaxis(np.array([ends(val[key(x)], level) for x in R]), 1, 0), [[float(x[c]) for c in columns] for x in R])
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--chips", type=int, default=3, help="chips of every tile rebuilt in B")
    a_, log = ap.parse_args(), Log()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke, sizes = P["e17_12"], P["smoke"], P["sizes"]
    T, seed, dev_chips, chips = e["t"], e["seed_base"], range(e["dev_chips"]), range(e["first_chip"], e["first_chip"] + e["chips"])
    # A
    want = ALWAYS | ({} if smoke else FULL)
    log.item("A plan: seeds, ages, chips, correlation, replicates, sizes, widths, shares, faults, runs", len(want) + 6, sum(e[k] != v for k, v in want.items()) + (sizes != SIZES) + (P["widths"] != WIDTHS)
             + (P["shares"] != SHARES) + (P["faults"] != FAULTS) + (not smoke and seed + 3 != SITES) + (list(map(str, P["runs"].values())) != [v.split("/")[-1] for v in RUNS.values()]))
    hashes(log, cfg, smoke)
    r17 = REPO / RUNS["E17"]
    J, p17, net = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8")), plan_of(r17), Net()
    bl, des, nl, i172 = (J["blocks"]["dev"], J["blocks"]["use"]), np.load(r17 / "partial" / "design.npz"), p17["e15"]["n_learn"] + p17["e15"]["n_test"], [T172.index(t) for t in T]
    D = {(m, b): dict(np.load(run / "records" / f"dev{m}_{b}.npz")) for m in sizes for b in range(len(bl[0]))}
    R = {(m, b): dict(np.load(run / "records" / f"use{m}_{b}.npz")) for m in sizes for b in range(len(bl[1]))}
    bad = 0
    for (m, b), z in R.items():
        K = bl[1][b][3] // m
        shape = {"healthy": (len(T), len(chips), 80, K, 2), "faulty": (len(T), len(chips), 80, len(FAULTS), 2), "ms": (len(T), len(chips), K), "rho": (len(T), len(chips)), "group": (len(chips),)}
        bad += sum(z[k].shape != v or not np.isfinite(z[k]).all() for k, v in shape.items()) + ([int(g) for g in z["group"]] != [site(seed + 3, b, c, K, m)["g"] for c in chips])
    log.item("A records in use: shapes, finite values, group with the fault", len(R), int(bad))
    log.item("A records of the development arrays: shapes, finite values", len(D), sum(z["cal"].shape != (len(dev_chips), 40, bl[0][b][3] // m, 2) or not np.isfinite(z["cal"]).all() for (m, b), z in D.items()))
    # B
    seen, stored = Differences(), {}

    def tile(s, b, m, c):
        n, r, k, w = bl[s][b]
        return Array(net.V[n][r:r + ROWS, k:k + w], des[f"{('dev', 'use')[s]}{b}"] / 255.0, m, (seed, 1, m, s, b, c))

    def codes(s, c):
        """Input codes of a chip; the file of one chip is open at a time."""
        if stored.get("key") != (s, c):
            stored.update(key=(s, c), file=np.load(r17 / "partial" / f"dev_{c}.npz" if s == 0 else REPO / RUNS["E17.2" if c < 16 else "E17.6"] / "partial" / f"chip_{c}.npz"))
        return stored["file"]
    for d in dev_chips:
        for b in range(d, len(bl[0]), len(dev_chips)):
            X = [codes(0, d)[f"{k}_0_{b}"] / 255.0 for k in ("store", "use")]
            for m in sizes:
                z = tile(0, b, m, d).rebuild([(1.0, 1.0)], lambda i: X, lambda i: ss(seed, 2, m, 0, b, d, 0), e["corr"])  # noqa: B023
                seen.add(f"B {m} columns, development arrays: windows at t0", z["healthy"][0], D[m, b]["cal"][d], SINGLE, z["e_healthy"][0][..., None])
    laws, pairs = {}, [(t, max(t / 2, 1.0)) for t in T]
    for n, c in enumerate(chips):
        for b in [b for b in range(len(bl[1])) if (n - b) % len(chips) < a_.chips]:
            X = [[codes(1, c)[f"{k}_{i}_{b}"] / 255.0 for k in ("store", "use")] for i in i172]
            for m in sizes:
                A, w = tile(1, b, m, c), R[m, b]
                z = A.rebuild(pairs, lambda i: X[i], lambda i: ss(seed, 2, m, 1, b, c, i), e["corr"], site(seed + 3, b, c, A.K, m))  # noqa: B023
                seen.add(f"B {m} columns, arrays in use: mean squares of the test inferences", z["ms"], w["ms"][:, n], EXACT, z["e_ms"][:, None])
                seen.add(f"B {m} columns, arrays in use: healthy windows, every age", z["healthy"], w["healthy"][:, n], SINGLE, z["e_healthy"][..., None])
                seen.add(f"B {m} columns, arrays in use: group with a fault, every age and fault", z["faulty"], w["faulty"][:, n], SINGLE, z["e_faulty"][..., None])
                if (m, b) not in laws:
                    laws[m, b] = Law(A, pairs, (seed, 5, m, b), e["law_draws"])
                v = np.array([laws[m, b].variance(X[i][0][:nl], i) for i in range(len(T))])
                seen.add(f"B {m} columns: width of the law over that of t0", np.sqrt(v / v[0]), w["rho"][:, n], LAW)
    seen.report(log)
    # C
    S, val, L = resnet_sample(J, seed, e["n_boot"]), {}, {}
    for m in sizes:
        cal = [D[m, b]["cal"].reshape(-1, 2) for b in range(len(bl[0]))]
        L[m] = {k: S.limits(cal, a) for k, a in SHARES.items()}
        for i, t in enumerate(T):
            recs = [(R[m, b]["healthy"][i], R[m, b]["faulty"][i]) for b in range(len(bl[1]))]
            for w in WIDTHS:
                wide = [R[m, b]["rho"][i] if w == "law" else np.median(np.sqrt(R[m, b]["ms"][i] / R[m, b]["ms"][0]), axis=-1) for b in range(len(bl[1]))]
                val |= {(m, w, t, *k): v for k, v in evaluate(S, recs, L[m], wide, {"matched": e["alpha_window"], "matched_tile": TILE[m]}).items()}
    X = table(run / "limits.csv")
    rows_once(log, "C limits.csv: every row once", [(int(x["columns"]), x["limits"], x["stage"]) for x in X], {(m, k, s) for m in sizes for k in SHARES for s in STAGES})
    compare(log, "C limits.csv", [L[int(x["columns"])][x["limits"]][x["stage"]][0] for x in X], [[float(x[c]) for c in ("running_sum", "sum_of_squares")] for x in X], SINGLE)
    at, parts = lambda x: (int(x["columns"]), x["width"], float(x["t_rel"]), x["limits"]), (*STAGES, "network")  # noqa: E731
    for name, last, some, c in (("rates", lambda x: x["part"], parts, "windows_reported"), ("detection", lambda x: x["fault"], FAULTS, "tiles"), ("nine", lambda x: "nine", ["nine"], "nine_tiles")):
        check_table(log, run, name, lambda x: (*at(x), last(x)), {k: v for k, v in val.items() if k[-1] in some}, (c, "lo", "hi"), level=e["level"])  # noqa: B023
    late = max(T)                                                            # 10^6 t0; a short run ends earlier
    pair = lambda k, m: val[(m, *k)] - val[(16, *k)][::-1]  # noqa: E731
    claims(log, run / "primary.csv", {"P1": pair(("law", e["t_primary"], "matched_tile", "nine"), 8), "P2": pair(("law", e["t_primary"], "matched_tile", "nine"), 32),
                                      "P3": pair(("law", late, "full", "network"), 8), "P4": pair(("law", late, "full", "network"), 32)}, e["level"])
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
