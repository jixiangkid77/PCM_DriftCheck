#!/usr/bin/env python3
"""Independent check of an E14.13 run, written from experiments/E14.13/E14_13_protocol.md and the plan; the experiment code is not used. Own tiles and their law are
those of the check of E14.8, arrays and law of the transformer those of the check of E18, samples and limits those of the checks of E17.11 and E17.12.

  A  plan against the protocol, hashed inputs, the faults of E14.11, names of the records
  B  rebuilt from the draws: own tiles of the ResNet-18 on two chips at every age (mean squares of 256 and 32 test inferences, law with the 32 inputs); the law of
     the arrays with the healthy windows with all inputs and with the 32, every fourth tile of the ResNet-18 and every sixth of the transformer on all chips.
     Shapes of the records; mean squares and laws with 256 test inferences against the runs before
  D  coverage.csv, healthy.csv, widths.csv and primary.csv from the records, with intervals, p values and Holm; a formal run also against E14.11 and E17.15

The experiment runs no network, so there is no part C. A window within rounding of its limit can fall to either side: every share is also computed with all limits
raised and lowered by a few roundings to 32 bits, and a value between the two is accepted and counted. With the limits `equal` the cumulative weight of the healthy
windows equals the share that it has to reach, up to rounding; "raised" takes it as not reached, which is one window less.

    python experiments/E14.13/independent/e1413_check.py results/E14.13/<runstamp>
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
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.2", "E17.11", "E17.12", "E14.7", "E14.8", "E18", "E17.15")]
import e148_check as c148  # noqa: E402
import e17_check as c17  # noqa: E402
import e18_check as c18  # noqa: E402
import e1715_check as c1715  # noqa: E402
from e172_check import Law  # noqa: E402
from e1711_check import Above, Log, between, compare, hashes, plan_of, rows_once, table  # noqa: E402
from e1712_check import NEAR, Sample, ends, exceed, own, resnet_sample  # noqa: E402

# ---- the protocol ----
RUNS = {"E14.10": "20261229_0444", "E14.11": "20261230_0242", "E14.8": "20261227_0020", "E17.15": "20261230_0054", "E17": "20261224_2358", "E17.2": "20261225_1413", "E17.6": "20261225_1704", "E18": "20261228_0318"}
FULL = {"n_boot": 1000}
ALWAYS = {"seed_base": 20261600, "t": [1.0, 1e2, 1e4, 1e6], "t_primary": 1e4, "n_further": 2000, "corr": 0.65, "level": 0.95}
NUMBERS, SHARES, EQUAL, SPANS, HARM = [256, 32], {"full": 0.005, "quarter": 0.00125}, ["fixed", "law", "quarter"], [1, 10], 0.01
RULES = [["constant", "zero", "t0", [256]], ["law", "probe", "law", [256, 32]], ["law_few", "probe", "law_few", [32]], ["median", "probe", "median", [256, 32]], ["fixed", "probe", "t0", [256, 32]]]
FAULTS = ["data_line_open"] + [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)]
HARMFUL = {"resnet": 184, "vit": 225}
T, KNOWN, NAMES = ALWAYS["t"], 2, ("resnet", "vit")
TEST, CENTRE, LAWS = 256, ("zero", "probe"), ("law", "law_few")
EXACT, SINGLE = 1e-9, 1e-6        # 64 bits; a share of windows, which the run keeps in 32 bits
ROUND = 1e-5                      # mean squares of an own tile, whose devices are kept in 32 bits (check of E14.8)
LAW_TOL = 2e-4                    # factor of the law of an own tile: two integrations (check of E14.8); 1e-4 on the other arrays (checks of E17.2 and E18)
SUM = 1e-9                        # weight of the healthy windows by which a cumulative weight may miss a share that it reaches; a window weighs at least 2e-5
OWN = 2                           # own tiles rebuilt on each of the two chips
at_ = lambda k: REPO / "results" / k / RUNS[k]  # noqa: E731


def grow(width, ms, rho, m, i):
    """Width in use over that of t0. ms: age x .. x number x group; rho: .. x (all inputs, those of the test inferences) x age."""
    if width == "t0":
        return np.ones(ms.shape[1:-2])
    if width == "median":
        return np.median(np.sqrt(ms[i, ..., m, :] / ms[0, ..., m, :]), axis=-1)
    return rho[..., LAWS.index(width), i]


def few(ms, m):
    """Width of t0 with the m-th number of test inferences over that with 256: .. x group."""
    return own(ms[0, ..., m, :]) / own(ms[0, ..., 0, :])


def over(x, w):
    """Window sums over the width w."""
    return np.stack([x[..., 0] / w, x[..., 1] / w ** 2], axis=-1)


def runs(y, span):
    """Largest value of every run of span windows; the windows are the first axis of a fault and the second one of an array."""
    a = 0 if y.ndim <= 2 else 1
    return y if span == 1 else y.reshape(*y.shape[:a], -1, span, *y.shape[a + 1:]).max(axis=a + 1)


def factor(S, s, level, share, slack):
    """Smallest level of the healthy windows of a stage at which their cumulative weight reaches 1 minus the share, tiles alike; one share per replicate."""
    on = np.nonzero(S.stage[1] == s)[0]
    v, o = np.concatenate([level[b].ravel() for b in on]), np.repeat(np.arange(len(on)), [level[b].size for b in on])
    k = np.argsort(v, kind="stable")[::-1]
    v, o, W = v[k], o[k], S.W[1][:, on] / np.array([level[b].size for b in on])
    n = max(int(4 * np.max(share) * len(v)), 200)
    while True:
        i = (np.cumsum(W[:, o[:n]], axis=1) <= (share * S.W[1][:, on].sum(axis=1) + slack)[:, None]).sum(axis=1)
        if i.max() < min(n, len(v)):
            return v[i]
        n *= 2


def whole(v):
    """Without the replicates in which no tile with such a fault was drawn."""
    return v[:, np.isfinite(v).all(axis=0)]


def holm(p):
    """Holm's step-down values of a family of p values."""
    out, h = np.empty(len(p)), 0.0
    for j, k in enumerate(np.argsort(p, kind="stable")):
        h = max(h, min(1.0, p[k] * (len(p) - j)))
        out[k] = h
    return out


def intervals(log, what, R, val, level):
    """Rows of a table with their intervals. val: one per row, (raised, as it is, lowered) x replicate; no interval if more than 5 % of the replicates have no such fault."""
    most = [np.isfinite(v).all(axis=0).mean() > 0.95 for v in val]
    A = [(x, whole(v)) for x, v, k in zip(R, val, most) if k]
    between(log, f"{what} with its intervals", np.moveaxis(np.array([ends(v, level) for _, v in A]), 1, 0), [[float(x[c]) for c in ("reported", "lo", "hi")] for x, _ in A], SINGLE)
    A = [(x, v[1, 0]) for x, v, k in zip(R, val, most) if not k]
    if A:
        log.item(f"{what}: rows without an interval", len(A), sum(x["lo"] != "" or x["hi"] != "" or not (abs(float(x["reported"]) - v) <= SINGLE or (math.isnan(v) and math.isnan(float(x["reported"])))) for x, v in A))


# ---- the two networks: development windows, healthy windows, faults ----
class Old:
    """Records of the own tiles of the ResNet-18 in the runs before: 10^4 t0 in E14.8 (chips 8 to 15) and E14.10, the other ages in E14.11."""

    def __init__(self):
        self.files = {}

    def __call__(self, i, c, key=None):
        if (i, c) not in self.files:
            self.files[i, c] = np.load(at_("E14.8" if c < 16 else "E14.10") / "records" / f"own_{c}.npz" if i == KNOWN else at_("E14.11") / "records" / f"own_resnet_{i}_{c}_0.npz")
        return self.files[i, c] if key is None else self.files[i, c][key]


def resnet(run, on, cases, X, old):
    """stage, checks, cal: centre: per development tile chip x window x group x 2, dms: chip x number x group, healthy: centre: per tile age x chip x window x group x 2,
    ms: age x chip x number x group, rho: chip x 2 x age, faults: tile, windows (centre x age x window x 2), ms, rho, group."""
    p17, num = X.p17, [c1715.NUMBERS.index(n) for n in NUMBERS]
    arm, rule = [a[0] for a in p17["arms"]].index("timed"), [a[0] for a in p17["rules"]]
    S = resnet_sample(X.J, 0, 2)
    G = SimpleNamespace(stage=[S.stage[0], S.stage[1][on]], every=S.stage[1], checks=dict(zip(S.parts, S.checks)), cal={k: [] for k in CENTRE}, dms=[], healthy={k: [] for k in CENTRE}, ms=[], rho=[], faults=[], hms=[], hrho=[])
    for b in range(len(X.bl[0])):
        z = np.load(at_("E17") / "records" / f"cal_{b}.npz")["cal"][arm]
        for k, name in zip(CENTRE, ("none_shrunk", "p1_shrunk")):
            G.cal[k].append(z[rule.index(name)][..., :2])
        G.dms.append(np.load(at_("E17.15") / "records" / f"resnet_dev_{b}.npz")["ms"][0][:, num])
    for b in on:
        Z = [np.load(at_(k) / "records" / f"tile_{b}.npz") for k in ("E17.2", "E17.6")]
        for o, k in enumerate(CENTRE):
            G.healthy[k].append(np.concatenate([z["healthy"][o] for z in Z], axis=1)[..., :2])
        G.ms.append(np.load(at_("E17.15") / "records" / f"resnet_use_{b}.npz")["ms"][:, :, num])
        G.rho.append(np.load(run / "records" / f"law_resnet_{b}.npz")["rho"])
        G.hms.append(np.concatenate([z["ms"][1] for z in Z], axis=1))                                # with 256 in the runs before: age x chip x group
        G.hrho.append(np.concatenate([z["rho"][1, 1] for z in Z], axis=1).T)                         # chip x age
    for b, c, f in cases:
        z = np.load(run / "records" / f"own_{b}.npz")
        j = list(z["chips"]).index(c)
        G.faults.append(SimpleNamespace(tile=on.index(b), x=np.array([[old(i, c, f"faulty_{b}")[o][:, f] for i in range(len(T))] for o in (0, 1)]), ms=z["ms"][j], rho=z["rho"][j], g=int(old(KNOWN, c, f"group_{b}"))))
    return G


def transformer(run, on, cases, X):
    R, num = X.R, [c1715.NUMBERS.index(n) for n in NUMBERS]
    stage, _, checks = X.sample(0, 2)
    G = SimpleNamespace(stage=[stage[0], stage[1][on]], every=stage[1], checks=checks, cal={k: [] for k in CENTRE}, dms=[], healthy={k: [] for k in CENTRE}, ms=[], rho=[], faults=[], hms=[], hrho=[])
    centre = {k: c18.CENTRES.index(k) for k in CENTRE}
    for b in range(len(X.bl[0])):
        for k in CENTRE:
            G.cal[k].append(R.record(0, b)["healthy"][centre[k], 0])
        G.dms.append(np.load(at_("E17.15") / "records" / f"vit_dev_{b}.npz")["ms"][0][:, num])
    group = {}
    for b in on:
        z = R.record(1, b)
        for k in CENTRE:
            G.healthy[k].append(z["healthy"][centre[k]])
        with np.load(at_("E17.15") / "records" / f"vit_use_{b}.npz") as y:
            G.ms.append(y["ms"][:, :, num])
            group[b] = y["group"]
        G.rho.append(np.load(run / "records" / f"law_vit_{b}.npz")["rho"])
        G.hms.append(z["ms"][c18.PROBE])
        G.hrho.append(z["rho"][c18.PROBE].T)
    for b, c, f in cases:
        k, z = on.index(b), R.record(1, b)
        G.faults.append(SimpleNamespace(tile=k, x=np.array([z["faulty"][centre[o], :, c][:, :, c18.FAULTS.index(FAULTS[f])] for o in CENTRE]), ms=G.ms[k][:, c], rho=G.rho[k][c], g=int(group[b][c])))
    return G


# ---- part B ----
KEPT, LAW_OF = {}, {}


class Own(c148.OwnTile):
    """The own tile of the check of E14.8; it also keeps the mean squares around the probe of the first 256 and 32 test inferences of both renewals."""

    def __init__(self, net, R, block, Xd, seq, cut):
        super().__init__(net, R, block, Xd, seq, cut)
        self.key = (int(seq[3]), int(seq[4]))

    def windows(self, U, b, i, noise, rng, t, *more):
        out = super().windows(U, b, i, noise, rng, t, *more)
        KEPT[(*self.key, t)] = np.array([[self.squares(x[:n], self.codes_of(y[0]), [c[:n] for c in self.codes_of(y[1])])[0][1] for n in NUMBERS] for x, y in self.sums])
        return out


class KeptLaw(Law):
    def __init__(self, V, A, ages, draws_, seq):
        super().__init__(V, A, ages, draws_, seq)
        LAW_OF[int(seq[-1])] = self


class Near:
    """Rebuilt values against the records, relative."""

    def __init__(self, log):
        self.log, self.seen = log, {}

    def add(self, what, mine, rec, tol):
        d = np.abs(np.asarray(mine, float) - np.asarray(rec, float)) / np.maximum(np.abs(np.asarray(mine, float)), 1e-12)
        v = self.seen.setdefault(what, [0, 0, 0.0, tol])
        v[0], v[1], v[2] = v[0] + d.size, v[1] + int((~(d <= tol)).sum()), max(v[2], float(d.max()))

    def report(self, edge=()):
        for what, (n, off, most, tol) in self.seen.items():
            soft = any(k in what for k in edge)
            self.log.item(what, n, 0 if soft and off <= 1e-3 * n else off, most, f"within {tol:.0e}" + (f"; {off} above it, up to one in a thousand allowed (a sum at an edge between two codes)" if soft else ""))
        self.seen = {}


def own_tiles(log, run, e, X, cases, old):
    """Own tiles of the first and the last chip with a fault, at every age."""
    p17, p2 = X.p17, plan_of(at_("E17.2"))
    order, lines = c17.ss(20261236, 1).permutation(len(X.net.y)), []
    ranges = c17.Ranges(X.net, order[:p17["e14"]["n_cal_img"]], p17["e17"]["n_store"])
    c148.line = lambda what, n, bad, note="": lines.append((what.split(": ")[-1], n, bad))
    c148.OwnTile, c148.Law = Own, KeptLaw
    raw, chips, seen = c148.unrounded(X.net, ranges, order[:p17["e17"]["n_store"]]), sorted({c for _, c, _ in cases}), Near(log)
    for c in dict.fromkeys((chips[0], chips[-1])):
        mine = sorted({b for b, d, _ in cases if d == c})
        mine = [mine[round(k * (len(mine) - 1) / max(OWN - 1, 1))] for k in range(min(OWN, len(mine)))]
        U = np.load(at_("E17.2" if c < 16 else "E17.6") / "partial" / f"chip_{c}.npz")
        for i, t in enumerate(T):
            rec = {c: {f"{k}_{b}": old(i, c, f"{k}_{b}") for b in mine for k in ("healthy", "faulty", "ms", "rho", "group", "codes", "step")}}
            c148.own_tiles({"e14_7": {"t": t}, "e14_8": {"corr": e["corr"]}, "column": FAULTS}, {"E17": at_("E17"), "E17.2": at_("E17.2" if c < 16 else "E17.6")}, p17, p2, X.net, ranges, [c], mine, X.bl[1], rec, raw)
            for b in mine:
                z = np.load(run / "records" / f"own_{b}.npz")
                j, x0, x1 = list(z["chips"]).index(c), U[f"store_0_{b}"][-TEST:] / 255.0, U[f"store_{i}_{b}"][-TEST:] / 255.0
                seen.add("B own tiles: mean squares of 256 and 32 test inferences, t0 and renewal", KEPT[b, c, t], z["ms"][j, [0, i]], ROUND)
                seen.add("B own tiles: factor of the law with the inputs of the 32 test inferences", math.sqrt(LAW_OF[b].var(x1[:NUMBERS[1]], i, 1) / LAW_OF[b].var(x0[:NUMBERS[1]], 0, 1)), z["rho"][j, 1, i], LAW_TOL)
    # the window sums of the runs before are not used here and were checked on every tile; on a few tiles their count of sums at an edge between two codes says little
    rest, sums = [x for x in lines if "window sums" not in x[0]], [x for x in lines if "window sums" in x[0]]
    log.item(f"B own tiles of the runs before on the chips {chips[0]} and {chips[-1]}: steps, groups, mean squares, law, probe, codes (check of E14.8)", len(rest), sum(bad > 0 for *_, bad in rest), None,
             "; ".join(dict.fromkeys(w for w, _, bad in rest if bad)) or f"window sums not counted: {sum(bad for *_, bad in sums)} of {sum(n for _, n, _ in sums)} differ")
    seen.report(("mean squares",))
    KEPT.clear()
    LAW_OF.clear()


def laws(log, run, X, V, on):
    """Factor of the law of the arrays with the healthy windows: all stored inputs, and those of the 32 test inferences, every chip and age."""
    seen, e2, files = Near(log), plan_of(at_("E17.2"))["e17_2"], {}
    pick = (lambda x: x, lambda x: x[-TEST:][:NUMBERS[1]])
    for b in on["resnet"][::4]:
        n, r0, c0, cb = X.bl[1][b]
        A = c17.Tile(X.net.V[n][r0:r0 + 128, c0:c0 + cb], X.des[f"use{b}"] / 255.0, (X.seed, 1, 1, b, 8))
        L, rec = Law(X.net.V[n][r0:r0 + 128, c0:c0 + cb], A, e2["t"], e2["law_draws"], (e2["seed_base"], 5, b)), np.load(run / "records" / f"law_resnet_{b}.npz")["rho"]
        for j in range(rec.shape[0]):
            U = files.setdefault(j, np.load(at_("E17.2" if j < 8 else "E17.6") / "partial" / f"chip_{8 + j}.npz"))
            x = [U[f"store_{i}_{b}"] / 255.0 for i in range(len(T))]
            for k, f in enumerate(pick):
                seen.add(f"B ResNet-18, arrays with the healthy windows: factor of the law, {('all stored inputs', 'inputs of the 32 test inferences')[k]}", [math.sqrt(L.var(f(x[i]), i, 1) / L.var(f(x[0]), 0, 1)) for i in range(len(T))], rec[j, k], c18.LAW)
    R, D = V.R, V.R.design()
    short = SimpleNamespace(T=R.T, e=R.e, seed=R.seed, inputs=lambda s, c, b, i, part: R.inputs(s, c, b, i, part)[-TEST:][:NUMBERS[1]])
    for b in on["vit"][::6]:
        n, r, k = V.net.tiles[1][b]
        q, p, rec = float(D[n + ".step"][r // c18.ROWS, k]), D[n + ".probe"][r:r + c18.ROWS] / float(c18.LEVELS), np.load(run / "records" / f"law_vit_{b}.npz")["rho"]
        for j, N in enumerate((V.net, SimpleNamespace(R=short, tiles=V.net.tiles, V=V.net.V))):
            seen.add(f"B transformer: factor of the law, {('all stored inputs', 'inputs of the 32 test inferences')[j]}", c18.law(N, b, range(rec.shape[0]), q, p)[c18.PROBE].T, rec[:, j], c18.LAW)
    seen.report()


# ---- part D ----
def tables(G, S, faults):
    """Every share of a network. faults: what is kept of the shares of the single faults, (raised, as it is, lowered) x replicate x fault, by set of faults. Keys: rule,
    number, limits, inferences, age; of the healthy windows a part too: (raised, as it is, lowered) x replicate."""
    B, n_t, cover, healthy, share = S.B + 1, len(S.stage[1]), {}, {}, {}
    for m, number in enumerate(NUMBERS):
        cal = {k: [over(c.astype(float), (own(d[:, m]) / own(d[:, 0]))[:, None]).reshape(-1, 2) for c, d in zip(G.cal[k], G.dms)] for k in CENTRE}
        lim = {(k, s): S.limits(cal[k], q) for k in CENTRE for s, q in SHARES.items()}
        above = {k: {s: Above(v) for s, v in L.items()} for k, L in lim.items()}
        for rule, centre, width, numbers in RULES:
            if number not in numbers:
                continue
            for i in range(len(T)):
                H = [over(G.healthy[centre][b][i].astype(float), (few(G.ms[b], m) * grow(width, G.ms[b], G.rho[b], m, i)[:, None])[:, None]) for b in range(n_t)]
                F = [over(f.x[CENTRE.index(centre), i].astype(float), few(f.ms, m)[f.g] * grow(width, f.ms, f.rho, m, i)) for f in G.faults]
                for name in SHARES:
                    for span in SPANS:
                        h, d = np.empty((3, B, n_t)), np.empty((3, B, len(F)))
                        for k, near in enumerate(NEAR):
                            for b, y in enumerate(H):
                                y = runs(y, span)
                                h[k, :, b] = above[centre, name][S.stage[1][b]](y[..., 0], y[..., 1], near)
                            for j, (y, f) in enumerate(zip(F, G.faults)):
                                y = runs(y, span)
                                d[k, :, j] = above[centre, name][S.stage[1][f.tile]](y[..., 0], y[..., 1], near)
                        r = S.rates(h)
                        cover[rule, number, name, 100 * span, T[i]], healthy[rule, number, name, 100 * span, T[i]] = faults(i, d), r
                        if (rule, name, span) == (EQUAL[1], EQUAL[2], 1):
                            share[m, i] = r
                if rule == EQUAL[0]:
                    L = {s: v[0] for s, v in lim[centre, EQUAL[2]].items()}                           # limits of the sample
                    level = lambda y, s: np.maximum(y[..., 0] / L[s][0], np.sqrt(y[..., 1] / L[s][1]))  # noqa: E731,B023
                    lh, lf = [level(y, S.stage[1][b]) for b, y in enumerate(H)], [level(y, S.stage[1][f.tile]) for y, f in zip(F, G.faults)]
                    # a cumulative weight that equals the share is counted as reaching it; raised: it is not
                    fac = {s: [factor(S, s, lh, share[m, i][s][k], SUM * (-1 if k == 0 else 1)) * (1 + near) for k, near in enumerate(NEAR)] for s in S.parts}
                    for span in SPANS:
                        h, d = np.empty((3, B, n_t)), np.empty((3, B, len(F)))
                        for k in range(3):
                            for b, y in enumerate(lh):
                                h[k, :, b] = exceed(runs(y, span), fac[S.stage[1][b]][k])
                            for j, (y, f) in enumerate(zip(lf, G.faults)):
                                d[k, :, j] = exceed(runs(y, span), fac[S.stage[1][f.tile]][k])
                        cover[rule, number, "equal", 100 * span, T[i]], healthy[rule, number, "equal", 100 * span, T[i]] = faults(i, d), S.rates(h)
    return cover, healthy


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log = Path(sys.argv[1]).resolve(), Log()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke = P["e14_13"], P["smoke"]
    # A
    want = ALWAYS | ({} if smoke else FULL)
    log.item("A plan: seed, ages, images, correlation, replicates, numbers, rules, shares, spans, runs", len(want) + 7, sum(e[k] != v for k, v in want.items()) + (P["numbers"] != NUMBERS) + (P["rules"] != RULES)
             + (P["shares"] != SHARES) + (P["equal"] != EQUAL) + (P["spans"] != SPANS) + (P["harm"] != HARM) + (P["runs"] != RUNS))
    hashes(log, cfg, smoke)
    A, lost, cases = table(at_("E14.11") / "cases.csv"), {}, {n: [] for n in NAMES}
    for x in A:
        k = x["network"], int(x["tile"]), int(x["chip"]), FAULTS.index(x["fault"])
        lost[(*k, T.index(float(x["t_rel"])))] = int(x["lost"]) if x["lost"] else None
        if float(x["t_rel"]) == T[KNOWN]:
            cases[k[0]].append(k[1:])
    log.item("A faults of E14.11: every one at every age, harmful at 1e4 t0, their number", len(A), int(len(lost) != len(A)) + sum(len(lost) != len(T) * sum(map(len, cases.values())) or len(v) != HARMFUL[n] or len(set(v)) != len(v) for n, v in cases.items())
             + sum(lost[n, *k, KNOWN] <= HARM * e["n_further"] for n, v in cases.items() for k in v))
    names = {p.stem for p in (run / "records").glob("*.npz")}
    on, old = {n: sorted(int(x.split("_")[2]) for x in names if x.startswith(f"law_{n}_")) for n in NAMES}, Old()
    cases = {n: sorted(k for k in v if k[0] in on[n]) for n, v in cases.items()}
    tiles = sorted({b for b, *_ in cases["resnet"]})
    log.item("A records: a law for every tile with healthy windows, an own tile for every tile of the ResNet-18 with a fault", len(names), len(names ^ ({f"law_{n}_{b}" for n in NAMES for b in on[n]} | {f"own_{b}" for b in tiles})))
    # B; the own tiles first, which need most memory
    Xr = c1715.ResNet()
    own_tiles(log, run, e, Xr, cases["resnet"], old)
    Xv = c1715.Transformer()
    if not smoke:
        log.item("B every tile of both networks", 2, sum(on[n] != list(range(len(X.bl[1]))) for n, X in zip(NAMES, (Xr, Xv))))
    G, bad, seen = {"resnet": resnet(run, on["resnet"], cases["resnet"], Xr, old), "vit": transformer(run, on["vit"], cases["vit"], Xv)}, 0, Near(log)
    for n in NAMES:
        bad += sum(r.shape != (m.shape[1], 2, len(T)) or not np.isfinite(r).all() or (r[..., 0] != 1).any() for r, m in zip(G[n].rho, G[n].ms))
        for m, r, m0, r0 in zip(G[n].ms, G[n].rho, G[n].hms, G[n].hrho):
            seen.add("B arrays with the healthy windows: mean squares of 256 test inferences of E17.15 against E17.2, E17.6 and E18", m[:, :, 0], m0, EXACT)
            seen.add("B arrays with the healthy windows: factor of the law against E17.2, E17.6 and E18", r[:, 0], r0, EXACT)
    for b in tiles:
        z, chips = np.load(run / "records" / f"own_{b}.npz"), sorted({c for d, c, _ in cases["resnet"] if d == b})
        K = Xr.bl[1][b][3] // 16
        bad += int(set(z.files) != {"chips", "ms", "rho"}) + int(list(z["chips"]) != chips) + int(z["ms"].shape != (len(chips), len(T), 2, K) or z["rho"].shape != (len(chips), 2, len(T)) or not all(np.isfinite(z[k]).all() for k in ("ms", "rho")))
        for j, c in enumerate(chips):
            for i in range(len(T)):
                seen.add("B own tiles: mean squares of 256 test inferences at t0 and at the renewal against E14.8, E14.10 and E14.11", z["ms"][j, [0, i], 0], old(i, c, f"ms_{b}")[1], EXACT)
                seen.add("B own tiles: factor of the law against E14.8, E14.10 and E14.11", z["rho"][j, 0, i], old(i, c, f"rho_{b}")[1], EXACT)
    log.item("B records: shapes, chips, finite values, factor 1 at t0", sum(map(len, on.values())) + len(tiles), int(bad))
    seen.report()
    laws(log, run, Xr, Xv, on)
    # D
    val, hval, est, wide = {}, {}, {}, {}
    for s, n in enumerate(NAMES):
        g = G[n]
        S = Sample(g.stage, np.ones(len(on[n])), {k: v for k, v in g.checks.items() if k in set(g.stage[1])}, e["seed_base"], e["n_boot"])
        # a short run draws the tiles of the whole network and keeps those that it has; a replicate without any of them is the sample, and a part without one has its tiles alike
        W = c17.draws(list(g.every), e["n_boot"], e["seed_base"], 11, s, 1)[:, on[n]]
        W[W.sum(axis=1) == 0] = 1
        S.W = [c17.draws(list(g.stage[0]), e["n_boot"], e["seed_base"], 11, s, 0), W.copy()]
        for k in S.parts:
            S.W[1][np.ix_(W[:, g.stage[1] == k].sum(axis=1) == 0, g.stage[1] == k)] = 1
        w = W[:, [f.tile for f in g.faults]].astype(float)
        cost = {i: np.array([lost[n, *k, i] for k in cases[n]], float) for i in range(len(T)) if all(lost[n, *k, i] is not None for k in cases[n])}
        sets = {i: [("at 1e4 t0", np.ones(len(g.faults), bool))] + ([("at this age", cost[i] > HARM * e["n_further"])] if i in cost else []) for i in range(len(T))}

        def faults(i, d):
            """Per set of faults: share with every fault alike; number of faults, of those reported every time and in less than half; share of the lost images."""
            out, c = {}, cost.get(i)
            for which, m in sets[i]:  # noqa: B023
                v = np.divide((d * w)[..., m].sum(axis=-1), w[:, m].sum(axis=1), out=np.full(d.shape[:2], np.nan), where=w[:, m].sum(axis=1) > 0)  # noqa: B023
                out[which] = [v, np.array([[int(m.sum()), int((x[m] == 1).sum()), int((x[m] < 0.5).sum())] for x in d[:, 0]]), (d[:, 0] * c)[:, m].sum(axis=1) / c[m].sum() if c is not None and c[m].sum() else None]
            return out
        cover, healthy = tables(g, S, faults)
        val |= {(n, rule, number, name, t, span, which): v for (rule, number, name, span, t), x in cover.items() for which, v in x.items()}
        hval |= {(n, *k[:3], k[4], k[3], part): v for k, r in healthy.items() for part, v in r.items()}
        p, q = T[KNOWN], "at 1e4 t0"
        est[s] = [whole(val[n, "law", 32, "quarter", p, 1000, q][0] - val[n, "law", 256, "quarter", p, 1000, q][0][::-1]), whole(val[n, "law", 256, "quarter", p, 100, q][0] - val[n, "fixed", 256, "equal", p, 100, q][0][::-1]),
                  whole(val[n, "law", 256, "quarter", p, 100, q][0] - val[n, "fixed", 256, "quarter", p, 100, q][0][::-1])]
        for i, t in enumerate(T):
            law = np.array([grow("law", ms, rho, 0, i) for ms, rho in zip(g.ms, g.rho)])
            for name, width, m in (("law", "law", 0), ("law_few", "law_few", 1), ("median_256", "median", 0), ("median_32", "median", 1)):
                u = np.array([grow(width, ms, rho, m, i) for ms, rho in zip(g.ms, g.rho)])
                wide[n, t, name] = [u.size, u.mean(), u.min(), u.max(), math.sqrt(np.mean((u / law - 1) ** 2))]
    R = table(run / "coverage.csv")
    key = lambda x: (x["network"], x["rule"], int(x["test_inferences"]), x["limits"], float(x["t_rel"]), int(x["inferences"]), x["harmful"])  # noqa: E731
    rows_once(log, "D coverage.csv: every row once", [key(x) for x in R], val)
    R = [x for x in R if key(x) in val]
    intervals(log, "D coverage.csv", R, [val[key(x)][0] for x in R], e["level"])
    n = np.array([[int(x[k]) for k in ("cases", "every_time", "less_than_half")] for x in R])
    v = np.array([val[key(x)][1] for x in R])
    log.item("D coverage.csv: numbers of faults, of those reported every time and in less than half", n.size, int(((n < v.min(axis=1)) | (n > v.max(axis=1))).sum()), None, f"{int((n != v[:, 1]).sum())} from a window at its limit" if (n != v[:, 1]).any() else "")
    log.item("D coverage.csv: share of the loss only where the loss was measured", len(R), sum((x["loss_reported"] == "") != (val[key(x)][2] is None) for x in R))
    R = [x for x in R if val[key(x)][2] is not None]
    between(log, "D coverage.csv: share of the loss", np.array([val[key(x)][2] for x in R]).T, [float(x["loss_reported"]) for x in R], SINGLE)
    R = table(run / "healthy.csv")
    key = lambda x: (x["network"], x["rule"], int(x["test_inferences"]), x["limits"], float(x["t_rel"]), int(x["inferences"]), x["part"])  # noqa: E731
    rows_once(log, "D healthy.csv: every row once", [key(x) for x in R], hval)
    R = [x for x in R if key(x) in hval]
    intervals(log, "D healthy.csv", R, [hval[key(x)] for x in R], e["level"])
    R = table(run / "widths.csv")
    key = lambda x: (x["network"], float(x["t_rel"]), x["width"])  # noqa: E731
    rows_once(log, "D widths.csv: every row once", [key(x) for x in R], wide)
    R = [x for x in R if key(x) in wide]
    compare(log, "D widths.csv", [wide[key(x)] for x in R], [[float(x[c]) for c in ("arrays", "over_t0", "lowest", "highest", "difference_to_law")] for x in R])
    if not smoke:                                                            # the shares with 256 test inferences are those of the runs before
        R = table(at_("E14.11") / "coverage.csv")
        between(log, "D faults with 256 test inferences: shares of E14.11", np.array([val[x["network"], x["rule"], 256, x["limits"], float(x["t_rel"]), int(x["inferences"]), x["harmful"]][0][:, 0] for x in R]).T, [float(x["reported"]) for x in R], SINGLE)
        R = [x for x in table(at_("E17.15") / "rates.csv") if int(x["inferences"]) in NUMBERS and x["limits"] in SHARES and x["fault_present"] == "after"]
        between(log, "D healthy windows with 256 and 32 test inferences: shares of E17.15", np.array([hval[x["network"], x["width"], int(x["inferences"]), x["limits"], float(x["t_rel"]), 100, x["part"]][:, 0] for x in R]).T, [float(x["windows_reported"]) for x in R], SINGLE)
    # primary claims
    est = {f"P{2 * j + s + 1}": est[s][j] for j in range(3) for s in (0, 1)}
    est = {k: est[k] for k in sorted(est)}
    R = table(run / "primary.csv")
    log.item("D primary.csv: every claim once, in order", len(est), int([x["id"] for x in R] != list(est)))
    # shares that differ by less than 1e-9 are equal; p values with the limits raised, as they are and lowered
    p = np.array([[max(2 / len(d), min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) for d in np.round(v[:, 1:], 9)] for v in est.values()])
    p = np.stack([p, np.array([holm(x) for x in p.T]).T], axis=-1)                                       # claim x limits x (p, Holm)
    lo, hi = np.stack([p[:, :, 0].min(axis=1), holm(p[:, :, 0].min(axis=1))], axis=1), np.stack([p[:, :, 0].max(axis=1), holm(p[:, :, 0].max(axis=1))], axis=1)
    R = [x for x in R if x["id"] in est]
    between(log, "D primary.csv: estimates and intervals", np.moveaxis(np.array([ends(est[x["id"]], e["level"]) for x in R]), 1, 0), [[float(x[c]) for c in ("estimate", "lo", "hi")] for x in R], SINGLE)
    if len(R) == len(est):
        between(log, "D primary.csv: p values, Holm", np.stack([lo, p[:, 1], hi]), [[float(x[c]) for c in ("p_at_most", "p_holm")] for x in R])
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
