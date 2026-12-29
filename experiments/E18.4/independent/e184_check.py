#!/usr/bin/env python3
"""Independent check of an E18.4 run, written from experiments/E18.4/E18_4_protocol.md, that of E17.10 and the plan; the experiment code is not used.
Network, chips and arrays are those of the check of E18, law and averages those of the check of E17.12.

  A  plan against the protocol, hashed inputs of the run, shape of the records, group with the fault; every record of interval 2 equals that of E18:
     classes, windows, mean squares, widths of the law; mean squares at t0
  B  the network on a chip after a renewal of every length, which gives the input codes that the run does not keep: classes of the images in use, and from
     these codes the windows and mean squares of every tile and the width of the law. The order of summation moves a sum at the edge between two codes, and
     every later layer passes the step on. For interval 2 the codes are compared with those of E18, and arrays from the stored codes have to agree to the
     last digit. For the others the network runs in two orders of summation: a value has to be ten times closer to the record of its interval than that one is
     to the record of interval 2, or no further away than twice the difference between the two orders and half of that to interval 2
  C  every table from the records, with intervals, p values and Holm

    python experiments/E18.4/independent/e184_check.py results/E18.4/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["OPENBLAS_CORETYPE"] = "Haswell"                                  # one code path of the matrix library, as in E18

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.10", "E17.11", "E17.12", "E18")]
import e18_check as c18  # noqa: E402
from e17_check import GMIN, adc, read_state, site, ss  # noqa: E402
from e1710_check import INTERVALS, RENEWALS, WIDTHS, renewed  # noqa: E402
from e1711_check import Log, compare, hashes, table  # noqa: E402
from e1712_check import EXACT, FAULTS, LAW, SHARES, SINGLE, Differences, Law, Sample, check_table, claims, evaluate, own  # noqa: E402

# ---- the protocol ----
RUNS = ["results/E17/20261224_2358", "results/E18/20261228_0318"]
FULL = {"seed_base": 20261400, "t": [1e2, 1e4, 1e6], "chips": 8, "n_boot": 1000}
ALWAYS = {"alpha_window": 0.01, "t_primary": 1e4, "level": 0.95}
KINDS, ROWS, LEVELS, TOKENS, STORED, TEST, PROBE = c18.KINDS, 128, 127, 65, 768, 256, c18.PROBE
AGAIN = [(0, 1e4, 0), (1, 1e2, 0), (3, 1e6, 100), (4, 1e4, 10), (6, 1e2, 4), (7, 1e4, 100)]              # chips, ages and intervals of the formal run on which the network runs again
SOME = 3                                                                     # of these arrays every third tile
DEPTH = ("blocks 0 to 3", "blocks 4 to 7", "blocks 8 to 11")
TWICE = 2.0                                                                  # the inputs of a tile may be this much further from those of E18 (and 0.05 steps) than two orders of summation from each other, as in the check of E18


class Chip:
    """A chip of E18 at an age after a renewal at another age."""

    def __init__(self, net, D, c):
        self.net, self.R, self.D, self.c, self.kept = net, net.R, D, c, {}

    def noise(self, n, role):
        return self.kept.setdefault((n, role), self.net.noise(1, self.c, n, role) if (n, role) not in self.kept else None)

    def through(self, i, before, turned=False):
        """Input codes of every tile, 768 stored ones at the renewal and 8000 in use at the i-th age, and the classes of the images in use.
        turned: the rows of every tile are summed in the opposite order."""
        net, R, G, gain, out = self.net, self.R, {}, {}, []
        self.kept = {k: v for k, v in self.kept.items() if k[1] in (1 + 2 * i, 2 + 2 * i)}
        for n in net.names:
            d = net.devices(1, self.c, n)
            for j, a in enumerate((before, R.T[i])):
                z = self.noise(n, 1 + j + 2 * i)
                G[j, n] = (read_state(d[0], d[2], a, z[0]) - read_state(d[1], d[3], a, z[1])).astype(np.float32)
            q, p = self.D[n]["q"].astype(float), self.D[n]["p"]
            y = adc(np.array([p[r:r + ROWS] @ G[0, n][r:r + ROWS] for r in range(0, len(p), ROWS)]), q, 8) * q
            gain[n] = net.reference(n, p) / float(np.abs(y).sum())           # factor of the matrix from the probe read of the renewal
        runs, length = R.runs[1]
        for j, (key, images, some, size) in enumerate(((4, R.e["n_store"], STORED, 1), (7, R.e["n_use"], runs, length))):
            pos = [(ss(R.seed, key, 1, self.c, b).integers(0, images * TOKENS - size + 1, (some, 1)) + np.arange(size)).ravel() for b in range(len(net.tiles[1]))]
            g, done, codes = {n: net.parts(G[j, n], turned, 1 / LEVELS) for n in net.names}, dict.fromkeys(net.names, 0), [np.zeros((len(p), ROWS), np.int8) for p in pos]

            def layer(n, u):
                k, lo = net.codes(n, u), done[n]                             # noqa: B023
                done[n] = lo + len(k)                                        # noqa: B023
                for b, (m, r, _) in enumerate(net.tiles[1]):
                    if m == n:
                        on = np.nonzero((pos[b] >= lo) & (pos[b] < lo + len(k)))[0]                    # noqa: B023
                        codes[b][on] = k[pos[b][on] - lo, r:r + ROWS]        # noqa: B023
                y = sum(np.clip(np.rint(x / q), -128, 127) * q for x, q in zip(net.sums(k, g[n], turned), self.D[n]["q"]))                        # noqa: B023
                return y * np.float32(gain[n] * net.a[n] * net.big[n] / (1 - GMIN))
            out += [codes, net.run(net.images[2 + j], layer).argmax(axis=1)]
        return out[0], out[2], out[3]

    def array(self, b, i, before, x, X, first):
        """Mean squares of the test inferences, windows of the healthy groups and of the group with every fault, over the spread of t0 (first: its mean squares, or
        none at t0), centre at the probe, and where a sum at an edge can have moved them. x, X: inputs at the renewal and in use."""
        R, A = self.R, c18.Tile(self.net, 1, b, self.c)
        q, p, at = *step_and_probe(self.net, self.D, b), site(R.seed, b, self.c, ROWS, c18.K)
        t, rng = R.T[i], ss(R.seed, 8, 1, b, self.c, 1 + i)
        z = [rng.standard_normal((2,) + A.V.shape) for _ in range(3)]
        for j, e in ((1, z[0]), (2, z[2])):                                  # the data columns have the read states of the chip
            e[:, :, :ROWS] = self.noise(A.n, j + 2 * i)[(slice(None), *A.at)]
        z[1] = R.e["corr"] * z[0] + math.sqrt(1 - R.e["corr"] ** 2) * z[1]
        S = [read_state(A.d[0], A.d[2], a, e[0]) - read_state(A.d[1], A.d[3], a, e[1]) for a, e in ((before, z[0]), (before, z[1]), (t, z[2]))]
        u = np.sign(p) / np.abs(p).sum()
        P, *_, e1 = A.whole(p[None] @ S[0], q)                               # residuals in sixteenths of a step
        r, *_, e2 = A.whole(x[-TEST:] @ S[1], q)
        ms = ((r - (x[-TEST:] @ u)[:, None] * P) ** 2).mean(axis=0) * (q / 16) ** 2
        s0, a = own(ms if first is None else first) * 16 / q, (X @ u)[:, None]
        r, cd, ck, e = A.whole(X @ S[2], q)
        healthy, e = c18.three((r - a * P) / s0), e.reshape(-1, 100, c18.K).any(axis=1) | bool(e1.any())
        y, ef = [np.stack(v, axis=1) for v in zip(*[A.fault(X, t, z[2], f, at, cd, ck, q) for f in FAULTS])]
        return ms, healthy, c18.three((y - a * P[0, at["g"]]) / s0[at["g"]]), bool(e1.any() or e2.any()), e, ef.reshape(-1, 100, len(FAULTS)).any(axis=1) | e[:, at["g"], None]


def step_and_probe(net, D, b):
    n, r, k = net.tiles[1][b]
    return float(D[n]["q"][r // ROWS, k]), D[n]["p"][r:r + ROWS]


class SignedLaw(Law):
    """Variance law of a tile; the factor of the probe takes the inputs with the signs of the probe."""

    def __init__(self, net, D, b, pairs):
        n, r, k = net.tiles[1][b]
        v, (q, p) = net.V[n][r:r + ROWS, k:k + ROWS], step_and_probe(net, D, b)
        V = np.concatenate([v, np.clip(v.reshape(ROWS, -1, 16).sum(axis=2) / 16, -1, 1)], axis=1)
        super().__init__(SimpleNamespace(V=V, tp=GMIN + (1 - GMIN) * np.maximum(V, 0), m=16, C=ROWS, q=q, p=p), pairs, (net.R.seed, 5, b), net.R.e["law_draws"])

    def variance(self, X, i):
        (mu, va, move), p = self.parts[i], self.A.p
        a = X @ np.sign(p) / np.abs(p).sum()
        Z, a2 = X - np.outer(a, p), np.mean(a * a)
        G = Z.T @ Z / len(Z)
        return np.mean(((G @ mu) * mu).sum(axis=0) + np.diag(G) @ va) + a2 * move + (1 + a2) * self.A.q ** 2 / 96


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log = Path(sys.argv[1]).resolve(), Log()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke, intervals = P["e18_4"], P["smoke"], P["intervals"]
    T, B, nc = e["t"], e["n_boot"], e["chips"]
    R18 = c18.Run(REPO / RUNS[1])
    net, i18 = c18.Net(R18), [R18.T.index(t) for t in T]
    D = {n: {"q": R18.design()[n + ".step"], "p": R18.design()[n + ".probe"] / float(LEVELS)} for n in net.names}
    # A
    want = ALWAYS | ({} if smoke else FULL)
    log.item("A plan: seed, ages, chips, replicates, intervals, widths, shares, faults, runs, plan of E18", len(want) + 6, sum(e[k] != v for k, v in want.items()) + (P["widths"] != WIDTHS)
             + (P["shares"] != SHARES) + (P["faults"] != FAULTS) + (not set(intervals) <= set(INTERVALS) if smoke else intervals != INTERVALS) + (P["runs"] != RUNS) + (P["e18"] != R18.e))
    hashes(log, cfg, smoke)
    Z = {(c, i): dict(np.load(run / "records" / f"chip_{c}_{i}.npz")) for c in range(nc) for i in range(len(T))}
    n = Z[0, 0]["ms0"].shape[0]
    tiles = list(range(0, len(net.tiles[1]), len(net.tiles[1]) // n))        # a short run takes every seventh tile
    lead, bad = (len(intervals), len(tiles)), len(tiles) != n or (not smoke and n != 84)
    shape = {"healthy": (*lead, 80, c18.K, 2), "faulty": (*lead, 80, len(FAULTS), 2), "ms": (*lead, c18.K), "ms0": (n, c18.K), "rho": lead, "group": (n,), "pred": (lead[0], 500)}
    for (c, _), z in Z.items():
        bad += sum(z[k].shape != v or not np.isfinite(z[k]).all() for k, v in shape.items()) + ([int(g) for g in z["group"]] != [site(R18.seed, b, c, ROWS, c18.K)["g"] for b in tiles])
        bad += int(z["images"]) != 500 or [int(x) for x in z["right"]] != [int((p == net.y[net.images[3]]).sum()) for p in z["pred"]]
    log.item(f"A records: {len(Z)} of {n} tiles, shapes, finite values, group with the fault, images classified right", len(Z), int(bad))
    seen, two, U = Differences(), intervals.index(2), [R18.record(1, b) for b in tiles]
    for (c, i), z in Z.items():
        for m, w in enumerate(U):
            for k, tol in (("healthy", 0), ("faulty", 0), ("ms", EXACT), ("rho", EXACT)):
                seen.add(f"A interval 2: {k} of E18", z[k][two, m], w[k][PROBE, i18[i], c], tol)
            seen.add("A mean squares at t0 of E18", z["ms0"][m], w["ms"][PROBE, 0, c], EXACT)
        seen.add("A interval 2: classes of the images of E18", z["pred"][two], R18.partial(1, c, f"pred_{i18[i]}"), 0)
    # B
    laws = {}

    def width(b, r, i, x, first):
        """Width of the law over that of t0. x, first: inputs at the renewal and at t0."""
        if (b, r) not in laws:
            laws[b, r] = SignedLaw(net, D, b, [(t, renewed(t, r)) for t in R18.T])
        return math.sqrt(laws[b, r].variance(x, i18[i]) / laws[b, r].variance(first, 0))
    c, i = 0, T.index(e["t_primary"])
    chip = Chip(net, D, c)
    for m, b in enumerate(tiles):
        x, X, x0 = [R18.inputs(1, c, b, k, part) for k, part in ((i18[i], "store"), (i18[i], "use"), (0, "store"))]
        ms, h, f, em, eh, ef = chip.array(b, i18[i], renewed(T[i], 2), x, X, Z[c, i]["ms0"][m])
        name, z = f"B chip {c}, {T[i]:g} t0, interval 2, stored codes of E18", Z[c, i]
        seen.add(f"{name}: mean squares of the test inferences", ms, z["ms"][two, m], EXACT, em)
        seen.add(f"{name}: healthy windows", h, z["healthy"][two, m], SINGLE, eh[..., None])
        seen.add(f"{name}: group with a fault, every fault", f, z["faulty"][two, m], SINGLE, ef[..., None])
        seen.add(f"{name}: width of the law", width(b, 2, i, x, x0), z["rho"][two, m], LAW)
    seen.report(log)
    trips = [(0, i, 2)] + ([(0, i, r) for r in intervals if r != 2] if smoke else [(c, T.index(t), r) for c, t, r in AGAIN])
    for c, i, r in trips:
        chip, k, z = Chip(net, D, c), intervals.index(r), Z[c, i]
        both = [chip.through(i18[i], renewed(T[i], r), turned) for turned in (False, True)]
        (store, use, pred), name = both[0], f"B chip {c}, {T[i]:g} t0, interval {r}"
        if r == 2:
            d = [[np.abs(a[b].astype(int) - x).mean() for x in (R18.partial(1, c, f"{part}_{i18[i]}_{b}"), o[b])] for part, a, o in (("store", store, both[1][0]), ("use", use, both[1][1])) for b in tiles]
            far, orders = np.array(d).T                                      # mean change of the codes of a tile: against E18, between the two orders
            log.item(f"{name}: input codes of E18, sets of inputs", len(d), int((~(far <= TWICE * orders + 0.05)).sum()), None,
                     f"mean change of a tile at most {far.max():.2f} of {LEVELS} steps, between two orders of summation {orders.max():.2f}")
            continue
        other, orders = [int((a != b).sum()) for a, b in ((pred, z["pred"][k]), (pred, both[1][2]))]
        log.item(f"{name}: classes of the images in use", len(pred), other if other > 2 * orders + 0.02 * len(pred) else 0, None, f"{other} changed by rounding, {orders} between two orders of summation")
        size, some = {}, list(enumerate(tiles)) if smoke else list(enumerate(tiles))[c % SOME::SOME]
        for m, b in some:
            x0, mine = R18.inputs(1, c, b, 0, "store"), []
            for a in both:
                x, X = a[0][b] / float(LEVELS), a[1][b] / float(LEVELS)
                mine.append([*chip.array(b, i18[i], renewed(T[i], r), x, X, z["ms0"][m])[:3], width(b, r, i, x, x0)])
            for key, what, v, w in zip(("ms", "healthy", "faulty", "rho"), ("mean squares of the test inferences", "healthy windows", "group with a fault, every fault", "width of the law"), *mine):
                rec = z[key][k, m].astype(float)
                gap = [(np.abs(np.asarray(x, float) - np.asarray(y, float)) / np.maximum(np.abs(rec), 1e-3)).ravel() for x, y in ((v, rec), (v, w), (z[key][two, m], rec))]
                size.setdefault(what, {}).setdefault(DEPTH[int(net.tiles[1][b][0].split(".")[1]) // 4], []).append(gap)
        for what, v in size.items():
            v = {d: [float(np.median(np.concatenate(y))) for y in zip(*x)] for d, x in v.items()}
            log.item(f"{name}: {what} from the inputs computed here", len(some), sum(not a <= min(max(0.1 * g, 2 * o), 0.5 * g) for a, o, g in v.values()), None,
                     "median relative difference, between two orders, to interval 2: " + "; ".join(f"{d} {a:.0e}, {o:.0e}, {g:.0e}" for d, (a, o, g) in v.items()))
    # C
    kind = [[x[0].split(".")[-1] for x in net.tiles[s]] for s in (0, 1)]
    checks = {k: sum(math.ceil(v.shape[0] / ROWS) * v.shape[1] / 16 * TOKENS for n, v in net.V.items() if n in net.count and n.endswith("." + k)) for k in KINDS}
    names = [net.tiles[1][b][0] for b in tiles]
    S, val = Sample([kind[0], [kind[1][b] for b in tiles]], [net.count[n] / names.count(n) for n in names], checks, e["seed_base"], B), {}
    cal = [R18.record(0, b)["healthy"][PROBE, 0].reshape(-1, 2) for b in range(len(kind[0]))]
    L, one = {k: S.limits(cal, a) for k, a in SHARES.items()}, {}
    for j, k in enumerate(("full_running_sum", "full_squares")):             # one of the two sums alone, the other without a limit
        one[k] = {s: np.where(np.arange(2) == j, v, np.inf) for s, v in L["full"].items()}
    for (u, r), (i, t) in ((x, z) for x in enumerate(intervals) for z in enumerate(T)):
        z = {k: np.stack([Z[c, i][k][u] if k != "ms0" else Z[c, i][k] for c in range(nc)], axis=1) for k in ("healthy", "faulty", "ms", "ms0", "rho")}            # tile x chip
        for w in WIDTHS:
            wide = list(z["rho"] if w == "law" else np.median(np.sqrt(z["ms"] / z["ms0"]), axis=-1) if w == "median" else np.ones((n, nc)))
            recs = list(zip(z["healthy"], z["faulty"]))
            val |= {(r, w, t, *k): v for k, v in {**evaluate(S, recs, L, wide, e["alpha_window"]), **evaluate(S, recs, one, wide, None, [])}.items()}
    at, parts = lambda x: (int(x["interval"]), x["width"], float(x["t_rel"]), x["limits"]), (*S.parts, "network")  # noqa: E731
    for name, last, some, col in (("rates", lambda x: x["part"], parts, "windows_reported"), ("detection", lambda x: x["fault"], FAULTS, "tiles"), ("nine", lambda x: "nine", ["nine"], "nine_tiles")):
        check_table(log, run, name, lambda x: (*at(x), last(x)), {k: v for k, v in val.items() if k[-1] in some}, (col, "lo", "hi"), level=e["level"])  # noqa: B023
    y = net.y[net.images[3]]
    ok = {(r, t): [float(np.mean(Z[c, i]["pred"][u] == y)) for c in range(nc)] for u, r in enumerate(intervals) for i, t in enumerate(T)}
    X, key = table(run / "accuracy.csv"), lambda x: (int(x["interval"]), float(x["t_rel"]))  # noqa: E731
    log.item("C accuracy.csv: every row once", len(ok), len({key(x) for x in X} ^ set(ok)) + abs(len(X) - len(ok)))
    X = [x for x in X if key(x) in ok]
    compare(log, "C accuracy.csv", [[np.mean(ok[key(x)]), min(ok[key(x)]), max(ok[key(x)])] for x in X], [[float(x[c]) for c in ("accuracy", "lowest_chip", "highest_chip")] for x in X])
    X = [x for x in X if int(x["interval"])]
    compare(log, "C accuracy.csv: renewals up to 10^6 t0", [RENEWALS[int(x["interval"])] for x in X], [float(x["renewals_until_1e6"]) for x in X])
    diff = lambda r, *k: val[(r, "law", e["t_primary"], *k)] - val[(2, "law", e["t_primary"], *k)][::-1]  # noqa: E731
    claims(log, run / "primary.csv", {f"P{m + 1}": diff(r, *k) for m, (k, r) in enumerate((k, r) for k in (("full", "network"), ("matched", "nine")) for r in intervals if r != 2)}, e["level"])
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
