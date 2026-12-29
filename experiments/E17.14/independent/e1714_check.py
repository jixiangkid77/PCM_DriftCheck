#!/usr/bin/env python3
"""Independent check of an E17.14 run, written from experiments/E17.14/E17_14_protocol.md and the plan; the experiment code is not used. Networks, arrays, laws
and averages are those of the checks of E17.10 and E17.12 (ResNet-18) and of E18 and E18.4 (transformer).

  A  plan against the protocol, hashed inputs of the run, shape of the records, group with the fault
  B  arrays rebuilt from the draws and the stored input codes: every tile once, chips and renewals in turn, at t0 and at the end of an interval (the inputs of
     these are stored); the mean squares of the renewal, the healthy groups and every fault, and the factor of the law at all three positions
  C  one chip run again through each network just after and in the middle of an interval whose inputs are not stored: classes, and the windows from the
     inputs computed here. The order of summation moves a sum at the edge between two codes, so these are compared by size
  D  every table from the records, with intervals, p values and Holm

    python experiments/E17.14/independent/e1714_check.py results/E17.14/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.10", "E17.11", "E17.12", "E18", "E18.4")]
import e17_check as c17  # noqa: E402
import e18_check as c18  # noqa: E402
from e17_check import draws, site, ss  # noqa: E402
from e1710_check import Network  # noqa: E402
from e1711_check import Log, compare, hashes, plan_of, table  # noqa: E402
from e1712_check import EXACT, FAULTS, LAW, ROWS, SINGLE, Array, Differences, Law, Sample, check_table, claims, ends, evaluate, resnet_sample  # noqa: E402
from e184_check import Chip, SignedLaw  # noqa: E402

# ---- the protocol ----
RENEWALS, POSITIONS, WEIGHTS, WIDTHS = [1.0, 50.0, 5e3, 5e5, 5.0, 500.0, 5e4], [1.0, 1.5, 2.0], [0.25, 0.5, 0.25], ["law_held", "law", "median"]
RUNS = {"E17": "results/E17/20261224_2358", "E17.2": "results/E17.2/20261225_1413", "E17.6": "results/E17.6/20261225_1704", "E18": "results/E18/20261228_0318"}
FULL = {"seed_base": 20261420, "first_chip": 8, "chips_resnet": 9, "chips_vit": 6, "n_boot": 1000}
ALWAYS = {"alpha_window": 0.01, "level_kept": 0.01, "level": 0.95}
QUARTERS = {"full": 0.005, "quarter": 0.00125}
STORED = 4                                                                   # the first renewals are those of the earlier experiments, whose inputs at the end of the interval (at t0: just after it) are stored
AGAIN = {"resnet": [(9, 6, 0), (12, 5, 1)], "vit": [(1, 6, 0), (3, 5, 1)]}   # chip, renewal and position of the passes of part C
SOME, M = 3, 16                                                              # of the tiles of part C every third


def resnet_inputs(N, c, i, r, now):
    """Input codes of every tile of chip c at the renewal r and at the age now, and the classes of the images in use."""
    seq, places = (N.p17["e17"]["seed_base"], 9, 1, c), lambda n, images: images * N.size[n][0] * N.size[n][1]  # noqa: E731
    runs, long = N.p17["e15"]["eval_runs"]
    ps = [ss(N.seed172, 4, c, b).integers(0, places(x[0], len(N.store)), 768) for b, x in enumerate(N.bl)]
    pu = [(ss(N.seed172, 7, c, b).integers(0, places(x[0], len(N.use)) - long + 1, (runs, 1)) + np.arange(long)).ravel() for b, x in enumerate(N.bl)]
    before = c17.chip_state(N.net, seq, r, 1 + 2 * i)
    gain = c17.gain_of(N.ranges, before)
    store = N.images(N.store, before, gain, ps)[1]
    pred, use = N.images(N.use, c17.chip_state(N.net, seq, now, 2 + 2 * i), gain, pu)
    return store, use, pred


class ResNet:
    full = 255.0

    def __init__(self):
        r17 = REPO / RUNS["E17"]
        self.p17, self.e172, self.J = plan_of(r17), plan_of(REPO / RUNS["E17.2"])["e17_2"], json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
        self.bl, self.seed, self.des = self.J["blocks"]["use"], self.p17["e17"]["seed_base"], np.load(r17 / "partial" / "design.npz")
        self.net, self.arrays = None, {}

    def groups(self, b):
        return self.bl[b][3] // M

    def fault_group(self, b, c):
        return site(self.seed, b, c, ROWS, self.groups(b))["g"]

    def stored(self, c, b, i, part):
        with np.load(REPO / RUNS["E17.2" if c < 16 else "E17.6"] / "partial" / f"chip_{c}.npz") as z:
            return z[f"{part}_{i}_{b}"]

    def tile(self, b, c):
        n, r0, k0, cb = self.bl[b]
        self.net = self.net or Network(self.bl, self.p17, self.e172["seed_base"])
        return Array(self.net.net.V[n][r0:r0 + ROWS, k0:k0 + cb], self.des[f"use{b}"] / 255.0, M, (self.seed, 1, 1, b, c))

    def array(self, b, c, i, r, now, x, X, first):
        """Mean squares at the renewal, windows of the healthy groups and of the group with every fault over the spread of t0, and where an edge can have moved them."""
        A, corr = self.tile(b, c), self.e172["corr"]
        z = A.rebuild([(now, r)], lambda _: [x, X], lambda _: ss(self.seed, 2, 1, b, c, i), corr, site(self.seed, b, c, ROWS, A.K), first)
        return z["ms"][0], z["healthy"][0], z["faulty"][0], z["e_ms"][0], z["e_healthy"][0][..., None], z["e_faulty"][0][..., None]

    def law(self, b, p):
        return Law(self.tile(b, 0), [(r * p, r) for r in RENEWALS], (self.e172["seed_base"], 5, b), self.e172["law_draws"])

    def first(self, b, c):
        """Mean squares of the test inferences of t0."""
        x = [self.stored(c, b, 0, k) / 255.0 for k in ("store", "use")]
        return self.tile(b, c).rebuild([(1.0, 1.0)], lambda _: x, lambda _: ss(self.seed, 2, 1, b, c, 0), self.e172["corr"])["ms"][0]

    def through(self, c, i, r, now, turned):
        self.tile(0, 0)
        return resnet_inputs(self.net, c, i, r, now)

    def cal(self):
        """Windows of the development arrays, arm of a renewal timed at half the age, centre at the probe."""
        arm, rule = [a[0] for a in self.p17["arms"]].index("timed"), [a[0] for a in self.p17["rules"]].index("p1_shrunk")
        return [np.load(REPO / RUNS["E17"] / "records" / f"cal_{b}.npz")["cal"][arm, rule][..., :2].reshape(-1, 2) for b in range(len(self.J["blocks"]["dev"]))]

    def labels(self):
        self.tile(0, 0)
        return self.net.net.y[self.net.use]


class Transformer:
    full = 127.0

    def __init__(self):
        self.R = c18.Run(REPO / RUNS["E18"])
        self.net = c18.Net(self.R)
        self.D, self.seed = {n: {"q": self.R.design()[n + ".step"], "p": self.R.design()[n + ".probe"] / 127.0} for n in self.net.names}, self.R.seed

    def groups(self, b):
        return c18.K

    def fault_group(self, b, c):
        return site(self.seed, b, c, ROWS, c18.K)["g"]

    def stored(self, c, b, i, part):
        return self.R.partial(1, c, f"{part}_{i}_{b}")

    def chip(self, c, i, now):
        R = copy.copy(self.R)
        R.T = [now if j == i else math.nan for j in range(len(RENEWALS))]
        chip = Chip(self.net, self.D, c)
        chip.R = R
        return chip

    def array(self, b, c, i, r, now, x, X, first):
        ms, h, f, em, eh, ef = self.chip(c, i, now).array(b, i, r, x, X, first)
        return ms, h, f, em, eh[..., None], ef[..., None]

    def law(self, b, p):
        return SignedLaw(self.net, self.D, b, [(r * p, r) for r in RENEWALS])

    def first(self, b, c):
        x = [self.stored(c, b, 0, k) / 127.0 for k in ("store", "use")]
        return self.chip(c, 0, 1.0).array(b, 0, 1.0, *x, None)[0]

    def through(self, c, i, r, now, turned):
        return self.chip(c, i, now).through(i, r, turned)

    def labels(self):
        return self.net.y[self.net.images[3]]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log = Path(sys.argv[1]).resolve(), Log()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke, renewals = P["e17_14"], P["smoke"], P["renewals"]
    # A
    want = ALWAYS | ({} if smoke else FULL)
    log.item("A plan: seed, chips, replicates, renewals, positions, weights, widths, shares, faults, runs", len(want) + 7, sum(e[k] != v for k, v in want.items()) + (P["positions"] != POSITIONS) + (P["weights"] != WEIGHTS) + (P["widths"] != WIDTHS)
             + (P["shares"] != QUARTERS) + (P["faults"] != FAULTS) + (sorted(P["runs"]) != sorted(RUNS.values())) + (not set(renewals) <= set(RENEWALS) if smoke else renewals != RENEWALS))
    hashes(log, cfg, smoke)
    nets = {"resnet": ResNet(), "vit": Transformer()}
    chips = {"resnet": list(range(e["first_chip"], e["first_chip"] + e["chips_resnet"])), "vit": list(range(e["chips_vit"]))}
    n_tiles = {"resnet": len(nets["resnet"].bl), "vit": len(nets["vit"].net.tiles[1])}
    Z = {(n, c, r): dict(np.load(run / "records" / f"{n}_{c}_{r:g}.npz")) for n in nets for c in chips[n] for r in renewals}
    tiles = {n: sorted(int(k.split("_")[1]) for k in Z[n, chips[n][0], renewals[0]] if k.startswith("healthy_")) for n in nets}
    log.item("A records: tiles of every chip and renewal", len(Z), sum({k for k in z if k.startswith("healthy_")} != {f"healthy_{b}" for b in tiles[k0[0]]} for k0, z in Z.items()) + (0 if smoke else sum(tiles[n] != list(range(n_tiles[n])) for n in nets)))
    bad = 0
    for (n, c, r), z in Z.items():
        for b in tiles[n]:
            K = nets[n].groups(b)
            shape = {"healthy": (3, 80, K, 2), "faulty": (3, 80, len(FAULTS), 2), "ms": (K,), "ms0": (K,), "rho": (3,)}
            bad += sum(z[f"{k}_{b}"].shape != v or not np.isfinite(z[f"{k}_{b}"]).all() for k, v in shape.items()) + (int(z[f"group_{b}"]) != nets[n].fault_group(b, c))
    log.item("A records: shapes, finite values, group with the fault", sum(len(tiles[k[0]]) for k in Z), int(bad))
    seen, laws, firsts = Differences(), {}, {}

    def factor(n, b, c, i, p, x):
        """Factor of the law at a position after the i-th renewal, inputs x of the renewal; mean square of the difference of two reads of the probe."""
        for q in {POSITIONS[0], p}:
            if (n, b, q) not in laws:
                laws[n, b, q] = nets[n].law(b, q)
        v = nets[n].stored(c, b, 0, "store") / nets[n].full
        return math.sqrt(laws[n, b, p].variance(x, i) / laws[n, b, POSITIONS[0]].variance(v, 0)), laws[n, b, p].parts[i][2]

    def first(n, b, c):
        if (n, b, c) not in firsts:
            firsts[n, b, c] = nets[n].first(b, c)
        return firsts[n, b, c]
    # B
    old = [r for r in renewals if RENEWALS.index(r) < STORED]
    for n, X in nets.items():
        exact = [c for c in chips[n] if n == "vit" or c < 16]                                         # the inputs of the later chips were stored with other rounding (E17.10)
        for m, b in enumerate(tiles[n]):
            c, r = exact[m % len(exact)], old[(m + m // len(exact)) % len(old)]
            i, z = RENEWALS.index(r), Z[n, c, r]
            x, U = [X.stored(c, b, i, k) / X.full for k in ("store", "use")]
            j = 0 if r == 1 else 2
            ms, h, f, em, eh, ef = X.array(b, c, i, r, r * POSITIONS[j], x, U, first(n, b, c))
            seen.add(f"B {n}: mean squares of the test inferences at t0", firsts[n, b, c], z[f"ms0_{b}"], EXACT)
            seen.add(f"B {n}: mean squares of the test inferences at the renewal", ms, z[f"ms_{b}"], EXACT, em)
            seen.add(f"B {n}: healthy windows", h, z[f"healthy_{b}"][j], SINGLE, eh)
            seen.add(f"B {n}: group with a fault, every fault", f, z[f"faulty_{b}"][j], SINGLE, ef)
            d2 = np.load(run / "records" / f"law_{n}_{b}.npz")["d2"][renewals.index(r)]
            for k, p in enumerate(POSITIONS):
                w, move = factor(n, b, c, i, p, x)
                seen.add(f"B {n}: factor of the law at the three positions", w, z[f"rho_{b}"][k], LAW)
                seen.add(f"B {n}: drift and noise of the probe since the renewal", move, d2[k], LAW)
    seen.report(log)
    # C
    for n, X in nets.items():
        trips = [(chips[n][0], RENEWALS.index(renewals[-1]), 1)] if smoke else AGAIN[n]
        for c, i, j in trips:
            r = RENEWALS[i]
            z, name = Z[n, c, r], f"C {n}, chip {c}, renewal at {r:g} t0, in use at {r * POSITIONS[j]:g} t0"
            both = [X.through(c, i, r, r * POSITIONS[j], turned) for turned in ((False,) if n == "resnet" else (False, True))]
            other = int((both[0][2] != z["pred"][j]).sum())
            orders = int((both[0][2] != both[-1][2]).sum())                                         # between two orders of summation (transformer)
            log.item(f"{name}: classes of the images in use", len(z["pred"][j]), other if other > 0.02 * len(z["pred"][j]) + 2 * orders else 0, None, f"{other} other, {orders} between two orders of summation; twice as many and 2 % allowed")
            size, some = {}, tiles[n] if smoke else tiles[n][c % SOME::SOME]
            for b in some:
                store, use = [v[b] / X.full for v in both[0][:2]]
                ms, h, f, *_ = X.array(b, c, i, r, r * POSITIONS[j], store, use, first(n, b, c))
                far = Z[n, c, renewals[0]]                                                            # the same arrays at t0
                w = factor(n, b, c, i, POSITIONS[j], store)[0]
                for what, v, rec, y in (("mean squares of the test inferences", ms, z[f"ms_{b}"], far[f"ms_{b}"]), ("healthy windows", h, z[f"healthy_{b}"][j], far[f"healthy_{b}"][0]), ("group with a fault, every fault", f, z[f"faulty_{b}"][j], far[f"faulty_{b}"][0]),
                                        ("factor of the law", np.array([w]), z[f"rho_{b}"][[j]], far[f"rho_{b}"][[0]])):
                    size.setdefault(what, []).append([(np.abs(np.asarray(q, float) - np.asarray(rec, float)) / np.maximum(np.abs(np.asarray(rec, float)), 1e-3)).ravel() for q in (v, y)])
            for what, v in size.items():
                a, g = [float(np.median(np.concatenate(q))) for q in zip(*v)]
                log.item(f"{name}: {what} from the inputs computed here", len(some), int(not a <= 0.1 * g), None, f"median relative difference {a:.0e}, to the same arrays at t0 {g:.0e}")
    # D
    val, wide, acc, mean, kept, est = {}, {}, {}, {}, {}, {}
    for n, X in nets.items():
        if n == "resnet":
            S = resnet_sample(X.J, e["seed_base"], e["n_boot"])
            cal = X.cal()
        else:
            net, kind = X.net, [[x[0].split(".")[-1] for x in X.net.tiles[s]] for s in (0, 1)]
            checks = {k: sum(math.ceil(v.shape[0] / ROWS) * v.shape[1] / 16 * 65 for m, v in net.V.items() if m in net.count and m.endswith("." + k)) for k in c18.KINDS}
            names = [x[0] for x in net.tiles[1]]
            S = Sample([kind[0], kind[1]], [net.count[m] / names.count(m) for m in names], checks, e["seed_base"], e["n_boot"])
            cal = [X.R.record(0, b)["healthy"][c18.PROBE, 0].reshape(-1, 2) for b in range(len(kind[0]))]
        on = tiles[n]
        L = {k: S.limits(cal, a) for k, a in QUARTERS.items()}
        if len(on) < n_tiles[n]:                                                                      # a pipeline check has some of the tiles
            S.stage[1], S.tw = S.stage[1][on], S.tw[on]
            S.W[1] = draws(list(S.stage[1]), e["n_boot"], e["seed_base"], 11, 1)
            here = [k for k in S.parts if k in set(S.stage[1])]
            S.checks = np.array([S.checks[S.parts.index(k)] for k in here])
            S.checks, S.parts = S.checks / S.checks.sum(), here
        y = X.labels()
        for r in renewals:
            z = [Z[n, c, r] for c in chips[n]]
            for j, p in enumerate(POSITIONS):
                right = [float(np.mean(q["pred"][j] == y)) for q in z]
                acc[n, r, r * p] = [np.mean(right), min(right), max(right)]
                recs = [[np.stack([q[f"{k}_{b}"][j] for q in z]) for k in ("healthy", "faulty")] for b in on]
                for w in WIDTHS:
                    u = [np.array([np.median(np.sqrt(q[f"ms_{b}"] / q[f"ms0_{b}"])) if w == "median" else q[f"rho_{b}"][j if w == "law" else 2] for q in z]) for b in on]
                    wide[n, w, r, r * p] = float(np.average([v.mean() for v in u], weights=S.tw))
                    val |= {(n, w, r, r * p, *k): v for k, v in evaluate(S, recs, L, u, e["alpha_window"]).items() if k[1] in FAULTS + ["nine", *S.parts, "network"]}
        for w in WIDTHS:
            for lim in (*QUARTERS, "matched"):
                for r in renewals:
                    for q, last in (("healthy windows", "network"), ("nine faults", "nine")):
                        if (n, w, r, r, lim, last) in val:
                            v = [val[n, w, r, r * p, lim, last] for p in POSITIONS]
                            mean[n, w, lim, r, q, "mean over the interval"] = sum(a * x for a, x in zip(WEIGHTS, v))
                            mean[n, w, lim, r, q, "just after the renewal minus just before the next"] = v[0] - v[2][::-1]
                if lim in QUARTERS:
                    at = [(r, r * p) for r in renewals for p in POSITIONS]
                    v = np.array([val[n, w, *k, lim, "network"] for k in at])
                    top, each = v.max(axis=0), [ends(x, e["level"]) for x in v]
                    est[n, w, lim] = top
                    m = int(v[:, 1, 0].argmax())
                    kept[n, w, lim] = (top, len(at), at[m], max(float(mean[n, w, lim, r, "healthy windows", "mean over the interval"][1, 0]) for r in renewals),
                                       ["exceeded" if x[1][1] > e["level_kept"] else "kept" if x[1][2] <= e["level_kept"] else "open" for x in np.array(each)])
    where = lambda x: (x["network"], x["width"], float(x["renewal"]), float(x["t_rel"]), x["limits"])  # noqa: E731
    parts = {k[-1] for k in val} - {"nine", *FAULTS}
    for name, last, some, col in (("rates", lambda x: x["part"], parts, "windows_reported"), ("detection", lambda x: x["fault"], FAULTS, "tiles"), ("nine", lambda x: "nine", ["nine"], "nine_tiles")):
        check_table(log, run, name, lambda x: (*where(x), last(x)), {k: v for k, v in val.items() if k[-1] in some}, (col, "lo", "hi"), level=e["level"])  # noqa: B023
    check_table(log, run, "interval", lambda x: (x["network"], x["width"], x["limits"], float(x["renewal"]), x["quantity"], x["value"]), mean, ("estimate", "lo", "hi"), level=e["level"])
    check_table(log, run, "kept", lambda x: (x["network"], x["width"], x["limits"]), {k: v[0] for k, v in kept.items()}, ("largest_rate", "lo", "hi"), level=e["level"])
    K = table(run / "kept.csv")
    word = lambda v: "exceeded" if "exceeded" in v else "open" if "open" in v else "kept"  # noqa: E731
    log.item("D kept.csv: number of ages, where the largest rate is, verdict", 3 * len(K), sum((int(x["ages"]) != v[1]) + ((float(x["at_renewal"]), float(x["at_t_rel"])) != v[2]) + (x["every_age"] != word(v[4])) for x in K for v in [kept[x["network"], x["width"], x["limits"]]]))
    compare(log, "D kept.csv: largest mean over an interval", [kept[x["network"], x["width"], x["limits"]][3] for x in K], [float(x["largest_mean_over_an_interval"]) for x in K])
    A = table(run / "accuracy.csv")
    log.item("D accuracy.csv, widths.csv: every row once", len(acc) + len(wide), len({(x["network"], float(x["renewal"]), float(x["t_rel"])) for x in A} ^ set(acc)) + abs(len(A) - len(acc)) + abs(len(table(run / "widths.csv")) - len(wide)))
    compare(log, "D accuracy.csv", [acc[x["network"], float(x["renewal"]), float(x["t_rel"])] for x in A], [[float(x[k]) for k in ("accuracy", "lowest_chip", "highest_chip")] for x in A])
    W = table(run / "widths.csv")
    compare(log, "D widths.csv", [wide[x["network"], x["width"], float(x["renewal"]), float(x["t_rel"])] for x in W], [float(x["width_over_t0"]) for x in W])
    late = [r for r in (5e3, 5e4, 5e5) if r in renewals]
    apart = lambda n, lim, q: sum(mean[n, "law_held", lim, r, q, "just after the renewal minus just before the next"] for r in late) / len(late)  # noqa: E731
    C = [est[n, "law_held", "quarter"] - e["level_kept"] for n in nets] + [apart(n, "full", "healthy windows") for n in nets] + [apart(n, "matched", "nine faults") for n in nets]
    claims(log, run / "primary.csv", {f"P{i + 1}": v for i, v in enumerate(C)}, e["level"])
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
