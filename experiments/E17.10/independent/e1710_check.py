#!/usr/bin/env python3
"""Independent check of an E17.10 run, written from experiments/E17.10/E17_10_protocol.md and the plan; the experiment code is not used.
Network and chips are those of the check of E17, arrays, law and tables those of the check of E17.12.

  A  plan against the protocol, hashed inputs of the run, shape of the records, group with the fault, kept input codes; those of interval 2 against E17.2
  B  the network on a chip with a long interval: factors of the layers at that renewal, predictions, tile inputs of all images, and the windows of every
     tile from the inputs computed here. The chip whose input codes are kept, and in a formal run two others at other ages.
     The order of summation moves a sum at the edge between two codes, and every later layer passes the step on, so these inputs are not equal to the last digit
  C  arrays rebuilt from the draws and stored input codes: interval 2 (every tile on one chip, not the same for every tile, every age), and every tile of
     the chip with kept codes at every interval; the spread of t0, every fault, the width of the law
  D  every table from the records, with intervals, p values and Holm

    python experiments/E17.10/independent/e1710_check.py results/E17.10/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.11", "E17.12")]
import e17_check as c17  # noqa: E402
from e17_check import site, ss  # noqa: E402
from e1711_check import Log, compare, hashes, plan_of, table  # noqa: E402
from e1712_check import EXACT, FAULTS, LAW, ROWS, RUNS, SHARES, SINGLE, STAGES, T172, Array, Differences, Law, check_table, claims, evaluate, resnet_sample  # noqa: E402

# ---- the protocol ----
INTERVALS, WIDTHS = [2, 4, 10, 100, 0], ["law", "median", "t0"]
FULL = {"seed_base": 20261365, "t": [1e2, 1e4, 1e6], "first_chip": 8, "chips": 9, "n_boot": 1000}
ALWAYS = {"alpha_window": 0.01, "t_primary": 1e4, "level": 0.95}
RENEWALS = {2: 20, 4: 10, 10: 6, 100: 3}                                      # up to 10^6 t0
M, STORED, KEPT, SEED14 = 16, 768, (8, 1e4), 20261236                         # KEPT: chip and age of the kept input codes
CHANGED = dict(zip(STAGES, (1e-3, 1e-2, 5e-2, 0.2)))                          # share of the input codes that rounding may change in a stage, as in the checks of E17 and E17.2


def renewed(t, r):
    """Age of the last renewal."""
    return max(t / r, 1.0) if r else 1.0


class Network:
    """The network on a chip: input codes of every tile and predictions at an age after a renewal."""

    def __init__(self, bl, p17, seed172):
        self.net, self.bl, self.p17, self.seed172, e = c17.Net(), bl, p17, seed172, p17["e17"]
        order, a = ss(SEED14, 1).permutation(len(self.net.y)), e["first_image"]
        self.store, self.use = order[a:a + e["n_store"]], order[a + e["n_store"]:a + e["n_store"] + e["n_use"]]
        self.ranges, self.size = c17.Ranges(self.net, order[:p17["e14"]["n_cal_img"]], e["n_store"]), {}
        self.net.run(self.net.x(self.use[:1]), self.net.plain(lambda n, v: self.size.setdefault(n, self.net.cols(n, v)[1:])))

    def images(self, idx, G, gain, pos):
        """Predictions, and per tile the input codes at the positions pos, counted through all images."""
        out, now = [np.zeros((len(p), ROWS), np.uint8) for p in pos], [0]

        def tap(n, inp):
            on = [b for b, x in enumerate(self.bl) if x[0] == n]
            if on:
                u, h, w = self.net.cols(n, inp)
                for b in on:
                    k = pos[b] - now[0] * h * w
                    i = np.nonzero((k >= 0) & (k < len(inp) * h * w))[0]
                    out[b][i] = np.rint(np.clip(u[k[i], self.bl[b][1]:self.bl[b][1] + ROWS] / self.ranges.a[n], 0, 1) * 255)
        pred = []
        for now[0] in range(0, len(idx), 50):
            pred.append(self.net.run(self.net.x(idx[now[0]:now[0] + 50]), c17.analog(self.net, self.ranges, G, gain, tap)).argmax(axis=1))
        return np.concatenate(pred), out

    def chip(self, c, t, r):
        """store, use: input codes of every tile on chip c at the age t with the interval r; predictions of the images in use."""
        i, seq, places = T172.index(t), (self.p17["e17"]["seed_base"], 9, 1, c), lambda n, images: images * self.size[n][0] * self.size[n][1]  # noqa: E731
        runs, long = self.p17["e15"]["eval_runs"]
        ps = [ss(self.seed172, 4, c, b).integers(0, places(x[0], len(self.store)), STORED) for b, x in enumerate(self.bl)]
        pu = [(ss(self.seed172, 7, c, b).integers(0, places(x[0], len(self.use)) - long + 1, (runs, 1)) + np.arange(long)).ravel() for b, x in enumerate(self.bl)]
        before = c17.chip_state(self.net, seq, renewed(t, r), 1 + 2 * i)
        gain = c17.gain_of(self.ranges, before)
        _, store = self.images(self.store, before, gain, ps)
        pred, use = self.images(self.use, c17.chip_state(self.net, seq, t, 2 + 2 * i), gain, pu)
        return store, use, pred


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log = Path(sys.argv[1]).resolve(), Log()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke, intervals = P["e17_10"], P["smoke"], P["intervals"]
    T, seed, B, chips = e["t"], e["seed_base"], e["n_boot"], list(range(e["first_chip"], e["first_chip"] + e["chips"]))
    # A
    want = ALWAYS | ({} if smoke else FULL)
    log.item("A plan: seed, ages, chips, replicates, intervals, widths, shares, faults, runs", len(want) + 5, sum(e[k] != v for k, v in want.items()) + (P["widths"] != WIDTHS) + (P["shares"] != SHARES)
             + (P["faults"] != FAULTS) + (not set(intervals) <= set(INTERVALS) if smoke else intervals != INTERVALS) + (list(P["runs"].values()) != [v.split("/")[-1] for v in RUNS.values()]))
    hashes(log, cfg, smoke)
    r17 = REPO / RUNS["E17"]
    p17, e172, J = plan_of(r17), plan_of(REPO / RUNS["E17.2"])["e17_2"], json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bl, s17, i17, corr = J["blocks"]["use"], p17["e17"]["seed_base"], [p17["e17"]["t"].index(t) for t in T], e172["corr"]
    source = lambda c: REPO / RUNS["E17.2" if c < 16 else "E17.6"]  # noqa: E731
    R = [dict(np.load(run / "records" / f"tile_{b}.npz")) for b in range(len(bl))]
    bad, lead = 0, (len(intervals), len(T), len(chips))
    for b, z in enumerate(R):
        K = bl[b][3] // M
        shape = {"healthy": (*lead, 80, K, 2), "faulty": (*lead, 80, len(FAULTS), 2), "ms": (*lead, K), "ms0": (len(chips), K), "rho": lead, "group": (len(chips),)}
        bad += sum(z[k].shape != v or not np.isfinite(z[k]).all() for k, v in shape.items()) + ([int(g) for g in z["group"]] != [site(s17, b, c, ROWS, K)["g"] for c in chips])
    log.item("A records: shapes, finite values, group with the fault", len(R), int(bad))
    ik, codes = T.index(KEPT[1]), np.load(run / "partial" / f"codes_{KEPT[0]}.npz")
    names = {f"{k}_{ik}_{r}_{b}" for k in ("store", "use") for r in intervals for b in range(len(bl))}
    log.item(f"A input codes of chip {KEPT[0]} at {KEPT[1]:g} t0: every interval and tile, 768 stored and 8000 in use", len(names), len(names ^ set(codes)) + sum(v.shape != ((768, 8000)[k[0] == "u"], ROWS) for k, v in codes.items()))
    there = {x.name for x in (run / "partial").iterdir()}
    log.item("A no other input codes are left", 1, int(any(x.startswith("chip_") for x in there)), None, "predictions of every chip and the kept codes" if len(there) == len(chips) + 1 else f"{len(there)} files")
    old, n = np.load(source(KEPT[0]) / "partial" / f"chip_{KEPT[0]}.npz"), [0, 0]
    for k, v in codes.items():
        part, _, r, b = k.split("_")
        if r == "2":
            n = [n[0] + v.size, n[1] + int((v != old[f"{part}_{T172.index(KEPT[1])}_{b}"]).sum())]
    log.item("A input codes of interval 2 equal those of E17.2", *n)
    pred = {c: dict(np.load(run / "partial" / f"pred_{c}.npz")) for c in chips}
    seen, laws, first = Differences(), {}, {}

    def rebuilt(what, b, c, i, r, X, count):
        """The array of tile b on chip c at the i-th age with the interval r and the inputs X, against its record; count: as an item of C."""
        n, r0, k0, cb = bl[b]
        A, u, d = Array(net.V[n][r0:r0 + ROWS, k0:k0 + cb], des[f"use{b}"] / 255.0, M, (s17, 1, 1, b, c)), intervals.index(r), chips.index(c)
        if (b, c) not in first:
            with np.load(source(c) / "partial" / f"chip_{c}.npz") as z:
                X0 = [z[f"{k}_0_{b}"] / 255.0 for k in ("store", "use")]
            first[b, c] = X0[0], A.rebuild([(1.0, 1.0)], lambda _: X0, lambda _: ss(s17, 2, 1, b, c, 0), corr)["ms"][0]
            seen.add("C mean squares of the test inferences at t0", first[b, c][1], R[b]["ms0"][d], EXACT)
        z = A.rebuild([(T[i], renewed(T[i], r))], lambda _: X, lambda _: ss(s17, 2, 1, b, c, i17[i]), corr, site(s17, b, c, ROWS, A.K), first[b, c][1])
        got = {"mean squares of the test inferences": (z["ms"][0], R[b]["ms"][u, i, d], z["e_ms"][0]), "healthy windows": (z["healthy"][0], R[b]["healthy"][u, i, d], z["e_healthy"][0][..., None]),
               "group with a fault, every fault": (z["faulty"][0], R[b]["faulty"][u, i, d], z["e_faulty"][0][..., None])}
        if count:
            for k, (mine, rec, edge) in got.items():
                seen.add(f"C {what}: {k}", mine, rec, EXACT if k[0] == "m" else SINGLE, edge)
        if (b, r) not in laws:
            laws[b, r] = Law(A, [(t, renewed(t, r)) for t in T172], (e172["seed_base"], 5, b), e172["law_draws"])
        w = math.sqrt(laws[b, r].variance(X[0], T172.index(T[i])) / laws[b, r].variance(first[b, c][0], 0))
        return got, w, R[b]["rho"][u, i, d]
    # B
    N, des, y = Network(bl, p17, e172["seed_base"]), np.load(r17 / "partial" / "design.npz"), None
    net, longest = N.net, max(intervals, key=lambda r: renewed(max(T), 1) / renewed(max(T), r))
    y = net.y[N.use]
    trips = [(KEPT[0], ik, longest)] + ([] if smoke else [(chips[4], T.index(1e6), 100), (chips[8], T.index(1e2), 0)])
    for c, i, r in trips:
        store, use, mine = N.chip(c, T[i], r)
        name, stage = f"B chip {c}, {T[i]:g} t0, interval {r}", [x[0].split(".")[0] for x in bl]
        k = int((mine != pred[c][f"pred_{i}_{r}"]).sum())
        log.item(f"{name}: predictions of the images in use", len(mine), k if k > 0.02 * len(mine) else 0, None, f"{k} other, up to 2 % allowed")
        if (c, i) == (KEPT[0], ik):
            for s in STAGES:
                on = [b for b in range(len(bl)) if stage[b] == s]
                for part, v in (("stored", store), ("in use", use)):
                    d = np.concatenate([(v[b].astype(int) - codes[f"{('use', 'store')[part[0] == 's']}_{i}_{r}_{b}"]).ravel() for b in on])
                    k = np.mean(d != 0)
                    log.item(f"{name}: input codes {part}, {s}", d.size, 0 if k <= CHANGED[s] else int((d != 0).sum()), None, f"{k:.1e} of them changed by rounding, up to {CHANGED[s]:g} allowed, most {np.abs(d).max()} steps")
        # rounding changes some codes of the later stages by a step; the windows then have to stay ten times closer to the record of this interval than that one is to the record of interval 2
        size, u, d = {}, intervals.index(r), chips.index(c)
        for b in range(len(bl)):
            got, w, rho = rebuilt(name, b, c, i, r, [store[b] / 255.0, use[b] / 255.0], False)
            pairs = {k: (v[0], v[1], R[b][key][0, i, d]) for (k, v), key in zip(got.items(), ("ms", "healthy", "faulty"))} | {"width of the law": (w, rho, R[b]["rho"][0, i, d])}
            for k, (mine, rec, two) in pairs.items():
                size.setdefault((k, stage[b]), []).append([(np.abs(x - np.asarray(rec, float)) / np.maximum(np.abs(rec), 1e-3)).ravel() for x in (np.asarray(mine, float), np.asarray(two, float))])
        for k in pairs:
            v = {s: [float(np.median(np.concatenate(x))) for x in zip(*size[k, s])] for s in STAGES}
            log.item(f"{name}: {k} from the inputs computed here", sum(x[0].size for s in STAGES for x in size[k, s]), sum(not x <= max(0.1 * y, SINGLE) for x, y in v.values()), None,
                     "median relative difference per stage " + ", ".join(f"{x:.0e} (interval 2: {y:.0e})" for x, y in v.values()))
    # C
    size, where = {}, []
    for n, c in enumerate(chips):
        with np.load(source(c) / "partial" / f"chip_{c}.npz") as Z:
            for b in [b for b in range(len(bl)) if (n - b) % len(chips) == 0]:
                for i, t in enumerate(T):
                    same = c < 16                                              # inputs of the later chips were stored with other rounding: compared by size
                    got, w, rho = rebuilt("interval 2, chips of E17.2", b, c, i, 2, [Z[f"{k}_{T172.index(t)}_{b}"] / 255.0 for k in ("store", "use")], same)
                    if same:
                        seen.add("C interval 2, chips of E17.2: width of the law over that of t0", w, rho, LAW)
                        continue
                    where.append(b)
                    for (k, v), key in zip(got.items(), ("ms", "healthy", "faulty")):
                        far = R[b][key][intervals.index(100), i, chips.index(c)]
                        size.setdefault(k, []).append([(np.abs(x - v[1]) / np.maximum(np.abs(v[1]), 1e-3)).ravel() for x in (v[0], far)])
                    size.setdefault("width of the law", []).append([np.abs(x - rho) / rho for x in (np.array([w]), np.array([R[b]["rho"][intervals.index(100), i, chips.index(c)]]))])
    for k, v in size.items():
        near, far = (float(np.median(np.concatenate(z))) for z in zip(*v))
        log.item(f"C interval 2, chip of E17.6 with the inputs stored there: {k}", sum(z[0].size for z in v), int(not near <= 0.1 * far), None, f"{len(set(where))} tiles, median relative difference {near:.0e} (to interval 100: {far:.0e})")
    for r in intervals:
        for b in range(len(bl)):
            _, w, rho = rebuilt(f"interval {r}, chip {KEPT[0]} at {KEPT[1]:g} t0", b, KEPT[0], ik, r, [codes[f"{k}_{ik}_{r}_{b}"] / 255.0 for k in ("store", "use")], True)
            seen.add(f"C interval {r}, chip {KEPT[0]} at {KEPT[1]:g} t0: width of the law over that of t0", w, rho, LAW)
    seen.report(log)
    # D
    S, val = resnet_sample(J, seed, B), {}
    arm, rule = [a[0] for a in p17["arms"]].index("timed"), [a[0] for a in p17["rules"]].index("p1_shrunk")
    cal = [np.load(r17 / "records" / f"cal_{b}.npz")["cal"][arm, rule][..., :2].reshape(-1, 2) for b in range(len(J["blocks"]["dev"]))]
    L, one = {k: S.limits(cal, a) for k, a in SHARES.items()}, {}
    for j, k in enumerate(("full_running_sum", "full_squares")):             # one of the two sums alone, the other without a limit
        one[k] = {s: np.where(np.arange(2) == j, v, np.inf) for s, v in L["full"].items()}
    for (u, r), (i, t) in ((x, z) for x in enumerate(intervals) for z in enumerate(T)):
        recs = [(z["healthy"][u, i], z["faulty"][u, i]) for z in R]
        for w in WIDTHS:
            wide = [z["rho"][u, i] if w == "law" else np.median(np.sqrt(z["ms"][u, i] / z["ms0"]), axis=-1) if w == "median" else np.ones(len(chips)) for z in R]
            val |= {(r, w, t, *k): v for k, v in {**evaluate(S, recs, L, wide, e["alpha_window"]), **evaluate(S, recs, one, wide, None, [])}.items()}
    at, parts = lambda x: (int(x["interval"]), x["width"], float(x["t_rel"]), x["limits"]), (*STAGES, "network")  # noqa: E731
    for name, last, some, c in (("rates", lambda x: x["part"], parts, "windows_reported"), ("detection", lambda x: x["fault"], FAULTS, "tiles"), ("nine", lambda x: "nine", ["nine"], "nine_tiles")):
        check_table(log, run, name, lambda x: (*at(x), last(x)), {k: v for k, v in val.items() if k[-1] in some}, (c, "lo", "hi"), level=e["level"])  # noqa: B023
    ok = {(r, t): [float(np.mean(pred[c][f"pred_{i}_{r}"] == y)) for c in chips] for r in intervals for i, t in enumerate(T)}
    X = table(run / "accuracy.csv")
    key = lambda x: (int(x["interval"]), float(x["t_rel"]))  # noqa: E731
    log.item("D accuracy.csv: every row once", len(ok), len({key(x) for x in X} ^ set(ok)) + abs(len(X) - len(ok)))
    compare(log, "D accuracy.csv", [[np.mean(ok[key(x)]), min(ok[key(x)]), max(ok[key(x)])] for x in X], [[float(x[c]) for c in ("accuracy", "lowest_chip", "highest_chip")] for x in X])
    X = [x for x in X if int(x["interval"])]
    compare(log, "D accuracy.csv: renewals up to 10^6 t0", [RENEWALS[int(x["interval"])] for x in X], [float(x["renewals_until_1e6"]) for x in X])
    diff = lambda r, *k: val[(r, "law", e["t_primary"], *k)] - val[(2, "law", e["t_primary"], *k)][::-1]  # noqa: E731
    others = [r for r in intervals if r != 2]
    claims(log, run / "primary.csv", {f"P{n + 1}": diff(r, *k) for n, (k, r) in enumerate((k, r) for k in (("full", "network"), ("matched", "nine")) for r in others)}, e["level"])
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
