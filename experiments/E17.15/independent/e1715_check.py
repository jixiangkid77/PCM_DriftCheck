#!/usr/bin/env python3
"""Independent check of an E17.15 run, written from experiments/E17.15/E17_15_protocol.md and the plan; the experiment code is not used. Devices, draws and converters
are those of the checks of E17.12 (ResNet-18) and E18 (transformer), averages those of the check of E17.12.

  A  plan against the protocol, hashed inputs, shape of the records, group with the fault
  B  renewals rebuilt: development arrays (every fourth tile, chips in turn) and arrays of the evaluation (every third tile, chips in turn, every age): mean
     squares and errors of the columns for every number of test inferences, without a fault and with every fault; windows of the transformer in use
  C  mean squares of the ResNet-18 with a fault against those of E17.9
  D  every table from the records, with intervals, p values and Holm

    python experiments/E17.15/independent/e1715_check.py results/E17.15/<runstamp>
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

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.11", "E17.12", "E18")]
import e18_check as c18  # noqa: E402
import e17_check as c17  # noqa: E402
from e17_check import GMIN, adc, draws, read_state, site, ss  # noqa: E402
from e1711_check import Log, compare, hashes, plan_of, table  # noqa: E402
from e1712_check import FAULTS, Array, Sample, check_table, claims, evaluate, own, resnet_sample, top, windows  # noqa: E402

# ---- the protocol ----
RUNS = {"E17": "results/E17/20261224_2358", "E17.2": "results/E17.2/20261225_1413", "E17.6": "results/E17.6/20261225_1704", "E17.9": "results/E17.9/20261229_0121", "E18": "results/E18/20261228_0318"}
FULL = {"n_boot": 1000}
ALWAYS = {"seed_base": 20261450, "t": [1.0, 1e2, 1e4, 1e6], "alpha_window": 0.01, "alpha_check": 0.001, "n_few": 32, "t_primary": 1e4, "claim": 0.9, "level": 0.95}
NUMBERS, WIDTHS, WHEN, QUARTERS, CORR = [256, 128, 64, 32, 16, 8], ["law", "median"], ["after", "before", "since_t0"], {"full": 0.005, "quarter": 0.00125}, 0.65
ROWS, M, TEST = 128, 16, 256
T = ALWAYS["t"]
NINE = [f for f in FAULTS if f == "data_line_open" or f.startswith("adc_")]


class Tile:
    """What the renewal and the use of a tile need: devices (ends of the range, values, exponents), converter step, probe, input over that of the probe."""

    def reads(self, i):
        """Both polarities of the read states of the probe, of the test inferences and in use at the i-th age."""
        t = T[i]
        z = [self.rng(i).standard_normal((2,) + self.tp.shape)]
        g = self.rng(i)
        z = [g.standard_normal((2,) + self.tp.shape) for _ in range(3)]
        self.of_chip(z, i)
        z[1] = CORR * z[0] + math.sqrt(1 - CORR ** 2) * z[1]
        return [[read_state(*self.d[p], a, x[p]) for p in (0, 1)] for a, x in zip((max(t / 2, 1.0),) * 2 + (t,), z)]

    def codes(self, x, state):
        y = x @ (state[0] - state[1])
        return adc(y[:, :self.C], self.q, 8), adc(y[:, self.C:], self.q / 4, 10)

    def broken(self, x, state, f, at, cd, ck):
        """Codes of the 16 data columns and of the checksum column of the group with the fault f."""
        cols = np.r_[at["g"] * M:(at["g"] + 1) * M, self.C + at["g"]]
        cg, kg = cd[:, cols[:M]].copy(), ck[:, [at["g"]]]
        if f.startswith("adc"):
            _, b, v = f.split("_")
            u = cg[:, at["j1"]].astype(int) % 256
            u = u | (1 << int(b)) if v == "1" else u & ~(1 << int(b))
            cg[:, at["j1"]] = np.where(u > 127, u - 256, u)
            return cg, kg
        G = [s[:, cols].copy() for s in state]
        j = M if f.startswith("checksum") else at["j1"]
        if f == "data_pair_open":
            G[0][:, j] = G[1][:, j] = 0
        elif f.endswith("open"):
            G[at["pol"]][:, j] = 0
        else:
            i, j = (at["i8"], at["j8"]) if f == "data_group8_stuck" else (np.array([at["i1"]]), np.array([j]))
            v = self.tp[i, cols[j]]
            G[0][i, j] = np.where(v - GMIN < 1 - v, 1.0, GMIN)
        y = x @ (G[0] - G[1])
        return adc(y[:, :M], self.q, 8), adc(y[:, M:], self.q / 4, 10)

    def residual(self, cg, kg):
        """Checksum output minus the mean of the group, in units of the stored range."""
        return (kg / 4 - cg.reshape(len(cg), -1, M).mean(axis=2)) * self.q

    def renewal(self, i, x, at):
        """Per number of test inferences: mean squares, largest error of a group over the median of the columns of its kind; both with every fault; residual of the
        probe with every fault. The last read state."""
        S, a, C, K = self.reads(i), self.over(x), self.C, self.C // M
        probe, test = self.codes(self.p[None], S[0]), self.codes(x, S[1])
        W = self.V * (1 - GMIN)
        W = np.concatenate([W, W.reshape(ROWS, K, M).mean(axis=2)], axis=1)
        exact, ref = x @ W, np.abs(self.p @ W[:, :C]).sum()
        first = lambda v: np.array([v[:n].mean(axis=0) for n in NUMBERS])  # noqa: E731
        root = lambda k, cd, ck: np.sqrt(first((k * self.q * np.concatenate([cd, ck / 4], axis=1) - exact) ** 2))  # noqa: E731

        def level(e):
            z = np.concatenate([e[:, :C] / np.median(e[:, :C], axis=1)[:, None], e[:, C:] / np.median(e[:, C:], axis=1)[:, None]], axis=1)
            return np.maximum(z[:, :C].reshape(len(e), K, M).max(axis=2), z[:, C:])
        P = self.residual(*probe)
        out = {"ms": first((self.residual(*test) - a[:, None] * P) ** 2), "level": level(root(ref / np.abs(probe[0] * self.q).sum(), *test))}
        if at is None:
            return out, S[2]
        g, F = at["g"], {k: [] for k in ("ms_f", "level_f", "P_f")}
        put = lambda whole, part: [np.concatenate([w[:, :g * n], v, w[:, (g + 1) * n:]], axis=1) for w, v, n in zip(whole, part, (M, 1))]  # noqa: E731
        for f in FAULTS:
            p, r = put(probe, self.broken(self.p[None], S[0], f, at, *probe)), put(test, self.broken(x, S[1], f, at, *test))
            Pf = self.residual(*p)[0, g]
            F["P_f"].append(Pf)
            F["ms_f"].append(first((self.residual(*r)[:, g] - a * Pf) ** 2))
            F["level_f"].append(level(root(ref / np.abs(p[0] * self.q).sum(), *r))[:, g])
        return out | {k: np.stack(v, axis=-1) for k, v in F.items()}, S[2]


class ResNetTile(Tile):
    def __init__(self, N, s, b, d):
        n, r, k, cb = N.bl[s][b]
        run, c = (REPO / RUNS["E17"], d) if s == 0 else (REPO / RUNS["E17.2" if d < 8 else "E17.6"], 8 + d)
        A = Array(N.net.V[n][r:r + ROWS, k:k + cb], N.des[f"{('dev', 'use')[s]}{b}"] / 255.0, M, (N.seed, 1, s, b, c))
        self.V, self.C, self.tp, self.d, self.q, self.p = A.V[:, :A.C], A.C, A.tp, A.d, A.q, A.p
        self.rng, self.at = (lambda i: ss(N.seed, 2, s, b, c, i)), site(N.seed, b, c, ROWS, A.K)
        with np.load(run / "partial" / f"{('dev', 'chip')[s]}_{c}.npz") as z:
            self.x = [z[f"store_{i}_{b}"][-TEST:] / 255.0 for i in range(4 if s else 1)]

    def of_chip(self, z, i):
        pass

    def over(self, x):
        return x.sum(axis=1) / self.p.sum()


class TransformerTile(Tile):
    def __init__(self, N, s, b, d):
        A = c18.Tile(N.net, s, b, d)
        n, r, k = N.net.tiles[s][b]
        self.V, self.C, self.tp, self.d = A.V[:, :ROWS], ROWS, A.tp, [(A.d[0], A.d[2]), (A.d[1], A.d[3])]
        self.q, self.p = float(N.R.design()[n + ".step"][r // ROWS, k]), N.R.design()[n + ".probe"][r:r + ROWS] / 127.0
        self.rng, self.at = (lambda i: ss(N.seed, 8, s, b, d, 1 + i)), site(N.seed, b, d, ROWS, c18.K)
        self.noise = lambda j: N.net.noise(s, d, n, j)[(slice(None), *A.at)]
        self.inputs = lambda i, part: N.R.inputs(s, d, b, i, part)
        self.x = [self.inputs(i, "store")[-TEST:] for i in range(4 if s else 1)]

    def of_chip(self, z, i):
        for j, e in ((1, z[0]), (2, z[2])):                                  # the data columns have the read states of the chip
            e[:, :, :ROWS] = self.noise(j + 2 * i)

    def over(self, x):
        return x @ np.sign(self.p) / np.abs(self.p).sum()


class ResNet:
    tile = ResNetTile

    def __init__(self):
        r = REPO / RUNS["E17"]
        self.p17, self.J = plan_of(r), json.loads((r / "partial" / "blocks.json").read_text(encoding="utf-8"))
        self.net, self.des, self.bl, self.seed = c17.Net(), np.load(r / "partial" / "design.npz"), [self.J["blocks"][k] for k in ("dev", "use")], self.p17["e17"]["seed_base"]
        self.chips = [self.p17["e17"]["dev_chips"], 16]

    def sample(self, seed, B):
        S = resnet_sample(self.J, seed, B)
        return S.stage, S.tw, dict(zip(S.parts, S.checks))

    def cal(self):
        arm, rule = [a[0] for a in self.p17["arms"]].index("timed"), [a[0] for a in self.p17["rules"]].index("p1_shrunk")
        return [np.load(REPO / RUNS["E17"] / "records" / f"cal_{b}.npz")["cal"][arm, rule][..., :2].astype(float) for b in range(len(self.bl[0]))]

    def old(self, b, nc):
        Z = [np.load(REPO / RUNS[k] / "records" / f"tile_{b}.npz") for k in ("E17.2", "E17.6")]
        join = lambda k, at: np.concatenate([z[k][at] for z in Z], axis=1)[:, :nc]  # noqa: E731
        z, names = np.load(REPO / RUNS["E17.9"] / "renewal" / "records" / f"tile_{b}.npz"), json.loads((REPO / "results/E17.3/20261225_1442/config.json").read_text(encoding="utf-8"))["plan"]["faults"]
        on = [names.index(f) for f in FAULTS]
        return {"healthy": join("healthy", 1)[..., :2], "faulty": join("faulty", 1)[..., :2], "ms": join("ms", 1), "rho": join("rho", (1, 1)), "before": z["faulty"][2][:, :nc][..., on, :], "ms_before": z["ms"][:, :nc][:, :, on]}


class Transformer:
    tile = TransformerTile

    def __init__(self):
        self.R = c18.Run(REPO / RUNS["E18"])
        self.net, self.seed = c18.Net(self.R), self.R.seed
        self.bl, self.chips = self.net.tiles, [self.R.e["dev_chips"], 8]

    def sample(self, seed, B):
        kind, V = [[x[0].split(".")[-1] for x in self.net.tiles[s]] for s in (0, 1)], self.net.V
        checks = {k: sum(math.ceil(v.shape[0] / ROWS) * v.shape[1] / 16 * 65 for m, v in V.items() if m in self.net.count and m.endswith("." + k)) for k in c18.KINDS}
        layers = [x[0] for x in self.net.tiles[1]]
        return [np.array(k) for k in kind], np.array([self.net.count[m] / layers.count(m) for m in layers]), checks

    def cal(self):
        return [self.R.record(0, b)["healthy"][c18.PROBE, 0].astype(float) for b in range(len(self.bl[0]))]

    def old(self, b, nc):
        z = self.R.record(1, b)
        return {k: z[k][c18.PROBE][:, :nc] for k in ("healthy", "faulty", "ms", "rho")}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log = Path(sys.argv[1]).resolve(), Log()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke = P["e17_15"], P["smoke"]
    want = ALWAYS | ({} if smoke else FULL)
    log.item("A plan: numbers, widths, shares, faults, correlation, runs", len(want) + 7, sum(e[k] != v for k, v in want.items()) + (P["numbers"] != NUMBERS) + (P["widths"] != WIDTHS) + (P["when"] != WHEN) + (P["shares"] != QUARTERS) + (P["faults"] != FAULTS)
             + (P["corr"] != CORR) + (P["runs"] != list(RUNS.values())))
    hashes(log, cfg, smoke)
    nets = {"resnet": ResNet(), "vit": Transformer()}
    Z = {(n, s, b): dict(np.load(run / "records" / f"{n}_{s}_{b}.npz")) for n in nets for s in ("dev", "use") for b in sorted(int(p.stem.split("_")[2]) for p in (run / "records").glob(f"{n}_{s}_*.npz"))}
    tiles = {n: [b for m, s, b in Z if m == n and s == "use"] for n in nets}
    log.item("A records: tiles", 4, sum([b for m, s, b in Z if m == n and s == "dev"] != list(range(len(X.bl[0]))) for n, X in nets.items()) + (0 if smoke else sum(tiles[n] != list(range(len(X.bl[1]))) for n, X in nets.items())))
    nc = {n: Z[n, "use", tiles[n][0]]["ms"].shape[1] for n in nets}
    bad = 0
    for (n, s, b), z in Z.items():
        K = nets[n].bl[1 if s == "use" else 0][b][3] // M if n == "resnet" else c18.K
        c = nc[n] if s == "use" else nets[n].chips[0]
        lead = (4 if s == "use" else 1, c, 6)
        shape = {"ms": (*lead, K), "level": (*lead, K)} | ({"ms_f": (*lead, 13), "level_f": (*lead, 13), "P_f": (4, c, 13), "group": (c,)} if s == "use" else {}) | ({"before": (4, c, 80, 13, 2)} if s == "use" and n == "vit" else {})
        bad += int(set(z) != set(shape)) + sum(z[k].shape != v or not np.isfinite(z[k]).all() for k, v in shape.items() if k in z)
    log.item("A records: names, shapes, finite values", len(Z), int(bad))
    if not smoke:
        log.item("A chips", 2, int(nc != {"resnet": 16, "vit": 8}))
    # B
    size = {}

    def near(what, mine, rec):
        d = np.abs(np.asarray(mine, float) - np.asarray(rec, float)) / np.maximum(np.abs(np.asarray(mine, float)), 1e-9)
        v = size.setdefault(what, [0, 0, 0.0])
        v[0], v[1], v[2] = v[0] + d.size, v[1] + int((d > 1e-6).sum()), max(v[2], float(d.max()))
    for n, X in nets.items():
        for m, b in enumerate(range(0, len(X.bl[0]), 4)):
            d = m % X.chips[0]
            got = X.tile(X, 0, b, d).renewal(0, X.tile(X, 0, b, d).x[0], None)[0]
            for k, v in got.items():
                near(f"B {n}, development arrays: {k}", v, Z[n, "dev", b][k][0, d])
        for m, b in enumerate(tiles[n] if smoke else tiles[n][::3]):
            d, z = m % nc[n], Z[n, "use", b]
            A, s0 = X.tile(X, 1, b, d), None
            log.item("A group with the fault", 1, int(z["group"][d] != A.at["g"])) if m == 0 else None
            for i in range(4):
                got, use = A.renewal(i, A.x[i], A.at)
                for k, v in got.items():
                    near(f"B {n}: {k}", v, z[k][i, d])
                if n == "vit":
                    s0 = own(got["ms"][0]) if i == 0 else s0
                    x = A.inputs(i, "use")
                    cd, ck = A.codes(x, use)
                    r = np.stack([A.residual(*A.broken(x, use, f, A.at, cd, ck))[:, 0] - A.over(x) * p for f, p in zip(FAULTS, got["P_f"])], axis=1)
                    near(f"B {n}: windows in use, fault present at the renewal", windows(r / s0[A.at["g"]]), z["before"][i, d])
    for what, (count, off, most) in size.items():
        log.item(what, count, off if off > 1e-3 * count else 0, None, f"largest relative difference {most:.0e}; {off} above 1e-6, up to one in a thousand allowed (a sum at an edge)")
    # C, D
    val, V, checked = {}, {}, {}
    for k, (n, X) in enumerate(nets.items()):
        stage, weight, checks = X.sample(e["seed_base"], 2)
        on = tiles[n]
        S = Sample([list(stage[0]), list(stage[1][on])], weight[on], {s: v for s, v in checks.items() if s in set(stage[1][on])}, e["seed_base"], e["n_boot"])
        S.W = [draws(list(q), e["n_boot"], e["seed_base"], 11, k, j) for j, q in enumerate((stage[0], stage[1][on]))]
        cal, old, N0, N1 = X.cal(), [X.old(b, nc[n]) for b in on], [Z[n, "dev", b] for b in range(len(X.bl[0]))], [Z[n, "use", b] for b in on]
        if n == "resnet":
            a = np.concatenate([(z["ms_f"][1:, :, 0] / np.stack([o["ms_before"][:, c, :, g] for c, g in enumerate(z["group"])], axis=1) - 1).ravel() for z, o in zip(N1, old)])
            log.item("C mean squares with a fault against E17.9", a.size, int((np.abs(a) > 1e-9).sum()), None, f"largest relative difference {np.abs(a).max():.0e}")
        for m, number in enumerate(NUMBERS):
            scaled = []
            for z, c in zip(N0, cal):
                r = own(z["ms"][0, :, 0]) / own(z["ms"][0, :, m])
                scaled.append(np.stack([c[..., 0] * r[:, None], c[..., 1] * r[:, None] ** 2], axis=-1).reshape(-1, 2))
            L = {s: S.limits(scaled, q) for s, q in QUARTERS.items()}
            for i, t in enumerate(T):
                for w in WIDTHS:
                    cases = {"after": ([o["faulty"][i] for o in old], None)}
                    if m == 0 and i:
                        cases |= {q: ([z["before"][i] if n == "vit" else o["before"][i - 1] for z, o in zip(N1, old)], q) for q in WHEN[1:]}
                    for when, (F, q) in cases.items():
                        wide = []
                        for z, o in zip(N1, old):
                            g, c = z["group"], np.arange(nc[n])
                            grow = o["rho"][i] if w == "law" else np.median(np.sqrt(z["ms"][i, :, m] / z["ms"][0, :, m]), axis=1)
                            h = own(z["ms"][0, :, m]) / own(z["ms"][0, :, 0]) * grow[:, None]
                            f = np.repeat(h[c, g][:, None], len(FAULTS), axis=1)
                            if q:
                                for j in range(len(FAULTS)):
                                    a0, a1 = z["ms"][0, :, 0].copy(), z["ms"][i, :, 0].copy()
                                    a1[c, g] = z["ms_f"][i, :, 0, j]
                                    if q == "since_t0":
                                        a0[c, g] = z["ms_f"][0, :, 0, j]
                                    f[:, j] = own(a0)[c, g] / own(z["ms"][0, :, 0])[c, g] * (o["rho"][i] if w == "law" else np.median(np.sqrt(a1 / a0), axis=1))
                            wide.append((h, f))
                        got = evaluate(S, [(o["healthy"][i], x) for o, x in zip(old, F)], L, wide, e["alpha_window"])
                        V |= {(n, number, when, w, t, *key): v for key, v in got.items()}
            tol = {}
            for s in S.parts:
                at = np.nonzero(S.stage[0] == s)[0]
                tol[s] = top(np.concatenate([N0[b]["level"][0, :, m].ravel() for b in at]), np.repeat(at, [N0[b]["level"][0, :, m].size for b in at]), S.W[0], e["alpha_check"])
            for i, t in enumerate(T):
                h = np.stack([(z["level"][i, :, m].ravel()[None] > tol[s][:, None]).mean(axis=1) for z, s in zip(N1, S.stage[1])], axis=1)
                f = np.stack([(z["level_f"][i, :, m][None] > tol[s][:, None, None]).mean(axis=1) for z, s in zip(N1, S.stage[1])], axis=1)
                three = lambda v: np.repeat(v[None], 3, axis=0)  # noqa: E731
                checked[n, number, t, "healthy"] = three(S.rates(h)["network"])
                checked |= {(n, number, t, x): three(S.tiles(f[..., j])) for j, x in enumerate(FAULTS)}
                checked[n, number, t, "nine"] = np.mean([checked[n, number, t, x] for x in NINE], axis=0)
    parts = {k[-1] for k in V} - {"nine", *FAULTS}
    where = lambda x: (x["network"], int(x["inferences"]), x["fault_present"], x["width"], float(x["t_rel"]), x["limits"])  # noqa: E731
    for name, last, some, col in (("rates", lambda x: x["part"], parts, "windows_reported"), ("detection", lambda x: x["fault"], FAULTS, "tiles"), ("nine", lambda x: "nine", ["nine"], "nine_tiles")):
        val = {k: v for k, v in V.items() if k[-1] in some and (name != "rates" or k[2] == "after")}
        check_table(log, run, name, lambda x: (*where(x), last(x)), val, (col, "lo", "hi"), level=e["level"])  # noqa: B023
    check_table(log, run, "check", lambda x: (x["network"], int(x["inferences"]), float(x["t_rel"]), x["groups"]), checked, ("failed", "lo", "hi"), level=e["level"])
    p, few = e["t_primary"], e["n_few"]
    apart = lambda n, *k: V[n, few, "after", "law", p, *k] - V[n, 256, "after", "law", p, *k][::-1]  # noqa: E731
    est = [apart(n, "quarter", "network") for n in nets] + [apart(n, "matched", "nine") for n in nets] + [checked[n, 256, p, "nine"] - e["claim"] for n in nets]
    claims(log, run / "primary.csv", {f"P{i + 1}": v for i, v in enumerate(est)}, e["level"])
    X = table(run / "primary.csv")
    compare(log, "D primary.csv: number of claims", 6, len(X))
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
