#!/usr/bin/env python3
"""Independent check of an E14.8 run, written from experiments/E14.8/E14_8_protocol.md and the plan; the experiment code is not used.
Network, devices, converters, faults and the law are those of the checks of E17, E17.2 and E14.7.

  A  hashed inputs of the run
  B  every own tile on every chip: converter steps, mean squares at the renewals, factor of the law, window sums of the healthy groups and
     of the group with a fault, codes of the data columns against those of the network. A sum at the edge between two codes can fall to
     either side, here and in the run; every value that differs has to come from such a sum; two chips with faults that E14.7 did not run on
     further images: change of the lead of the right class and classes
  C  which case ran on which images, cases.csv: losses, harmful faults and reports on both kinds of array
  D  tiles.csv, faults.csv, coverage.csv, rest.csv and before.csv with their intervals, limits set again in every replicate; coverage and
     rest also for a fault that was there before the last renewal
  E  primary.csv

    python experiments/E14.8/independent/e148_check.py --run results/E14.8/<runstamp>
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_CORETYPE"] = "Haswell"                       # one code path of the matrix library on every processor, that of the run

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src"), *[str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.2", "E14.7")]]
import e17_check as c17  # noqa: E402
from e17_check import GMIN, M, adc, draws, line, ss, table  # noqa: E402
from e147_check import Chip, close, lead, num, rms  # noqa: E402
from e172_check import Law, shrink  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

CENTRE = ("none", "p1")
LAW_TOL = 2e-4                    # two integrations of the law, here over the stored values themselves, there over a table (check of E17.2: 1e-4 on two tiles)
ROUND, EDGE = 1e-5, 1e-5          # 32 bits of the records; a sum is at the edge between two codes if it is less than this from it, in steps
WINDOW = 1e-5                     # a share with one window of 351360 on the other side of its limit, tiles weighted
MOST, CASE_TOL = {"third": 3, "rest": 8}, 2.5      # part B: cases with the largest change of the lead, per class of fault and in all; scatter as in the check of E14.7


# ---- own tiles ----
class OwnTile(c17.Tile):
    """The array of E17.2 with the same tile and chip, its data columns, converter step and probe input replaced by those of the chip."""

    def __init__(self, net, R, block, Xd, seq, cut):
        n, r0, c0, cb = block
        super().__init__(net.V[n][r0:r0 + 128, c0:c0 + cb], Xd, seq)
        self.other = self.q
        for x, v in zip((self.gp, self.gn, self.np, self.nn), cut):
            x[:, :cb] = v
        self.q, self.p = float(R.q[n][r0 // 128][c0]), R.p[n][r0:r0 + 128]

    def codes_of(self, y):
        return adc(y[:, :self.C], self.q, 8), adc(y[:, self.C:], self.q / 4, 10)

    def squares(self, Xt, probe, test):
        """Mean squares of the test inferences around both centres, from the codes of the probe read and of the test inferences."""
        c, s = self.parts(*probe)
        P = {"P": (c - s)[0]}
        c, s = self.parts(*test)
        return [(self.z(o, Xt, c, s, P, slice(None)) ** 2).mean(axis=0) for o in CENTRE], P

    def from_edge(self, y):
        """Distance of every sum from the next edge between two codes, in steps."""
        d = np.concatenate([y[:, :self.C] / self.q, y[:, self.C:] / (self.q / 4)], axis=1)
        return np.abs(d - np.floor(d) - 0.5)

    def one_code(self, j, g, old):
        """Whether one sum of group g at an edge, in the probe read or the test inferences of renewal j, taken to the other code gives the mean
        squares of the run."""
        Xt, y = self.sums[j]
        for k in (0, 1):
            cols = [*range(g * M, g * M + M), self.C + g]
            for r, n in np.argwhere(self.from_edge(y[k])[:, cols] < EDGE):
                v, step = [x.copy() for x in y], self.q if n < M else self.q / 4
                x = v[k][r, cols[n]] / step
                v[k][r, cols[n]] = step * (np.floor(x) + (0.25 if x - np.floor(x) >= 0.5 else 0.75))
                if (np.abs(np.array(self.squares(Xt, *[self.codes_of(z) for z in v])[0])[:, g] / old - 1) < ROUND).all():
                    return True
        return False

    def windows(self, U, b, i, noise, rng, t, corr, faults, fp):
        """Mean squares at the renewals of t0 and of half the age; at the age t the window sums over the spread of t0, and the codes."""
        ms, self.sums = [], []
        for j, (now, k) in enumerate(((1.0, 0), (t, i))):
            e1, new, use = [rng[j].standard_normal((2,) + self.gp.shape) for _ in range(3)]
            e1[:, :, :self.C], use[:, :, :self.C] = noise[j]
            old, Xt = max(now / 2, 1.0), U[f"store_{k}_{b}"][-256:] / 255.0
            y = [x @ (S[0] - S[1]) for x, S in ((self.p[None], self.state(old, e1)), (Xt, self.state(old, corr * e1 + math.sqrt(1 - corr ** 2) * new)))]
            m, P = self.squares(Xt, *[self.codes_of(v) for v in y])
            ms.append(m)
            self.sums.append((Xt, y))
        X, S = U[f"use_{i}_{b}"] / 255.0, self.state(t, use)
        y = X @ (S[0] - S[1])
        cd, ck = self.codes_of(y)
        e = self.from_edge(y).reshape(-1, 100, self.C + self.K).min(axis=1)
        self.edge = np.minimum(e[:, :self.C].reshape(len(e), self.K, M).min(axis=2), e[:, self.C:]) < EDGE              # window x group
        c, s = self.parts(cd, ck)
        first, g = [shrink(m) for m in ms[0]], fp["g"]
        healthy = [c17.three(self.z(o, X, c, s, P, slice(None)) / w)[..., :2] for o, w in zip(CENTRE, first)]
        faulty = []
        for f in faults:
            Xf, cf, sf = self.fault(X, S, f, fp, cd, ck, None)
            faulty.append([c17.three(self.z(o, Xf, cf, sf, P, slice(g, g + 1)) / w[g])[:, 0, :2] for o, w in zip(CENTRE, first)])
        return np.array(ms).swapaxes(0, 1), np.array(healthy), np.moveaxis(np.array(faulty), 0, 2), X, cd, ck


def unrounded(net, R, images):
    """Probe inputs in steps of 8 bits before they are rounded, from the calibration images."""
    total, out = {}, {}

    def look(n, x):
        total[n] = total.get(n, 0.0) + np.abs(net.cols(n, R.dac(n, x))[0]).sum(axis=0, dtype=np.float64)
    for i in range(0, len(images), 50):
        net.run(net.x(images[i:i + 50]), net.plain(look))
    for n, v in total.items():
        v = [x / x.max() for x in np.split(v, range(128, len(v), 128))]
        out[n] = 255 * np.concatenate([x * min(1.0, float((0.9 * 128 * R.q[n][k] / np.maximum(np.abs(x @ net.V[n][128 * k:128 * k + 128] * (1 - GMIN)), 1e-12)).min())) for k, x in enumerate(v)])
    return out


def own_tiles(P, D, p17, p2, net, R, chips, tiles, bu, own, raw):
    e17, e2, seed, t = p17["e17"], p2["e17_2"], p17["e17"]["seed_base"], P["e14_7"]["t"]
    i, i17, des = e2["t"].index(t), e17["t"].index(t), np.load(D["E17"] / "partial" / "design.npz")
    U, n = {c: np.load(D["E17.2"] / "partial" / f"chip_{c}.npz") for c in chips}, {k: [0, 0, 0.0] for k in ("steps", "groups", "mean squares", "law", "healthy", "faulty")}
    codes, other, edges = np.zeros(4, int), 0, {k: [0, 0] for k in ("mean squares", "healthy", "faulty")}

    def count(k, mine, old, tol):
        mine, old = np.asarray(mine, float), np.asarray(old, float)
        d = np.abs(mine - old) / np.maximum(np.abs(old), 1e-3)
        n[k] = [n[k][0] + d.size, n[k][1] + int((d > tol).sum()), max(n[k][2], float(d.max()))]
        return d > tol
    for ln in dict.fromkeys(bu[b][0] for b in tiles):
        li, V, laws = list(net.spec).index(ln), net.V[ln], {}
        mine = [b for b in tiles if bu[b][0] == ln]
        g = [GMIN + (1 - GMIN) * np.maximum(v, 0) for v in (V, -V)]
        for c in chips:
            z, reads = ss(seed, 9, 1, c, 0, li).standard_normal((4,) + V.shape), [[ss(seed, 9, 1, c, 1, li, 1 + 2 * k + u).standard_normal((2,) + V.shape) for u in (0, 1)] for k in (0, i17)]
            dev = [np.maximum(g[k] + c17.s_prog(g[k]) * z[k], 0).astype(np.float32) for k in (0, 1)] + [c17.drift_exponent(g[k], z[2 + k]).astype(np.float32) for k in (0, 1)]
            G = [c17.read_state(dev[k], dev[2 + k], t, reads[1][1][k]) for k in (0, 1)]
            G = (G[0] - G[1]).astype(np.float32)
            for b in mine:
                _, r0, c0, cb = bu[b]
                cut, old = (slice(r0, r0 + 128), slice(c0, c0 + cb)), {k: own[c][f"{k}_{b}"] for k in ("healthy", "faulty", "ms", "rho", "group", "codes", "step")}
                A, fp = OwnTile(net, R, bu[b], des[f"use{b}"] / 255.0, (seed, 1, 1, b, c), [x[cut] for x in dev]), c17.site(seed, b, c, len(V[cut]), cb // M)
                look = lambda: A.windows(U[c], b, i, [[x[(slice(None), *cut)] for x in r] for r in reads], [ss(seed, 2, 1, b, c, k) for k in (0, i17)], t, P["e14_8"]["corr"], P["column"], fp)  # noqa: E731,B023
                far = lambda m: (np.abs(m[1] / old["ms"][1] - 1) > ROUND).mean()  # noqa: E731,B023
                ms, healthy, faulty, X, cd, ck = look()
                # a probe input at the edge between two of its 8-bit codes (the mean inputs move by up to 2e-5 of their size with the number of images
                # in a batch): the code with which the mean squares around the probe are those of the run
                for r in np.nonzero(np.abs(raw[ln][cut[0]] - np.floor(raw[ln][cut[0]]) - 0.5) < 2e-3)[0]:
                    if far(ms) > 0.25:
                        p, A.p = A.p, A.p.copy()
                        A.p[r] = (2 * np.floor(raw[ln][cut[0]][r]) + 1 - round(255 * A.p[r])) / 255
                        if far(look()[0]) > 0.25:
                            A.p = p
                        else:
                            other += c == chips[0]
                        ms, healthy, faulty, X, cd, ck = look()
                if b not in laws:
                    laws[b] = Law(V[cut], A, e2["t"], e2["law_draws"], (e2["seed_base"], 5, b))
                X0, X1 = [U[c][f"store_{k}_{b}"] / 255.0 for k in (0, i)]
                count("steps", [A.q, A.other], old["step"], 1e-6)
                count("groups", fp["g"], old["group"], 0)
                off = count("mean squares", ms, old["ms"], ROUND)
                for j, k in np.argwhere(off.any(axis=0)):
                    edges["mean squares"][not A.one_code(j, k, old["ms"][:, j, k])] += int(off[:, j, k].sum())
                count("law", [math.sqrt(laws[b].var(X1, i, o) / laws[b].var(X0, 0, o)) for o in (0, 1)], old["rho"], LAW_TOL)
                w = np.stack([shrink(ms[:, 0]) / shrink(old["ms"][:, 0])] * 2, axis=-1) ** [1, 2]                 # over the spread of the run
                for k, here, near in (("healthy", healthy * w[:, None], A.edge[..., None]), ("faulty", faulty * w[:, None, fp["g"]][:, None], A.edge[:, fp["g"], None, None])):
                    off = count(k, here, old[k], ROUND)
                    edges[k] = [edges[k][0] + int((off & near).sum()), edges[k][1] + int((off & ~near).sum())]
                there = adc(X.astype(np.float32) @ G[cut], R.q[ln][r0 // 128][c0:c0 + cb], 8)
                codes += [int((there != cd).sum()), cd.size, int(old["codes"][1] != cd.size) + int(old["codes"][3] != ck.size), int(((ck == -512) | (ck == 511)).sum()) - int(old["codes"][2])]
    for k, name in (("steps", "converter steps"), ("groups", "groups with the fault"), ("mean squares", "mean squares at both renewals"), ("law", "factor of the law"), ("healthy", "window sums of the healthy groups"), ("faulty", "window sums of the group with a fault")):
        few = k in edges and n[k][1] <= 2e-3 * n[k][0] and n[k][2] < (0.2 if k == "faulty" else 0.05)        # a stuck bit turns one step into up to 2^b steps
        line(f"B own tiles, {len(tiles)} on {len(chips)} chips: {name}", n[k][0], edges[k][1] if few else n[k][1], f"[largest difference {n[k][2]:.1e}{f', {edges[k][0]} from a sum at an edge' if few and n[k][1] else ''}]")
    line("B probe inputs of the own tiles", sum(len(raw[x]) for x in dict.fromkeys(bu[b][0] for b in tiles)), 0, f"[{other} at the edge between two codes, taken as in the run]")
    line("B own tiles: codes of the data columns against those of this network", codes[1], int(codes[0]) if codes[0] > 1e-5 * codes[1] else 0, f"[{codes[0]} at an edge]")
    line("B own tiles: number of codes, and of checksum codes at the end of the range", 2 * len(tiles) * len(chips), int(codes[2] + abs(codes[3])))


# ---- faults in the network ----
def network(P, p17, net, R, images, Z, bu, su):
    """Lead of the right class (its score minus the best of the others) and its change by a fault, on one batch of the third look and one of the
    images after it; two orders of summation show what rounding does."""
    e, F, seed, by = P["e14_7"], P["column"] + P["row"], p17["e17"]["seed_base"], {}
    for c in dict.fromkeys((e["first_chip"], e["first_chip"] + e["chips"] - 1)):
        chip = Chip(net, R, (seed, 9, 1, c), e["t"], 1 + 2 * p17["e17"]["t"].index(e["t"]))
        for kind in ("third", "rest"):
            batch = max(Z[kind, c], key=lambda i: (Z[kind, c][i]["pred"] != Z[kind, c][i]["ref"]).sum())
            z = Z[kind, c][batch]
            x, y, cases = net.x(images[batch * e["batch"]:(batch + 1) * e["batch"]]), z["label"], z["cases"]
            (s0, k0), (s1, k1) = chip.run(x), chip.run(x, order=1)
            moved, cell, rows = z["pred_lead"].astype(float) - z["ref_lead"], {}, []
            for i in np.argsort(-rms(moved, axis=1), kind="stable"):
                t, f = int(cases[i, 0]), F[cases[i, 1]]
                key = f if kind == "third" else 0
                cell[key] = cell.get(key, 0) + 1
                if cell[key] <= MOST[kind]:
                    ln, r0, c0, cb = bu[t]
                    p = c17.site(seed, t, c, len(net.V[ln][r0:r0 + 128]), cb // M)
                    fault = (f, r0, c0, cb, p["i1"], p["g"] * M + p["j1"], p["pol"])
                    a, o = chip.run(x, ln, fault, k0)[0], chip.run(x, ln, fault, k1, 1)[0]
                    rows.append((t, f, z["pred"][i], a, o, lead(a, y) - lead(s0, y), lead(o, y) - lead(s1, y), moved[i]))
            width = 2 * max((d.max(axis=1) - d.min(axis=1)).max() for d in (s0 - s1, *[r[3] - r[4] for r in rows]))
            level, n, bad = {s: rms([rms(r[5] - r[6]) for r in rows if su[r[0]] == s]) for s in {su[r[0]] for r in rows}}, [0, 0, 0], 0
            for old, s in ((z["ref"], s0), *[(r[2], r[3]) for r in rows]):
                k, mine = np.arange(len(s)), s.argmax(axis=1)
                n = [n[0] + len(s), n[1] + int((mine != old).sum()), n[2] + int(((mine != old) & (s[k, mine] - s[k, old] > width)).sum())]
            for t, f, _, _, _, d0, d1, d in rows:
                by.setdefault(f, []).append((d0, d1, d))
                if rms(d - d0) > CASE_TOL * max(level[su[t]], 0.01):
                    bad += 1
                    print(f"    tile {t} ({bu[t][0]}), {f}: change of the lead {rms(d):.3f}, here {rms(d0):.3f}, scatter {rms(d - d0):.3f}")
            name = f"B chip {c}, {'third look' if kind == 'third' else 'images after it'}"
            line(f"{name}: classes without a fault and with one, {len(rows)} cases", n[0], n[2], f"[{n[1] - n[2]} differ at an edge, two scores within {width:.2f}]")
            line(f"{name}: change of the lead by a fault, case by case", len(rows), bad)
    for f in [f for f in F if f in by]:
        # as in the check of E14.7: four standard errors, and rounding that both orders share
        v = by[f]
        both, m = sum(float((d0 * d1).sum()) for d0, d1, _ in v), [((d0 + d1) / 2, d0 - d1, d) for d0, d1, d in v]
        size = sum(float((a * d).sum()) for a, _, d in m) / both
        tol = 0.01 + (4 * math.sqrt(sum(float(((a * b) ** 2).sum()) for a, b, _ in m)) + sum(float((b ** 2).sum()) / 2 for _, b, _ in m)) / abs(both)
        line(f"B {f}: size of the change of the lead over that here", sum(len(d) for *_, d in v), int(abs(size - 1) > tol), f"[{size:.3f}, 1 within {tol:.3f}{'; too small a change to tell' if tol >= 1 else ''}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e, e7 = cfg["plan"], cfg["plan"]["e14_8"], cfg["plan"]["e14_7"]
    D = {k: REPO / "results" / k / v for k, v in P["runs"].items()}
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    p17, p2, p3 = [json.loads((D[k] / "config.json").read_text(encoding="utf-8"))["plan"] for k in ("E17", "E17.2", "E17.3")]
    J = json.loads((D["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bd, bu, e17, n, B, seed, nb = J["blocks"]["dev"], J["blocks"]["use"], p17["e17"], P["further_images"], e["n_boot"], e["seed_base"], e7["batch"]
    F, chips, first, last = P["column"] + P["row"], range(e7["first_chip"], e7["first_chip"] + e7["chips"]), e["third"] // nb, n // nb
    net, layer, su, sd = c17.Net(), [x[0] for x in bu], np.array([x[0].split(".")[0] for x in bu]), [x[0].split(".")[0] for x in bd]
    order, a = ss(20261236, 1).permutation(len(net.y)), e17["first_image"] + e17["n_store"] + e17["n_use"]
    images, own_ = order[a:a + n], {c: dict(np.load(run / "records" / f"own_{c}.npz")) for c in chips}
    C = table(run / "cases.csv")
    K = [(int(x["tile"]), int(x["chip"]), x["fault"]) for x in C]
    tiles = sorted({k[0] for k in K})
    load = lambda d, k, c, span: {i: dict(np.load(d / "partial" / f"{k}_{c}_{i}.npz")) for i in span}  # noqa: E731
    Z = {("third", c): load(run, "third", c, range(first)) for c in chips} | {("rest", c): load(run, "rest", c, range(first, last)) for c in chips}
    second = {c: load(D["E14.7"], "further", c, range(last)) for c in chips}
    both = [(z, second[c][i]) for (_, c), v in Z.items() for i, z in v.items()]
    line("B labels in partial/ are those of the images", nb * len(both), sum(int((z["label"] != net.y[images[i * nb:(i + 1) * nb]]).sum()) for v in Z.values() for i, z in v.items()))
    line("B classes and leads without a fault: those of E14.7", 2 * nb * len(both), sum(int((z[k] != q[k]).sum()) for z, q in both for k in ("ref", "ref_lead")))
    twice = [(layer[z["cases"][z["whole"][0], 0]], z["whole"][1]) for z, _ in both if len(z["cases"])]
    line("B whole pass with one fault of every batch: the same classes", len(twice), sum(x != 1 for _, x in twice), f"[{len({x for x, _ in twice})} layers]")
    R = c17.Ranges(net, order[:500], e17["n_store"])
    own_tiles(P, D, p17, p2, net, R, chips, tiles, bu, own_, unrounded(net, R, order[:e17["n_store"]]))
    network(P, p17, net, R, images, Z, bu, su)
    # C: images right without the fault minus right with it, case x image; seen: the images on which a case ran
    X, seen, at = np.zeros((len(K), n)), np.zeros((len(K), n), bool), {k: i for i, k in enumerate(K)}
    ran = {"second": set(), "third": set(), "rest": set()}
    twofold = 0
    for name, c, v in [("second", c, v) for c, v in second.items()] + [(k, c, v) for (k, c), v in Z.items()]:
        for i, z in v.items():
            keys = [(int(b), c, F[f]) for b, f in z["cases"]]
            use = [j for j, k in enumerate(keys) if k in at or name != "second"]
            rows_, span = [at[keys[j]] for j in use], slice(i * nb, (i + 1) * nb)
            twofold += int(seen[rows_, span].sum()) + len(keys) - len(set(keys))
            X[rows_, span], seen[rows_, span] = (z["ref"] == z["label"]).astype(int) - (z["pred"] == z["label"])[use], True
            twofold += 0 if np.array_equal(z["cases"], v[min(v)]["cases"]) else len(keys)
            ran[name] |= {keys[j] for j in use}
    line("C no case twice on an image, the same cases in every batch", int(seen.sum()), twofold)
    want = {(b, c, f) for b in tiles for c in chips for f in (F if c < chips[0] + e7["row_chips"] else P["column"])}
    line("C cases.csv: every case once", len(want), len(set(K) ^ want) + len(K) - len(set(K)) + (0 if P["smoke"] else abs(len(tiles) - len(bu))))
    before = {(int(b), c, F[f]): 0 for c in chips for b, f in np.load(D["E14.7"] / "partial" / f"use_{c}_0.npz")["cases"]}
    for c in chips:
        for i in range(e17["n_use"] // nb):
            z = np.load(D["E14.7"] / "partial" / f"use_{c}_{i}.npz")
            for (b, f), v in zip(z["cases"], (z["ref"] == z["label"]).sum() - (z["pred"] == z["label"]).sum(axis=1)):
                before[int(b), c, F[f]] += int(v)
    in_use, col, bt = np.array([before[k] for k in K]), np.array([k[2] in P["column"] for k in K]), np.array([k[0] for k in K])
    line("C cases of the second look: those of E14.7 with its first share", len(ran["second"]), len(ran["second"] ^ {k for k, x in zip(K, in_use) if x >= e7["first_look"] * e17["n_use"] - 1e-9}))
    line("C cases of the third look: all others", len(ran["third"]), len(ran["third"] ^ (set(K) - ran["second"])))
    # reports: share of the windows of 100 inferences and of the runs of ten windows, per case or tile and replicate
    stages, N3 = [s for s in c17.STAGES if s in su], [np.load(D["E17.3"] / "records" / f"tile_{b}.npz") for b in range(len(bu))]
    Wd, Wu = draws(sd, B, seed, 11, 0), draws(list(su), B, seed, 11, 1)
    arm, names, i2, i3 = [x[0] for x in p17["arms"]].index("timed"), [x[0] for x in p17["rules"]], p2["e17_2"]["t"].index(e7["t"]), p3["e17_3"]["t"].index(e7["t"])
    cal, f3 = [np.load(D["E17"] / "records" / f"cal_{b}.npz")["cal"][arm] for b in range(len(bd))], [p3["faults"].index(f) for f in P["column"]]
    A = {"other": {}, "own": {}}
    for b in range(len(bu)):
        z, x = np.load(D["E17.2"] / "records" / f"tile_{b}.npz"), N3[b]["faulty"][:, i3][..., f3, :]             # x: centre zero; probe, fault new after the renewal; fault there before
        A["other"][b] = {"healthy": z["healthy"][:, i2][..., :2], "ms": z["ms"][:, [0, i2]], "rho": z["rho"][:, 1, i2], "faulty": x[:2], "before": x[2], "ms_before": N3[b]["ms"][i3][:, f3]}
    A["own"] = {b: {k: np.stack([own_[c][f"{k}_{b}"] for c in chips], axis=-1 if k == "rho" else 2 if k == "ms" else 1) for k in ("healthy", "faulty", "ms", "rho")} for b in tiles}

    def reach(v, b, W, q):
        """Smallest value at which the weight of the values up to it reaches the share q, per replicate."""
        k = np.argsort(v, kind="stable")
        v, b = v[k], b[k]
        out = np.empty(len(W))
        for i, w in enumerate(W):
            c = np.cumsum(w[b])
            out[i] = v[np.argmax(c >= q * c[-1] - 1e-9)]
        return out

    def over(x, k):
        """Window sums over the width in use, 32 bits as in the records."""
        r = 1.0 / np.broadcast_to(k, x.shape[:-1])
        return (x * np.stack([r, r * r], axis=-1)).astype(np.float32)

    def runs(v, sp):
        """Largest value of the windows (third axis) in every run of sp windows."""
        return v.reshape(*v.shape[:2], -1, sp, *v.shape[3:]).max(axis=3)
    grown = lambda now, then: np.median(np.sqrt(now) / np.sqrt(then), axis=-1)  # noqa: E731
    every_kind = [*P["arrays"], "before"]                             # before: the other arrays, the fault there before the last renewal
    pile, S, healthy, alpha = lambda v, ids: np.concatenate([np.full(x.size, b) for x, b in zip(v, ids)]), {}, {}, dict(zip(P["spans"], (e["alpha_window"], e["alpha_run"])))
    level = lambda x, q: np.maximum(x[..., 0] / q[0], np.sqrt(x[..., 1] / q[1]))  # noqa: E731
    above = lambda y, L: (y[..., None, 0] > L[:, 0]) | (y[..., None, 1] > L[:, 1])  # noqa: E731
    for rule, centre, width in P["rules"]:
        o = CENTRE.index(centre)
        for s in stages:
            ids = [b for b in range(len(bd)) if sd[b] == s]
            v = [cal[b][names.index(("none_shrunk", "p1_shrunk")[o])] for b in ids]
            L = np.stack([reach(np.concatenate([x[..., j].ravel() for x in v]), pile([x[..., j] for x in v], ids), Wd, 1 - e17["alpha_pair"]) for j in (0, 1)], axis=1).astype(np.float32)
            for kind, Q in A.items():
                ib = [b for b in Q if su[b] == s]
                k = {b: {"t0": np.ones(len(chips)), "law": Q[b]["rho"][o], "median": grown(Q[b]["ms"][o, 1], Q[b]["ms"][o, 0])}[width] for b in ib}
                x = {b: [np.moveaxis(over(v, k[b][:, None, None]), 1, 2) for v in (Q[b]["healthy"][o], Q[b]["faulty"][o])] for b in ib}         # chip x group or fault x window x sum
                for sp in P["spans"]:
                    v, ran_ = [runs(level(x[b][0], L[0]), sp) for b in ib if b in tiles], [b for b in ib if b in tiles]           # a smoke run: from its own tiles
                    factor = reach(np.concatenate([y.ravel() for y in v]), pile(v, ran_), Wu, 1 - alpha[sp]).astype(np.float32)
                    for b in ib:
                        for lim, (sound, faulty) in (("t0", [runs(above(y, L), sp) for y in x[b]]), ("matched", [runs(level(y, L[0]), sp)[..., None] > factor for y in x[b]])):
                            healthy[kind, rule, lim, sp, b], S[kind, rule, lim, sp, b] = sound.mean(axis=(0, 1, 2)), faulty.mean(axis=2)
                        if kind == "other":
                            # the fault was there before the renewal: the probe read with it is the centre, its mean squares enter the median
                            w = {"t0": np.ones((len(chips), len(f3))), "law": np.repeat(Q[b]["rho"][o][:, None], len(f3), axis=1), "median": grown(Q[b]["ms_before"], Q[b]["ms"][o, 0][:, None])}[width]
                            y = np.moveaxis(over(Q[b]["before"] if o else Q[b]["faulty"][0], w[:, None]), 1, 2)
                            for lim, hit in (("t0", runs(above(y, L), sp)), ("matched", runs(level(y, L[0]), sp)[..., None] > factor)):
                                S["before", rule, lim, sp, b], healthy["before", rule, lim, sp, b] = hit.mean(axis=2), healthy["other", rule, lim, sp, b]
    tw = np.array([J["tiles"][x] / layer.count(x) for x in layer])
    old = [x for x in table(D["E14.7"] / "coverage.csv") if x["weight"] in ("equal", "healthy") and (x["limits"] == "t0" or not P["smoke"])]
    every = lambda x, Q: np.average([Q["other", x["rule"], x["limits"], int(x["inferences"]) // 100, b][..., 0].mean() for b in range(len(bu))], weights=None if x["scale"] == "cases" else tw)  # noqa: E731
    close("C all faults alike and the healthy groups on the other arrays, all tiles: those of E14.7", [every(x, S if x["weight"] == "equal" else healthy) for x in old], [float(x["value"]) for x in old], WINDOW)
    nan, place = np.full(B + 1, math.nan), {f: i for i, f in enumerate(P["column"])}
    S = {k: np.array([S[*k, b][c - chips[0], place[f]] if f in place else nan for b, c, f in K]) for k in {x[:4] for x in S}}
    lost, some = X.sum(axis=1), seen.sum(axis=1)
    third = np.array([k in ran["third"] for k in K])
    hidden = np.any([S[kind, "law", lim, P["spans"][1]][:, 0] < e["hidden"] for kind in every_kind for lim in P["limits"]], axis=0)
    costly = in_use + X[:, :e["third"]].sum(axis=1) >= e["third_look"] * (e17["n_use"] + e["third"]) - 1e-9
    on = {k for k, t_, h, x in zip(K, third, hidden, costly) if t_ and (h or x)}
    line("C cases that went on to all images: for their loss or because the band mostly misses them", len(on), len(on ^ ran["rest"]), f"[{int((third & costly).sum())} and {int((third & hidden & ~costly).sum())}]")
    line("C every case on all images or on those of the third look", len(K), int(((some != n) & ((some != e["third"]) | ~seen[:, 0])).sum()))
    harm, *more = [(some == n) & (lost > round(h * n)) for h in (e["harm"], *e["harm_other"])]
    close("C cases.csv: images, losses and harmful faults", np.stack([in_use, some, lost, harm], axis=1), [[num(x[c]) for c in ("lost_in_use", "further_images", "lost_further", "harmful")] for x in C], 0)
    line("C cases.csv: layers", len(K), sum(x["layer"] != layer[k[0]] for k, x in zip(K, C)))
    trio = [(kind, r[0], sp) for kind in P["arrays"] for r in P["rules"] for sp in P["spans"]]
    close("C cases.csv: reports on both kinds of array with the limits of t0", np.stack([S[kind, r, "t0", sp][:, 0] for kind, r, sp in trio], axis=1), [[num(x[f"{kind}_{r}_{100 * sp}"]) for kind, r, sp in trio] for x in C], 1e-6)
    # D
    Wi = np.concatenate([np.ones((1, n)), ss(seed, 12).multinomial(n, np.full(n, 1 / n), size=B)])
    loss, fault, top = 100 * (X @ Wi.T) / (seen @ Wi.T), np.array([k[2] for k in K]), np.where(some == n, 100 * lost / n, 0)      # top: loss of the cases on all images
    W = {"cases": Wu[:, bt].T.astype(float), "network": (Wu * tw)[:, bt].T}

    def mean(v, w, sel):
        with np.errstate(invalid="ignore", divide="ignore"):
            return (np.broadcast_to(v, w.shape)[sel] * w[sel]).sum(axis=0) / w[sel].sum(axis=0)
    ends = lambda v: [v[0], *np.quantile(v[1:], [(1 - e["level"]) / 2, (1 + e["level"]) / 2])]  # noqa: E731
    cols = lambda x, *c: [num(x[k + y]) for k in c for y in ("", "_lo", "_hi")]  # noqa: E731
    H = harm[:, None].astype(float)
    G = {"loss": np.maximum(loss, 0), "harmful": H, "other": 1 - H, "equal": 1 + 0 * H} | {f"harmful_{100 * h:g}": m[:, None].astype(float) for h, m in zip(e["harm_other"], more)}

    def covered(kind, rule, lim, sp, scale, weight):
        """Mean share of the cases reported under a weight, per replicate."""
        if weight == "healthy":
            return mean(np.array([healthy[kind, rule, lim, sp, b] for b in tiles]), Wu[:, tiles].T * (1.0 if scale == "cases" else tw[tiles][:, None]), slice(None))
        return mean(S[kind, rule, lim, sp], W[scale] * G[weight], col)

    def rows(name, keys_, full):
        """Rows of a table, after a look at their number and keys."""
        R_ = table(run / f"{name}.csv")
        have, want_ = [tuple(x[k] for k in keys_) for x in R_], {tuple(map(str, k)) for k in full}
        line(f"{'E' if name == 'primary' else 'D'} {name}.csv: every row once", len(R_), len(set(have) ^ want_) + len(have) - len(set(have)))
        return R_
    R_ = rows("tiles", ["tile", "layer"], [(b, layer[b]) for b in tiles])
    close("D tiles.csv", [[*own_[chips[0]][f"step_{x['tile']}"], *sum(own_[c][f"codes_{x['tile']}"] for c in chips)[[1, 0, 3, 2]]] for x in R_],
          [[num(x[k]) for k in ("step_of_the_chip", "step_of_the_other_arrays", "codes", "codes_not_as_in_the_network", "checksum_codes", "checksum_codes_at_the_end")] for x in R_], 1e-7)
    mine = []
    for x in (R_ := rows("faults", ["fault", "scale"], [(f, s) for f in F for s in W])):
        w, q = W[x["scale"]], fault == x["fault"]
        mine.append([q.sum(), (some[q] == n).sum(), harm[q].sum(), top[q].max(), *ends(mean(loss, w, q)), *ends(mean(H, w, q)), *[v for kind in P["arrays"] for sp in P["spans"] for v in ends(mean(S[kind, "law", "t0", sp], w, q))]])
    close("D faults.csv with its intervals", mine, [[num(x[k]) for k in ("cases", "all_images", "harmful", "largest_loss")] + cols(x, "loss", "harmful_share", *[f"{kind}_law_{100 * sp}" for kind in P["arrays"] for sp in P["spans"]]) for x in R_], 1e-5)
    mine = []
    for x in (R_ := rows("coverage", ["array", "rule", "limits", "inferences", "scale", "weight"], [(kind, r[0], lim, 100 * sp, c, g) for kind in every_kind for r in P["rules"] for lim in P["limits"] for sp in P["spans"] for c in W for g in ["healthy", *G]])):
        v = covered(x["array"], x["rule"], x["limits"], int(x["inferences"]) // 100, x["scale"], x["weight"])
        mine.append([*ends(v), np.isnan(v[1:]).sum()])
    close("D coverage.csv with its intervals", mine, [[num(x[k]) for k in ("value", "lo", "hi", "undefined")] for x in R_], 2e-4)
    mine = []
    for x in (R_ := rows("rest", ["array", "rule", "limits", "scale"], [(kind, r[0], lim, c) for kind in every_kind for r in P["rules"] for lim in P["limits"] for c in W])):
        s, w = S[x["array"], x["rule"], x["limits"], P["spans"][1]], W[x["scale"]]
        q = col & (s[:, 0] < 0.5)                                    # hidden faults are kept in the replicates, as the harmful ones
        mine.append([*ends(mean(loss, w, col)), *ends(mean(loss * (1 - s), w, col)), *ends(mean(loss, w, q)), q.sum(), (some[q] == n).sum(), harm[q].sum(), top[q].max()])
    close("D rest.csv with its intervals", mine, [cols(x, "loss", "loss_not_reported", "loss_of_hidden") + [num(x[k]) for k in ("hidden", "hidden_on_all_images", "harmful_hidden", "largest_hidden")] for x in R_], 2e-4)
    mine, kinds = [], ["harmful", *[f for f in P["column"] if harm[fault == f].any()]]
    for x in (R_ := rows("before", ["rule", "faults", "inferences"], [(r[0], f, 100 * sp) for r in P["rules"] if r[1] == "p1" for f in kinds for sp in P["spans"]])):
        q = harm & col & ((fault == x["faults"]) | (x["faults"] == "harmful"))
        mine.append([q.sum(), *[v for kind in ("other", "before") for v in ends(mean(S[kind, x["rule"], "t0", int(x["inferences"]) // 100], W["cases"], q))]])
    close("D before.csv with its intervals", mine, [[num(x["cases"]), *cols(x, "after", "before")] for x in R_], 2e-4)
    # E
    V = lambda kind, r, lim, sp: covered(kind, r, lim, sp, "cases", "harmful")  # noqa: E731
    one, ten = P["spans"]
    est = {"P1": V("own", "law", "matched", one) - V("own", "constant", "matched", one), "P2": V("own", "median", "matched", one) - V("own", "law", "matched", one),
           "P3": V("own", "law", "matched", ten) - V("own", "constant", "matched", ten), "P4": V("own", "law", "t0", one) - V("other", "law", "t0", one)}
    tie = {k: np.round(v[1:], 9) for k, v in est.items()}              # equal shares are a tie, whatever the last digit says
    p_ = {k: max(2 / B, min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))) for k, v in tie.items()}
    holm, h = {}, 0.0
    for i, k in enumerate(sorted(p_, key=lambda k: p_[k])):
        h = max(h, min(1.0, p_[k] * (len(p_) - i)))
        holm[k] = h
    R_ = rows("primary", ["id"], [(k,) for k in est])
    close("E primary.csv: estimates and intervals", [ends(est[x["id"]]) for x in R_], [[num(x[c]) for c in ("estimate", "lo", "hi")] for x in R_], 2e-4)
    close("E primary.csv: p values", [[p_[x["id"]], holm[x["id"]]] for x in R_], [[num(x[c]) for c in ("p_at_most", "p_holm")] for x in R_], 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return int(bool(c17.BAD))


if __name__ == "__main__":
    sys.exit(main())
