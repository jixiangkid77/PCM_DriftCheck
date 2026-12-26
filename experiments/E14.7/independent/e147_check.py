#!/usr/bin/env python3
"""Independent check of an E14.7 run, written from experiments/E14.7/E14_7_protocol.md and the plan; the experiment code is not used.
Network, devices, converters and fault sites are those of the check of E17; the reports come from the records of E17, E17.2 and E17.3.

  A  hashed inputs of the run
  B  the network of three chips without a fault and with one, on images in use and further images, for every class of fault in every
     stage: the lead of the right class and its change by the fault, within the scatter between two orders of summation, and the
     classes, which may differ from the record only at the edge between two classes
  C  cases.csv: sites, losses and harmful faults from the classes in partial/, reports from the records
  D  accuracy.csv, faults.csv, stages.csv, coverage.csv and rest.csv with their intervals, limits set again in every replicate
  E  primary.csv

    python experiments/E14.7/independent/e147_check.py --run results/E14.7/<runstamp>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "E17" / "independent")]
import e17_check as c17  # noqa: E402
from e17_check import GMIN, M, adc, draws, line, set_bit, ss, table  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

IMAGES, PLAIN = 40, 200           # part B: images with a fault and without one, at least, per chip and set of images
PER_CELL, PER_CHIP = 2, 12        # cases per chip, class and stage; cases per chip on further images
PLAIN_TOL, CASE_TOL = 1.6, 2.5    # scatter of the lead against the record over that between two orders of summation; the first without a fault, over all chips and images


def close(what, a, b, tol):
    """As in the check of E17; an empty value or nan equals only another one."""
    a, b = [np.nan_to_num(np.asarray(x, float).ravel(), nan=1e99) for x in (a, b)]
    c17.close(what, a, b, tol) if a.size == b.size else line(what, a.size, abs(a.size - b.size))


def num(x):
    return float(x) if x != "" else math.nan


# ---- the network with a fault ----
class Chip:
    """One chip in use, with the devices of the two polarities apart, for passes that start again at the layer of a fault."""

    def __init__(self, net, R, seq, t, role):
        self.net, self.R, self.at = net, R, {n: i for i, n in enumerate(net.spec)}
        self.gain, self.pn, self.G = c17.gain_of(R, c17.chip_state(net, seq, t / 2, role)), {}, {}
        for n, li in self.at.items():
            z, e = ss(*seq, 0, li).standard_normal((4,) + net.V[n].shape), ss(*seq, 1, li, role + 1).standard_normal((2,) + net.V[n].shape)
            g = [GMIN + (1 - GMIN) * np.maximum(v, 0) for v in (net.V[n], -net.V[n])]
            self.pn[n] = [c17.read_state(np.maximum(g[k] + c17.s_prog(g[k]) * z[k], 0).astype(np.float32), c17.drift_exponent(g[k], z[2 + k]).astype(np.float32), t, e[k]) for k in (0, 1)]
            self.G[n] = (self.pn[n][0] - self.pn[n][1]).astype(np.float32)

    def layer(self, n, inp, fault=None, order=None):
        """Output of a layer. fault: class, first row, first column and columns of the tile, row and column in the tile, polarity.
        order: number of a random order in which the rows are summed."""
        u, h, w = self.net.cols(n, self.R.dac(n, inp))
        y = 0.0
        for i, r in enumerate(range(0, u.shape[1], 128)):
            x, G, q = u[:, r:r + 128], self.G[n][r:r + 128], self.R.q[n][i]
            k = slice(None) if order is None else ss(order, self.at[n], i).permutation(len(G))
            c = adc(x[:, k] @ G[k], q, 8)
            if fault and r == fault[1]:
                f, _, c0, cb, i1, j1, pol = fault
                j, tile, kind = c0 + j1, slice(c0, c0 + cb), f.split("_")
                if kind[0] == "adc":
                    c[:, j] = set_bit(c[:, j], int(kind[1]), int(kind[2]))
                elif f == "data_line_open":
                    c[:, j] = adc(x[:, k] @ (-self.pn[n][1] if pol == 0 else self.pn[n][0])[r:r + 128, j][k].astype(np.float32), q[j], 8)
                else:
                    x, v = x.copy(), np.rint(x[:, i1] * 255).astype(int)
                    x[:, i1] = {"word_line_open": 0 * v, "dac_7_1": v | 128, "dac_7_0": v & 127}[f] / 255
                    c[:, tile] = adc(x[:, k] @ G[k][:, tile], q[tile], 8)
            y = y + c * q
        return (y * (self.gain[n] * self.R.a[n] * self.net.big[n] / (1 - GMIN))).astype(np.float32), h, w

    def run(self, x, n=None, fault=None, kept=None, order=None):
        """Class scores with a fault in layer n, and the outputs of all layers; layers before n are taken from kept."""
        out = {}

        def f(m, inp):
            out[m] = kept[m] if kept and self.at[m] < self.at[n] else self.layer(m, inp, fault if m == n else None, order)
            return out[m]
        return self.net.run(x, f), out


def lead(s, y):
    """Score of the right class minus the best of the others."""
    k, rest = np.arange(len(s)), s.astype(float)
    rest[k, y] = -np.inf
    return s[k, y] - rest.max(axis=1)


def rms(x, axis=None):
    return np.sqrt((np.asarray(x, float) ** 2).mean(axis=axis))


def part_b(P, p17, net, images, Z, bu, su):
    """The network again. The experiment sums in another order, so that a sum at the edge between two codes can fall to the other side; what
    such steps do to the scores is measured by two orders of summation in this network. The lead is the score of the right class minus the
    best of the others, its change by a fault that with the fault minus that without."""
    e, F, e17, seed = P["e14_7"], P["column"] + P["row"], p17["e17"], p17["e17"]["seed_base"]
    R, seen, first, nb, by, free = c17.Ranges(net, images["calibration"], e17["n_store"]), set(), e["first_chip"], e["batch"], {f: [] for f in F}, []
    pairs = []
    for c in dict.fromkeys((first, first + e["row_chips"] - 1, first + e["chips"] - 1)):
        chip = Chip(net, R, (seed, 9, 1, c), e["t"], 1 + 2 * e17["t"].index(e["t"]))
        for kind, name in (("use", "in use"), ("further", "further")):
            z, cases = Z[kind, c], Z[kind, c][0]["cases"]
            order = np.argsort([-int((q["pred"] != q["ref"]).sum()) for q in z], kind="stable")
            some, more = order[:math.ceil(IMAGES / nb)], order[:math.ceil(PLAIN / nb)]          # batches with most changed classes
            get = lambda k, i: np.concatenate([z[j][k] for j in i], axis=-1)  # noqa: E731,B023
            pick = lambda i: net.x(np.concatenate([images[kind][j * nb:(j + 1) * nb] for j in i]))  # noqa: E731,B023
            x, y, ref, pred = pick(some), get("label", some), get("ref", some), get("pred", some)
            (s0, k0), (s1, k1) = chip.run(x), chip.run(x, order=1)
            L, plain = [lead(s0, y), lead(s1, y), get("ref_lead", some).astype(float)], [s0, s1]
            for j in range(len(some), len(more), len(some)):
                q = pick(more[j:j + len(some)])
                plain = [np.concatenate([v, chip.run(q, order=o)[0]]) for v, o in zip(plain, (None, 1))]
            own, rec = rms(lead(plain[0], get("label", more)) - lead(plain[1], get("label", more))), rms(lead(plain[0], get("label", more)) - get("ref_lead", more))
            free.append((c, name, len(plain[0]), rec, own))
            pairs.append((lead(plain[0], get("label", more)), get("ref_lead", more).astype(float)))
            # the cases that move the lead most, per class and stage or, on further images, of all
            moved, cell, rows = get("pred_lead", some).astype(float) - L[2], {}, []
            for i in np.argsort(-rms(moved, axis=1), kind="stable"):
                t, f = int(cases[i, 0]), F[cases[i, 1]]
                key = (f, su[t]) if kind == "use" else 0
                cell[key] = cell.get(key, 0) + 1
                if cell[key] > (PER_CELL if kind == "use" else PER_CHIP):
                    continue
                seen.add((f, su[t]))
                ln, r0, c0, cb = bu[t]
                p = c17.site(seed, t, c, len(net.V[ln][r0:r0 + 128]), cb // M)
                fault = (f, r0, c0, cb, p["i1"], p["g"] * M + p["j1"], p["pol"])
                a, o = chip.run(x, ln, fault, k0)[0], chip.run(x, ln, fault, k1, 1)[0]
                rows.append((t, f, pred[i], a, o, lead(a, y) - L[0], lead(o, y) - L[1], moved[i]))
            shift = [d.max(axis=1) - d.min(axis=1) for d in (plain[0] - plain[1], *[r[3] - r[4] for r in rows])]
            width, n, bad = 2 * max(d.max() for d in shift), [0, 0, 0, 0], 0       # at an edge: two scores within twice the largest shift between them
            for old, s in ((get("ref", more), plain[0]), *[(r[2], r[3]) for r in rows]):
                k, mine = np.arange(len(s)), s.argmax(axis=1)
                best = np.sort(s, axis=1)
                n = [n[0] + len(s), n[1] + int((mine != old).sum()), n[2] + int(((mine != old) & (s[k, mine] - s[k, old] > width)).sum()), n[3] + int((best[:, -1] - best[:, -2] <= width).sum())]
            line(f"B chip {c}, images {name}: classes without a fault and with one, {len(rows)} cases", n[0], n[2], f"[{n[1] - n[2]} differ among {n[3]} at an edge, two scores within {width:.2f}]")
            level = {s: rms([rms(r[5] - r[6]) for r in rows if su[r[0]] == s]) for s in {su[r[0]] for r in rows}}
            for t, f, _, _, _, d0, d1, d in rows:
                by[f].append((c, kind, d0, d1, d))
                if rms(d - d0) > CASE_TOL * max(level[su[t]], 0.01):
                    bad += 1
                    print(f"    tile {t} ({bu[t][0]}), {f}: change of the lead {rms(d):.3f}, here {rms(d0):.3f}, scatter {rms(d - d0):.3f}")
            line(f"B chip {c}, images {name}: change of the lead by a fault, case by case", len(rows), bad)
    # the two orders share the rounding of the inputs and of the normalization, two programs do not: about 1.4 times the scatter is expected
    both = math.sqrt(sum(n * o ** 2 for *_, n, _, o in free) / sum(n for *_, n, _, _ in free))
    for c, name, n, rec, own in free:
        line(f"B chip {c}, images {name}: lead without a fault", n, int(rec > PLAIN_TOL * both), f"[scatter {rec:.3f}, between two orders {own:.3f}, over all {both:.3f}]")
    mine, old = [np.concatenate(v) for v in zip(*pairs)]
    slope, err = ((old - mine) * mine).sum() / (mine ** 2).sum(), rms(old - mine) / math.sqrt((mine ** 2).sum())
    line("B lead without a fault: record over that here, minus 1", len(mine), int(abs(slope) > 4 * err), f"[{slope:+.5f}, standard error {err:.5f}]")
    for f, v in by.items():
        # recorded change along the change here, over the same between the two orders. Tolerance: four standard errors, errors of one image
        # taken together, and rounding that both orders share, which lowers the ratio, taken as large as that in which they differ
        both = sum(float((d0 * d1).sum()) for _, _, d0, d1, _ in v)
        size = sum(float(((d0 + d1) / 2 * d).sum()) for _, _, d0, d1, d in v) / both
        part = {}
        for c, kind, d0, d1, _ in v:
            part[c, kind] = part.get((c, kind), 0) + (d0 + d1) / 2 * (d0 - d1)
        tol = 0.01 + (4 * math.sqrt(sum(float((x ** 2).sum()) for x in part.values())) + sum(float(((d0 - d1) ** 2).sum()) / 2 for _, _, d0, d1, _ in v)) / abs(both)
        r = np.corrcoef(np.concatenate([(x[2] + x[3]) / 2 for x in v]), np.concatenate([x[4] for x in v]))[0, 1]
        line(f"B {f}: size of the change of the lead over that here", sum(x[2].size for x in v), int(abs(size - 1) > tol), f"[{size:.3f}, 1 within {tol:.3f}; correlation {r:.3f}{'; too small a change to tell' if tol >= 1 else ''}]")
    want = {(f, s) for f in F for s in su[Z["use", first][0]["cases"][:, 0]]}
    line("B every class of fault in every stage", len(want), len(want - seen))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e14_7"]
    D = {k: REPO / "results" / k / v for k, v in P["runs"].items()}
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    p17, p2, p3 = [json.loads((D[k] / "config.json").read_text(encoding="utf-8"))["plan"] for k in ("E17", "E17.2", "E17.3")]
    J = json.loads((D["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bd, bu, e17, n, B, seed = J["blocks"]["dev"], J["blocks"]["use"], p17["e17"], P["images_in_use"], e["n_boot"], e["seed_base"]
    F, chips = P["column"] + P["row"], range(e["first_chip"], e["first_chip"] + e["chips"])
    net, layer, su, sd = c17.Net(), [x[0] for x in bu], np.array([x[0].split(".")[0] for x in bu]), [x[0].split(".")[0] for x in bd]
    order, a = ss(20261236, 1).permutation(len(net.y)), e17["first_image"] + e17["n_store"]
    images = {"calibration": order[:500], "use": order[a:a + n], "further": order[a + e17["n_use"]:a + e17["n_use"] + e["n_further"]]}
    Z = {(k, c): [dict(np.load(run / "partial" / f"{k}_{c}_{i}.npz")) for i in range(math.ceil(len(images[k]) / e["batch"]))] for k in ("use", "further") for c in chips}
    line("B labels in partial/ are those of the images", sum(len(z["label"]) for v in Z.values() for z in v), sum(int((np.concatenate([z["label"] for z in v]) != net.y[images[k]]).sum()) for (k, _), v in Z.items()))
    twice = [(layer[z["cases"][z["whole"][0], 0]], z["whole"][1]) for v in Z.values() for z in v if len(z["cases"])]
    line("B whole pass with one fault of every batch: the same classes", len(twice), sum(x != 1 for _, x in twice), f"[{len({x for x, _ in twice})} layers]")
    part_b(P, p17, net, images, Z, bu, su)
    # C: images right without the fault minus right with it, case x image
    right = {k: [np.concatenate([(z["ref"] == z["label"]).astype(int) for z in v]), np.concatenate([(z["pred"] == z["label"]).astype(int) for z in v], axis=1)] for k, v in Z.items()}
    keys = {k: [(int(b), k[1], F[f]) for b, f in v[0]["cases"]] for k, v in Z.items()}
    line("C the same cases in every batch", sum(map(len, Z.values())), sum(not np.array_equal(z["cases"], v[0]["cases"]) for v in Z.values() for z in v))
    diff = {w: {k: right[w, c][0] - x for c in chips for k, x in zip(keys[w, c], right[w, c][1])} for w in ("use", "further")}
    C = table(run / "cases.csv")
    K = [(int(x["tile"]), int(x["chip"]), x["fault"]) for x in C]
    tiles = sorted({k[0] for k in K})
    want = {(b, c, f) for b in tiles for c in chips for f in (F if c < chips[0] + e["row_chips"] else P["column"])}
    line("C cases.csv: every case once, as in partial/", len(want), len(set(K) ^ want) + len(set(K) ^ set(diff["use"])) + len(K) - len(set(K)) + (0 if P["smoke"] else abs(len(tiles) - len(bu))))
    X = np.array([diff["use"][k] for k in K])
    lost = X.sum(axis=1)
    again = {k: int(v.sum()) for k, v in diff["further"].items()}
    line("C cases run on further images are those that lose the first share", len(again), len(set(again) ^ {k for k, x in zip(K, lost) if x >= e["first_look"] * n - 1e-9}))
    harm, *more = [np.array([again.get(k, 0) > round(h * e["n_further"]) for k in K]) for h in (e["harm"], *e["harm_other"])]        # thresholds in whole images
    site, col = [c17.site(e17["seed_base"], b, c, len(net.V[layer[b]][bu[b][1]:bu[b][1] + 128]), bu[b][3] // M) for b, c, _ in K], np.array([k[2] in P["column"] for k in K])
    mine = [[bu[b][2] + p["g"] * M + p["j1"] if q else math.nan, math.nan if q else bu[b][1] + p["i1"], p["pol"] if f == "data_line_open" else math.nan] for (b, _, f), p, q in zip(K, site, col)]
    close("C cases.csv: site of every fault", mine, [[num(x[c]) for c in ("column", "row", "polarity")] for x in C], 0)
    line("C cases.csv: layers", len(K), sum(x["layer"] != layer[k[0]] for k, x in zip(K, C)))
    close("C cases.csv: losses and harmful faults", np.stack([lost, (X > 0).sum(axis=1), [again.get(k, math.nan) for k in K], harm], axis=1),
          [[num(x[c]) for c in ("lost_in_use", "class_changed_right_to_wrong", "lost_further", "harmful")] for x in C], 0)
    # reports: share of the windows of 100 inferences and of the runs of ten windows, per case or tile and replicate; the factors of
    # `matched` from the healthy windows or runs of all tiles
    stages = [s for s in c17.STAGES if s in su]
    Wd, Wu = draws(sd, B, seed, 11, 0), draws(list(su), B, seed, 11, 1)
    arm, names, i2, i3 = [x[0] for x in p17["arms"]].index("timed"), [x[0] for x in p17["rules"]], p2["e17_2"]["t"].index(e["t"]), p3["e17_3"]["t"].index(e["t"])
    cal = [np.load(D["E17"] / "records" / f"cal_{b}.npz")["cal"][arm] for b in range(len(bd))]
    A = [dict(np.load(D["E17.2"] / "records" / f"tile_{b}.npz")) for b in range(len(bu))]
    N = [np.load(D["E17.3"] / "records" / f"tile_{b}.npz")["faulty"][:, i3][..., [p3["faults"].index(f) for f in P["column"]], :] for b in range(len(bu))]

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
    own, S, healthy, alpha = lambda v, ids: np.concatenate([np.full(x.size, b) for x, b in zip(v, ids)]), {}, {}, dict(zip(P["spans"], (e["alpha_window"], e["alpha_run"])))
    level = lambda x, q: np.maximum(x[..., 0] / q[0], np.sqrt(x[..., 1] / q[1]))  # noqa: E731
    tw = np.array([J["tiles"][x] / layer.count(x) for x in layer])
    for rule, centre, width in P["rules"]:
        o = int(centre == "p1")
        for s in stages:
            ids, ib = [b for b in range(len(bd)) if sd[b] == s], np.nonzero(su == s)[0]
            v = [cal[b][names.index("p1_shrunk" if o else "none_shrunk")] for b in ids]
            L = np.stack([reach(np.concatenate([x[..., j].ravel() for x in v]), own([x[..., j] for x in v], ids), Wd, 1 - e17["alpha_pair"]) for j in (0, 1)], axis=1).astype(np.float32)
            k = {b: {"t0": np.ones(len(chips)), "law": A[b]["rho"][o, 1, i2], "median": np.median(np.sqrt(A[b]["ms"][o, i2]) / np.sqrt(A[b]["ms"][o, 0]), axis=1)}[width] for b in ib}
            x = {b: [np.moveaxis(over(v, k[b][:, None, None]), 1, 2) for v in (A[b]["healthy"][o, i2][..., :2], N[b][o])] for b in ib}      # chip x group or fault x window x sum
            for sp in P["spans"]:
                v = [runs(level(x[b][0], L[0]), sp) for b in ib]
                factor = reach(np.concatenate([y.ravel() for y in v]), own(v, ib), Wu, 1 - alpha[sp]).astype(np.float32)
                for b in ib:
                    for lim, sound, faulty in (("t0", *[runs((y[..., None, 0] > L[:, 0]) | (y[..., None, 1] > L[:, 1]), sp) for y in x[b]]),
                                               ("matched", *[runs(level(y, L[0]), sp)[..., None] > factor for y in x[b]])):
                        healthy[rule, lim, sp, b], S[rule, lim, sp, b] = sound.mean(axis=(0, 1, 2)), faulty.mean(axis=2)
    for rule, run_, col_, want in (("constant", "E17.2", "nine_tiles", {"chips": "new", "rule": "zero_t0", "limits": "matched"}), ("law", "E17.3", "nine_tiles", {"fault_present": "after", "rule": "probe_law", "limits": "matched"}),
                                   ("median", "E17.7", "matched_tiles", {"fault_present": "after", "width": "median"})):
        x = [float(r[col_]) for r in table(REPO / next(k for k in cfg["input_sha256"] if k.startswith(f"results/{run_}/") and k.endswith("nine.csv"))) if float(r["t_rel"]) == e["t"] and all(r.get(k, v) == v for k, v in want.items())]
        close(f"C mean over the nine faults, {rule}, matched: that of {run_}", [np.average([S[rule, "matched", 1, b][..., 0].mean() for b in range(len(bu))], weights=tw)], x, 2e-4)
    nan, at = np.full(B + 1, math.nan), {f: i for i, f in enumerate(P["column"])}
    S = {(r[0], lim, sp): np.array([S[r[0], lim, sp, b][c - chips[0], at[f]] if f in at else nan for b, c, f in K]) for r in P["rules"] for lim in P["limits"] for sp in P["spans"]}
    close("C cases.csv: reports of the three rules with the limits of t0", np.stack([S[r[0], "t0", sp][:, 0] for r in P["rules"] for sp in P["spans"]], axis=1), [[num(x[f"{r[0]}_{100 * sp}"]) for r in P["rules"] for sp in P["spans"]] for x in C], 1e-6)
    # D
    Wi = np.concatenate([np.ones((1, n)), ss(seed, 12).multinomial(n, np.full(n, 1 / n), size=B)])
    loss, bt, stage, fault = 100 * X @ Wi.T / n, np.array([k[0] for k in K]), su[[k[0] for k in K]], np.array([k[2] for k in K])
    W = {"cases": Wu[:, bt].T.astype(float), "network": (Wu * tw)[:, bt].T}

    def mean(v, w, sel):
        with np.errstate(invalid="ignore", divide="ignore"):
            return (np.broadcast_to(v, w.shape)[sel] * w[sel]).sum(axis=0) / w[sel].sum(axis=0)
    ends = lambda v: [v[0], *np.quantile(v[1:], [(1 - e["level"]) / 2, (1 + e["level"]) / 2])]  # noqa: E731
    cols = lambda x, *c: [num(x[k + y]) for k in c for y in ("", "_lo", "_hi")]  # noqa: E731
    top = np.array([100 * again.get(k, 0) / e["n_further"] for k in K])                      # loss on the further images, 0 where they were not run
    H = harm[:, None].astype(float)
    G = {"loss": np.maximum(loss, 0), "harmful": H, "other": 1 - H, "equal": 1 + 0 * H} | {f"harmful_{100 * h:g}": m[:, None].astype(float) for h, m in zip(e["harm_other"], more)}

    def covered(rule, lim, sp, scale, weight):
        """Mean share of the cases reported under a weight, per replicate."""
        v, w = S[rule, lim, sp], W[scale]
        if weight == "healthy":
            t = tiles if scale == "cases" else range(len(bu))                                   # a smoke run gives `network` over all tiles, too
            return mean(np.array([healthy[rule, lim, sp, b] for b in t]), Wu[:, t].T * (1.0 if scale == "cases" else tw[:, None]), slice(None))
        if weight != "other_same_classes":
            return mean(v, w * G[weight], col)
        part = np.stack([(w * H)[fault == f].sum(axis=0) for f in P["column"]])
        each = np.stack([mean(v, w * (1 - H), fault == f) for f in P["column"]])
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(part > 0, part * each, 0).sum(axis=0) / part.sum(axis=0)

    def rows(name, keys_, *full):
        """Rows of a table, after a look at their number and keys."""
        R_ = table(run / f"{name}.csv")
        have = [tuple(x[k] for k in keys_) for x in R_]
        want_ = {tuple(map(str, k)) for k in full}
        line(f"{'E' if name == 'primary' else 'D'} {name}.csv: every row once", len(R_), len(set(have) ^ want_) + len(have) - len(set(have)))
        return R_
    R_ = rows("accuracy", ["chip"], *[(c,) for c in chips])
    old = {c: np.load(D["E17.2"] / "partial" / f"chip_{c}.npz")[f"pred_{i2}"][:n] for c in chips}
    ref = {c: np.concatenate([z["ref"] for z in Z["use", c]]) for c in chips}
    close("D accuracy.csv", [[right["use", c][0].mean(), right["further", c][0].mean(), (ref[c] != old[c]).sum(), (old[c] == net.y[images["use"]]).mean()] for c in chips],
          [[float(x[k]) for k in ("accuracy_use", "accuracy_further", "other_class_than_E17.2", "accuracy_E17.2")] for x in sorted(R_, key=lambda x: int(x["chip"]))], 1e-9)
    few = sum(int((ref[c] != old[c]).sum()) for c in chips)
    line("D classes without a fault: those of E17.2 in all but a few images", n * len(chips), few if few > max(0.01 * n * len(chips), 4) else 0, f"[{few} other]")
    mine = []
    for x in (R_ := rows("faults", ["fault", "scale"], *[(f, s) for f in F for s in W])):
        w, q = W[x["scale"]], fault == x["fault"]
        mine.append([q.sum(), harm[q].sum(), top[q].max(), *ends(mean(loss, w, q)), *ends(mean(H, w, q)), *ends(mean(S["law", "t0", 1], w, q)), *ends(mean(S["law", "t0", 10], w, q))])
    close("D faults.csv with its intervals", mine, [[num(x[k]) for k in ("cases", "harmful", "largest_loss")] + cols(x, "loss", "harmful_share", "law_100", "law_1000") for x in R_], 1e-5)
    mine = []
    for x in (R_ := rows("stages", ["faults", "stage", "scale"], *[(f, s, c) for f in ("column", "row") for s in [*stages, "all"] for c in W])):
        q = (col == (x["faults"] == "column")) & ((stage == x["stage"]) | (x["stage"] == "all"))
        mine.append([q.sum(), harm[q].sum(), *ends(mean(loss, W[x["scale"]], q)), *ends(mean(H, W[x["scale"]], q))])
    close("D stages.csv with its intervals", mine, [[num(x[k]) for k in ("cases", "harmful")] + cols(x, "loss", "harmful_share") for x in R_], 1e-5)
    mine, every = [], ["healthy", "other_same_classes", *G]
    for x in (R_ := rows("coverage", ["rule", "limits", "inferences", "scale", "weight"], *[(r[0], lim, 100 * sp, c, g) for r in P["rules"] for lim in P["limits"] for sp in P["spans"] for c in W for g in every])):
        v = covered(x["rule"], x["limits"], int(x["inferences"]) // 100, x["scale"], x["weight"])
        mine.append([*ends(v), np.isnan(v[1:]).sum()])
    close("D coverage.csv with its intervals", mine, [[num(x[k]) for k in ("value", "lo", "hi", "undefined")] for x in R_], 2e-4)
    mine = []
    for x in (R_ := rows("rest", ["rule", "limits", "scale"], *[(r[0], lim, c) for r in P["rules"] for lim in P["limits"] for c in W])):
        s, w = S[x["rule"], x["limits"], 10], W[x["scale"]]
        q = col & (s[:, 0] < 0.5)                                    # the hidden faults are kept in the replicates, as the harmful ones
        mine.append([*ends(mean(loss, w, col)), *ends(mean(loss * (1 - s), w, col)), *ends(mean(loss, w, q)), q.sum(), harm[q].sum(), top[q].max()])
    close("D rest.csv with its intervals", mine, [cols(x, "loss", "loss_not_reported", "loss_of_hidden") + [num(x[k]) for k in ("hidden", "harmful_hidden", "largest_hidden")] for x in R_], 2e-4)
    # E
    V = lambda r, lim, sp, g: covered(r, lim, sp, "cases", g)  # noqa: E731
    est = {"P1": V("law", "matched", 1, "harmful") - V("constant", "matched", 1, "harmful"), "P2": V("median", "matched", 1, "harmful") - V("law", "matched", 1, "harmful"),
           "P3": V("law", "matched", 10, "harmful") - V("constant", "matched", 10, "harmful"), "P4": V("law", "t0", 1, "harmful") - V("law", "t0", 1, "other")}
    p_ = {k: max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for k, v in est.items()}
    holm, h = {}, 0.0
    for i, k in enumerate(sorted(p_, key=lambda k: p_[k])):
        h = max(h, min(1.0, p_[k] * (len(p_) - i)))
        holm[k] = h
    R_ = rows("primary", ["id"], *[(k,) for k in est])
    close("E primary.csv: estimates and intervals", [ends(est[x["id"]]) for x in R_], [[num(x[c]) for c in ("estimate", "lo", "hi")] for x in R_], 2e-4)
    close("E primary.csv: p values", [[p_[x["id"]], holm[x["id"]]] for x in R_], [[num(x[c]) for c in ("p_at_most", "p_holm")] for x in R_], 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return int(bool(c17.BAD))


if __name__ == "__main__":
    sys.exit(main())
