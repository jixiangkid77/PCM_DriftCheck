#!/usr/bin/env python3
"""Independent check of an E14.12 run, written from experiments/E14.12/E14_12_protocol.md and the plan; the experiment code is not used. Replicates, limits and
intervals are those of the checks of E17, E17.11 and E17.12.

  A  plan against the protocol, hashed inputs, names and shapes of the records, the columns, rows and polarities of the faults from their generators, weights
  B  the first chip of each network rebuilt from the seeds at both ages: the first layer, every tile of both classifiers and one tile of the patch embedding with a
     fault: mean squares, healthy windows, windows with the nine faults and the two checksum faults at every site, variance of the law, levels of the comparison of
     the test inferences without and with every fault; in the first layer the windows with the faults of a row and the reads of every row with every fault;
     development arrays of the classifiers and arrays for the limits of the row reads. The classifiers take their inputs from partial/, as the run stored them
  C  the classes of every case of both classifiers on every image, from the stored inputs (only the last product); a column and a row of the first layer and a
     column of the patch embedding through a network of its own on the first batch of the images in use, by the size of the change of the lead in two orders of
     summation (check of E14.11); the input codes of the classifier of the ResNet-18 against those stored
  D  cases.csv, cost.csv, coverage.csv, healthy.csv, check.csv, rows.csv and primary.csv from the records and the classes in partial/, with intervals, p values and Holm

Not rebuilt: the development arrays of the patch embedding, the stored inputs of the classifier of the transformer (they are used as stored), the other chips.
A window within rounding of its limit can fall to either side: every share is also computed with all limits raised and lowered by a few roundings to 32 bits, and a
value between the two is accepted and counted.

    python experiments/E14.12/independent/e1412_check.py results/E14.12/<runstamp>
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
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.2", "E17.11", "E17.12", "E17.15", "E14.7", "E14.8", "E14.11", "E18", "E18.1", "E18.4")]
import e17_check as c17  # noqa: E402
import e18_check as c18  # noqa: E402
import e1715_check as c1715  # noqa: E402
from e17_check import GMIN, adc, draws, drift_exponent, read_state, s_prog, set_bit, ss  # noqa: E402
from e147_check import Chip as Chip147, lead, rms  # noqa: E402
from e172_check import Law  # noqa: E402
from e1411_check import sizes  # noqa: E402
from e1712_check import Law as Law1712, own, windows  # noqa: E402
import e181_check as c181  # noqa: E402
from e184_check import SignedLaw  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from e1711_check import Log, between, compare, hashes, plan_of, rows_once, table  # noqa: E402
from e1712_check import NEAR, ends, top  # noqa: E402

# ---- the protocol ----
RUNS = ["20261224_2358", "20261230_0054", "20261230_0129", "20261226_1658", "20261227_0020", "20261228_0551"]            # E17, E17.15, E17.16, E14.7, E14.8, E18.1
FULL = {"chips": 8, "sites": [4, 0, 1, 0], "every": [1, 1, 3, 1], "row_sites": 2, "dev_draws": [0, 32, 2, 8], "read_draws": 1000, "n_first": 500, "n_further": 2000, "first_look": 0.004, "n_dev": 500, "n_boot": 1000}
ALWAYS = {"seed_base": 20261590, "first_chip": [8, 0], "t": [1.0, 1e4], "t_loss": 1e4, "alpha_reads": 0.01, "alpha_check": 0.001, "batch": 50, "claim": 0.9, "level_kept": 0.01, "level": 0.95}
MATRICES = [["resnet", "conv1", "median"], ["resnet", "linear", "law"], ["vit", "patch_embed.proj", "law"], ["vit", "head", "law"]]
SHAPE, LAST = [(27, 64), (512, 10), (768, 192), (192, 100)], (1, 3)
RULES, SHARES, SPANS = [["constant", "zero", "t0"], ["law", "probe", "law"], ["median", "probe", "median"]], {"full": 0.005, "quarter": 0.00125}, [1, 10]
COLUMN = ["data_line_open"] + [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)]
CHECKSUM, ROW = ["checksum_device_stuck", "checksum_line_open"], ["word_line_open", "dac_7_0", "dac_7_1", "dac_6_0", "dac_6_1"]
NUMBERS, HARM, HARMFUL = [256, 32], [0.005, 0.01, 0.02], 0.01
ABOVE = ["above 0.5 point", "above 1 point", "above 2 points"]
NETS, M, ROWS, T = ("resnet", "vit"), 16, 128, ALWAYS["t"]
CENTRE = ("probe", "zero")                                                   # first axis of the windows and mean squares of a record
EXACT, SINGLE = 1e-9, 1e-6        # 64 bits; a share of windows, which the run keeps in 32 bits
IN_EDGE = 3e-5                    # an input code of up to 127 after sums in 32 bits: a few times 127 * 6e-8
EDGE = 1e-5                       # a sum is at the edge between two codes if it is less than this from it, in steps (sums in 32 bits, check of E18)
ROUND, LAW_TOL, TWICE = 1e-5, 2e-4, 2.0      # records and devices of a chip in 32 bits; two integrations of the law (check of E14.8); a pass against two orders of summation (check of E18)
CORR, STORED, TEST, LAW_DRAWS, S1716 = 0.65, 768, 256, 16, 20261460
ELEVEN, NUM = COLUMN + CHECKSUM, [c1715.NUMBERS.index(n) for n in NUMBERS]
E17, E1715, E18 = REPO / "results" / "E17" / RUNS[0], REPO / "results" / "E17.15" / RUNS[1], REPO / "results" / "E18" / "20261228_0318"


def tiles_of(i):
    """First row, first column, rows and columns of the tiles of a matrix, row by row."""
    r, c = SHAPE[i]
    return [(a, b, min(ROWS, r - a), min(ROWS, c - b)) for a in range(0, r, ROWS) for b in range(0, c, ROWS)]


def groups_of(i):
    """Tile of every group of a matrix."""
    return np.repeat(np.arange(len(tiles_of(i))), [math.ceil(t[3] / M) for t in tiles_of(i)])


def sites_of(e, i, c):
    """Columns with a fault on a chip: tile, first row, column in the matrix, group, row of the checksum device, polarity, weight."""
    out, first = [], np.cumsum([0] + [math.ceil(t[3] / M) for t in tiles_of(i)])
    for b, (r0, c0, nr, nc) in enumerate(tiles_of(i)):
        if (b + c) % e["every"][i]:
            continue
        rng, n = ss(e["seed_base"], 3, i, b, c), e["sites"][i] or nc
        cols = rng.choice(nc, size=n, replace=False) if e["sites"][i] else np.arange(nc)
        row, pol = rng.integers(nr, size=n), rng.integers(2, size=n)
        out += [(b, r0, c0 + int(j), int(first[b] + j // M), int(r), int(p), nc / n * e["every"][i]) for j, r, p in zip(cols, row, pol)]
    return out


def reported(x, L, near, span):
    """x: cases x windows x 2 over the width in use; L: replicate x 2. Share of the windows, or of the runs of span windows, of every case with a sum above its limit:
    case x replicate."""
    x = x if span == 1 else x.reshape(len(x), -1, span, 2).max(axis=2)
    u, back = np.unique(np.asarray(L, float), axis=0, return_inverse=True)
    u, a, b = u * (1 + near), x[..., 0], x[..., 1]
    sure = (a > u[:, 0].max()) | (b > u[:, 1].max())
    some = ~sure & ((a > u[:, 0].min()) | (b > u[:, 1].min()))
    n = np.repeat(sure.sum(axis=1)[:, None].astype(float), len(u), axis=1)
    for s in range(0, len(x), 256):                                          # the windows between the lowest and the highest limit, a part of the cases at a time
        i, j = np.nonzero(some[s:s + 256])
        if len(i):
            hit = (a[s + i, j][:, None] > u[:, 0]) | (b[s + i, j][:, None] > u[:, 1])
            k, first = np.unique(i, return_index=True)
            n[s + k] += np.add.reduceat(hit, first, axis=0)
    return (n / a.shape[1])[:, back.ravel()]


def over(x, w):
    return np.stack([x[..., 0] / w, x[..., 1] / w ** 2], axis=-1)


def mean(num, den):
    """Weighted share per replicate; none where the replicate has no case."""
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=np.broadcast_to(den, np.shape(num)) > 0)


def whole(v):
    return v[:, np.isfinite(v).all(axis=0)]


def holm(p):
    out, h = np.empty(len(p)), 0.0
    for j, k in enumerate(np.argsort(p, kind="stable")):
        h = max(h, min(1.0, p[k] * (len(p) - j)))
        out[k] = h
    return out


def chance(n, h):
    """Probability that a fault that changes n images, each either way alike, loses more than h of them."""
    k = math.floor((n + h) / 2)
    return sum(math.comb(n, j) for j in range(k + 1, n + 1)) / 2 ** n


def intervals(log, what, R, val, cols, level, undefined=None):
    """Rows of a table with their intervals. val: one per row, (raised, as it is, lowered) x replicate; a replicate without a case is left out, and with more than 5 % of
    them no interval is given."""
    most = [np.isfinite(v).all(axis=0)[1:].mean() >= 0.95 for v in val]
    A = [(x, whole(v)) for x, v, k in zip(R, val, most) if k]
    between(log, f"{what} with its intervals", np.moveaxis(np.array([ends(v, level) for _, v in A]), 1, 0), [[float(x[c]) for c in cols] for x, _ in A], SINGLE)
    A = [(x, v[1, 0]) for x, v, k in zip(R, val, most) if not k]
    if A:
        log.item(f"{what}: rows without an interval", len(A), sum(x[cols[1]] != "" or x[cols[2]] != "" or not (abs(float(x[cols[0]]) - v) <= SINGLE or (math.isnan(v) and math.isnan(float(x[cols[0]])))) for x, v in A))
    if undefined:
        log.item(f"{what}: replicates without a case", len(R), sum(int(x[undefined]) != int((~np.isfinite(v).all(axis=0)).sum()) for x, v in zip(R, val)))


class Matrix:
    """Records of a matrix on its chips: windows over the width of t0, mean squares, law, levels of the test inferences; the cases and what they cost."""

    def __init__(self, run, e, i, smoke):
        self.i, (self.net, self.name, self.best) = i, MATRICES[i]
        n = NETS.index(self.net)
        self.chips = list(range(e["first_chip"][n], e["first_chip"][n] + e["chips"]))
        self.Z = [np.load(run / "records" / f"tile_{i}_{c}.npz") for c in self.chips]
        self.tile, self.sites = groups_of(i), [sites_of(e, i, c) for c in self.chips]
        self.dev = sorted(int(p.stem.split("_")[2]) for p in (run / "records").glob(f"dev_{i}_*.npz"))
        self.D = [np.load(run / "records" / f"dev_{i}_{c}.npz") for c in self.dev]
        self.lost(run, e)

    def width(self, j, k, width):
        """Width in use over that of t0 of every group of the j-th chip at the k-th age."""
        z = self.Z[j]
        if width == "t0":
            return np.ones(len(self.tile))
        if width == "law":
            return np.sqrt(z[f"law_{k}"] / z["law_0"])[self.tile]
        g = np.sqrt(z[f"ms_{k}"][0] / z["ms_0"][0])
        return np.array([np.median(g[self.tile == b]) for b in range(self.tile.max() + 1)])[self.tile]

    def lost(self, run, e):
        """Per chip and case (site x nine): images lost in use, further images, lost and changed there (right with the fault and wrong without, or the reverse); the
        same of the faults of a row. Age: that of the losses of the
        first matrices; a classifier has both ages."""
        self.cost, self.rows, nf, nu = {}, {}, e["n_further"], e["n_first"]
        for j, c in enumerate(self.chips):
            n = len(self.sites[j]) * len(COLUMN)
            if self.i in LAST:
                for k in range(len(T)):
                    z = np.load(run / "partial" / f"free_{self.net}_1_{c}_{k}.npz")
                    first = sum(len(sites_of(e, a, c)) for a in LAST if a < self.i and MATRICES[a][0] == self.net) * len(COLUMN)
                    right, pred = z["ref"] == z["label"], z["pred"][first:first + n]
                    good = pred == z["label"]
                    self.cost[j, k] = np.stack([right[:nu].sum() - good[:, :nu].sum(axis=1), np.full(n, nf), right[nu:].sum() - good[:, nu:].sum(axis=1), (good[:, nu:] != right[nu:]).sum(axis=1)], axis=1).astype(float)
            else:
                out = np.full((n + (len(ROW) * e["row_sites"] if self.i == 0 else 0), 4), np.nan)
                out[:, :2] = 0
                for kind, a in (("use", 0), ("further", 2)):
                    for p in sorted((run / "partial").glob(f"loss_{self.net}_{kind}_{c}_*.npz")):
                        z = np.load(p)
                        d = (z["ref"] == z["label"]).sum() - (z["pred"] == z["label"]).sum(axis=1)
                        if kind == "use":
                            out[z["cases"], 0] += d
                        else:
                            out[z["cases"], 1] += len(z["ref"])
                            out[z["cases"], 2], out[z["cases"], 3] = np.nan_to_num(out[z["cases"], 2]) + d, np.nan_to_num(out[z["cases"], 3]) + ((z["pred"] == z["label"]) != (z["ref"] == z["label"])).sum(axis=1)
                self.cost[j, T.index(e["t_loss"])], self.rows[j] = out[:n], out[n:]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log = Path(sys.argv[1]).resolve(), Log()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke = P["e14_12"], P["smoke"]
    B, seed, level, nf = e["n_boot"], e["seed_base"], e["level"], e["n_further"]
    # A
    want = ALWAYS | ({} if smoke else FULL)
    log.item("A plan: seeds, chips, ages, sites, arrays, images, replicates, matrices, rules, shares, spans, faults, numbers, runs", len(want) + 11, sum(e[k] != v for k, v in want.items()) + (P["matrices"] != MATRICES) + (P["rules"] != RULES)
             + (P["shares"] != SHARES) + (P["spans"] != SPANS) + (P["column"] != COLUMN) + (P["checksum"] != CHECKSUM) + (P["row"] != ROW) + (P["numbers"] != NUMBERS) + (P["harm"] != HARM) + (P["corr"] != 0.65) + (P["runs"] != RUNS))
    hashes(log, cfg, smoke)
    X = [Matrix(run, e, i, smoke) for i in range(len(MATRICES))]
    F, bad = len(COLUMN) + len(CHECKSUM), 0
    for x in X:
        G = len(x.tile)
        for j, z in enumerate(x.Z):
            n = len(x.sites[j])
            shape = {"healthy": (2, G, 80, 2), "faulty": (2, n, F, 80, 2), "ms": (2, G), "law": (x.tile.max() + 1,), "level": (2, G), "level_f": (2, n, F)}
            shape |= {"row": (e["row_sites"],), "row_windows": (2, e["row_sites"], len(ROW), G, 80, 2), "reads": (1 + SHAPE[0][0] * len(ROW), 2)} if x.i == 0 else {}
            bad += int(set(z.files) != {f"{k}_{a}" for k in (*shape, "codes") for a in range(len(T))}) + sum(z[f"{k}_{a}"].shape != v or not np.isfinite(z[f"{k}_{a}"]).all() for k, v in shape.items() for a in range(len(T)) if f"{k}_{a}" in z.files)
        for z in x.D:
            bad += int(z["healthy"].shape != (2, e["dev_draws"][x.i], G, 40, 2) or z["level"].shape != (2, e["dev_draws"][x.i], G) or not np.isfinite(z["healthy"]).all())
        bad += int(len(x.dev) != (0 if x.i == 0 else 8 if not smoke else len(x.dev)))
    log.item("A records: names, shapes, finite values, development chips", sum(len(x.Z) + len(x.D) for x in X), int(bad))
    # the generators of the faults: cases.csv
    C = table(run / "cases.csv")
    mine = [(x.net, x.name, c, r0, col, f, pol, w) for x in X for c, s in zip(x.chips, x.sites) for b, r0, col, g, r, pol, w in s for f in COLUMN]
    log.item("A cases.csv: every case once, in order; column, polarity and weight from the generator of the tile", len(mine), sum(a != (y["network"], y["matrix"], int(y["chip"]), int(y["first_row"]), int(y["column"]), y["fault"], int(y["polarity"]), float(y["weight"]))
                                                                                                                         for a, y in zip(mine, C)) + abs(len(mine) - len(C)))
    if e["every"][2] in (1, 3):                                              # a short run takes fewer tiles of the patch embedding
        log.item("A weights of a chip add up to the columns of its matrix times its rows of tiles", sum(len(x.chips) for x in X), sum(abs(sum(s[-1] for s in sites) - SHAPE[x.i][1] * math.ceil(SHAPE[x.i][0] / ROWS)) > 1e-9 for x in X for sites in x.sites))
    rows = [ss(seed, 6, c).choice(SHAPE[0][0], size=e["row_sites"], replace=False) for c in X[0].chips]
    log.item("A rows of the first layer with a fault", len(rows) * len(T), sum(list(z[f"row_{k}"]) != list(r) for z, r in zip(X[0].Z, rows) for k in range(len(T))))
    seen = Near(log)
    resnet_parts(log, run, e, X, seen)
    vit_parts(log, run, e, X, seen)
    seen.report()
    # D: replicates of the chips, of the development chips, of the development tiles of the first stage
    J, p17 = json.loads((E17 / "partial" / "blocks.json").read_text(encoding="utf-8")), plan_of(E17)
    stage = [b[0].split(".")[0] for b in J["blocks"]["dev"]]
    first = [b for b, s in enumerate(stage) if s == "layer1"]
    W1 = draws(stage, B, seed, 11, 2)
    arm, rule = [a[0] for a in p17["arms"]].index("timed"), [a[0] for a in p17["rules"]]
    Wc = {n: draws(["chip"] * e["chips"], B, seed, 11, k, 1) for k, n in enumerate(NETS)}
    val = {k: {} for k in ("coverage", "healthy", "check", "cost", "rows")}
    case_rows, num = {}, [[256, 128, 64, 32, 16, 8].index(n) for n in NUMBERS]                      # numbers of test inferences in the records of E17.15
    both = {}
    for x in X:
        W, Wd = Wc[x.net].astype(float), draws(["chip"] * len(x.dev), B, seed, 11, NETS.index(x.net), 0) if x.i else None
        # limits and tolerance of the test inferences
        lim, tol = {}, None
        if x.i == 0:
            for o, name in enumerate(("p1_shrunk", "none_shrunk")):
                cal = [np.load(E17 / "records" / f"cal_{b}.npz")["cal"][arm, rule.index(name)][..., :2].reshape(-1, 2).astype(float) for b in first]
                own_ = np.repeat(first, [len(v) for v in cal])
                lim |= {(CENTRE[o], s): np.stack([top(np.concatenate([v[:, a] for v in cal]), own_, W1, q) for a in (0, 1)], axis=1) for s, q in SHARES.items()}
            lv = [np.load(E1715 / "records" / f"resnet_dev_{b}.npz")["level"][0][:, num] for b in first]                      # chip x number x group
            tol = [top(np.concatenate([v[:, m].ravel() for v in lv]), np.repeat(first, [v[:, m].size for v in lv]), W1, e["alpha_check"]) for m in range(len(NUMBERS))]
        else:
            for o in range(2):
                cal = [z["healthy"][o].reshape(-1, 2).astype(float) for z in x.D]
                own_ = np.repeat(np.arange(len(cal)), [len(v) for v in cal])
                lim |= {(CENTRE[o], s): np.stack([top(np.concatenate([v[:, a] for v in cal]), own_, Wd, q) for a in (0, 1)], axis=1) for s, q in SHARES.items()}
            tol = [top(np.concatenate([z["level"][m].ravel() for z in x.D]), np.repeat(np.arange(len(x.D)), [z["level"][m].size for z in x.D]), Wd, e["alpha_check"]) for m in range(len(NUMBERS))]
        wt = [np.repeat([s[-1] for s in sites], len(COLUMN)) for sites in x.sites]                                           # weight of every case of a chip
        ws = [np.array([s[-1] for s in sites]) for sites in x.sites]
        for k, t in enumerate(T):
            harm = {}
            if (0, k) in x.cost:
                harm = {name: [x.cost[j, k][:, 2] > h * nf for j in range(len(x.chips))] for name, h in zip(ABOVE, HARM)}
            sets = {"every fault": [np.ones(len(w), bool) for w in wt]} | harm
            for rule_, centre, width in RULES:
                o = CENTRE.index(centre)
                for s in SHARES:
                    for span in SPANS:
                        h, d = np.empty((3, len(x.chips), B + 1)), {}
                        for j, z in enumerate(x.Z):
                            u = x.width(j, k, width)
                            g = np.array([site[3] for site in x.sites[j]])
                            for a, near in enumerate(NEAR):
                                h[a, j] = reported(over(z[f"healthy_{k}"][o].astype(float), u[:, None]), lim[centre, s], near, span).mean(axis=0)
                                f = over(z[f"faulty_{k}"][o].astype(float), u[g][:, None, None])
                                d[a, j] = reported(f.reshape(-1, 80, 2), lim[centre, s], near, span).reshape(len(g), F, B + 1).astype(np.float32)                 # shares of 80 windows or 8 runs: exact in 32 bits
                        key = (x.net, x.name, t, rule_, s, 100 * span)
                        val["healthy"][key] = (h * W.T).sum(axis=1) / W.sum(axis=1)
                        for name, m in sets.items():
                            n_ = np.array([[(d[a, j][:, :len(COLUMN)].reshape(-1, B + 1) * (wt[j] * m[j])[:, None]).sum(axis=0) for j in range(len(x.chips))] for a in range(3)])        # limits x chip x replicate
                            w_ = np.array([(wt[j] * m[j]).sum() for j in range(len(x.chips))])
                            v0 = [np.concatenate([d[a, j][:, :len(COLUMN), 0].ravel()[m[j]] for j in range(len(x.chips))]) for a in range(3)]
                            c0 = np.concatenate([x.cost[j, k][:, 2][m[j]] * wt[j][m[j]] for j in range(len(x.chips))]) if (0, k) in x.cost else None
                            val["coverage"][(*key, name)] = [mean((n_ * W.T).sum(axis=1), W @ w_), int(sum(v.sum() for v in m)), [int((v == 1).sum()) for v in v0], [int((v < 0.5).sum()) for v in v0],
                                                             [float((v * c0).sum() / c0.sum()) for v in v0] if name in ABOVE and c0.sum() else None, (n_, w_)]        # the share of the loss: of the sets chosen by their loss
                        for a_, name in enumerate(CHECKSUM):
                            n_ = np.array([[(d[a, j][:, len(COLUMN) + a_] * ws[j][:, None]).sum(axis=0) for j in range(len(x.chips))] for a in range(3)])
                            w_ = np.array([w.sum() for w in ws])
                            v0 = [np.concatenate([d[a, j][:, len(COLUMN) + a_, 0] for j in range(len(x.chips))]) for a in range(3)]
                            val["coverage"][(*key, name)] = [mean((n_ * W.T).sum(axis=1), W @ w_), int(sum(len(w) for w in ws)), [int((v == 1).sum()) for v in v0], [int((v < 0.5).sum()) for v in v0], None, None]
                        if s == "quarter" and t == e["t_loss"]:
                            case_rows[x.i, rule_, 100 * span] = np.concatenate([d[1, j][:, :len(COLUMN), 0].ravel() for j in range(len(x.chips))])
                        if x.i == 0 and span == SPANS[1]:                    # runs of 1000 inferences in which a group of the tile reports
                            L = lim[centre, s][0]
                            val["rows"][t, "none", f"runs_of_1000_{rule_}_{s}"] = float(np.mean([runs_any(over(z[f"healthy_{k}"][o].astype(float), x.width(j, k, width)[:, None]), L) for j, z in enumerate(x.Z)]))
                            for q, name in enumerate(ROW):
                                val["rows"][t, name, f"runs_of_1000_{rule_}_{s}"] = float(np.mean([runs_any(over(z[f"row_windows_{k}"][o][r, q].astype(float), x.width(j, k, width)[:, None]), L) for j, z in enumerate(x.Z) for r in range(e["row_sites"])]))
                        both[(*key, x.i)] = {name: val["coverage"][(*key, name)][5] for name in sets}
            # comparison of the test inferences
            for m, number in enumerate(NUMBERS):
                key = (x.net, x.name, t, number)
                h = np.array([(z[f"level_{k}"][m][:, None] > tol[m]).mean(axis=0) for z in x.Z])                                # chip x replicate
                val["check"][(*key, "healthy")] = [np.repeat(((h * W.T).sum(axis=0) / W.sum(axis=1))[None], 3, axis=0), sum(len(z[f"level_{k}"][m]) for z in x.Z)]
                f = [z[f"level_f_{k}"][m][:, :, None] > tol[m] for z in x.Z]                                                    # chip: site x fault x replicate
                for q, name in enumerate(COLUMN + CHECKSUM):
                    n_ = np.array([(v[:, q] * w[:, None]).sum(axis=0) for v, w in zip(f, ws)])
                    val["check"][(*key, name)] = [np.repeat(mean((n_ * W.T).sum(axis=0), W @ np.array([w.sum() for w in ws]))[None], 3, axis=0), sum(len(w) for w in ws)]
                for name, m_ in (("nine", sets["every fault"]), *((("harmful", harm[ABOVE[HARM.index(HARMFUL)]]),) if harm else ())):
                    n_ = np.array([(v[:, :len(COLUMN)].reshape(-1, B + 1) * (w * a)[:, None]).sum(axis=0) for v, w, a in zip(f, wt, m_)])
                    val["check"][(*key, name)] = [np.repeat(mean((n_ * W.T).sum(axis=0), W @ np.array([(w * a).sum() for w, a in zip(wt, m_)]))[None], 3, axis=0), int(sum(a.sum() for a in m_))]
            # what the faults cost
            if (0, k) in x.cost:
                c = [x.cost[j, k] for j in range(len(x.chips))]
                for q, name in enumerate(COLUMN + ["nine"]):
                    on = [np.arange(len(v)) % len(COLUMN) == q if name != "nine" else np.ones(len(v), bool) for v in c]
                    loss = mean(W @ np.array([(v[a, 0] * w[a]).sum() for v, w, a in zip(c, wt, on)]), W @ np.array([w[a].sum() for w, a in zip(wt, on)])) * 100 / e["n_first"]
                    fu = np.concatenate([v[a] for v, a in zip(c, on)])
                    fu = fu[fu[:, 1] == nf]
                    share = mean(W @ np.array([((v[a, 2] > HARMFUL * nf) * w[a]).sum() for v, w, a in zip(c, wt, on)]), W @ np.array([w[a].sum() for w, a in zip(wt, on)]))
                    val["cost"][x.net, x.name, t, name] = [np.repeat(loss[None], 3, axis=0), np.repeat(share[None], 3, axis=0), [sum(int(a.sum()) for a in on), len(fu), *[int((fu[:, 2] > h * nf).sum()) for h in HARM],
                                                                                                                         sum(chance(int(n), HARMFUL * nf) for n in fu[:, 3]), 100 * max(float(fu[:, 2].max()), 0.0) / nf if len(fu) else 0.0]]
    # the two matrices of a network together, each with the weights of its cases; the larger share of healthy windows of the two
    for n in NETS:
        two = [x for x in X if x.net == n]
        W = Wc[n].astype(float)
        for k, t in enumerate(T):
            for s in SHARES:
                for span in SPANS:
                    for rule_ in [r[0] for r in RULES] + ["recommended"]:
                        parts = [both[n, x.name, t, x.best if rule_ == "recommended" else rule_, s, 100 * span, x.i] for x in two]
                        for name in set(parts[0]) & set(parts[1]):
                            val["coverage"][n, "both", t, rule_, s, 100 * span, name] = [mean(sum((q[name][0] * W.T).sum(axis=1) for q in parts), sum(W @ q[name][1] for q in parts)), None, None, None, None, None]
                    val["healthy"][n, "larger of the two", t, "recommended", s, 100 * span] = np.max([val["healthy"][n, x.name, t, x.best, s, 100 * span] for x in two], axis=0)
    # reads of single rows of the first layer
    x, W, lim_r = X[0], Wc["resnet"].astype(float), np.load(run / "records" / "reads.npz")["reads"]
    found = {}
    for k, t in enumerate(T):
        q = [np.quantile(lim_r[:, k, 0], 1 - e["alpha_reads"]), np.quantile(lim_r[:, k, 1], 1 - e["alpha_reads"] / 2)]
        r = np.array([z[f"reads_{k}"][1:].reshape(SHAPE[0][0], len(ROW), 2) for z in x.Z])                                 # chip x row x fault x sign
        for j, name in enumerate(ROW):
            found[t, name] = [W @ (r[:, :, j, 0] > q[0]).mean(axis=1) / W.sum(axis=1), W @ (r[:, :, j].max(axis=-1) > q[1]).mean(axis=1) / W.sum(axis=1)]
    # tables
    R = table(run / "coverage.csv")
    key = lambda y: (y["network"], y["matrix"], float(y["t_rel"]), y["rule"], y["limits"], int(y["inferences"]), y["faults"])  # noqa: E731
    rows_once(log, "D coverage.csv: every row once", [key(y) for y in R], val["coverage"])
    R = [y for y in R if key(y) in val["coverage"]]
    intervals(log, "D coverage.csv", R, [val["coverage"][key(y)][0] for y in R], ("reported", "reported_lo", "reported_hi"), level, "undefined")
    one = [y for y in R if y["matrix"] != "both"]
    n = np.array([[int(y[c]) for c in ("every_time", "less_than_half")] for y in one])
    v = np.array([val["coverage"][key(y)][2:4] for y in one])
    log.item("D coverage.csv: cases; a single matrix: reported every time and in less than half", len(R) + n.size, sum(int(y["cases"]) != val["coverage"][key(y)][1] for y in one) + int(((n < v.min(axis=2)) | (n > v.max(axis=2))).sum()))
    log.item("D coverage.csv: the two matrices together have no counts", len(R) - len(one), sum(y["every_time"] != "" or y["less_than_half"] != "" or y["loss_reported"] != "" for y in R if y["matrix"] == "both"))
    lossy = [y for y in one if val["coverage"][key(y)][4] is not None]
    log.item("D coverage.csv: share of the loss only where the loss was measured", len(one), sum((y["loss_reported"] == "") != (val["coverage"][key(y)][4] is None) for y in one))
    between(log, "D coverage.csv: share of the loss", np.array([val["coverage"][key(y)][4] for y in lossy]).T, [float(y["loss_reported"]) for y in lossy], SINGLE)
    R = table(run / "healthy.csv")
    key = lambda y: (y["network"], y["matrix"], float(y["t_rel"]), y["rule"], y["limits"], int(y["inferences"]))  # noqa: E731
    rows_once(log, "D healthy.csv: every row once", [key(y) for y in R], val["healthy"])
    R = [y for y in R if key(y) in val["healthy"]]
    intervals(log, "D healthy.csv", R, [val["healthy"][key(y)] for y in R], ("reported", "reported_lo", "reported_hi"), level)
    R = table(run / "check.csv")
    key = lambda y: (y["network"], y["matrix"], float(y["t_rel"]), int(y["inferences"]), y["groups"])  # noqa: E731
    rows_once(log, "D check.csv: every row once", [key(y) for y in R], val["check"])
    R = [y for y in R if key(y) in val["check"]]
    intervals(log, "D check.csv", R, [val["check"][key(y)][0] for y in R], ("failed", "failed_lo", "failed_hi"), level)
    log.item("D check.csv: cases", len(R), sum(int(y["cases"]) != val["check"][key(y)][1] for y in R))
    R = table(run / "cost.csv")
    key = lambda y: (y["network"], y["matrix"], float(y["t_rel"]), y["fault"])  # noqa: E731
    rows_once(log, "D cost.csv: every row once", [key(y) for y in R], val["cost"])
    R = [y for y in R if key(y) in val["cost"]]
    intervals(log, "D cost.csv: mean loss", R, [val["cost"][key(y)][0] for y in R], ("mean_loss", "mean_loss_lo", "mean_loss_hi"), level)
    intervals(log, "D cost.csv: share above 1 point", R, [val["cost"][key(y)][1] for y in R], ("share_above_1", "share_above_1_lo", "share_above_1_hi"), level)
    compare(log, "D cost.csv: cases, those on further images, above 0.5, 1 and 2 points, by chance, largest loss", [val["cost"][key(y)][2] for y in R], [[float(y[c]) for c in ("cases", "on_further_images", "above_0.5", "above_1", "above_2", "above_1_by_chance", "largest_loss")] for y in R], SINGLE)
    R = table(run / "rows.csv")
    A = [y for y in R if y["fault"] != "none"]
    rows_once(log, "D rows.csv: every row once", [(float(y["t_rel"]), y["fault"]) for y in R], [(t, f) for t in T for f in ["none"] + ROW])
    for a, name in enumerate(("found_positive", "found_both")):
        intervals(log, f"D rows.csv: {name}", A, [np.repeat(found[float(y["t_rel"]), y["fault"]][a][None], 3, axis=0) for y in A], (name, name + "_lo", name + "_hi"), level)
    cols = [f"runs_of_1000_{r[0]}_{s}" for r in RULES for s in SHARES]
    compare(log, "D rows.csv: runs of 1000 inferences in which a group reports; rows read", [[val["rows"][float(y["t_rel"]), y["fault"], c] for c in cols] + [0 if y["fault"] == "none" else SHAPE[0][0] * e["chips"]] for y in R], [[float(y[c]) for c in cols] + [float(y["rows_read"])] for y in R], SINGLE)
    k, c = T.index(e["t_loss"]), np.array([x.rows[j].reshape(e["row_sites"], len(ROW), 4) for j in range(len(x.chips))])     # chip x row x fault x 4
    A = [y for y in R if y["fault"] != "none" and float(y["t_rel"]) == e["t_loss"]]
    loss = [np.repeat((W @ c[:, :, ROW.index(y["fault"]), 0].mean(axis=1) / W.sum(axis=1) * 100 / e["n_first"])[None], 3, axis=0) for y in A]
    intervals(log, "D rows.csv: mean loss of the faults of a row", A, loss, ("mean_loss", "mean_loss_lo", "mean_loss_hi"), level)
    got = []
    for y in A:
        v = c[:, :, ROW.index(y["fault"])].reshape(-1, 4)
        fu = v[v[:, 1] == nf]
        got.append([len(v), len(fu), *[int((fu[:, 2] > h * nf).sum()) for h in HARM], 100 * max(float(fu[:, 2].max()), 0.0) / nf if len(fu) else 0.0])
    compare(log, "D rows.csv: cases, those on further images, above 0.5, 1 and 2 points, largest loss", got, [[float(y[c_]) for c_ in ("cases", "on_further_images", "above_0.5", "above_1", "above_2", "largest_loss")] for y in A])
    log.item("D rows.csv: no loss at t0 and without a fault", len(R) - len(A), sum(y["cases"] != "" or y["mean_loss"] != "" for y in R if y not in A))
    # cases.csv
    cost = np.concatenate([x.cost[j, k] for x in X for j in range(len(x.chips))])
    blank = lambda v: math.nan if v == "" else float(v)  # noqa: E731
    got = np.array([[blank(y[c_]) for c_ in ("lost_in_use", "further_images", "lost_further", "changed_further")] for y in C])
    log.item("D cases.csv: images lost in use, further images, lost and changed there", got.size, int((~((got == cost) | (np.isnan(got) & np.isnan(cost)))).sum()) if got.shape == cost.shape else got.size)
    compare(log, "D cases.csv: reports with the limits quarter", np.stack([np.concatenate([case_rows[x.i, r[0], 100 * sp] for x in X]) for r in RULES for sp in SPANS], axis=1), [[float(y[f"{r[0]}_quarter_{100 * sp}"]) for r in RULES for sp in SPANS] for y in C], SINGLE)
    go = cost[:, 0] >= e["first_look"] * e["n_first"] - 1e-9
    first = np.concatenate([np.full(len(x.cost[j, k]), x.i not in LAST) for x in X for j in range(len(x.chips))])
    log.item("D first matrices: on the further images the cases that lose at least two images in use", int(first.sum()), int(((cost[:, 1] == nf) != go)[first].sum()))
    # primary claims
    p, q = e["t_loss"], ABOVE[HARM.index(HARMFUL)]
    est = {f"P{a + 1}": whole(val["coverage"][n, "both", p, "recommended", "quarter", 1000, q][0] - e["claim"]) for a, n in enumerate(NETS)}
    est |= {f"P{a + 3}": val["healthy"][n, "larger of the two", p, "recommended", "quarter", 100] - 0.01 for a, n in enumerate(NETS)}
    est["P5"] = np.repeat(((found[p, "dac_7_0"][1] + found[p, "dac_7_1"][1]) / 2 - e["claim"])[None], 3, axis=0)
    R = table(run / "primary.csv")
    log.item("D primary.csv: every claim once, in order", len(est), int([y["id"] for y in R] != list(est)))
    if [y["id"] for y in R] == list(est):
        pv = np.array([[max(2 / len(d), min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) for d in np.round(v[:, 1:], 9)] for v in est.values()])      # shares that differ by less than 1e-9 are equal
        lo, hi = pv.min(axis=1), pv.max(axis=1)
        between(log, "D primary.csv: estimates and intervals", np.moveaxis(np.array([ends(v, level) for v in est.values()]), 1, 0), [[float(y[c_]) for c_ in ("estimate", "lo", "hi")] for y in R], SINGLE)
        between(log, "D primary.csv: p values, Holm", np.stack([np.stack([lo, holm(lo)], axis=1), np.stack([pv[:, 1], holm(pv[:, 1])], axis=1), np.stack([hi, holm(hi)], axis=1)]), [[float(y[c_]) for c_ in ("p_at_most", "p_holm")] for y in R])
    return log.end(run)


# ---- parts B and C ----
class Near:
    """Rebuilt values against the records, relative; a sum at the edge between two codes can fall to either side, so up to one value in a thousand may differ."""

    def __init__(self, log):
        self.log, self.seen = log, {}

    def add(self, what, mine, rec, tol=ROUND, edge=False):
        """edge: where a sum of the window lies at an edge between two codes."""
        mine, rec = np.asarray(mine, float), np.asarray(rec, float)
        v = self.seen.setdefault(what, [0, 0, 0.0, tol, 0])
        if mine.shape != rec.shape:
            v[0], v[1] = v[0] + rec.size, v[1] + rec.size
            return
        d = np.abs(mine - rec) / np.maximum(np.abs(rec), 1e-3)
        off = ~(d <= tol)
        v[0], v[1], v[2], v[4] = v[0] + d.size, v[1] + int((off & ~np.broadcast_to(edge, off.shape)).sum()), max(v[2], float(d.max())), v[4] + int((off & edge).sum())

    def report(self):
        for what, (n, off, most, tol, soft) in self.seen.items():
            self.log.item(what, n, 0 if off <= 1e-3 * n else off, most, f"within {tol:.0e}" + (f"; {soft} from a sum at an edge" if soft else "") + (f"; {off} others, up to one in a thousand allowed (a sum that a fault changes, at an edge)" if off else ""))
        self.seen = {}


def wrong_code(k, f):
    """Signed code of 8 bits that a faulty driver of a row applies in place of k."""
    if f == "word_line_open":
        return 0 * k
    b, v = int(f[4]), int(f[6])
    n = np.where(k < 0, k + 256, k).astype(int)
    n = np.where(v, n | (1 << b), n & ~(1 << b))
    n = np.where(n >= 128, n - 256, n)
    return np.where(n == -128, -127, n)


def row_reads(G, V, q, p, row=None, f=None):
    """Reads of every row alone at the largest and at the smallest input: largest deviation of the gain of a row from the median row over its standard error.
    G: read matrix of the data columns (rows x columns), V: stored values."""
    W, out = V * (1 - GMIN), []

    def y(k):
        if f:
            k = k.copy()
            k[:, row] = wrong_code(k[:, row], f)
        return adc(k / 127 @ G, q, 8) * q
    h = np.abs(p @ W).sum() / np.abs(y(np.rint(127 * p)[None])).sum()
    for s in (1, -1):
        d, w = s * h * y(s * 127 * np.eye(len(V))) - W, (W * W).sum(axis=1)
        g = (d * W).sum(axis=1) / w
        out.append((np.abs(g - np.median(g)) / np.maximum(np.sqrt((((d - g[:, None] * W) * W) ** 2).sum(axis=1)) / w, 1e-3)).max())
    return out


class Tile(c1715.Tile):
    """A tile with checksum columns of its own, empty rows and empty columns up to a full group. V: stored values; chip: devices of both polarities and their exponents
    in the network, or none; noise(role): read noise of the chip there; seq, seeds(k): seeds of the devices of the array and of its renewals."""

    def __init__(self, V, chip, noise, q, p, seq, seeds, signed, ages=T):
        nr, nc = V.shape
        self.nr, self.nc, self.C = nr, nc, M * math.ceil(nc / M)
        self.V = np.zeros((ROWS, self.C))
        self.V[:nr, :nc] = V
        A = np.concatenate([self.V, np.clip(self.V.reshape(ROWS, -1, M).mean(axis=2), -1, 1)], axis=1)
        self.tp, self.tn = GMIN + (1 - GMIN) * np.maximum(A, 0), GMIN + (1 - GMIN) * np.maximum(-A, 0)
        z = np.random.default_rng(np.random.SeedSequence([int(i) for i in seq]).spawn(3)[0]).standard_normal((4,) + A.shape)
        d = [[np.maximum(g + s_prog(g) * z[j], 0), drift_exponent(g, z[2 + j])] for j, g in enumerate((self.tp, self.tn))]
        for j in (0, 1) if chip else ():
            for w in (0, 1):
                d[j][w][:nr, :nc] = chip[j + 2 * w]
        self.d, self.q, self.p, self.noise, self.seeds, self.signed, self.ages = [tuple(x) for x in d], float(q), np.r_[p, np.zeros(ROWS - nr)], noise, seeds, signed, ages

    def reads(self, k):
        rng, t = ss(*self.seeds(k)), self.ages[k]
        z = [rng.standard_normal((2,) + self.tp.shape) for _ in range(3)]
        for role, x in ((1 + 4 * k, z[0]), (2 + 4 * k, z[2])) if self.noise else ():
            x[:, :self.nr, :self.nc] = self.noise(role)
        z[1] = CORR * z[0] + math.sqrt(1 - CORR ** 2) * z[1]
        return [[read_state(*self.d[j], a, x[j]) for j in (0, 1)] for a, x in zip((max(t / 2, 1.0),) * 2 + (t,), z)]

    def over(self, x):
        return x @ np.sign(self.p) / np.abs(self.p).sum() if self.signed else x.sum(axis=1) / self.p.sum()

    def levels(self, x, S, at=None):
        """Comparison of the outputs of the test inferences with their products: root mean square error of every column over the median of the columns of its kind,
        the largest of a group; empty columns are left out. Number x group, or with every fault of a site number x fault."""
        C, K, W = self.C, self.C // M, self.V * (1 - GMIN)
        W = np.concatenate([W, W.reshape(ROWS, K, M).mean(axis=2)], axis=1)
        probe, test, exact, ref, real = self.codes(self.p[None], S[0]), self.codes(x, S[1]), x @ W, np.abs(self.p @ W[:, :C]).sum(), np.arange(C) < self.nc

        def level(p, t):
            e = np.sqrt(np.array([((ref / np.abs(p[0] * self.q).sum() * self.q * np.concatenate([t[0], t[1] / 4], axis=1) - exact)[:n] ** 2).mean(axis=0) for n in NUMBERS]))
            z = np.where(real, e[:, :C] / np.median(e[:, :C][:, real], axis=1)[:, None], 0.0)
            return np.maximum(z.reshape(len(e), K, M).max(axis=2), e[:, C:] / np.median(e[:, C:], axis=1)[:, None])
        if at is None:
            return level(probe, test)
        g, out = at["g"], []
        put = lambda whole, part: [np.concatenate([w[:, :g * n], v, w[:, (g + 1) * n:]], axis=1) for w, v, n in zip(whole, part, (M, 1))]  # noqa: E731
        for f in ELEVEN:
            out.append(level(put(probe, self.broken(self.p[None], S[0], f, at, *probe)), put(test, self.broken(x, S[1], f, at, *test)))[:, g])
        return np.stack(out, axis=1)

    def rebuild(self, k, x, X, sites, first, rows=()):
        """Mean squares of the 256 test inferences (centre x group); windows of the healthy groups (centre x group x window x 2), of the group of every site with every
        fault (centre x site x fault x window x 2) and of all groups with every fault of a row (centre x row x fault x group x window x 2), over the width of t0
        (first: its mean squares); the levels of the comparison of the test inferences (number x group, number x site x fault)."""
        S = self.reads(k)
        P, a, A = self.residual(*self.codes(self.p[None], S[0])), self.over(x)[:, None], self.over(X)[:, None]
        r = self.residual(*self.codes(x, S[1]))
        ms = np.array([((r - a * P) ** 2).mean(axis=0), (r ** 2).mean(axis=0)])
        s = own(ms if first is None else first)
        cd, ck = self.codes(X, S[2])
        y = np.abs(X @ (S[2][0] - S[2][1]) / np.r_[np.full(self.C, self.q), np.full(self.C // M, self.q / 4)] % 1 - 0.5) < EDGE               # sums at an edge between two codes
        edge = (y[:, :self.C].reshape(len(y), -1, M).any(axis=2) | y[:, self.C:]).reshape(-1, 100, self.C // M).any(axis=1).T                # group x window
        r, two = self.residual(cd, ck), lambda v, g: np.array([windows((v - A * P[:, g]) / s[0][g]), windows(v / s[1][g])])  # noqa: E731
        out = {"ms": ms, "healthy": two(r, slice(None)).transpose(0, 2, 1, 3), "faulty": [], "level_f": [], "rows": [], "level": self.levels(x, S), "edge": edge[None, :, :, None],
               "edge_f": np.array([edge[at["g"]] for at in sites])[None, :, None, :, None] if sites else False}
        for at in sites:
            f = np.stack([self.residual(*self.broken(X, S[2], name, at, cd, ck))[:, 0] for name in ELEVEN], axis=1)
            out["faulty"].append(two(f, [at["g"]]).transpose(0, 2, 1, 3))
            out["level_f"].append(self.levels(x, S, at))
        for row in rows:
            w = []
            for name in ROW:
                Z = X.copy()
                Z[:, row] = wrong_code(np.rint(X[:, row] * 127), name) / 127
                Af = (self.over(X if name == "word_line_open" else Z))[:, None]
                v = self.residual(*self.codes(Z, S[2]))
                w.append(np.array([windows((v - Af * P) / s[0]), windows(v / s[1])]).transpose(0, 2, 1, 3))
            out["rows"].append(np.array(w).transpose(1, 0, 2, 3, 4))
        out["faulty"], out["level_f"] = [np.array(out[key]).swapaxes(0, 1) if sites else None for key in ("faulty", "level_f")]
        out["rows"] = np.array(out["rows"]).swapaxes(0, 1) if len(rows) else None
        return out, S


class Chip(Chip147):
    """The chip of the check of E14.7 at an age with its renewal at half of it, at least t0; faults of a row of the first layer, whose codes have a sign."""

    def __init__(self, net, R, seq, t, role):
        super().__init__(net, R, seq, t, role)
        self.gain = c17.gain_of(R, c17.chip_state(net, seq, max(t / 2, 1.0), role))

    def layer(self, n, inp, fault=None, order=None):
        if not fault or fault[0] not in ROW:
            return super().layer(n, inp, fault, order)
        u, h, w = self.net.cols(n, self.R.dac(n, inp))
        k, q = slice(None) if order is None else ss(order, self.at[n], 0).permutation(len(self.G[n])), self.R.q[n][0]
        x = u.copy()
        x[:, fault[4]] = wrong_code(np.rint(u[:, fault[4]] * 127), fault[0]) / 127
        return (adc(x[:, k] @ self.G[n][k], q, 8) * q * (self.gain[n] * self.R.a[n] * self.net.big[n] / (1 - GMIN))).astype(np.float32), h, w


def last_product(codes, G, pn, q, factor, bias, sites, level):
    """Classes of a classifier for every case (site x nine) from its input codes over the largest one: only the last product, with the fault in one column."""
    x, tiles = codes.astype(np.float32) / level, range(0, G.shape[0], ROWS)
    c = [adc(x[:, r:r + ROWS] @ G[r:r + ROWS], q[i], 8) for i, r in enumerate(tiles)]
    y, out = sum(v * q[i] for i, v in enumerate(c)), []
    for b, r0, col, g, row, pol, w in sites:
        i, r = r0 // ROWS, slice(r0, r0 + ROWS)
        for f in COLUMN:
            if f == "data_line_open":
                v = adc(x[:, r] @ (-pn[1] if pol == 0 else pn[0])[r, col].astype(np.float32), q[i][col], 8)
            else:
                v = set_bit(c[i][:, col], int(f[4]), int(f[6]))
            z = y.copy()
            z[:, col] += (v - c[i][:, col]) * q[i][col]
            out.append((z * factor + bias).argmax(axis=1))
    return (y * factor + bias).argmax(axis=1), np.array(out)


def resnet_parts(log, run, e, X, seen):
    """ResNet-18, first chip. B: the first layer and every tile of the classifier at both ages, development arrays, limits of the row reads. C: the classes of every
    case of the classifier from its stored inputs; a column and a row of the first layer through the network on one batch of the images in use."""
    p17, s, c = plan_of(E17), e["seed_base"], e["first_chip"][0]
    s17, net = p17["e17"], c17.Net()
    order, sb = ss(20261236, 1).permutation(len(net.y)), s17["seed_base"]
    R, a0 = c17.Ranges(net, order[:p17["e14"]["n_cal_img"]], s17["n_store"]), s17["first_image"]
    stored, used = order[a0:a0 + s17["n_store"]], order[a0 + s17["n_store"]:a0 + s17["n_store"] + s17["n_use"]]

    def chip_of(d, c_, n):
        V, li = net.V[n], list(net.spec).index(n)
        g, z = [GMIN + (1 - GMIN) * np.maximum(v, 0) for v in (V, -V)], ss(sb, 9, d, c_, 0, li).standard_normal((4,) + V.shape)
        return [np.maximum(g[k] + s_prog(g[k]) * z[k], 0).astype(np.float32) for k in (0, 1)] + [drift_exponent(g[k], z[2 + k]).astype(np.float32) for k in (0, 1)], lambda role: ss(sb, 9, d, c_, 1, li, role).standard_normal((2,) + V.shape)
    flat = lambda A: SimpleNamespace(tp=A.tp, tn=A.tn, p=A.p, q=A.q, C=A.C)  # noqa: E731
    pad = lambda v: np.concatenate([v, np.zeros((len(v), ROWS - v.shape[1]))], axis=1)  # noqa: E731
    # the first layer: seeds and positions of E17.16; its inputs are the images
    x0, z = X[0], X[0].Z[0]
    dev, noise = chip_of(1, c, "conv1")
    A = Tile(net.V["conv1"], dev, noise, R.q["conv1"][0][0], R.p["conv1"], (S1716, 1, 0, 0, c), lambda k: (S1716, 2, 0, 0, c, 2 * k), True)
    u, U = [net.cols("conv1", R.dac("conv1", net.x(i)))[0] for i in (stored, used)]
    xs = pad(u[ss(S1716, 4, c, 0).integers(0, len(u), STORED)])
    Xu = pad(U[(ss(S1716, 7, c, 0).integers(0, len(U) - 1000 + 1, (8, 1)) + np.arange(1000)).ravel()])
    del u, U
    sites = [dict(g=v[3], j1=v[2] % M, i1=v[4], pol=v[5]) for v in x0.sites[0]]
    L, first, nr = Law(A.V, flat(A), T, LAW_DRAWS, (s, 5, 0, 0)), None, SHAPE[0][0]
    for k in range(len(T)):
        o, S = A.rebuild(k, xs[-TEST:], Xu, sites, first, z[f"row_{k}"])
        first = o["ms"] if first is None else first
        for key, name in (("ms", "mean squares"), ("healthy", "healthy windows"), ("faulty", "windows with the nine faults and the checksum faults"), ("level", "levels of the test inferences"), ("level_f", "levels with a fault"), ("rows", "windows with the faults of a row")):
            seen.add(f"B first layer: {name}", o[key], z[f"{'row_windows' if key == 'rows' else key}_{k}"], ROUND, {"healthy": o["edge"], "faulty": o["edge_f"]}.get(key, False))
        seen.add("B first layer and classifiers: variance of the law", L.var(xs, k, 1), z[f"law_{k}"][0], LAW_TOL)
        g = ss(s, 8, c, k).standard_normal((2,) + A.tp.shape)
        G = (read_state(*A.d[0], max(T[k] / 2, 1.0), g[0]) - read_state(*A.d[1], max(T[k] / 2, 1.0), g[1]))[:nr, :SHAPE[0][1]]
        mine = [row_reads(G, net.V["conv1"], A.q, R.p["conv1"])] + [row_reads(G, net.V["conv1"], A.q, R.p["conv1"], r, f) for r in range(nr) for f in ROW]
        seen.add("B first layer: reads of every row without and with every fault of a row", mine, z[f"reads_{k}"], SINGLE)
        log.item(f"B first layer, {T[k]:g} t0: both reads of the array without a fault are equal (the opposite input turns every output)", 1, int(mine[0][0] != mine[0][1]))
    lim = np.load(run / "records" / "reads.npz")["reads"]
    for d in range(min(8, len(lim))):
        B_, rng = Tile(net.V["conv1"], None, None, A.q, R.p["conv1"], (s, 9, 0, d), None, True), ss(s, 9, 1, d)
        for k in range(len(T)):
            g = rng.standard_normal((2,) + B_.tp.shape)
            G = (read_state(*B_.d[0], max(T[k] / 2, 1.0), g[0]) - read_state(*B_.d[1], max(T[k] / 2, 1.0), g[1]))[:nr, :SHAPE[0][1]]
            seen.add("B first layer: reads of arrays without a fault, for the limits", row_reads(G, net.V["conv1"], A.q, R.p["conv1"]), lim[d, k], SINGLE)
    # the classifier: its inputs are those that the run stored
    x1, z, G = X[1], X[1].Z[0], {}
    dev, noise = chip_of(1, c, "linear")
    for b, (r0, c0, nr, nc) in enumerate(tiles_of(1)):
        cut = (slice(r0, r0 + nr), slice(c0, c0 + nc))
        A = Tile(net.V["linear"][cut], [v[cut] for v in dev], lambda role: noise(role)[(slice(None), *cut)], R.q["linear"][b][0], R.p["linear"][r0:r0 + nr], (s, 1, 1, 1, c, b), lambda k: (s, 2, 1, 1, c, b, k), False)  # noqa: B023
        L, first, on = Law(A.V, flat(A), T, LAW_DRAWS, (s, 5, 1, b)), None, [j for j, v in enumerate(x1.sites[0]) if v[0] == b]
        sites = [dict(g=x1.sites[0][j][3] - b, j1=x1.sites[0][j][2] % M, i1=x1.sites[0][j][4], pol=x1.sites[0][j][5]) for j in on]
        for k in range(len(T)):
            f = np.load(run / "partial" / f"free_resnet_1_{c}_{k}.npz")
            xs = (f["store"][ss(s, 4, 1, 1, c).integers(0, len(f["store"]), STORED)] / 255.0)[:, cut[0]]
            rng = ss(s, 7, 1, 1, c)
            Xu = (f["use"][np.concatenate([np.resize(rng.permutation(len(f["use"])), 1000) for _ in range(8)])] / 255.0)[:, cut[0]]
            o, _ = A.rebuild(k, xs[-TEST:], Xu, sites, first)
            first = o["ms"] if first is None else first
            for key, name, at in (("ms", "mean squares", [b]), ("healthy", "healthy windows", [b]), ("faulty", "windows with the nine faults and the checksum faults", on), ("level", "levels of the test inferences", [b]), ("level_f", "levels with a fault", on)):
                seen.add(f"B classifier of the ResNet-18: {name}", o[key], z[f"{key}_{k}"][:, at], ROUND, {"healthy": o["edge"], "faulty": o["edge_f"]}.get(key, False))
            seen.add("B first layer and classifiers: variance of the law", L.var(xs, k, 1), z[f"law_{k}"][b], LAW_TOL)
        # development arrays of the first development chip
        D, f = x1.D[0]["healthy"], np.load(run / "partial" / f"free_resnet_0_{x1.dev[0]}_0.npz")
        xs = (f["store"][ss(s, 4, 1, 0, x1.dev[0]).integers(0, len(f["store"]), STORED)] / 255.0)[:, cut[0]]
        rng = ss(s, 7, 1, 0, x1.dev[0])
        Xu = (f["use"][np.concatenate([np.resize(rng.permutation(len(f["use"])), 100) for _ in range(40)])] / 255.0)[:, cut[0]]
        for d in range(min(2, D.shape[1])):
            B_ = Tile(net.V["linear"][cut], None, None, A.q, R.p["linear"][r0:r0 + nr], (s, 1, 1, 0, x1.dev[0], b, d), lambda k: (s, 2, 1, 0, x1.dev[0], b, d), False)  # noqa: B023
            seen.add("B classifier of the ResNet-18: windows of development arrays", B_.rebuild(0, xs[-TEST:], Xu, [], None)[0]["healthy"], D[:, d, [b]])
    # C: the last product of every case, both ages
    q, W = R.q["linear"], net.V["linear"] * (1 - GMIN)
    for k, t in enumerate(T):
        pn = [[read_state(dev[j], dev[2 + j], a, noise(role)[j]) for j in (0, 1)] for a, role in ((max(t / 2, 1.0), 1 + 4 * k), (t, 2 + 4 * k))]
        g = (pn[0][0] - pn[0][1]).astype(np.float32)
        gain = R.k0["linear"] / sum(float(np.abs(adc(R.p["linear"][r:r + ROWS] @ g[r:r + ROWS], q[i], 8) * q[i]).sum()) for i, r in enumerate(range(0, len(g), ROWS)))
        f = np.load(run / "partial" / f"free_resnet_1_{c}_{k}.npz")
        ref, pred = last_product(f["use"], (pn[1][0] - pn[1][1]).astype(np.float32), pn[1], q, gain * R.a["linear"] * net.big["linear"] / (1 - GMIN), net.w["linear.bias"], x1.sites[0], 255)
        bad = int((ref != f["ref"]).sum()) + int((pred != f["pred"][:len(pred)]).sum())
        log.item(f"C classifier of the ResNet-18, {t:g} t0: classes without a fault and of every case on every image, last product from the stored inputs", ref.size + pred.size, 0 if bad <= 1e-3 * pred.size else bad, None, f"{bad} differ, up to one in a thousand allowed (a sum at an edge)")
    del W
    # C: the whole network on the first batch of the images in use
    k, nb = T.index(e["t_loss"]), e["batch"]
    chip = Chip(net, R, (sb, 9, 1, c), T[k], 1 + 4 * k)
    f, idx = np.load(run / "partial" / f"loss_resnet_use_{c}_0.npz"), used[:nb]
    f = {name: v if name == "cases" else v[..., :nb] for name, v in f.items()}     # a part holds several batches
    y, x = net.y[idx].astype(int), net.x(idx)
    log.item("C ResNet-18: labels of the first batch of images in use", nb, int((y != f["label"]).sum()))
    got = []

    def tap(n, inp):
        if n == "linear":
            got.append(np.rint(R.dac(n, inp) * 255))
        return chip.layer(n, inp, None, tap.order)
    tap.order = None
    s0 = net.run(x, tap)
    tap.order = 1
    s1 = net.run(x, tap)
    rec = np.load(run / "partial" / f"free_resnet_1_{c}_{k}.npz")["use"][:nb]
    d = [np.abs(got[0] - v).mean() for v in (rec, got[1])]
    log.item("C ResNet-18: input codes of the classifier against those stored; allowed: twice the mean difference between two orders of summation", rec.size, int(d[0] > max(TWICE * d[1], 1e-3)), None, f"mean difference {d[0]:.3f} codes, two orders {d[1]:.3f}")
    (_, k0), (_, k1) = chip.run(x), chip.run(x, order=1)
    L0, L1, moved, n = lead(s0, y), lead(s1, y), f["pred_lead"].astype(float) - f["ref_lead"], len(x0.sites[0]) * len(COLUMN)
    pairs, other = [], int((s0.argmax(axis=1) != f["ref"]).sum())
    for part in (np.arange(len(moved)) < n, np.arange(len(moved)) >= n):
        j = int(np.argmax(np.where(part, rms(moved, axis=1), -1)))
        i = int(f["cases"][j])
        if i < n:
            v = x0.sites[0][i // len(COLUMN)]
            fault = (COLUMN[i % len(COLUMN)], 0, 0, SHAPE[0][1], v[4], v[2], v[5])
        else:
            fault = (ROW[(i - n) % len(ROW)], 0, 0, SHAPE[0][1], int(X[0].Z[0][f"row_{k}"][(i - n) // len(ROW)]), 0, 0)
        a, o = chip.run(x, "conv1", fault, k0)[0], chip.run(x, "conv1", fault, k1, 1)[0]
        other += int((a.argmax(axis=1) != f["pred"][j]).sum())
        pairs.append((lead(a, y) - L0, lead(o, y) - L1, moved[j]))
    sizes(log, "C ResNet-18, first layer, a column and a row", pairs, (L0 - f["ref_lead"], L0 - L1))
    log.item("C ResNet-18: classes without a fault and with the two", 3 * nb, other if other > 0.1 * 3 * nb else 0, None, f"{other} other, up to 10 % allowed")


class Chip18(c181.Chip):
    """The chip of the check of E18.1 with a fault in a column of the patch embedding."""

    def scores(self, idx, o, fault=None):
        net, n = self.net, len(idx)
        x = np.einsum("oi,ncij,pj->ncop", net.up, net.x[idx] / 127.5 - 1.0, net.up, optimize=True).astype(np.float32)
        x = self.layer("patch_embed.proj", x.reshape(n, 3, 8, 16, 8, 16).transpose(0, 2, 4, 1, 3, 5).reshape(n, 64, 768), o, fault)
        return self.run(np.concatenate([np.broadcast_to(net.w["cls_token"], (n, 1, 192)), x], axis=1) + net.w["pos_embed"], o)


def vit_parts(log, run, e, X, seen):
    """Transformer, first chip. B: one tile of the patch embedding with a fault and both tiles of the classifier at both ages, development arrays. C: the classes of
    every case of the classifier from its stored inputs; a column of the patch embedding through the network on one batch of the images in use."""
    R18, s, c = c18.Run(E18), e["seed_base"], e["first_chip"][1]
    net, D = c18.Net(R18), R18.design()
    patches = lambda idx: np.concatenate([np.einsum("oi,ncij,pj->ncop", net.up, net.x[idx[i:i + 50]] / 127.5 - 1.0, net.up, optimize=True).astype(np.float32).reshape(-1, 3, 8, 16, 8, 16).transpose(0, 2, 4, 1, 3, 5).reshape(-1, 768) for i in range(0, len(idx), 50)])  # noqa: E731
    for i, name in ((2, "patch embedding"), (3, "classifier of the transformer")):
        x, n = X[i], MATRICES[i][1]
        z, dev = x.Z[0], net.devices(1, c, n)
        for b in sorted({v[0] for v in x.sites[0]})[:1 if i == 2 else None]:
            r0, c0, nr, nc = tiles_of(i)[b]
            cut, on = (slice(r0, r0 + nr), slice(c0, c0 + nc)), [j for j, v in enumerate(x.sites[0]) if v[0] == b]
            q, p, groups = float(D[n + ".step"][r0 // ROWS, c0]), D[n + ".probe"][r0:r0 + nr] / 127.0, np.nonzero(x.tile == b)[0]
            A = Tile(net.V[n][cut], [v[cut] for v in dev], lambda role: net.noise(1, c, n, role)[(slice(None), *cut)], q, p, (s, 1, i, 1, c, b), lambda k: (s, 2, i, 1, c, b, k), True)  # noqa: B023
            full = np.concatenate([A.V, np.clip(A.V.reshape(ROWS, -1, M).mean(axis=2), -1, 1)], axis=1)
            L = SignedLaw.__new__(SignedLaw)
            Law1712.__init__(L, SimpleNamespace(V=full, tp=A.tp, m=M, C=A.C, q=q, p=A.p), [(t, max(t / 2, 1.0)) for t in T], (s, 5, i, b), LAW_DRAWS)
            sites, first = [dict(g=x.sites[0][j][3] - groups[0], j1=(x.sites[0][j][2] - c0) % M, i1=x.sites[0][j][4], pol=x.sites[0][j][5]) for j in on], None
            for k in range(len(T)):
                if i == 2:
                    if k == 0:                                               # the inputs are the images
                        u, U = [np.clip(patches(net.images[a])[:, cut[0]] / np.float32(net.a[n]), -1, 1) * np.float32(127) for a in (2, 3)]
                        pu = (ss(s, 7, i, 1, c).integers(0, len(U) - 1000 + 1, (8, 1)) + np.arange(1000)).ravel()
                        xs, Xu = np.rint(u[ss(s, 4, i, 1, c).integers(0, len(u), STORED)]) / 127.0, np.rint(U[pu]) / 127.0
                        # the images are interpolated in 32 bits: an input within a few roundings of the edge between two codes can have the other code in the run
                        soft = (np.abs(U[pu] % 1 - 0.5) < IN_EDGE).any(axis=1).reshape(-1, 100).any(axis=1)
                        del u, U
                else:
                    f, rng = np.load(run / "partial" / f"free_vit_1_{c}_{k}.npz"), ss(s, 7, i, 1, c)
                    xs = (f["store"][ss(s, 4, i, 1, c).integers(0, len(f["store"]), STORED)] / 127.0)[:, cut[0]]
                    Xu = (f["use"][np.concatenate([np.resize(rng.permutation(len(f["use"])), 1000) for _ in range(8)])] / 127.0)[:, cut[0]]
                pad = lambda v: np.concatenate([v, np.zeros((len(v), ROWS - v.shape[1]))], axis=1).astype(float)  # noqa: E731
                o, _ = A.rebuild(k, pad(xs)[-TEST:], pad(Xu), sites, first)
                first = o["ms"] if first is None else first
                if i == 2:
                    o["edge"], o["edge_f"] = o["edge"] | soft[None, None, :, None], o["edge_f"] | soft[None, None, None, :, None]
                for key, what, at in (("ms", "mean squares", groups), ("healthy", "healthy windows", groups), ("faulty", "windows with the nine faults and the checksum faults", on), ("level", "levels of the test inferences", groups), ("level_f", "levels with a fault", on)):
                    seen.add(f"B {name}: {what}", o[key], z[f"{key}_{k}"][:, at], ROUND, {"healthy": o["edge"], "faulty": o["edge_f"]}.get(key, False))
                seen.add("B first layer and classifiers: variance of the law", L.variance(pad(xs), k), z[f"law_{k}"][b], LAW_TOL)
            if i == 3:
                d0, f = x.dev[0], np.load(run / "partial" / f"free_vit_0_{x.dev[0]}_0.npz")
                xs, rng = (f["store"][ss(s, 4, i, 0, d0).integers(0, len(f["store"]), STORED)] / 127.0)[:, cut[0]], ss(s, 7, i, 0, d0)
                Xu = (f["use"][np.concatenate([np.resize(rng.permutation(len(f["use"])), 100) for _ in range(40)])] / 127.0)[:, cut[0]]
                for d in range(min(2, x.D[0]["healthy"].shape[1])):
                    B_ = Tile(net.V[n][cut], None, None, q, p, (s, 1, i, 0, d0, b, d), lambda k: (s, 2, i, 0, d0, b, d), True)  # noqa: B023
                    seen.add(f"B {name}: windows of development arrays", B_.rebuild(0, pad(xs)[-TEST:], pad(Xu), [], None)[0]["healthy"], x.D[0]["healthy"][:, d][:, groups])
    # C: the last product of every case of the classifier, both ages
    n, x = "head", X[3]
    dev, q, p = net.devices(1, c, n), D[n + ".step"].astype(float), D[n + ".probe"] / 127.0
    for k, t in enumerate(T):
        pn = [[read_state(dev[j], dev[2 + j], a, net.noise(1, c, n, role)[j]) for j in (0, 1)] for a, role in ((max(t / 2, 1.0), 1 + 4 * k), (t, 2 + 4 * k))]
        g = pn[0][0] - pn[0][1]
        gain = net.reference(n, p) / float(np.abs(adc(np.array([p[r:r + ROWS] @ g[r:r + ROWS] for r in range(0, len(g), ROWS)]), q, 8) * q).sum())
        f = np.load(run / "partial" / f"free_vit_1_{c}_{k}.npz")
        ref, pred = last_product(f["use"], (pn[1][0] - pn[1][1]).astype(np.float32), pn[1], q, gain * net.a[n] * net.big[n] / (1 - GMIN), net.w[n + ".bias"], x.sites[0], 127)
        bad = int((ref != f["ref"]).sum()) + int((pred != f["pred"][:len(pred)]).sum())
        log.item(f"C classifier of the transformer, {t:g} t0: classes without a fault and of every case on every image, last product from the stored inputs", ref.size + pred.size, 0 if bad <= 1e-3 * pred.size else bad, None, f"{bad} differ, up to one in a thousand allowed (a sum at an edge)")
    # C: the whole network on the first batch of the images in use
    k, nb, x = R18.T.index(e["t_loss"]), e["batch"], X[2]
    chip = Chip18(SimpleNamespace(net=net, e18=R18, age=k, e={"t": e["t_loss"]}, tiles=net.tiles[1]), {m: D[m + ".step"].astype(float) for m in net.names}, c)
    f, idx = np.load(run / "partial" / f"loss_vit_use_{c}_0.npz"), net.images[3][:nb]
    f = {name: v if name == "cases" else v[..., :nb] for name, v in f.items()}     # a part holds several batches
    y = net.y[idx]
    log.item("C transformer: labels of the first batch of images in use", nb, int((y != f["label"]).sum()))
    s0, s1 = chip.scores(idx, 0), chip.scores(idx, 1)
    L0, L1, moved = lead(s0, y), lead(s1, y), f["pred_lead"].astype(float) - f["ref_lead"]
    j = int(np.argmax(rms(moved, axis=1)))
    v = x.sites[0][int(f["cases"][j]) // len(COLUMN)]
    fault = ("patch_embed.proj", v[1], v[2], COLUMN[int(f["cases"][j]) % len(COLUMN)], v[5])
    a, o = chip.scores(idx, 0, fault), chip.scores(idx, 1, fault)
    sizes(log, "C transformer, patch embedding, a column", [(lead(a, y) - L0, lead(o, y) - L1, moved[j])], (L0 - f["ref_lead"], L0 - L1))
    other = int((s0.argmax(axis=1) != f["ref"]).sum()) + int((a.argmax(axis=1) != f["pred"][j]).sum())
    log.item("C transformer: classes without a fault and with it", 2 * nb, other if other > 0.1 * 2 * nb else 0, None, f"{other} other, up to 10 % allowed")


def runs_any(y, L):
    """Share of the runs of ten windows in which a group reports. y: group x window x 2."""
    hit = ((y[..., 0] > L[0]) | (y[..., 1] > L[1])).any(axis=0)
    return hit.reshape(-1, SPANS[1]).any(axis=1).mean()


if __name__ == "__main__":
    sys.exit(main())
