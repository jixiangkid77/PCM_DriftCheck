#!/usr/bin/env python3
"""Independent check of an E17.11 run, written from experiments/E17.11/E17_11_protocol.md and the plan; the experiment code is not used.
Every number is computed again from the window sums, mean squares and widths of the law in the records of E17, E17.2, E17.6 and E18.

  A  plan against the protocol, hashed inputs of the run
  B  choices.csv: every choice of development chips once, its arrays, healthy windows reported and nine faults with limits of its own
  C  summary.csv: mean, lowest and highest value over the choices of one size, share of the choices above 1 %
  D  the rows of all eight chips against the tables of E17.6, E17.7 and E18

A window within rounding of its limit can fall to either side: every share is also computed with all limits raised and lowered by a few roundings to
32 bits, and a value between the two is accepted and counted.

    python experiments/E17.11/independent/e1711_check.py results/E17.11/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from itertools import combinations  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
from pcm_drift.provenance import same_version  # noqa: E402

# ---- the protocol ----
RUNS = {"E17": "results/E17/20261224_2358", "E17.2": "results/E17.2/20261225_1413", "E17.6": "results/E17.6/20261225_1704", "E18": "results/E18/20261228_0318"}
E177 = "results/E17.7/20261225_1816"                                         # the median on the chips 8 to 23
T, SIZES, SHARES, WIDTHS = [1.0, 1e2, 1e4, 1e6], [1, 2, 4, 8], {"full": 0.005, "half": 0.0025, "quarter": 0.00125}, ["law", "median"]
PARTS = {"resnet": ("layer1", "layer2", "layer3", "layer4"), "vit": ("qkv", "proj", "fc1", "fc2")}
CHIPS, LEVEL = 8, 0.01
EXACT = 1e-9                      # tables, 64 bits
LIMIT = 3e-7                      # four roundings to 32 bits; a window that is no further from its limit can fall to either side


# ---- items and tables ----
class Log:
    """Items of a check, printed and kept in the folder of the run."""

    def __init__(self):
        self.lines, self.bad, self.t0 = [], [], time.time()

    def say(self, x):
        self.lines.append(x)
        print(x, flush=True)

    def item(self, what, n, bad, most=None, note=""):
        self.say(f"{what:<118s} {n:>9d} values" + ("" if most is None else f", largest difference {most:.1e}") + f", {bad} differ {f'[{note}] ' if note else ''}{'PASS' if bad == 0 else 'FAIL'}")
        if bad:
            self.bad.append(what)

    def end(self, run):
        self.say(f"({time.time() - self.t0:.0f} s)")
        self.say(f"OVERALL {'FAIL' if self.bad else 'PASS'}")
        (run / "independent_check.txt").write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        return int(bool(self.bad))


def compare(log, what, mine, old, tol=EXACT, relative=False):
    """Values of the check against those of the run; one that is not a number differs."""
    mine, old = np.asarray(mine, float), np.asarray(old, float)
    if mine.shape != old.shape or not mine.size:
        log.item(what, mine.size, max(abs(mine.size - old.size), 1), None, f"shapes {mine.shape} and {old.shape}")
        return
    d = np.abs(mine - old) / (np.maximum(np.abs(mine), 1e-12) if relative else 1.0)
    log.item(what, d.size, int((~(d <= tol)).sum()), float(np.nanmax(d)))


def between(log, what, val, old, tol=EXACT):
    """Values of a table against those with every limit raised, as it is, and lowered (first axis of val)."""
    val, old = np.asarray(val, float), np.asarray(old, float)
    if val.shape[1:] != old.shape or not old.size:
        log.item(what, old.size, max(old.size, 1), None, f"shapes {val.shape[1:]} and {old.shape}")
        return
    d = np.abs(val[1] - old)
    off = ~(d <= tol)
    soft = off & (old >= val.min(axis=0) - tol) & (old <= val.max(axis=0) + tol)
    log.item(what, old.size, int((off & ~soft).sum()), float(np.nanmax(d)), f"{int(soft.sum())} from a window at its limit" if soft.any() else "")


def table(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rows_once(log, what, rows, want):
    """Counts rows that are missing, twice or do not belong there."""
    log.item(what, len(want), len(set(rows) ^ set(want)) + len(rows) - len(set(rows)))


def plan_of(path):
    return json.loads((path / "config.json").read_text(encoding="utf-8"))["plan"]


def hashes(log, cfg, smoke):
    """Files that the run read; a short run may precede the last change of a program or a protocol."""
    h = {k: v for k, v in cfg["input_sha256"].items() if not smoke or k.startswith(("results/", "data/"))}
    log.item("A hashed inputs of the run equal the files or a version of them in the history" + (" (data only)" if smoke else ""), len(h), sum(not same_version(REPO, k, v) for k, v in h.items()))


# ---- windows and limits ----
def smallest(v, share):
    """Smallest value that at most this share of the values exceed."""
    v = np.sort(v, axis=None)
    return v[max(v.size - math.floor(share * v.size + 1e-9), 1) - 1]


class Above:
    """Share of the windows above one of two limits, for many pairs of limits (rows of L)."""

    def __init__(self, L):
        self.L, self.back = np.unique(np.asarray(L, float), axis=0, return_inverse=True)
        self.lo, self.hi, self.back = self.L.min(axis=0), self.L.max(axis=0), self.back.ravel()

    def __call__(self, a, b, near=0.0):
        """a, b: the two sums of every window; near: all limits raised by this share."""
        (l0, l1), (h0, h1), L, a, b = self.lo * (1 + near), self.hi * (1 + near), self.L * (1 + near), a.ravel(), b.ravel()
        every = (a > h0) | (b > h1)                                          # above every pair of limits
        some = ~every & ((a > l0) | (b > l1))                                # above some of them
        n = ((a[some][:, None] > L[:, 0]) | (b[some][:, None] > L[:, 1])).sum(axis=0)
        return (n + every.sum())[self.back] / a.size


def median_growth(ms):
    """Median over the groups of a tile of the growth of the spread since t0: age x chip."""
    return np.median(np.sqrt(ms / ms[:1]), axis=-1)


def resnet():
    """Development windows (chip x values x 2) with their part, records of the evaluation, weights of the tiles for the faults, shares of the parts."""
    r = REPO / RUNS["E17"]
    p, J = plan_of(r), json.loads((r / "partial" / "blocks.json").read_text(encoding="utf-8"))
    arm, rule, of = [a[0] for a in p["arms"]].index("timed"), [a[0] for a in p["rules"]].index("p1_shrunk"), lambda s: [b[0].split(".")[0] for b in J["blocks"][s]]
    dev = [(s, np.load(r / "records" / f"cal_{b}.npz")["cal"][arm, rule, ..., :2].reshape(CHIPS, -1, 2)) for b, s in enumerate(of("dev"))]
    use, layer = [], [b[0] for b in J["blocks"]["use"]]
    for b, s in enumerate(of("use")):
        z = [np.load(REPO / RUNS[k] / "records" / f"tile_{b}.npz") for k in ("E17.2", "E17.6")]                     # centre: zero, probe; law: inputs of t0, of the renewal
        h, f, ms, rho = [np.concatenate([y[k][at] for y in z], axis=1) for k, at in (("healthy", 1), ("faulty", 1), ("ms", 1), ("rho", (1, 1)))]
        use.append((s, h, f, ms, rho, np.concatenate([y["group"] for y in z])))
    weight, checks = np.array([J["tiles"][x] / layer.count(x) for x in layer]), np.array([J["checks"][s] for s in PARTS["resnet"]], float)
    return dev, use, weight, checks / checks.sum(), plan_of(REPO / RUNS["E17.2"])["faults"]


def transformer():
    r, kinds = REPO / RUNS["E18"], PARTS["vit"]
    names, checks, weight = [], dict.fromkeys(kinds, 0.0), []
    for x in table(r / "network.csv"):
        k = x["matrix"].split(".")[-1]
        if x["matrix"].startswith("blocks."):
            checks[k] += math.ceil(int(x["rows"]) / 128) * int(x["columns"]) / 16 * int(x["inferences_per_image"])
            names.append((k, int(x["development_tiles"]), int(x["evaluation_tiles"])))
            weight += [int(x["full_tiles"]) / names[-1][2]] * names[-1][2]                            # full tiles of the matrix over those that are evaluated
    of = [[k for k, *n in names for _ in range(n[s])] for s in (0, 1)]
    dev = [(k, np.load(r / "records" / f"dev_{b}.npz")["healthy"][0, 0].reshape(CHIPS, -1, 2)) for b, k in enumerate(of[0])]
    use = []
    for b, k in enumerate(of[1]):
        z = np.load(r / "records" / f"use_{b}.npz")
        use.append((k, z["healthy"][0], z["faulty"][0], z["ms"][0], z["rho"][0], z["group"]))
    c = np.array([checks[k] for k in kinds])
    return dev, use, np.array(weight), c / c.sum(), plan_of(r)["faults"]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log = Path(sys.argv[1]).resolve(), Log()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke, sizes = P["e17_11"], P["smoke"], P["sizes"]
    # A
    log.item("A plan: runs, ages, shares, widths, development chips, level, sizes", 7, (P["runs"] != list(RUNS.values())) + (e["t"] != T) + (P["shares"] != SHARES) + (P["widths"] != WIDTHS)
             + (e["chips"] != CHIPS) + (e["level"] != LEVEL) + (not set(sizes) <= set(SIZES) if smoke else sizes != SIZES))
    hashes(log, cfg, smoke)
    # B
    C, S = table(run / "choices.csv"), table(run / "summary.csv")
    choices = [c for n in sizes for c in combinations(range(CHIPS), n)]
    want, arrays = {}, {}
    for net, get in (("resnet", resnet), ("vit", transformer)):
        dev, use, weight, share, faults = get()
        nine = [i for i, f in enumerate(faults) if f == "data_line_open" or f.startswith("adc_")]
        parts = PARTS[net]
        arrays[net] = len(dev)
        log.item(f"B {net}: development tiles, evaluated arrays, nine faults", 3, (len(dev) != {"resnet": 70, "vit": 84}[net]) + (sum(len(x[5]) for x in use) != {"resnet": 976, "vit": 672}[net]) + (len(nine) != 9))
        for limits, a in SHARES.items():
            L = {s: np.array([[smallest(np.concatenate([v[list(c), :, j] for k, v in dev if k == s]), a) for j in (0, 1)] for c in choices], float) for s in parts}
            above = {s: Above(x) for s, x in L.items()}
            for width in WIDTHS:
                h, d = [np.empty((3, len(T), len(use), len(choices))) for _ in range(2)]
                for b, (s, healthy, faulty, ms, rho, group) in enumerate(use):
                    k = rho if width == "law" else median_growth(ms)
                    for i in range(len(T)):
                        x, y = healthy[i].astype(float) / k[i][:, None, None, None], faulty[i][:, :, nine].astype(float) / k[i][:, None, None, None]
                        x[..., 1] /= k[i][:, None, None]
                        y[..., 1] /= k[i][:, None, None]
                        for m, near in enumerate((LIMIT, 0.0, -LIMIT)):
                            h[m, i, b], d[m, i, b] = above[s](x[..., 0], x[..., 1], near), above[s](y[..., 0], y[..., 1], near)
                of = np.array([x[0] for x in use])
                rate = sum(q * h[:, :, of == s].mean(axis=2) for s, q in zip(parts, share))
                found = np.einsum("mibc,b->mic", d, weight / weight.sum())
                for i, t in enumerate(T):
                    want |= {(net, " ".join(map(str, c)), limits, width, t): (rate[:, i, n], found[:, i, n]) for n, c in enumerate(choices)}
    key = lambda x: (x["network"], x["chosen"], x["limits"], x["width"], float(x["t_rel"]))  # noqa: E731
    rows_once(log, "B choices.csv: every choice, share, width and age once", [key(x) for x in C], want)
    C = [x for x in C if key(x) in want]
    size = [(len(x["chosen"].split()), len(x["chosen"].split()) * arrays[x["network"]]) for x in C]
    compare(log, "B choices.csv: development chips and arrays", size, [[float(x["development_chips"]), float(x["arrays"])] for x in C])
    for j, (c, what) in enumerate((("windows_reported", "healthy windows reported over the network"), ("nine_tiles", "nine faults"))):
        for net in PARTS:
            R = [x for x in C if x["network"] == net]
            between(log, f"B choices.csv, {net}: {what}", np.array([want[key(x)][j] for x in R]).T, [float(x[c]) for x in R])
    # C
    group, val = {}, []
    for (net, chosen, *k), v in want.items():
        group.setdefault((net, len(chosen.split()), *k), []).append(v)
    key = lambda x: (x["network"], int(x["development_chips"]), x["limits"], x["width"], float(x["t_rel"]))  # noqa: E731
    rows_once(log, "C summary.csv: every size, share, width and age once", [key(x) for x in S], group)
    S = [x for x in S if key(x) in group]
    compare(log, "C summary.csv: arrays and choices", [[k[1] * arrays[k[0]], math.comb(CHIPS, k[1])] for k in map(key, S)], [[float(x["arrays"]), float(x["choices"])] for x in S])
    for x in S:
        r, f = np.moveaxis(np.array(group[key(x)]), 0, -1)                       # raised, as it is, lowered x choices
        val.append([r.mean(axis=1), r.min(axis=1), r.max(axis=1), (r > LEVEL).mean(axis=1), f.mean(axis=1), f.min(axis=1), f.max(axis=1)])
    for j, c in enumerate(("mean", "lowest", "highest", "choices_above_level", "nine_mean", "nine_lowest", "nine_highest")):
        between(log, f"C summary.csv: {c}", np.array(val)[:, j].T, [float(x[c]) for x in S])
    # D
    mine = {(x["network"], x["limits"], x["width"], float(x["t_rel"])): (float(x["windows_reported"]), float(x["nine_tiles"])) for x in C if int(x["development_chips"]) == CHIPS}
    law = {"probe_law": "law"}
    others = [("E17.6, law, limits full and half", RUNS["E17.6"], 0, "rates", "windows_reported", lambda x: x["chips"] == "all" and x["part"] == "network" and ("resnet", x["limits"], law.get(x["rule"]), float(x["t_rel"]))),
              ("E17.6, law, limits full and half", RUNS["E17.6"], 1, "nine", "nine_tiles", lambda x: x["chips"] == "all" and ("resnet", x["limits"], law.get(x["rule"]), float(x["t_rel"]))),
              ("E17.7, law and median, limits full", E177, 0, "rates", "windows_reported", lambda x: x["tiles"] == "all" and x["part"] == "network" and ("resnet", "full", x["width"], float(x["t_rel"]))),
              ("E18, law and median, every limit", RUNS["E18"], 0, "rates", "windows_reported", lambda x: x["part"] == "network" and ("vit", x["limits"], x["rule"], float(x["t_rel"]))),
              ("E18, law and median, every limit", RUNS["E18"], 1, "nine", "nine", lambda x: ("vit", x["limits"], x["rule"], float(x["t_rel"])))]
    for what, r, j, name, c, k in others:
        X = [(mine[k(x)][j], float(x[c])) for x in table(REPO / r / f"{name}.csv") if k(x) in mine]
        compare(log, f"D eight chips, {name}.csv of {what}", [x for x, _ in X], [x for _, x in X], 2e-6 if name == "rates" else 2e-5)
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
