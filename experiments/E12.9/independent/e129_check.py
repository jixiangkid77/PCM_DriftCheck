#!/usr/bin/env python3
"""Independent check of an E12.9 run, written from experiments/E12.9/E12_9_protocol.md, those of E12.7 and E12.8, and the plan; the experiment code is not used.
Arrays, renewals, faults and test reads are those of the checks of E17, E12.3, E12.4 and E12.6.

  A  hashed inputs of the run, its plan; limits per stage at the full, the half and the quarter share from the development records of E17; limits.csv
  B  arrays (--arrays for more or fewer) spread over the tiles, on the chips 4 to 15 that E12.8 did not have, rebuilt with every policy and age: reports without a
     fault; first report, catch and verifications of every fault; every error that ends. Whole images without a fault: two parts, on chip 8 and on an earlier chip, carried
     through a network of its own, counts of every rule for every third tile. Rounding travels through the layers, so that single counts can differ
  C  R0: the chips 0 to 3 against the records of E12.8 and E12.7, whole images on the chips 0 to 7 against E12.7; first report, catch and count fit together
  D  found.csv, cost.csv, bursts.csv and images.csv from the records, with intervals
  E  primary.csv

    python experiments/E12.9/independent/e129_check.py results/E12.9/<runstamp> [--arrays 61]"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / n / "independent") for n in ("E17", "E12.3", "E12.4", "E12.6")]
import e17_check as c17  # noqa: E402
from e17_check import M, draws, ss, table  # noqa: E402
from e123_check import World  # noqa: E402
from e124_check import groups, kept, reports  # noqa: E402
from e126_check import Noisy, broken  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

# ---- the protocol ----
RUNS = {"E17": "20261224_2358", "E17.2": "20261225_1413", "E12.3": "20261225_0145", "E12.4": "20261225_0541", "E12.6": "20261225_0833", "E12.7": "20261225_1731", "E12.8": "20261227_0122"}
FULL = {"seed_base": 20261352, "chips": 16, "t": [1.0, 1e2, 1e4, 1e6], "t_images": [1.0, 1e2, 1e4], "image_chips": 9, "n_boot": 1000}
ALWAYS = {"alpha_equal": 0.01, "horizon": [100, 1000, 7000], "quantiles": [0.5, 0.9], "t_primary": 1e4, "level": 0.95}
# centre, limits (rule of E17 and the part of its share), width in use, factor for equal shares, third limit
RULES = {"constant": ("none", 1, "t0", False, False), "sums": ("p1", 1, "law", False, False), "constant_equal": ("none", 1, "t0", True, False), "sums_equal": ("p1", 1, "law", True, False),
         "band": ("p1", 1, "law", False, True), "half": ("p1", 2, "law", False, True), "quarter": ("p1", 4, "law", False, False), "median_quarter": ("p1", 4, "median", False, False),
         "band_quarter": ("p1", 4, "law", False, True)}
POLICIES = ["constant", "sums", "constant_equal", "sums_equal", "band", "half", "tests", "quarter", "median_quarter", "band_quarter"]
SHARES = (0.005, 0.005, 0.001)                                               # running sum, sum of squares, one inference
FAULTS = ["data_line_open", "data_line_half", "data_dead", "data_short", "data_group8_stuck", "adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1", "adc_5_0", "adc_5_1", "adc_4_0", "adc_4_1",
          "offset_8", "checksum_line_open", "checksum_device_stuck"]
COSTLY, ERRORS, BURSTS = ["adc_7_0", "adc_6_1"], ["flip_7", "flip_6"], [1, 5, 10, 20, 50, 100, 200]
STEP, VERIFY, REFS = 16, 8, (85, -86)                                        # inferences between two test reads; recomputed ones; codes of the test reads
LATE, NOT, NONE = 1e12, 2e12, 3e12                                           # numbers for the words of the tables
WATCHED = {"images": ("online_p1", "band", "quarter"), "half": ("online_p1", "band", "half")}         # rules on whole images, per kind of record
IMAGES = {"online_p1": (1, "measured", False), "band": (1, "law", True), "half": (2, "law", True), "quarter": (4, "law", True)}            # part of the share, width, third limit
DELAY = 1000                                                                 # inferences between the two checks of a group that is declared faulty
EXACT, SINGLE = 1e-8, 1e-6
FEW = 0.05, 2                                                                # whole images: share of the counts that rounding of the inputs can change, and by how much at most (check of E12.7)


class Log:
    def __init__(self, path):
        self.file, self.bad = open(path, "w", encoding="utf-8"), []

    def say(self, x):
        print(x, flush=True)
        print(x, file=self.file, flush=True)

    def item(self, what, n, bad, largest=None):
        d = "" if largest is None else f"largest difference {largest:.1e}, "
        self.say(f"{what:<112s} {n:>9d} values, {d}{int(bad)} differ {'FAIL' if bad else 'PASS'}")
        if bad:
            self.bad.append(what)

    def close(self, what, mine, old, tol=EXACT):
        a, b = np.asarray(mine, float).ravel(), np.asarray(old, float).ravel()
        if a.size != b.size:
            return self.item(what, a.size, abs(a.size - b.size))
        d = np.abs(a - b) / np.maximum(1.0, np.abs(a))
        self.item(what, a.size, (~(d <= tol)).sum(), d.max() if d.size else 0.0)


def plan_of(k):
    return json.loads((REPO / "results" / k / RUNS[k] / "config.json").read_text(encoding="utf-8"))["plan"]


def record(k, name):
    with np.load(REPO / "results" / k / RUNS[k] / "records" / f"{name}.npz") as z:
        return {x: z[x] for x in z.files}


def top(v, a):
    """Smallest value with at least 1 - a of the values up to it."""
    v = np.sort(v, axis=None)
    return float(v[math.ceil(round((1 - a) * v.size, 7)) - 1])


def spread(ms):
    return np.sqrt((ms + ms.mean(axis=-1, keepdims=True)) / 2)


class Run:
    def __init__(self, path):
        self.path, self.cfg = path, json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.P, self.e = self.cfg["plan"], self.cfg["plan"]["e12_9"]
        self.T, self.chips, self.tiles, self.smoke = self.e["t"], self.e["chips"], self.P["tiles"], self.P["smoke"]
        self.p17, self.p172, self.p123, self.p126, self.p127 = (plan_of(k) for k in ("E17", "E17.2", "E12.3", "E12.6", "E12.7"))
        self.s5 = json.loads((REPO / "results" / "E12.5" / self.p126["e12_5_run"] / "config.json").read_text(encoding="utf-8"))["plan"]["e12_5"]["seed_base"]
        self.r17 = REPO / "results" / "E17" / RUNS["E17"]
        J = json.loads((self.r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
        self.J, self.bd, self.bu = J, J["blocks"]["dev"], J["blocks"]["use"]
        self.arm, self.names = [a[0] for a in self.p17["arms"]].index("timed"), [r[0] for r in self.p17["rules"]]
        self.stage = [b[0].split(".")[0] for b in self.bu]
        self.stages = [s for s in c17.STAGES if s in {self.stage[b] for b in self.tiles}]
        self.parts = [(c, i, s) for c in range(self.e["image_chips"]) for i in range(len(self.e["t_images"])) for s in range(self.P["segments"])]
        self.R = {}
        for b in self.tiles:
            with np.load(path / "records" / f"tile_{b}.npz") as z:
                self.R[b] = {k: z[k] for k in z.files}
        self.at = [self.p172["e17_2"]["t"].index(t) for t in self.T]          # the same four ages in E17 and E17.2
        self.N = self.p17["e15"]["eval_runs"][0] * self.p17["e15"]["eval_runs"][1]

    def law(self, b, d):
        """Width of the law over that of t0 for the centre at the probe, every age of the run."""
        r = record("E17.2", f"law_{b}")["rho17"][self.arm, 1, 1, :, d] if d < 8 else record("E17.2", f"tile_{b}")["rho"][1, 1, :, d - 8]
        return r[self.at]

    def counts(self, kind, c, i, s):
        """Whole images: tile x rule x group x (inferences, reports, first check failed, declared faulty)."""
        with np.load(self.path / "records" / f"{kind}_{c}_{i}_{s}.npz") as z:
            return z["counts"]

    def codes(self, d):
        return np.load(self.r17 / "partial" / f"use_{d}.npz" if d < 8 else REPO / "results" / "E17.2" / RUNS["E17.2"] / "partial" / f"chip_{d}.npz")


# ---- A ----
def check_plan(R, L):
    known = {k: v for k, v in R.cfg["input_sha256"].items() if not R.smoke or k.startswith(("data", "results", "src"))}
    L.item("A hashed inputs of config.json equal the files or a version of them in the history", len(known), sum(not (v and same_version(REPO, k, v)) for k, v in known.items()))
    want = ALWAYS | ({} if R.smoke else FULL)
    x = [R.P["policies"] == POLICIES, R.P["faults"] == FAULTS, R.P["costly"] == COSTLY, R.P["burst_faults"] == ERRORS, R.P["bursts"] == BURSTS, all(R.P["runs"].get(k) == v for k, v in RUNS.items()),
         R.smoke or R.tiles == list(range(len(R.bu))), R.smoke or [R.P["images"], R.P["segments"]] == [1000, 4]]
    L.item("A plan: seed, chips, ages, shares, horizons, replicates; policies, faults, errors, source runs, tiles", len(want) + len(x), sum(R.e[k] != v for k, v in want.items()) + x.count(False))
    bad, nT = 0, len(R.T)
    for b in R.tiles:
        K = R.bu[b][3] // M
        shape = {"reports": (nT, R.chips, len(POLICIES), K), "burst": (nT, R.chips, len(ERRORS), len(BURSTS), 8, len(POLICIES))} | {k: (nT, R.chips, len(FAULTS), len(POLICIES)) for k in ("first", "caught", "verified")}
        bad += len(set(shape) ^ set(R.R[b])) + sum(R.R[b][k].shape != v for k, v in shape.items() if k in R.R[b])
    half = [x for x in R.parts if R.smoke or x[0] >= 8]                       # `half` on the chips 0 to 7 comes from E12.7
    there = {x.name for x in (R.path / "records").iterdir()} ^ {f"tile_{b}.npz" for b in R.tiles} ^ {"{}_{}_{}_{}.npz".format(k, *x) for k, v in (("images", R.parts), ("half", half)) for x in v}
    L.item("A records: one of every tile, shapes", len(R.tiles), bad + len(there))
    if R.chips > 8:                                                          # the widths of the law of both runs, as the run has put them together
        d, n = 0.0, 0
        for f in sorted((R.path / "chips" / "law" / "records").glob("law_*.npz")):
            b = int(f.stem.split("_")[1])
            with np.load(f) as z:
                x = z["rho17"][R.arm, 1, 1]
            y = np.concatenate([record("E17.2", f"law_{b}")["rho17"][R.arm, 1, 1], record("E17.2", f"tile_{b}")["rho"][1, 1]], axis=1)
            d, n = max(d, float(np.abs(x[:, :16] - y).max())), n + y.size
        L.item("A widths of the law that the run has put together for its chips: those of E17 and E17.2", n, d > 0 or not n, d)


def limits(R, L):
    """Limits per centre, part of the share and stage; factors for equal shares per centre, stage and age."""
    cal, sd = [record("E17", f"cal_{b}")["cal"][R.arm] for b in range(len(R.bd))], [b[0].split(".")[0] for b in R.bd]
    lim = {}
    for s in R.stages:
        for o, rule in (("none", "none_shrunk"), ("p1", "p1_shrunk")):
            v = np.concatenate([cal[b][R.names.index(rule)].reshape(-1, 3) for b in range(len(R.bd)) if sd[b] == s])
            for part in (1, 2, 4):
                lim[o, part, s] = [top(v[:, m], a / part) for m, a in enumerate(SHARES)]
    old = {(r["rule"], r["stage"]): r for r in table(R.r17 / "limits.csv") if (r["arm"], r["limits"]) == ("timed", "stage")}
    half = {r["stage"]: r for r in table(REPO / "results" / "E12.7" / RUNS["E12.7"] / "limits.csv") if r["limits"] == "half"}
    mine = [x for s in R.stages for k in (("none", 1), ("p1", 1), ("p1", 2)) for x in lim[*k, s]]
    was = [float(r[c]) for s in R.stages for r, cs in ((old["none_shrunk", s], ("running_sum", "sum_of_squares", "one_inference")), (old["p1_shrunk", s], ("running_sum", "sum_of_squares", "one_inference")),
                                                       (half[s], ("sum", "squares", "one"))) for c in cs]
    L.close("A limits at the full and the half share: those of E17 and E12.7", mine, was, SINGLE)
    over, H = {}, {b: record("E17.2", f"tile_{b}") for b in range(len(R.bu))}
    for s in R.stages:
        for o, c in enumerate(("none", "p1")):
            for i, t in zip(R.at, R.T):
                v = []
                for b, z in H.items():
                    if R.stage[b] == s:
                        w, x = z["rho"][1, 1, i][:, None, None] if o else 1.0, z["healthy"][o, i].astype(float)
                        v.append(np.maximum(x[..., 0] / w / lim[c, 1, s][0], np.sqrt(x[..., 1] / lim[c, 1, s][1]) / w))       # the factor belongs to the width
                over[c, s, t] = top(np.concatenate(v), R.e["alpha_equal"])
    rows = {(r["stage"], r["policy"], float(r["t_rel"])): r for r in table(R.path / "limits.csv")}
    want = {(s, p, t): [over[c, s, t], *lim["p1", 4, s]] for s in R.stages for p, c in (("constant", "none"), ("sums", "p1")) for t in R.T}
    L.item("A limits.csv: one row for every stage, rule and age", len(want), len(set(want) ^ set(rows)))
    k = [x for x in want if x in rows]
    L.close("A limits.csv: factors for equal shares, limits at the quarter share", [want[x] for x in k], [[float(rows[x][c]) for c in ("factor", "quarter_sum", "quarter_squares", "quarter_one")] for x in k], SINGLE)
    return lim, over


# ---- B ----
class Chip:
    """An array with everything that the policies see of it."""

    def __init__(self, R, net, des, b, d, lim, over):
        self.R, self.b, self.d, self.lim, self.over = R, b, d, lim, over
        self.W, self.U, self.law = World(net, des, R.bu, "use", b, d, R.p17["e17"]["seed_base"]), R.codes(d), R.law(b, d)
        self.A, self.st, self.fp = self.W.A, self.W.st, self.W.fp
        self.A.__class__ = Noisy
        c3 = R.p123["e12_3"]
        r = ss(c3["seed_base"], 4, b, d)
        r.integers(0, c3["period_check"], self.A.K), r.integers(0, c3["period_probe"]), [r.integers(0, w) for w in c3["bit_windows"]]                      # phases of other policies of E12.3
        self.onset, r = int(r.integers(0, 1000)), ss(R.s5, 4, b, d)                                                                                    # errors: those of E12.5
        self.starts = [r.integers(0, 1000 - n + 1, 8) + 1000 * np.arange(8) for n in BURSTS]
        self.reads = np.arange(int(ss(R.p126["e12_6"]["seed_base"], 5, b, d, 3 * STEP).integers(STEP)), R.N, STEP)
        tab = lambda k, name: {x["stage"]: x for x in table(REPO / "results" / k / RUNS[k] / f"{name}.csv") if float(x.get("noise", 0)) == 0}  # noqa: E731
        t, self.far = tab("E12.3", "tolerances")[self.st], tab("E12.6", "limits")[self.st]
        self.one, self.many, self.first = float(t["one"]), float(t["many"]), None

    def age(self, i):
        """The renewal and the read state in use at the age i."""
        R, A, c3, t = self.R, self.A, self.R.p123["e12_3"], self.R.T[i]
        nl, corr = R.p17["e15"]["n_learn"], R.p172["e17_2"]["corr"]
        rng = ss(c3["seed_base"], 3, self.b, self.d, c3["t"].index(t) if t in c3["t"] else len(c3["t"]))
        Xs, self.X, self.t = self.U[f"store_{R.at[i]}_{self.b}"] / 255.0, self.U[f"use_{R.at[i]}_{self.b}"] / 255.0, t
        self.k = k = self.W.renew(max(t / 2, 1.0), Xs[:nl], Xs[nl:], rng, corr)
        self.S = A.state(t, rng.standard_normal((2,) + A.gp.shape))
        self.first = self.first or {o: k["ms"][o] for o in ("none", "p1")}
        s0 = spread(self.first["p1"])
        self.width = {("none", "t0"): spread(self.first["none"]), ("p1", "law"): s0 * self.law[i], ("p1", "median"): s0 * np.median(np.sqrt(k["ms"]["p1"] / self.first["p1"]))}

    def see(self, f):
        """Residuals over their width, squared errors of the columns, and which test reads tell, with the fault f."""
        A, k, j = self.A, self.k, self.fp["g"] * M + self.fp["j1"]
        cd, ck = A.with_fault(self.X, self.S, f, self.fp, 0.0)
        y, y0 = A.with_fault(A.p[None], self.S, f, self.fp, 0.0)[0][0].astype(float), k["y"]
        tell = [(np.abs(y - (y @ y0) / (y0 @ y0) * y0) / np.abs(y0).mean()).reshape(A.K, M).max(axis=1) > float(self.far[f"spread_{3 * STEP}_{self.t:g}"])]
        for ref in REFS:
            c = np.full(A.C, ref)
            c[j] = broken(c[j:j + 1], f)[0] if f else ref
            tell.append((np.abs(c - ref) > 4).reshape(A.K, M).any(axis=1))
        parts = A.parts(cd, ck)
        r = {o: A.z(o, self.X, *parts, k, slice(None)) for o in ("none", "p1")}
        return {w: r[w[0]] / x for w, x in self.width.items()}, self.W.err(self.X, cd, ck, k["kap"]) ** 2, np.array(tell)

    def play(self, v, h, g, on):
        """Reports of a group under every policy as (inference, inferences recomputed after it), and a test whether the verification of one fails. The fault is there where `on` is."""
        cols, N, out = groups(self.A)[g], self.R.N, {}
        E, er = np.where(on[:, None], v[1][:, cols], h[1][:, cols]), self.k["e"][cols]
        for p, (o, part, wide, equal, one) in RULES.items():
            z, l_ = np.where(on, v[0][o, wide][:, g], h[0][o, wide][:, g]), self.lim[o, part, self.st]
            a = self.over[o, self.st, self.t] if equal else 1.0
            out[p] = [(j, VERIFY) for j in reports(z, (a * l_[0], a * a * l_[1]))] + [(int(j), 0) for j in np.nonzero(np.abs(z) > l_[2])[0] if one]
        out["tests"] = [(int(j), VERIFY) for q, j in enumerate(self.reads) if (v if on[j] else h)[2][q % 3, g]]

        def fails(j, w):
            if not w:
                return bool((np.sqrt(E[j]) > self.one * er).any())
            a = min(j + 1, N - VERIFY)
            return bool((np.sqrt(E[a:a + VERIFY].mean(axis=0)) > self.many * er).any())
        return [out[p] for p in POLICIES], fails


def check_arrays(R, L, which, lim, over):
    net, des = c17.Net(), np.load(R.r17 / "partial" / "design.npz")
    n = {k: [0, 0, 0] for k in ("reports", "first", "caught", "verified", "burst")}

    def note(k, a, b):
        d = np.abs(np.asarray(a, int) - np.asarray(b, int))
        n[k] = [n[k][0] + d.size, n[k][1] + int((d > 0).sum()), max(n[k][2], int(d.max()))]
    last = R.e["horizon"][-1]
    for b, d in which:
        C, F, g = Chip(R, net, des, b, d, lim, over), R.R[b], None
        g, N = C.fp["g"], R.N
        for i in range(len(R.T)):
            C.age(i)
            h = C.see("")
            note("reports", np.array([[len(r) for r in C.play(h, h, x, np.ones(N, bool))[0]] for x in range(C.A.K)]).T, F["reports"][i, d])
            for fi, f in enumerate(FAULTS):
                r, fails = C.play(C.see(f), h, g, np.arange(N) >= C.onset)
                for p, x in enumerate(r):
                    x = sorted((y for y in x if y[0] >= C.onset), key=lambda y: (y[0] + y[1], y[0]))             # in the order in which the verifications end
                    end = [(j + w - C.onset, fails(j, w)) for j, w in x]
                    m = next((m for m, y in enumerate(end) if y[1]), None)
                    c = -1 if m is None else end[m][0]
                    note("first", min(j for j, _ in x) - C.onset if x else -1, F["first"][i, d, fi, p])
                    note("caught", c, F["caught"][i, d, fi, p])
                    note("verified", m + 1 if 0 <= c <= last else sum(y[0] <= last for y in end), F["verified"][i, d, fi, p])
            for fi, f in enumerate(ERRORS):
                v = C.see(f)
                for li, (n_, starts) in enumerate(zip(BURSTS, C.starts)):
                    on = np.zeros(N, bool)
                    on[(starts[:, None] + np.arange(n_)).ravel()] = True
                    r, fails = C.play(v, h, g, on)
                    note("burst", [[any(s <= j < s + n_ and fails(j, w) for j, w in x) for x in r] for s in starts], F["burst"][i, d, fi, li])
    where = f"B {len(which)} arrays of {len({x[0] for x in which})} tiles, chips {min(x[1] for x in which)} to {max(x[1] for x in which)}"
    for k, what in (("reports", "reports without a fault"), ("first", "time of the first report"), ("caught", "time of the catch"), ("verified", "verifications"), ("burst", "errors that end")):
        L.item(f"{where}: {what}, every policy and age", n[k][0], n[k][1], n[k][2])


def check_images(R, L, which, lim):
    """Counts of the groups on whole images. which: chip, number of the age and part."""
    net, des, p4 = c17.Net(), np.load(R.r17 / "partial" / "design.npz"), plan_of("E12.4")["e12_4"]
    order = ss(20261236, 1).permutation(len(net.y))
    ranges, s4, s17, T, T17 = c17.Ranges(net, order[:500], R.p17["e17"]["n_store"]), p4["seed_base"], R.p17["e17"]["seed_base"], R.e["t_images"], R.p17["e17"]["t"]
    nl, corr, tiles = R.p17["e15"]["n_learn"], R.p172["e17_2"]["corr"], R.tiles if R.smoke else R.tiles[1::3]
    many = {r["stage"]: float(r["many"]) for r in table(REPO / "results" / "E12.3" / RUNS["E12.3"] / "tolerances.csv")}
    one = {r["stage"]: float(r["one"]) for r in table(REPO / "results" / "E12.3" / RUNS["E12.3"] / "tolerances.csv")}
    stored = {r["stage"]: float(r["stored"]) for r in table(REPO / "results" / "E12.4" / RUNS["E12.4"] / "tolerances.csv")}
    size = R.P["images"] // R.P["segments"]
    for c, i, s in which:
        t, i17, U = T[i], T17.index(T[i]), R.codes(c)
        first = p4["first_image"] + (c * R.P["images"] + s * size) % p4["pool"]                       # the chips take the images of the pool in turn
        gain, G, X = c17.gain_of(ranges, c17.chip_state(net, (s17, 9, 1, c), max(t / 2, 1.0), 1 + 2 * i17)), c17.chip_state(net, (s17, 9, 1, c), t, 2 + 2 * i17), {b: [] for b in tiles}

        def tap(n, inp):
            on = [b for b in tiles if R.bu[b][0] == n]
            if on:
                u = net.cols(n, inp)[0]
                for b in on:
                    X[b].append(np.rint(np.clip(u[:, R.bu[b][1]:R.bu[b][1] + 128] / ranges.a[n], 0, 1) * 255).astype(np.uint8))  # noqa: B023
        for j in range(first, first + size, 50):
            net.run(net.x(order[j:min(j + 50, first + size)]), c17.analog(net, ranges, G, gain, tap))
        kinds = [k for k in WATCHED if (R.path / "records" / f"{k}_{c}_{i}_{s}.npz").exists()]
        rec, n = {k: R.counts(k, c, i, s) for k in kinds}, {k: [0, 0, 0] for k in kinds}
        for b in tiles:
            W = World(net, des, R.bu, "use", b, c, s17)
            A, st, x = W.A, W.st, np.concatenate(X.pop(b))
            Xs = [U[f"store_{T17.index(a)}_{b}"] / 255.0 for a in (1.0, t)]
            k0, k = [W.renew(max(a / 2, 1.0), v[:nl], v[nl:], ss(s4, 3, b, c, p4["t"].index(a)), corr) for a, v in zip((1.0, t), Xs)]
            S = A.state(t, ss(s4, 4, b, c, p4["t"].index(t), s).standard_normal((2,) + A.gp.shape))
            law = R.law(b, c)[R.T.index(t)]
            width, z, E = {"measured": spread(k["ms"]["p1"]), "law": spread(k0["ms"]["p1"]) * law}, [], []
            for j in range(0, len(x), 20000):
                y = x[j:j + 20000] / 255.0
                cd, ck = A.codes(y, S)
                z.append(A.z("p1", y, *A.parts(cd, ck), k, slice(None)))
                E.append(W.err(y, cd, ck, k["kap"]) ** 2)
            z, E, bad, last = np.concatenate(z), np.concatenate(E), kept(W, Xs[1][nl:], S, k) > stored[st], len(x) - DELAY - VERIFY - 1
            mine = {}
            for p, (part, w, third) in IMAGES.items():
                mine[p] = np.zeros((8, 4), int)
                for g, cols in enumerate(groups(A)):
                    v, l_ = z[:, g] / width[w][g], lim["p1", part, st]

                    def fails(j):
                        a = min(j + 1, len(E) - VERIFY)
                        return bool((np.sqrt(E[a:a + VERIFY, cols].mean(axis=0)) > many[st] * k["e"][cols]).any())  # noqa: B023
                    r = [(j, fails(j)) for j in reports(v, l_)]
                    r += [(int(j), bool((np.sqrt(E[j, cols]) > one[st] * k["e"][cols]).any())) for j in np.nonzero(np.abs(v) > l_[2])[0] if third]
                    r = [q for q in r if q[0] <= last]                                                # the second check of a later one would lie outside
                    mine[p][g] = max(last + 1, 0), len(r), sum(q[1] for q in r), sum(q[1] and bool(bad[g]) and fails(q[0] + DELAY) for q in r)
            for kind in kinds:
                d = np.abs(np.array([mine[p] for p in WATCHED[kind]]) - rec[kind][R.tiles.index(b)])
                n[kind] = [n[kind][0] + d.size, n[kind][1] + int((d > 0).sum()), max(n[kind][2], int(d.max()))]
        for kind, (size_, off, most) in n.items():
            few = off <= FEW[0] * size_ and most <= FEW[1]
            L.item(f"B whole images, chip {c}, t/t0 {t:g}, part {s}, {len(tiles)} tiles: counts of {', '.join(WATCHED[kind])}", size_, 0 if few else off, most)
            if few and off:
                L.say(f"    {off} counts changed by rounding of the inputs")


# ---- C ----
def check_records(R, L):
    n = {k: [0, 0] for k in ("reports", "first", "caught", "verified", "burst")}
    i8, i7, last, few = [plan_of("E12.8")["e12_8"]["t"].index(t) for t in R.T], [R.p127["e12_7"]["t"].index(t) for t in R.T], R.e["horizon"][-1], min(R.chips, 4)
    p7, e7 = [R.p127["policies"].index(p) for p in ("band", "half", "tests")], [R.p127["burst_faults"].index(f) for f in ERRORS]
    mine, fit = [POLICIES.index(p) for p in ("band", "half", "tests")], [0, 0]
    single = np.array([p in RULES and RULES[p][4] for p in POLICIES])         # a report of the third limit ends at once, every other one after 8
    for b, z in R.R.items():
        o, q = record("E12.8", f"tile_{b}"), record("E12.7", f"tile_{b}")
        for k in ("reports", "first", "caught", "verified"):
            x, y = (z[k][:, :few, :7], o[k][i8][:, :few]) if k == "reports" else (z[k][:, :few, :, :7], o[k][i8][:, :few])
            n[k] = [n[k][0] + x.size, n[k][1] + int((x != y).sum())]
        x, y = z["burst"][:, :few][..., mine], q["burst"][i7][:, :few][:, :, e7][..., p7]
        n["burst"] = [n["burst"][0] + x.size, n["burst"][1] + int((x != y).sum())]
        f, c, v = z["first"], z["caught"], z["verified"]
        yes = (c >= 0) & (c <= last)
        off = ((f < 0) & ((v != 0) | (c >= 0))) | ((f >= 0) & (f <= last - VERIFY) & (v == 0)) | (yes & ((v < 1) | (c < f) | ((v == 1) & np.where(single, c > f + VERIFY, c != f + VERIFY))))
        fit = [fit[0] + f.size, fit[1] + int(off.sum())]
    for k in ("reports", "first", "caught", "verified"):
        L.item(f"C R0, chips 0 to {few - 1}, first seven policies against E12.8: {k}", *n[k])
    L.item(f"C R0, chips 0 to {few - 1}, `band`, `half` and `tests` against E12.7: errors that end", *n["burst"])
    L.item("C first report, catch and number of verifications of every fault fit together", *fit)
    n, m = [0, 0, 0], [0, 0]
    for c, i, s in R.parts:
        x = R.counts("images", c, i, s)
        if (R.path / "records" / f"half_{c}_{i}_{s}.npz").exists():
            y = R.counts("half", c, i, s)[:, :2]
            m = [m[0] + y.size, m[1] + int((x[:, :2] != y).sum())]
        if c < 8 and not R.smoke:                                            # the same images, in E12.7 with inputs of another code path
            d = np.abs(x[:, :2] - record("E12.7", f"images_{c}_{i}_{s}")["counts"][:, :2])
            n = [n[0] + d.size, n[1] + int((d > 0).sum()), max(n[2], int(d.max()))]
    L.item("C whole images: `online_p1` and `band` are the same in both kinds of record", *m)
    if n[0]:
        few = n[1] <= FEW[0] * n[0] and n[2] <= 2 * FEW[1]
        L.item("C R0, whole images, chips 0 to 7: counts of `online_p1` and `band` against E12.7", n[0], 0 if few else n[1], n[2])
        L.say(f"    {n[1]} counts changed by rounding of the inputs")


# ---- D, E ----
def cell(x):
    """A value of a table; a text without a finite value agrees with nothing."""
    words = {">7000": LATE, "not caught": NOT, "": NONE}
    return words[x] if x in words else float(x) if math.isfinite(float(x)) else -LATE


def ends(v, level, whole=False):
    """Estimate and percentile interval, between two replicates interpolated, or the nearer one of the two (whole: times, which can be later than any). Replicates without a
    value (no such fault) are left out."""
    x, out = np.sort(v[1:][~np.isnan(v[1:])]), [v[0]]
    for q in ((1 - level) / 2, (1 + level) / 2):
        h = q * (x.size - 1)
        out.append(np.nan if not x.size else x[round(h)] if whole else x[math.floor(h)] + (h - math.floor(h)) * (x[math.ceil(h)] - x[math.floor(h)]))
    return [NONE if np.isnan(y) else float(y) for y in out]


def check_tables(R, L):
    e, ids, T = R.e, R.tiles, R.T
    B, lev, last = e["n_boot"], e["level"], e["horizon"][-1]
    layer, su, net, seen = [R.bu[b][0] for b in ids], np.array([R.stage[b] for b in ids]), c17.Net(), {}
    net.run(net.x(np.arange(1)), net.plain(lambda n, x: seen.setdefault(n, net.cols(n, x)[1:])))
    pos = np.array([seen[n][0] * seen[n][1] for n in layer])                 # output positions of the layer per image
    parts = math.lcm(*(layer.count(n) for n in layer))
    tw = np.array([R.J["tiles"][n] * parts // layer.count(n) for n in layer])                  # whole numbers, so that a sum meets a share exactly
    Wb = draws(list(su), B, e["seed_base"], 11, 0)
    Wt, chk = Wb * tw, {s: float(R.J["checks"][s]) for s in R.stages}
    tiled = lambda v: (Wt @ v) / Wt.sum(axis=1)  # noqa: E731
    get = lambda key, i, fs, p: np.array([R.R[b][key][i][:, [FAULTS.index(f) for f in fs], POLICIES.index(p)] for b in ids]).reshape(len(ids), -1).astype(float)  # noqa: E731
    member = lambda f: COSTLY if f == "costly" else [f]  # noqa: E731
    share = lambda i, f, p, h: tiled((lambda x: ((x >= 0) & (x <= h)).mean(axis=1))(get("caught", i, member(f), p)))  # noqa: E731
    alike = lambda v, s: (Wb[:, su == s] @ v[su == s]) / Wb[:, su == s].sum(axis=1)  # noqa: E731

    def cost(i, p, part="network"):
        """Reports per group and 1000 inferences: tiles alike within a stage, stages by their group checks per image."""
        v = np.array([R.R[b]["reports"][i, :, POLICIES.index(p)].mean() for b in ids]) / R.N * 1000
        return alike(v, part) if part != "network" else sum(chk[s] * alike(v, s) for s in R.stages) / sum(chk.values())

    def reach(x, q):
        """Smallest value whose cumulative weight reaches the share q, per replicate; x: tiles x chips."""
        k, q = np.argsort(x, axis=None, kind="stable"), Fraction(str(q))
        c = np.cumsum(Wt[:, k // x.shape[1]], axis=1)
        return x.ravel()[k][(c * q.denominator >= q.numerator * c[:, -1:]).argmax(axis=1)]
    F, C, U = (table(R.path / f"{x}.csv") for x in ("found", "cost", "bursts"))
    for name, rows, want, key in (("found.csv", F, {(f, p, t) for f in [*FAULTS, "costly"] for p in POLICIES for t in T}, lambda r: (r["fault"], r["policy"], float(r["t_rel"]))),
                                  ("cost.csv", C, {(p, t, s) for p in POLICIES for t in T for s in ["network", *R.stages]}, lambda r: (r["policy"], float(r["t_rel"]), r["part"])),
                                  ("bursts.csv", U, {(f, n, p, t) for f in ERRORS for n in BURSTS for p in POLICIES for t in T}, lambda r: (r["fault"], int(r["inferences"]), r["policy"], float(r["t_rel"])))):
        L.item(f"D {name}: every row once", len(want), len(want ^ {key(r) for r in rows}) + abs(len(rows) - len(want)))
    both = {k: [[], []] for k in ("shares", "times", "counts", "means", "cost", "bursts")}

    def add(kind, r, cols, v):
        both[kind][0].extend(ends(v, lev, kind == "times"))
        both[kind][1].extend(cell(r[c]) for c in cols)
    three = lambda c: (c, c + "_lo", c + "_hi")  # noqa: E731
    for r in F:
        i, f, p, pair = T.index(float(r["t_rel"])), r["fault"], r["policy"], r["fault"] == "costly"
        c, fr, n = (get(key, i, member(f), p) for key in ("caught", "first", "verified"))
        for h in e["horizon"]:
            add("shares", r, three(f"caught_{h}"), share(i, f, p, h))
        yes, nothing = (c >= 0) & (c <= last), np.full(B + 1, np.nan)
        for q in e["quantiles"]:
            for name, x in (("inferences", np.where(yes, c, LATE)), ("images", np.where(yes, c / pos[:, None], LATE)), ("first_report", np.where((fr >= 0) & (fr <= last), fr, LATE))):
                add("times", r, three(f"{name}_{round(100 * q)}"), nothing if pair else reach(x, q))
            both["counts"][0].append(NONE if pair else reach(np.where(yes, n, NOT), q)[0])
            both["counts"][1].append(cell(r[f"verifications_{round(100 * q)}"]))
        with np.errstate(invalid="ignore"):
            for name, x in (("if_caught", yes), ("if_not", ~yes)):
                add("means", r, three(f"verifications_{name}"), nothing if pair else (Wt @ (n * x).sum(axis=1)) / (Wt @ x.sum(axis=1)))
        both["counts"][0].extend([c.size, NONE if pair else n.max()])
        both["counts"][1].extend([cell(r["arrays"]), cell(r["most_verifications"])])
    for r in C:
        add("cost", r, three("verifications_per_group_and_1000"), cost(T.index(float(r["t_rel"])), r["policy"], r["part"]))
        both["cost"][0].append(1000 / STEP if r["policy"] == "tests" else 0)
        both["cost"][1].append(cell(r["test_reads_per_1000"]))
    for r in U:
        at = T.index(float(r["t_rel"])), slice(None), ERRORS.index(r["fault"]), BURSTS.index(int(r["inferences"])), slice(None), POLICIES.index(r["policy"])
        add("bursts", r, ("caught", "lo", "hi"), tiled(np.array([R.R[b]["burst"][at].mean() for b in ids])))
    for kind, what in (("shares", "found.csv: shares caught, with intervals"), ("times", "found.csv: quantiles of the times, with intervals"), ("counts", "found.csv: arrays, quantiles and largest number of verifications"),
                       ("means", "found.csv: mean verifications, caught and not caught, with intervals"), ("cost", "cost.csv, every part, with intervals"), ("bursts", "bursts.csv with intervals")):
        L.close(f"D {what}", *both[kind])
    V, policies = table(R.path / "images.csv"), [p for p in IMAGES if p != "half" or not R.smoke]
    want = {(p, t) for p in policies for t in e["t_images"]}
    L.item("D images.csv: every row once", len(want), len(want ^ {(r["policy"], float(r["t_rel"])) for r in V}) + abs(len(V) - len(want)))
    mine, old = [[], []], [[], []]
    for r in (r for r in V if (r["policy"], float(r["t_rel"])) in want):
        p, k = r["policy"], e["t_images"].index(float(r["t_rel"]))
        x = []
        for c in range(e["image_chips"]):
            part = [record("E12.7", f"images_{c}_{k}_{s}")["counts"][ids, 2] if p == "half" and c < 8 else R.counts("half" if p == "half" else "images", c, k, s)[:, WATCHED["half" if p == "half" else "images"].index(p)]
                    for s in range(R.P["segments"])]
            x.append(np.sum(part, axis=0))
        x = np.array(x)                                                      # chip x tile x group x count
        n = x[..., 0].sum(axis=(0, 2)).astype(float)
        mine[0] += [len(ids) * e["image_chips"], n.sum(), sum(R.bu[b][3] // M for b in ids) * e["image_chips"]]
        old[0] += [cell(r[c]) for c in ("arrays", "group_inferences", "groups")]
        for q, name in enumerate(("reported", "caught", "declared"), 1):
            y = x[..., q].sum(axis=(0, 2)).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                v = sum(chk[s] * (Wb[:, su == s] @ y[su == s]) / (Wb[:, su == s] @ n[su == s]) for s in R.stages)
            mine[0] += [y.sum(), (x[..., q] > 0).sum()]
            old[0] += [cell(r[f"{name}_{c}"]) for c in ("events", "groups")]
            mine[1] += ends(v, lev)
            old[1] += [cell(r[c]) if r[c] != "nan" else NONE for c in three(f"{name}_per_image")]
    L.close("D images.csv: arrays, inferences, groups and events", mine[0], old[0])
    L.close("D images.csv: reported, caught and declared per image, with intervals", mine[1], old[1])
    i, prim = T.index(e["t_primary"]), table(R.path / "primary.csv")
    est = {"P1": share(i, "costly", "sums_equal", 100) - share(i, "costly", "constant_equal", 100), "P2": share(i, "data_line_open", "sums_equal", 1000) - share(i, "data_line_open", "constant_equal", 1000),
           "P3": share(i, "costly", "sums", 100) - share(i, "costly", "tests", 100), "P4": cost(i, "sums") - cost(i, "constant")}
    est = {q: np.round(v, 9) for q, v in est.items()}
    p_ = {q: max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for q, v in est.items()}
    holm, m = {}, 0.0
    for j, q in enumerate(sorted(p_, key=lambda q: p_[q])):
        m = max(m, min(1.0, p_[q] * (len(p_) - j)))
        holm[q] = m
    L.item("E primary.csv: the four claims", 4, [r["id"] for r in prim] != list(est))
    prim = [r for r in prim if r["id"] in est]
    L.close("E primary.csv: estimates and intervals", [ends(est[r["id"]], lev) for r in prim], [[cell(r[x]) for x in ("estimate", "lo", "hi")] for r in prim])
    L.close("E primary.csv: p values, Holm", [[p_[r["id"]], holm[r["id"]]] for r in prim], [[cell(r[x]) for x in ("p_at_most", "p_holm")] for r in prim])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--arrays", type=int, default=61, help="arrays rebuilt in B on a formal run")
    a, t0 = ap.parse_args(), time.time()
    R = Run(Path(a.run).resolve())
    L = Log(R.path / "independent_check.txt")
    check_plan(R, L)
    lim, over = limits(R, L)
    new = list(range(min(4, R.chips - 1), R.chips))                          # chips that E12.8 did not have
    if R.smoke:
        which = [(b, new[(2 * m + k) % len(new)]) for m, b in enumerate(R.tiles) for k in (0, 3)] + [(R.tiles[0], 0)]
    else:
        which = [(R.tiles[int(x)], new[(5 * m + m // len(new)) % len(new)]) for m, x in enumerate(np.linspace(0, len(R.tiles) - 1, a.arrays).round())]
    check_arrays(R, L, sorted(set(which)), lim, over)
    L.say(f"  {time.time() - t0:.0f} s")
    check_images(R, L, R.parts[:1] if R.smoke else [(8, 2, 1), (5, 1, 2)], lim)
    L.say(f"  {time.time() - t0:.0f} s")
    check_records(R, L)
    check_tables(R, L)
    L.say(f"  {time.time() - t0:.0f} s")
    L.say(f"OVERALL {'FAIL' if L.bad else 'PASS'}")
    return int(bool(L.bad))


if __name__ == "__main__":
    sys.exit(main())
