#!/usr/bin/env python3
"""Independent check of an E17.9 run, written from experiments/E17.9/E17_9_protocol.md, the protocols of the experiments that it repeats and the plan; the
experiment code is not used. Arrays, faults, widths and rules are those of the checks of E17, E17.3, E17.4, E17.7, E17.8, E16.4 and E14.6, the
averages those of the check of E17.12.

  A  plan against the protocol, hashed inputs of the run; the chips of the earlier runs keep their records: joined records of `online`, `renewal` and
     `shared`, chips 0 to 7 of `noise` and `reads`, `centre` at zero and at the probe against E17.2 and E17.6 after a change of the width (every tile)
  B  arrays on new chips rebuilt from the draws and the stored input codes, tiles of every stage: every age, fault, rule or condition of every part.
     A sum at the edge between two codes can fall to either side; a value that differs has to come from such a sum
     The window sums of E17 end at 6e4; in the renewal part they are ended here as well and counted
  C  every table of every part from the records, with intervals. A window within rounding of its limit can fall to either side
  D  summary.csv against the tables of this run and of the earlier ones, claims.csv with p values and Holm within every experiment

    python experiments/E17.9/independent/e179_check.py results/E17.9/<runstamp>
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
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.8", "E16", "E16.2", "E14.2", "E14.6", "E17.11", "E17.12")]
import e17_check as c17  # noqa: E402
from e17_check import draws, site, ss  # noqa: E402
import e146_check as c146  # noqa: E402
import e162_check as c162  # noqa: E402
import e178_check as c178  # noqa: E402
from e1711_check import LIMIT, Above, Log, between, compare, hashes, plan_of, rows_once, table  # noqa: E402
from e1712_check import EXACT, NEAR, ROWS, SINGLE, STAGES, Differences, ends, evaluate, exceed, own, resnet_sample, top  # noqa: E402

# ---- the protocol ----
RUNS = {"E17": "20261224_2358", "E17.2": "20261225_1413", "E17.6": "20261225_1704", "E17.3": "20261225_1442", "E17.4": "20261225_1518", "E17.8": "20261227_1406", "E17.7": "20261225_1816",
        "E16.4": "20261225_1722", "E16.5": "20261227_1700", "E14.6": "20261225_0726"}
PARTS, CENTRES = ["online", "renewal", "shared", "centre", "noise", "reads"], ["none_shrunk", "p1_shrunk", "rows_shrunk", "dig_p1_shrunk"]
T, CHIPS, M, SHARE = [1.0, 1e2, 1e4, 1e6], 16, 16, 0.005
FULL = {"seed_base": 20261363, "first_chip": 8, "chips": CHIPS, "n_boot": 1000}
ALWAYS = {"t": T, "alpha_window": 0.01, "t_primary": 1e4, "level": 0.95}
NINE = ["data_line_open"] + [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)]
OFFSET = {"none_shrunk": "none", "p1_shrunk": "p1", "rows_shrunk": "rows", "dig_p1_shrunk": "dig_p1"}
EXACTLY = ("sound groups, inferences reported", "sound groups, mean of the residual in steps, at most 1", "sound groups, mean magnitude of the residual in steps", "nine faults, inferences reported")
OFTEN, WINDOWS = 0.1, 80
ALL, NEW = slice(None), slice(8, None)                                       # chips of the records of a part: all, those that the earlier run did not have
nine = lambda f: f == "data_line_open" or f.startswith("adc_")  # noqa: E731


def folder(name):
    return REPO / "results" / name / RUNS[name]


def load(path, keys=None):
    with np.load(path) as z:
        return {k: z[k] for k in keys or z.files}


def follow(q, keep, m):
    """Running estimate that every window of q (first axis) is compared with, and the one after the last window."""
    seen = []
    for v in q:
        seen.append(m)
        m = keep * m + (1 - keep) * v
    return np.array(seen), m


class Run:
    """Files of the run and of the experiments that it repeats."""

    def __init__(self, path, log):
        self.path, self.log = path, log
        self.cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.P, self.e = self.cfg["plan"], self.cfg["plan"]["e17_9"]
        self.smoke, self.level, self.n = self.P["smoke"], self.e["level"], self.e["chips"]
        self.chips = list(range(self.e["first_chip"], self.e["first_chip"] + self.n))
        self.early = list(range(self.n))                                     # chips of `noise` and `reads`
        self.J = json.loads((folder("E17") / "partial" / "blocks.json").read_text(encoding="utf-8"))
        self.dev, self.use = self.J["blocks"]["dev"], self.J["blocks"]["use"]
        self.stage = [x[0].split(".")[0] for x in self.use]
        self.p17, self.e2 = plan_of(folder("E17")), plan_of(folder("E17.2"))["e17_2"]
        self.ended = 0
        self.s17, self.nl, self.arm = self.p17["e17"]["seed_base"], self.p17["e15"]["n_learn"], [a[0] for a in self.p17["arms"]].index("timed")
        self.rules17 = [r[0] for r in self.p17["rules"]]
        self.net, self.des, self.files = c17.Net(), load(folder("E17") / "partial" / "design.npz"), {}
        self.S = resnet_sample(self.J, self.e["seed_base"], self.e["n_boot"])
        self.cal = [np.load(folder("E17") / "records" / f"cal_{b}.npz")["cal"][self.arm] for b in range(len(self.dev))]
        self.lim = {r: self.limits([c[self.rules17.index(r)][..., :2] for c in self.cal]) for r in CENTRES}
        self.point = {r: {s: v[0] for s, v in x.items()} for r, x in self.lim.items()}

    def limits(self, cal):
        return self.S.limits([c.reshape(-1, 2) for c in cal], SHARE)

    def codes(self, c, part, i, b):
        """Input codes of tile b on chip c over full scale; one chip is open at a time."""
        if self.files.get("chip") != c:
            f = folder("E17") / "partial" / f"use_{c}.npz" if c < 8 else folder("E17.2" if c < 16 else "E17.6") / "partial" / f"chip_{c}.npz"
            self.files = {"chip": c, "file": np.load(f)}
        return self.files["file"][f"{part}_{i}_{b}"] / 255.0

    def array(self, b, c):
        n, r, k, w = self.use[b]
        return c17.Tile(self.net.V[n][r:r + ROWS, k:k + w], self.des[f"use{b}"] / 255.0, (self.s17, 1, 1, b, c))

    def base(self, b, some=ALL):
        """Records of E17.2 and E17.6 on the chips of this run: centre (zero, probe) x age x chip; law: with the inputs of the last renewal."""
        z = [load(folder(k) / "records" / f"tile_{b}.npz") for k in ("E17.2", "E17.6")]
        out = {k: np.concatenate([x[k] for x in z], axis=2)[:, :, :self.n][:, :, some] for k in ("healthy", "faulty", "ms")}
        return {**{k: v[..., :2] if k != "ms" else v for k, v in out.items()}, "law": np.concatenate([x["rho"][:, 1] for x in z], axis=2)[:, :, :self.n][:, :, some],
                "group": np.concatenate([x["group"] for x in z])[:self.n][some]}

    def records(self, part, some=ALL):
        """Records of a part, of every tile: the chips `some`."""
        axis = {"online": 1, "renewal": {"faulty": 2, "ms": 1}, "shared": {"windows": 2, "ms": 1}, "noise": {"healthy": 2, "faulty": 2, "ms": 2, "group": 0}, "reads": 2}[part]
        for b in range(len(self.use)):
            z = load(self.path / part / "records" / f"tile_{b}.npz")
            yield {k: v[(slice(None),) * (axis if isinstance(axis, int) else axis[k]) + (some,)] for k, v in z.items()}

    def table(self, name):
        """Rows of a table of the run; none if it is not there, which every item on it counts as an error."""
        path = self.path / f"{name}.csv"
        return table(path) if path.exists() else []

    def check(self, name, key, val, columns, ref=None):
        """A table with its intervals: every row once, every value; returns the values by key."""
        R = self.table(name)
        rows_once(self.log, f"C {name}.csv: every row once", [key(x) for x in R], val if ref is None else ref)
        R = [x for x in R if key(x) in val]
        for cols in columns if R else ():
            v = [val[key(x)] if len(columns) == 1 else val[key(x)][cols[0]] for x in R]
            what = f"C {name}.csv" + (f", {cols[0]}" if len(columns) > 1 else "") + " with its intervals"
            between(self.log, what, np.moveaxis(np.array([ends(x, self.level) for x in v]), 1, 0), [[float(x[c]) for c in cols[-3:]] for x in R])


def plain(R, name, key, val, columns, tol=EXACT):
    """A table without intervals."""
    X = R.table(name)
    rows_once(R.log, f"C {name}.csv: every row once", [key(x) for x in X], val)
    X = [x for x in X if key(x) in val]
    if not X:
        return
    v = np.array([np.broadcast_to(np.atleast_2d(val[key(x)]), (3, len(columns))) for x in X], float)
    between(R.log, f"C {name}.csv", np.moveaxis(v, 1, 0), [[float(x[c]) for c in columns] for x in X], tol)


# ---- the parts: every one returns the replicates of the averages that its claims need; with new, from the new chips alone and nothing else ----
def online(R, seen, new=False):
    """E17.4: exact equality, a constant tolerance, widths estimated in use, the band."""
    P4, times = plan_of(folder("E17.4")), T
    faults, rules, phases = P4["faults"], [tuple(r) for r in P4["rules"]], P4["phases"]
    base, rates, phase, curve = [R.base(b, NEW if new else ALL) for b in range(len(R.use))], {}, {}, {}
    if new:
        rules, times = [r for r in rules if r[0] in ("band", "online_group", "online_tile")], [R.e["t_primary"]]
    else:
        rec = online_records(R, seen, faults)

    def over(x, width, tile):
        """Second pass of the estimate through chip x window x group x 2: statistics over it, estimates at its start."""
        keep, q = (1 - 1 / width) ** 100, np.moveaxis(x[..., 1], 1, 0)
        q = np.repeat(q.mean(axis=2, keepdims=True), q.shape[2], axis=2) if tile else q
        start = follow(q, keep, np.ones(q.shape[1:]))[1]
        m = np.moveaxis(follow(q, keep, start)[0], 0, 1)
        return np.stack([x[..., 0] / np.sqrt(m), x[..., 1] / m], axis=-1), start
    for rule, offset, width in rules:
        o, running = int(offset == "p1"), isinstance(width, list)
        name = ("none_shrunk", "p1_shrunk")[o]
        cal = [c[R.rules17.index(name)][..., :2].astype(float) for c in R.cal]
        L = R.limits([over(x, width[1], width[0] == "tile")[0] for x in cal]) if running else R.lim[name]
        for i, t in ((T.index(t), t) for t in times):
            recs, wide = [], []
            for z in base:
                x, y, g = z["healthy"][o, i].astype(float), z["faulty"][o, i].astype(float), z["group"]
                on = np.arange(len(g))
                if running:
                    q = np.moveaxis(y[..., 1], 1, 0)                         # window x chip x fault
                    if width[0] == "tile":                                   # mean over the groups, the one with the fault among them
                        q = (np.moveaxis(x[..., 1].sum(axis=2) - x[on, :, g, 1], 1, 0)[..., None] + q) / x.shape[2]
                    x, start = over(x, width[1], width[0] == "tile")
                    m = np.moveaxis(follow(q, (1 - 1 / width[1]) ** 100, np.repeat(start[on, g][:, None], y.shape[2], axis=1))[0], 0, 1)
                    y = np.stack([y[..., 0] / np.sqrt(m), y[..., 1] / m], axis=-1)
                recs.append((x, y))
                wide.append(z["law"][o, i] if width == "law" else np.ones(len(g)))
            for ph, (a, e) in phases.items():
                v = evaluate(R.S, [(x, y[:, a:e]) for x, y in recs], {"full": L}, wide, R.e["alpha_window"], faults)
                phase |= {(rule, t, f, ph): {"tiles": v["full", f], "matched": v["matched", f]} for f in [*faults, "nine"]}
            rates |= {(rule, t, s): v["full", s] for s in (*STAGES, "network")}
            if new:
                continue
            level = [[np.maximum(x[..., 0] / k[:, None, None] / q[0], np.sqrt(x[..., 1] / q[1]) / k[:, None, None]) for x in r] for r, k, q in zip(recs, wide, [L[s][0] for s in R.stage])]
            factor = R.S.factor([x[0] for x in level], R.e["alpha_window"])[:, 0]
            h = np.array([[(y > f * (1 + near)).mean(axis=0) for near in NEAR] for (_, y), f in zip(level, factor)])                       # tile x near x window x fault
            h = np.einsum("bnwf,b->nwf", h, R.S.tw / R.S.tw.sum())
            curve |= {(rule, t, f, w + 1): h[:, w, j, None] for j, f in enumerate(faults) for w in range(WINDOWS)}
            curve |= {(rule, t, "nine", w + 1): h[:, w][:, [j for j, f in enumerate(faults) if nine(f)]].mean(axis=1, keepdims=True) for w in range(WINDOWS)}
    if not new:
        online_tables(R, rec, faults, rates, phase, curve)
    N, p = lambda r, ph: phase[r, R.e["t_primary"], "nine", ph]["matched"], R.e["t_primary"]  # noqa: E731
    return {"P1": (N("band", "late"), N("online_group", "late")), "P2": (N("band", "first"), N("online_group", "first")), "P3": (N("online_group", "late"), N("online_group", "first")),
            "P4": (N("band", "late"), N("online_tile", "late")), "P5": (rates["band", p, "network"], rates["online_group", p, "network"])}


def online_tables(R, rec, faults, rates, phase, curve):
    at = lambda x: (x["rule"], float(x["t_rel"]))  # noqa: E731
    R.check("online/rates", lambda x: (*at(x), x["part"]), rates, [("windows_reported", "lo", "hi")])
    R.check("online/phases", lambda x: (*at(x), x["fault"], x["phase"]), phase, [("tiles", "tiles", "lo", "hi"), ("matched", "matched_tiles", "matched_lo", "matched_hi")])
    plain(R, "online/transient", lambda x: (*at(x), x["fault"], int(x["window"])), curve, ["matched_tiles"])
    exact, on = {}, [j for j, f in enumerate(faults) if nine(f)]
    for i, t in enumerate(T):
        h = [np.array([f(z) for z in rec]) for f in (lambda z: z["differ"][i].mean(), lambda z: np.minimum(z["size"][i], 1).mean(), lambda z: z["size"][i].mean())]  # noqa: B023
        v = [R.S.rates(np.broadcast_to(x, (R.S.B + 1, len(x))))["network"] for x in h] + [R.S.tiles(np.broadcast_to([z["faulty"][i][:, on].mean() for z in rec], (R.S.B + 1, len(rec))))]
        exact |= {(t, k): np.stack([x] * 3) for k, x in zip(EXACTLY, v)}
    R.check("online/exact", lambda x: (float(x["t_rel"]), x["quantity"]), exact, [("value", "lo", "hi")])


def online_records(R, seen, faults):
    """Records of the earlier run, and arrays of the new chips from the draws."""
    rec, old = list(R.records("online")), folder("E17.4") / "records"
    keys = ("differ", "size", "faulty")
    for b, z in enumerate(rec):
        x = load(old / f"tile_{b}.npz")
        for k in keys:
            seen.add("A online: records of the chips 8 to 15 are those of E17.4", z[k][:, :8], x[k], 0)
    for n, c in enumerate(R.chips[8:]):
        for b in range(n, len(R.use), len(R.chips[8:])) if not R.smoke else range(0, len(R.use), 3):
            A, fp, d = R.array(b, c), site(R.s17, b, c, ROWS, R.use[b][3] // M), c - R.chips[0]
            for i, t in enumerate(T):
                rng, X = ss(R.s17, 2, 1, b, c, i), R.codes(c, "use", i, b)
                for _ in range(2):                                           # the two reads of the renewal
                    rng.standard_normal((2,) + A.gp.shape)
                S = A.state(t, rng.standard_normal((2,) + A.gp.shape))
                cd, ck = A.codes(X, S)
                a, s = [v / A.q for v in A.parts(cd, ck)]
                x = [(np.rint(a) != np.rint(s)).mean(axis=0), np.abs(a - s).mean(axis=0)]
                seen.add("B online: exact equality and size of the residual, new chips, every age", x, [rec[b]["differ"][i, d], rec[b]["size"][i, d]], EXACT)
                x = [A.fault(X, S, f, fp, cd, ck, None)[1:] for f in faults]
                x = [(np.rint(u / A.q) != np.rint(v / A.q)).mean() for u, v in x]
                seen.add("B online: exact equality, group with a fault, new chips, every age and fault", x, rec[b]["faulty"][i, d], EXACT)
    return rec


def grown(z, o, k, width):
    """Width in use over that of t0 at the k-th age, chip x group; z: records of a tile, o: centre."""
    now, first = z["ms"][o, k], z["ms"][o, 0]
    if width == "measured":
        return own(now) / own(first)
    v = z["law"][o, k] if width == "law" else np.median(np.sqrt(now / first), axis=1)
    return np.repeat(v[:, None], now.shape[1], axis=1)


def with_fault(A, X, S, f, q, sound):
    """Scale of the inputs, residual of the group q['g'] with the fault f."""
    y, a, b = A.fault(X, S, f, q, *sound, None)
    return y.sum(axis=1) / A.p.sum(), (a - b)[:, 0]


def renewal_tables(R, main3, base, val, healthy, spread):
    name7 = {"law": "probe_law", "measured": "probe_measured", "median": "median"}
    at = lambda x: (x["rule"], x["fault_present"], float(x["t_rel"]))  # noqa: E731
    both = [("tiles", "tiles", "lo", "hi"), ("matched", "matched_tiles", "matched_lo", "matched_hi")]
    R.check("renewal/detection", lambda x: (*at(x), x["fault"]), {k: v for k, v in val.items() if k[0] in main3 and k[3] != "nine"}, both)
    some = {(*k[:3], h): v[c] for k, v in val.items() if k[0] in main3 and k[3] == "nine" for h, c in (("t0", "tiles"), ("matched", "matched"))}
    R.check("renewal/nine", lambda x: (*at(x), x["limits"]), some, [("nine_tiles", "lo", "hi")])
    per = lambda v: sum(np.mean([x for x, s in zip(v, R.stage) if s == q], axis=0) * c for q, c in zip(STAGES, R.S.checks))  # noqa: E731
    groups, some = {}, {}
    for (rule, t), hit in spread.items():
        g = np.sort(np.concatenate([h.mean(axis=2).reshape(3, -1) for h in hit], axis=1), axis=1)                                       # near x group
        n = g.shape[1]
        one = [h.mean(axis=(1, 2, 3)) for h in hit]
        groups[rule, t] = np.stack([np.full(3, n), (g == 0).mean(axis=1), (g > 0.05).mean(axis=1), (g > 0.5).mean(axis=1), g[:, -1], g[:, n - round(0.1 * n):].sum(axis=1) / g.sum(axis=1),
                                    per(one), per([h.any(axis=3).mean(axis=(1, 2)) for h in hit]), per([1 - (1 - x) ** h.shape[3] for x, h in zip(one, hit)])], axis=1)
        some[rule, t] = np.stack([np.full(3, n), (g == 0).mean(axis=1), (g > OFTEN).mean(axis=1), (g * (g > OFTEN)).sum(axis=1) / g.sum(axis=1), g[:, -1]], axis=1)
    plain(R, "renewal/groups", lambda x: (x["rule"], float(x["t_rel"])), {k: v for k, v in groups.items() if k[0] in main3},
          ["groups", "never", "above_0.05", "above_0.5", "largest", "reports_from_top_tenth", "group_window", "tile_window", "tile_window_if_independent"])
    # E17.7
    dev = {tuple(map(str, x)) for x in R.dev}
    new = np.array([tuple(map(str, x)) not in dev for x in R.use])                                                                       # tiles that did not set the limits
    W, st, rates = draws([f"{s} {x}" for s, x in zip(R.stage, new)], R.S.B, R.e["seed_base"], 11, 2), np.array(R.stage), {}
    for w, rule in name7.items():
        for t in T:
            rates |= {(w, t, "all", s): healthy[rule, t, s] for s in (*STAGES, "network")}
    for w, rule in name7.items():
        for k, t in enumerate(T):
            h = np.empty((3, R.S.B + 1, len(R.use)))
            for b, z in enumerate(base):
                if new[b]:
                    x, u, above = z["healthy"][1, k].astype(float), grown(z, 1, k, w), Above(R.lim["p1_shrunk"][st[b]])
                    h[:, :, b] = [above(x[..., 0] / u[:, None], x[..., 1] / u[:, None] ** 2, near) for near in NEAR]
            rates |= {(w, t, "other", s): (h * W)[..., (st == s) & new].sum(axis=-1) / W[:, (st == s) & new].sum(axis=1) for s in STAGES if ((st == s) & new).any()}
    at = lambda x: (x["width"], float(x["t_rel"]))  # noqa: E731
    R.check("median/rates", lambda x: (*at(x), x["tiles"], x["part"]), rates, [("windows_reported", "lo", "hi")])
    found = {(w, t, when, f): v["matched"] for w, rule in name7.items() for (r, when, t, f), v in val.items() if r == rule}
    R.check("median/detection", lambda x: (*at(x), x["fault_present"], x["fault"]), {k: v for k, v in found.items() if k[3] != "nine"}, [("matched_tiles", "lo", "hi")])
    R.check("median/nine", lambda x: (*at(x), x["fault_present"]), {k[:3]: v for k, v in found.items() if k[3] == "nine"}, [("matched_tiles", "lo", "hi")])
    plain(R, "median/groups", at, {(w, t): some[rule, t] for w, rule in name7.items() for t in T}, ["groups", "never", "often", "reports_from_often", "largest"])


def renewal_records(R, seen, base, rec, faults, ages):
    """Records of the earlier run, windows of E17.2 and E17.6, and arrays of the new chips from the draws."""
    rows, corr = {"word_line_open", "word_line_break", "dac_7_1", "dac_7_0"}, R.e2["corr"]                                               # these faults reach every group
    for b, z in enumerate(rec):
        x = load(folder("E17.3") / "records" / f"tile_{b}.npz")
        for k, axis in (("faulty", 2), ("ms", 1)):
            seen.add("A renewal: records of the chips 8 to 15 are those of E17.3", np.take(z[k], range(8), axis=axis), x[k], 0)
    named = plan_of(folder("E17.2"))["faults"]
    for z, y in zip(base, rec):                                              # a fault after the renewal: the windows of E17.2 and E17.6
        x = z["faulty"][:, [T.index(t) for t in ages]]
        seen.add("A renewal: windows with a fault of E17.2 after the renewal, every array", y["faulty"][:2][..., [faults.index(f) for f in named], :], x, SINGLE)
    for b, c in ((b, c) for c in R.chips[8:] for b in range(len(R.use))):
        A, fp, d, s0 = R.array(b, c), site(R.s17, b, c, ROWS, R.use[b][3] // M), c - R.chips[0], own(base[b]["ms"][:, 0, c - R.chips[0]])
        g, every = fp["g"], b % 9 == 1 if R.smoke else b % 3 == 0 and b // 3 % 8 == c - R.chips[8]                                       # arrays with their windows
        for i, t in enumerate(ages):
            k, rng = T.index(t), ss(R.s17, 2, 1, b, c, T.index(t))
            Xt, X, p = R.codes(c, "store", k, b)[R.nl:], R.codes(c, "use", k, b) if every else None, A.p[None]
            z = [rng.standard_normal((2,) + A.gp.shape) for _ in range(3)]
            S = A.state(t / 2, z[0]), A.state(t / 2, corr * z[0] + math.sqrt(1 - corr ** 2) * z[1]), A.state(t, z[2])
            sound = [A.codes(x, s) if x is not None else None for x, s in zip((p, Xt, X), S)]
            P0, rt = [np.subtract(*A.parts(*x)) for x in sound[:2]]
            ms0, mine = ((rt - Xt.sum(axis=1, keepdims=True) / A.p.sum() * P0) ** 2).mean(axis=0), []
            for j, f in enumerate(faults):
                ms, Pg = ms0.copy(), 0.0                                     # Pg: residual of the probe in the group with the fault, if it was there at the renewal
                for n in range(A.K) if f in rows else (g,):
                    q = {**fp, "g": n}
                    Pn = with_fault(A, p, S[0], f, q, sound[0])[1][0]
                    at, x = with_fault(A, Xt, S[1], f, q, sound[1])
                    ms[n], Pg = np.mean((x - at * Pn) ** 2), Pn if n == g else Pg
                mine.append(ms)
                if every:
                    a, x = with_fault(A, X, S[2], f, fp, sound[2])
                    w = [c17.three(((x - a * u) / s0[o, g])[:, None])[:, 0, :2] for o, u in ((0, 0.0), (1, P0[0, g]), (1, Pg))]
                    w = np.asarray(w)
                    R.ended += int((w > 6e4).sum())                          # the window sums of E17 end at 6e4
                    seen.add("B renewal: windows of the group with a fault, new chips, every age, fault and centre", np.minimum(w, 6e4), rec[b]["faulty"][:, i, d, :, j], SINGLE)
            seen.add("B renewal: mean squares of the test inferences with the fault, every array of the new chips", mine, rec[b]["ms"][i, d], EXACT)


def renewal(R, seen, new=False):
    """E17.3 and E17.7: 34 faults after the last renewal or before it; width of the law, of the group, median over the groups of the tile."""
    P3, some = plan_of(folder("E17.3")), NEW if new else ALL
    every, ages, times = P3["faults"], P3["e17_3"]["t"], [R.e["t_primary"], T[-1]] if new else T
    faults = [f for f in every if nine(f) or f == "checksum_device_stuck"] if new else every
    base, rec = [R.base(b, some) for b in range(len(R.use))], list(R.records("renewal", some))
    if not new:
        renewal_records(R, seen, base, rec, faults, ages)
    pick = [every.index(f) for f in faults]
    # E17.3: rules, limits of t0 and matched; E17.7: widths at the centre probe, matched
    rules = {} if new else {"zero_law": (0, "law")}
    rules |= {"probe_law": (1, "law"), "probe_measured": (1, "measured"), "median": (1, "median")}
    val, healthy, spread = {}, {}, {}
    for rule, (o, width) in rules.items():
        L = R.lim[CENTRES[o]]
        for k, t in ((T.index(t), t) for t in times):
            wider = [grown(z, o, k, width) for z in base]
            hit = [np.stack([(x[..., 0] / w[:, None] > q[0] * (1 + near)) | (x[..., 1] / w[:, None] ** 2 > q[1] * (1 + near)) for near in NEAR])
                   for x, w, q in ((z["healthy"][o, k].astype(float), w, L[s][0]) for z, w, s in zip(base, wider, R.stage))]
            spread[rule, t] = hit
            i = ages.index(t) if t in ages else None
            for w, when in enumerate(P3["when"] if i is not None else ["after"]):
                recs, wide = [], []
                for z, y, u in zip(base, rec, wider):
                    on, g = np.arange(len(z["group"])), z["group"]
                    n = np.repeat(u[on, g][:, None], len(faults), axis=1)
                    if i is not None and when == "before" and width != "law":
                        now, first = y["ms"][i][:, pick], z["ms"][o, 0][:, None]                     # chip x fault x group
                        n = own(now)[on, :, g] / own(first)[on, 0, g][:, None] if width == "measured" else np.median(np.sqrt(now / first), axis=-1)
                    recs.append((z["healthy"][o, k], y["faulty"][0 if o == 0 else 1 + w, i][:, :, pick] if i is not None else np.zeros((len(g), 1, len(faults), 2))))
                    wide.append((u, n))
                v = evaluate(R.S, recs, {"full": L}, wide, R.e["alpha_window"], faults)
                healthy |= {(rule, t, s): v["full", s] for s in (*STAGES, "network")}
                if i is not None:
                    val |= {(rule, when, t, f): {"tiles": v["full", f], "matched": v["matched", f]} for f in [*faults, "nine"]}
    if not new:
        renewal_tables(R, P3["rules"], base, val, healthy, spread)
    N, p = lambda r, w, f: val[r, w, R.e["t_primary"], f]["matched"], T[-1]  # noqa: E731
    three = {k: (N("probe_law", "before", f), N("probe_measured", "before", f)) for k, f in (("P1", "nine"), ("P2", "adc_5_1"), ("P3", "checksum_device_stuck"))}
    three |= {k: (N("probe_law", "before", f), N("probe_law", "after", f)) for k, f in (("P4", "data_line_open"), ("P5", "nine"))}
    return three, {"P1": (N("median", "before", "nine"), N("probe_law", "before", "nine")), "P2": (N("median", "before", "nine"), N("probe_measured", "before", "nine")),
                   "P3": (healthy["median", p, "network"], healthy["probe_law", p, "network"])}


def shared_tables(R, ages, found, healthy, groups, told):
    now = lambda x: ages.index(float(x["t_rel"]))  # noqa: E731
    kinds = [(k, f"{k}_windows", f"{k}_windows_lo", f"{k}_windows_hi") for k in ("group", "tile")]
    for name, val, key in (("detection", found, lambda x: (x["width"], now(x), x["columns"], x["fault"], x["fault_present"], x["limits"])),
                           ("healthy", healthy, lambda x: (x["width"], now(x), x["limits"]))):
        R.check(f"shared/{name}", key, {k: {kind: val[(*k, kind)] for kind in ("group", "tile")} for k in {k[:-1] for k in val}}, kinds)
    R.check("shared/groups", lambda x: (x["width"], now(x), x["columns"], int(x["groups_of_the_tile"]), int(x["groups_with_the_fault"])), groups, [kinds[0][1:]])
    told = {k: np.stack([v] * 3) for k, v in told.items()}
    R.check("shared/renewal", lambda x: (x["against"], x["columns"], x["fault"], now(x)), told, [("tiles_reported", "tiles_reported_lo", "tiles_reported_hi")])


def shared_records(R, seen, base, rec, ages):
    """Records of the earlier run, of `renewal` in the group of the site, and arrays of the new chips from the draws."""
    CASES, su = c178.CASES, np.array(R.stage)
    for b, z in enumerate(rec):
        x = load(folder("E17.8") / "records" / f"tile_{b}.npz")
        for k, axis in (("windows", 2), ("ms", 1)):
            seen.add("A shared: records of the chips 8 to 15 are those of E17.8", np.take(z[k], range(8), axis=axis), x[k], 0)
    for n, b in enumerate([b for s in STAGES for b in np.nonzero(su == s)[0][1::7][:1 if R.smoke else 2]]):
        c = R.chips[8:][n % len(R.chips[8:])]
        d, L = c - R.chips[0], R.point["p1_shrunk"][su[b]]
        R.codes(c, "use", 0, b)
        w, ms, ew, em, _ = c178.rebuild(R.net, R.des, R.use, b, c, R.files["file"], base[b]["ms"][1, 0, d], L, R.s17, ages, R.e2, T, R.nl)
        seen.add("B shared: windows, new chips, every case and age", w, rec[b]["windows"][:, :, d], SINGLE, ew)
        seen.add("B shared: mean squares of the test inferences, new chips", ms, rec[b]["ms"][:, d], EXACT, em)
    P3 = plan_of(folder("E17.3"))
    one, i3 = [j for j, (c, _) in enumerate(CASES) if c != "tile"], [P3["e17_3"]["t"].index(t) for t in ages]
    for b, (z, y) in enumerate(zip(base, rec)):                              # the group of the site: a column of every group or the checksum columns, as one column in E17.3
        w, L, f, d, g = load(R.path / "renewal" / "records" / f"tile_{b}.npz"), R.point["p1_shrunk"][su[b]], [P3["faults"].index(CASES[j][1]) for j in one], range(R.n), z["group"]
        x = w["faulty"][1:][:, i3][..., f, :].astype(float)
        x, u = np.minimum(x, c178.TOP), np.stack([y["windows"][:, :, k, :, :, g[k]] for k in d], axis=2)[..., one]
        seen.add("A shared: group of the site, windows of `renewal`, every array", np.maximum(x[..., 0] / L[0], np.sqrt(x[..., 1] / L[1])), u, SINGLE)
        u = np.stack([y["ms"][:, k, :, g[k]] for k in d], axis=1)[..., one]
        seen.add("A shared: group of the site, mean squares of `renewal`, every array", np.stack([w["ms"][i3][:, k, :, g[k]] for k in d], axis=1)[..., f], u, EXACT)


def shared(R, seen, new=False):
    """E17.8: a converter that serves several groups; cap, typical and most from the chips 0 to 7."""
    ages, CASES, MEANS, WIDTHS, WHEN = plan_of(folder("E17.8"))["e17_8"]["t"], c178.CASES, c178.MEANS, c178.WIDTHS, c178.WHEN
    at, su, S, some = [T.index(t) for t in ages], np.array(R.stage), R.S, NEW if new else ALL
    base, rec = [R.base(b, some) for b in range(len(R.use))], list(R.records("shared", some))
    grown, ref = {}, {}
    for b, s in enumerate(R.stage):
        ms, law = np.load(folder("E17") / "records" / f"ev_{b}.npz")["ms"][R.arm][:, :, c17.OFFS.index("p1")], np.load(folder("E17.2") / "records" / f"law_{b}.npz")["rho17"][R.arm][1, 1]
        grown.setdefault(s, []).append(np.stack([np.median(np.sqrt(ms / ms[:1]), axis=-1), law])[:, at])
    most = lambda v: np.sort(v, axis=None)[v.size - 1 - math.floor(0.01 * v.size + 1e-9)]  # noqa: E731
    for s, v in grown.items():
        v = np.array(v)                                                      # tile x (median, law) x age x chip
        ref |= {(s, t): (most(v[:, 0] / v[:, 1]), float(np.median(v[:, 0, i])), most(v[:, 0, i])) for i, t in enumerate(ages)}
    if not new:
        plain(R, "shared/references", lambda x: (x["stage"], float(x["t_rel"])), ref, ["cap", "typical", "most"])
        shared_records(R, seen, base, rec, ages)
    # averages, limits of the sample as in E17.8
    Wu, B, K = draws(R.stage, S.B, R.e["seed_base"], 11, 0), S.B, np.array([x[3] // M for x in R.use])
    parts, tw = {"t0": slice(0, 1), "matched": slice(1, B + 2), "matched_tile": slice(B + 2, None)}, S.tw
    tiled = lambda v, on=slice(None): (Wu * tw * v)[..., on].sum(axis=-1) / (Wu * tw)[:, on].sum(axis=1)  # noqa: E731
    network = lambda v: sum(c * (Wu * v)[..., su == s].sum(axis=-1) / Wu[:, su == s].sum(axis=1) for s, c in zip(STAGES, S.checks))  # noqa: E731
    found, healthy, groups, told, bits = {}, {}, {}, {}, {c: [i for i, (x, f) in enumerate(CASES) if x == c and f in m] for c, _, m in MEANS}
    for i, t in enumerate(ages):
        if new and t != R.e["t_primary"]:
            continue
        k0, k1, hit, H = [], [], [], []
        for b, (z, r) in enumerate(zip(base, rec)):
            x, q, c = z["healthy"][1, at[i]].astype(float), R.point["p1_shrunk"][su[b]], ref[su[b], t]
            H.append(np.maximum(x[..., 0] / q[0], np.sqrt(x[..., 1] / q[1])))                                                            # chip x window x group
            first, law = z["ms"][1, 0], z["law"][1, at[i]]
            k, h = c178.growth(z["ms"][1, at[i]], first, law, c)
            kf, hf = c178.growth(r["ms"][i], first[:, None], np.repeat(law[:, None], len(CASES), axis=1), c)                             # chip x case x group
            k0, k1, hit = k0 + [k], k1 + [kf], hit + [[np.concatenate([h[x][:, None], hf[x]], axis=1).mean(axis=0) for x in ("law", "table")]]
        for a, h in zip(("law", "table"), np.moveaxis(np.array(hit), 1, 0)):
            told |= {(a, *x, i): tiled(h[:, j]) for j, x in enumerate([["none", "none"], *CASES])}
            told |= {(a, c, "bits", i): np.mean([tiled(h[:, 1 + j]) for j in m], axis=0) for c, m in bits.items()}
        for w in ("law", "median", "capped") if new else WIDTHS:
            v, factor = [h / k[w][:, None] for h, k in zip(H, k0)], np.ones((2 * B + 3, len(su)))    # above 1, above the factor of the groups, of the tiles
            for s in STAGES:
                on = np.nonzero(su == s)[0]
                for cols, get in ((parts["matched"], lambda x: x), (parts["matched_tile"], lambda x: x.max(axis=-1))):
                    y = [get(v[b]).ravel() for b in on]
                    factor[cols, on[0]:on[-1] + 1] = top(np.concatenate(y), np.repeat(on, [len(x) for x in y]), Wu, R.e["alpha_window"])[:, None]

            def share(x, b, near=LIMIT):
                """Share of the values above every limit (columns), the limit raised, as it is, and lowered (rows)."""
                return exceed(x, np.array([1 + near, 1, 1 - near])[:, None] * factor[:, b])  # noqa: B023
            for kind, get in (("group", lambda x: x), ("tile", lambda x: x.max(axis=-1)))[:1 if new else 2]:
                # a factor is one of the healthy windows: no allowance
                h = np.stack([np.stack([share(get(x), b)[:, 0], *share(get(x), b, 0)[:, 1:].T], axis=1) for b, x in enumerate(v)], axis=-1)
                healthy |= {(w, i, how, kind): network(h[:, c]) for how, c in parts.items()}
                for m, when in enumerate(WHEN):
                    for j, x in enumerate(CASES):
                        h = np.stack([share(get(rec[b]["windows"][m, i, :, :, j] / (k0[b][w] if m == 0 else k1[b][w][:, j])[:, None]), b) for b in range(len(su))], axis=-1)
                        found |= {(w, i, *x, when, how, kind): tiled(h[:, c]) for how, c in parts.items()}
                    for (c, name, f), how in ((x, y) for x in MEANS for y in parts):
                        found[w, i, c, name, when, how, kind] = np.mean([found[w, i, c, x, when, how, kind] for x in f], axis=0)
            for c in () if new else ("across", "tile"):                      # the fault in n groups of the tile, from that of the site on
                for k_ in dict.fromkeys(K):
                    for n in range(1, k_ + 1):
                        y = np.zeros((3, B + 1, len(su)))
                        for b in np.nonzero(K == k_)[0]:
                            z, d = base[b], np.arange(len(base[b]["group"]))[:, None]
                            g = (z["group"][:, None] + np.arange(n)) % k_
                            for j in bits[c]:
                                now = z["ms"][1, at[i]].copy()
                                now[d, g] = rec[b]["ms"][i, :, j][d, g]
                                k = c178.growth(now, z["ms"][1, 0], z["law"][1, at[i]], ref[su[b], t])[0][w]
                                y[..., b] += share(np.moveaxis(rec[b]["windows"][1, i, :, :, j], 1, 2)[d, g] / k[d, g][..., None], b)[:, parts["matched"]] / len(bits[c])
                        groups[w, i, c, k_, n] = tiled(y, K == k_)
    if not new:
        shared_tables(R, ages, found, healthy, groups, told)
    N = lambda w, c, when="before": found[w, ages.index(R.e["t_primary"]), c, "bits", when, "matched", "group"]  # noqa: E731
    three = {f"P{n + 1}": (N("law", c), N("median", c)) for n, c in enumerate(("across", "tile", "checksum"))}
    return three | {"P4": (N("capped", "across"), N("median", "across")), "P5": (N("law", "across"), N("law", "across", "after"))}


def centre(R, seen):
    """E17: what is subtracted from the residual; the group's own width at the last renewal."""
    base, rec = [R.base(b) for b in range(len(R.use))], [load(R.path / "centre" / "records" / f"{b}.npz") for b in range(len(R.use))]
    named = plan_of(folder("E17.2"))["faults"]
    for z, y in zip(base, rec):
        for o in (0, 1):
            w, on = own(z["ms"][o]) / own(z["ms"][o][:1]), np.arange(R.n)
            for k, mine, u in (("healthy", z["healthy"][o], w[:, :, None]), ("faulty", z["faulty"][o][:, :, :, [named.index(f) for f in NINE]], w[:, on, z["group"]][:, :, None, None])):
                mine = np.stack([mine[..., 0] / u, mine[..., 1] / u ** 2], axis=-1)
                seen.add(f"A centre at zero and at the probe, {k} windows: those of E17.2 and E17.6 over the width of the last renewal", mine, y[k][o], SINGLE)
    for b in range(0, len(R.use), 6 if R.smoke else 2):
        c = R.chips[(b // 2 if not R.smoke else b) % R.n]
        A, fp, d = R.array(b, c), site(R.s17, b, c, ROWS, R.use[b][3] // M), c - R.chips[0]
        for i, t in enumerate(T):
            rng, Xs, X = ss(R.s17, 2, 1, b, c, i), R.codes(c, "store", i, b), R.codes(c, "use", i, b)
            k = A.renew(max(t / 2, 1.0), Xs[:R.nl], Xs[R.nl:], R.e2["corr"], rng)
            S = A.state(t, rng.standard_normal((2,) + A.gp.shape))
            cd, ck = A.codes(X, S)
            x_c, x_s = A.parts(cd, ck)
            bad = [A.fault(X, S, f, fp, cd, ck, None) for f in NINE]
            for r, name in enumerate(CENTRES):
                o = OFFSET[name]
                s = own(k["ms"][o])
                seen.add("B centre: healthy windows, every rule and age", c17.three(A.z(o, X, x_c, x_s, k, slice(None)) / s)[..., :2], rec[b]["healthy"][r, i, d], SINGLE)
                z = np.stack([c17.three(A.z(o, *x, k, slice(fp["g"], fp["g"] + 1)) / s[fp["g"]])[:, 0, :2] for x in bad], axis=1)
                seen.add("B centre: group with a fault, every rule, age and fault", z, rec[b]["faulty"][r, i, d], SINGLE)
    val = {}
    for r, name in enumerate(CENTRES):
        for i, t in enumerate(T):
            v = evaluate(R.S, [(z["healthy"][r, i], z["faulty"][r, i]) for z in rec], {"full": R.lim[name]}, [np.ones(R.n)] * len(rec), R.e["alpha_window"], NINE)
            val |= {(name, t, {"full": "t0"}.get(k[0], k[0]), k[1]): x for k, x in v.items()}
    at, parts = lambda x: (x["rule"], float(x["t_rel"])), (*STAGES, "network")  # noqa: E731
    R.check("centre/rates", lambda x: (*at(x), "t0", x["part"]), {k: v for k, v in val.items() if k[3] in parts}, [("windows_reported", "lo", "hi")])
    R.check("centre/detection", lambda x: (*at(x), x["limits"], x["fault"]), {k: v for k, v in val.items() if k[3] in NINE}, [("tiles", "lo", "hi")])
    R.check("centre/nine", lambda x: (*at(x), x["limits"], "nine"), {k: v for k, v in val.items() if k[3] == "nine"}, [("nine_tiles", "lo", "hi")])


def noise_records(R, seen, rec, names, faults):
    """Records of the earlier run, windows of E17.2 under `state`, and arrays of the new chips from the draws."""
    P4, one = plan_of(folder("E16.4")), c162.RULE["p1_shrunk"]
    for b, z in enumerate(rec):
        x = load(folder("E16.4") / "records" / f"tile_{b}.npz")
        for k in ("healthy", "faulty", "ms"):
            seen.add("A noise: records of the chips 0 to 7 are those of E16.4", z[k][:, :, :8], x[k], 0)
    named, state = plan_of(folder("E17.2"))["faults"], names.index("state")
    for b, z in enumerate(rec):                                              # no noise that is new in every input: the windows of E17.2 over the width of the last renewal
        x, q, on = R.base(b), R.point["p1_shrunk"][R.stage[b]], np.arange(R.n - 8)
        u = own(x["ms"][1, :, :R.n - 8]) / own(x["ms"][1, :1, :R.n - 8])
        for k, w, f in (("healthy", u[:, :, None], slice(None)), ("faulty", u[:, on, x["group"][on]][:, :, None, None], [named.index(f) for f in faults])):
            v = x[k][1, :, :R.n - 8].astype(float)[..., f, :]
            seen.add("A noise: `state` on the new chips, windows of E17.2 over the width of the last renewal", np.maximum(v[..., 0] / q[0], np.sqrt(v[..., 1] / q[1])) / w, z[k][state][:, 8:], SINGLE)
    c16 = c162.c16
    for n, b in enumerate(range(4, len(R.use), 28 if R.smoke else 8)):
        c = R.early[8:][n % len(R.early[8:])]
        ln, r0, k0, w = R.use[b]
        f, q = site(R.s17, b, c, ROWS, w // M), R.point["p1_shrunk"][R.stage[b]]
        for j, (_, cond) in enumerate(P4["conditions"]):
            cond = {k: tuple(v) if isinstance(v, list) else v for k, v in cond.items()}
            A = c162.Chip(R.net.V[ln][r0:r0 + ROWS, k0:k0 + w], R.des[f"use{b}"] / 255.0, cond, c16.plan15.E15Config(), c16.plan_file.E16Config(),
                          c16.ss(R.s17, 1, 1, b, c), c16.ss(R.P["e16_4"]["seed_base"], 1, b, c, j), c16.E9Config().g_ref)
            for i, t in enumerate(T):
                gen, Xs, X = ss(R.s17, 2, 1, b, c, i), R.codes(c, "store", i, b), R.codes(c, "use", i, b)
                k = A.renewal(max(t / 2, 1.0), Xs[:R.nl], Xs[R.nl:], False, gen)
                ms = A.six[one]
                S, k = A.working(t, Xs[:R.nl], Xs[R.nl:], k, gen)
                cd, ck, z = A.out(X, S, False, None)
                fk, fs = A.broken(X, S, False, z, cd, ck, (f["g"], f["i1"], f["j1"], f["i8"], f["j8"], f["pol"]))
                seen.add("B noise: mean squares at the last renewal, new chips, every condition", ms, rec[b]["ms"][j, i, c], 1e-8)
                for key, u, s in (("healthy", A.after(X, *A.net(cd, ck), k, None), own(ms)), ("faulty", A.after(X, fk, fs, k, f["g"]), own(ms)[f["g"]])):
                    v = c17.three(u[one] / s)[..., :2]
                    seen.add(f"B noise: {key} windows, new chips, every condition and age", np.maximum(v[..., 0] / q[0], np.sqrt(v[..., 1] / q[1])), rec[b][key][j, i, c], 1e-5)
            A.dT, A.sc = 0.0, 1.0


def noise(R, seen, new=False):
    """E16.4: the part of the read noise that is new in every input; limits of E17 on every tile, width of the law or of the last renewal."""
    P4, some = plan_of(folder("E16.4")), NEW if new else ALL
    e, names, faults, rec = R.P["e16_4"], [c[0] for c in P4["conditions"]], list(c162.FAULTS), list(R.records("noise", some))
    if not new:
        noise_records(R, seen, rec, names, faults)
    r2 = folder("E17.2") / "records"
    law = [np.concatenate([np.load(r2 / f"law_{b}.npz")["rho17"][R.arm][1, 1], np.load(r2 / f"tile_{b}.npz")["rho"][1, 1]], axis=1)[:, :R.n][:, some] for b in range(len(R.use))]
    W, su, val = draws(R.stage, e["n_boot"], e["seed_base"], 11, 0), np.array(R.stage), {}
    tw, near = R.S.tw, np.array([1 + LIMIT, 1, 1 - LIMIT])
    for j, name in enumerate(names):
        for width in ("law",) if new else ("law", "measured"):
            for i, t in enumerate(T):
                h, d = np.empty((3, len(su))), np.empty((len(faults), 3, len(su)))
                for b, z in enumerate(rec):
                    # over the width that the record was divided by, that of the last renewal
                    f = np.ones(z["ms"].shape[2:]) if width == "measured" else own(z["ms"][j, i]) / own(z["ms"][j, 0]) / law[b][i][:, None]
                    x, y = z["healthy"][j, i] * f[:, None], z["faulty"][j, i] * f[np.arange(len(z["group"])), z["group"]][:, None, None]
                    h[:, b], d[..., b] = [(x > q).mean() for q in near], np.array([(y > q).mean(axis=(0, 1)) for q in near]).T
                st = {s: (W * h[:, None])[..., su == s].sum(axis=-1) / W[:, su == s].sum(axis=1) for s in STAGES}
                val |= {(name, width, t, s): v for s, v in st.items()} | {(name, width, t, "network"): sum(st[s] * c for s, c in zip(STAGES, R.S.checks))}
                x = (W * tw * d[:, :, None]).sum(axis=-1) / (W * tw).sum(axis=1)
                val |= {(name, width, t, f): v for f, v in zip(faults, x)} | {(name, width, t, "nine"): np.mean([v for f, v in zip(faults, x) if nine(f)], axis=0)}
    if not new:
        at, parts = lambda x: (x["new_in_every_input"], x["width"], float(x["t_rel"])), (*STAGES, "network")  # noqa: E731
        R.check("noise/rates", lambda x: (*at(x), x["part"]), {k: v for k, v in val.items() if k[3] in parts}, [("windows_reported", "lo", "hi")])
        R.check("noise/detection", lambda x: (*at(x), x["fault"]), {k: v for k, v in val.items() if k[3] not in parts}, [("tiles", "lo", "hi")])
    p = e["t_primary"]
    return {k: (val["all", "law", p, x], val["state", "law", p, x]) for k, x in (("P1", "network"), ("P2", "nine"))}


def finite(x):
    """Values without a reference or a limit are stored as such."""
    return np.where(np.isfinite(x), x, -1.0)


def reads_tables(R, names, L, val, stage):
    X = R.table("reads/limits")
    rows_once(R.log, "C reads/limits.csv: every row once", [(x["stage"], float(x["t_rel"])) for x in X], L)
    compare(R.log, "C reads/limits.csv", finite(np.array([L[x["stage"], float(x["t_rel"])] for x in X])), finite(np.array([[float(x[n]) for n in names] for x in X])))
    for name in ("healthy", "detection"):
        key = lambda x: (x.get("fault", "none"), x["converters"], float(x["t_rel"]), x["compared"])  # noqa: E731
        X = R.table(f"reads/{name}")
        want = {k for k in val if (k[0] == "none") == (name == "healthy") and (k[2], k[3]) != (1.0, "weights")}                         # at t0 the comparison has no reference
        R.check(f"reads/{name}", key, val, [("arrays", "lo", "hi")], want)
        X = [x for x in X if key(x) in val]
        compare(R.log, f"C reads/{name}.csv: every stage", [stage[key(x)] for x in X], [[float(x[s]) for s in STAGES] for x in X])


def reads_records(R, seen, rec, dev, faults):
    """Records of the earlier run, and arrays of the new chips from the draws."""
    P6, seed, ages = plan_of(folder("E14.6")), R.P["e14_6"]["seed_base"], R.P["e14_6"]["t"]
    c142 = c146.c142
    for b, z in enumerate(rec):
        seen.add("A reads: records of the chips 0 to 7 are those of E14.6", finite(z[:, :, :8]), finite(np.load(folder("E14.6") / "records" / f"tile_{b}.npz")["stats"]), 0)
    for b, z in enumerate(dev):
        seen.add("A reads: records of the development arrays are those of E14.6", finite(z), finite(np.load(folder("E14.6") / "records" / f"dev_{b}.npz")["stats"]), 0)
    model = c142.MODELS[c142.E14Config().model]

    def array(x, k, kind, b, d):
        W = R.net.V[x[0]][x[1]:x[1] + ROWS, x[2]:x[2] + x[3]]
        A = c146.Chip(W, R.des[f"{kind}{b}"] / 255.0, model, c142.plan15.E15Config(), ss(seed, 1, k, b, d), c142.E9Config().g_ref)
        A.W, A.seen = W, []
        return A
    for n, b in enumerate(range(2, len(R.use), 28 if R.smoke else 9)):
        c = R.early[8:][n % len(R.early[8:])]
        A = array(R.use[b], 1, "use", b, c)
        A.put(site(R.s17, b, c, ROWS, R.use[b][3] // M))
        for a, (_, rough) in enumerate(P6["converters"]):
            ref, A.rough = None, rough
            for i, t in enumerate(ages):
                Xt, gen = R.codes(c, "store", T.index(t), b)[R.nl:], np.random.default_rng(np.random.SeedSequence([seed, 2, 1, b, c, i]))
                S = [A.state(t, gen) for _ in range(3)]
                for j, f in enumerate(faults):
                    A.f = None if f == "none" else f
                    v, m = A.five(Xt, S, ss(seed, 3, 1, b, c, i), ref if i else None)
                    ref = m if ref is None else ref
                    seen.add("B reads: five values, new chips, every fault, age and converter", finite(np.array(v, float)), finite(rec[b][a, i, c, j]), 2e-5)


def reads(R, seen, new=False):
    """E14.6: one read of every row at a renewal."""
    P6, e = plan_of(folder("E14.6")), R.P["e14_6"]
    faults, ages, names, seed = ["none", *P6["faults"]], e["t"], P6["values"], e["seed_base"]
    dev, rec = [np.load(R.path / "reads" / "records" / f"dev_{b}.npz")["stats"] for b in range(len(R.dev))], [z["stats"] for z in R.records("reads", NEW if new else ALL)]
    if not new:
        reads_records(R, seen, rec, dev, faults)
    # limits, tables
    su, L, rows = np.array(R.stage), {}, {**{n: [n] for n in names}, **P6["compared"]}
    for s in STAGES:
        D = np.concatenate([z[0, :, :, 0] for z, x in zip(dev, R.dev) if x[0].startswith(s + ".")], axis=1).astype(float)              # age x array x value
        last = lambda v, q: np.sort(v)[math.ceil(round(q * len(v), 9)) - 1]  # noqa: E731
        for i, t in enumerate(ages):
            L[s, t] = np.array([last(D[i, :, j], 1 - e["alpha"] / 3) for j in range(3)] + [e["zero_limit"], last(D[i, :, 4], 1 - e["alpha"]) if i else np.inf])
    W, val, stage, arms = draws(R.stage, e["n_boot"], seed, 11, 0) * R.S.tw, {}, {}, [a[0] for a in P6["converters"]]
    for name, some in rows.items():
        js = [names.index(x) for x in some]
        hit = [(z[..., js] > np.array([L[s, t][js] for t in ages])[:, None, None]).any(axis=-1).mean(axis=2) for z, s in zip(rec, su)]
        hit = np.array(hit)                                                  # tile x converter x age x fault
        for a, i, j in np.ndindex(hit.shape[1:]):
            k = faults[j], arms[a], ages[i], name
            val[k], stage[k] = np.stack([(W @ hit[:, a, i, j]) / W.sum(axis=1)] * 3), [hit[su == s, a, i, j].mean() for s in STAGES]
    if not new:
        reads_tables(R, names, L, val, stage)
    V = lambda f, name, arm="ideal": val[f, arm, e["t_primary"], name]  # noqa: E731
    return {f"P{n + 1}": (V(f, "rows"), V(f, "weights")) for n, f in enumerate(("word_line_open", "dac_7_0", "data_device_stuck", "data_line_open"))} | \
        {"P5": (V("none", "rows"), np.full((3, e["n_boot"] + 1), e["alpha"])), "P6": (V("word_line_open", "rows", "noise_1"), V("word_line_open", "rows"))}


def conditions(R):
    """The comparison of the median with the law at a renewal, changed conditions of E16.5, tiles without a fault."""
    cases = plan_of(folder("E16.5"))["cases"]
    cap = {r["stage"]: float(r["cap"]) for r in table(folder("E17.8") / "references.csv")}             # one per stage for every age
    W, h = draws(R.stage, R.S.B, R.e["seed_base"], 11, 2) * R.S.tw, np.empty((len(R.use), len(cases), len(T)))
    for b, s in enumerate(R.stage):
        z = load(folder("E16.5") / "records" / f"tile_{b}.npz", ("ms", "first", "law"))
        med = np.median(np.sqrt(z["ms"][:, :, :, 0] / z["first"][:, None, :, 0]), axis=-1)                                               # condition x age x chip, centre at the probe
        h[b] = (med > cap[s] * z["law"]).mean(axis=2)
    val = {(run, name, t): np.stack([(W @ h[:, j, i]) / W.sum(axis=1)] * 3) for j, (run, _, name) in enumerate(cases) for i, t in enumerate(T)}
    R.check("conditions/tiles", lambda x: (x["run"], x["condition"], float(x["t_rel"])), val, [("tiles_reported", "lo", "hi")])
    old = {(x["run"], x["condition"], float(x["t_rel"])): float(x["tiles_reported_at_the_renewal"]) for x in table(folder("E17.8") / "conditions.csv") if x["width"] == "law"}
    X = R.table("conditions/tiles")
    mine = [(old.get((x["run"], x["condition"], float(x["t_rel"])), -1.0), float(x["with_244_arrays"] or -1)) for x in X]
    compare(R.log, "C conditions/tiles.csv: earlier values, those of E17.8", [a for a, _ in mine], [b for _, b in mine])


def summary(R):
    """summary.csv: every value with its interval stands in the table of its part, in a row that the case names, and the earlier value in the same row and
    column of the table of the earlier experiment."""
    of = {"online": "E17.4", "renewal": "E17.3", "median": "E17.7", "shared": "E17.8", "centre": "E17", "noise": "E16.4", "reads": "E14.6"}
    tables, X, bad, new, n = {}, R.table("summary"), 0, 0, 0
    number = lambda c: c.endswith(("lo", "hi", "tiles")) or c in ("value", "arrays", "windows_reported", "group_windows", "tile_windows", *STAGES)  # noqa: E731
    for x in X:
        k = x["part"], x["table"]
        if k not in tables:
            old = [r for r in table(folder(of[k[0]]) / k[1]) if r.get("arm", "timed") == "timed"]
            names = [c for c in R.table(f"{k[0]}/{k[1][:-4]}")[0] if not number(c)]
            old = [r for r in old if k[0] != "centre" or r["limits"] != "pool"]                        # E17: limits per stage
            tables[k] = names, R.table(f"{k[0]}/{k[1][:-4]}"), {tuple("t0" if (c, r[c]) == ("limits", "stage") else r[c] for c in names): r for r in old}
        names, rows, old = tables[k]
        case, place = x["case"].split(", "), None
        case = [", ".join(case[:-1]), case[-1]] if k[1] == "exact.csv" else case                      # the names of the quantities contain commas
        for r in rows:
            if set(case) - {"matched", "network"} <= {r[c] for c in names}:
                cols = [c for c in r if number(c) and not c.endswith(("lo", "hi")) and r[c] == x["value"]]
                pairs = lambda c: ((c + "_lo", c + "_hi"), (c.replace("tiles", "lo"), c.replace("tiles", "hi")), ("lo", "hi"))  # noqa: E731
                cols = [c for c in cols if any((r[a], r[b]) == (x["lo"], x["hi"]) for a, b in pairs(c) if a in r)]
                if cols and ("matched" not in case or cols[0].startswith("matched") or r.get("limits") == "matched") and ("network" not in case or r["part"] == "network"):
                    place = r, cols[0]
                    break
        n += 1
        if place is None:
            bad += 1
            continue
        r = old.get(tuple(place[0][c] for c in names))
        new += r is None
        bad += (x["with_488_arrays"] != "") if r is None else x["with_488_arrays"] == "" or abs(float(x["with_488_arrays"]) - float(r[place[1]])) > EXACT
    R.log.item("D summary.csv: values with their intervals and the earlier values stand in the tables", n, bad, None, f"{new} without an earlier value")
    R.log.item("D summary.csv: every case once", len(X), len(X) - len({(x["part"], x["table"], x["case"]) for x in X}))


def claims(R, est, fresh):
    """claims.csv: estimates on all arrays and on the new chips alone, two-sided p values of at least 2 / replicates, Holm within the claims of an experiment
    that are tested again; earlier values."""
    X = {(x["experiment"], x["id"]): x for x in R.table("claims")}
    want = {(n, k) for n, v in est.items() for k in v}
    R.log.item("D claims.csv: every claim once", len(want), len(set(X) ^ want) + abs(len(R.table("claims")) - len(want)))
    side = lambda lo, hi: 1 if lo > 0 else -1 if hi < 0 else 0  # noqa: E731
    seen = {}
    for prefix, what, val in (("", "all arrays", est), ("new_chips_", "the new chips alone", fresh)):
        mine, prob = [], []
        for n, some in val.items():
            d = {k: np.stack([a[0] - b[2], a[1] - b[1], a[2] - b[0]]) for k, (a, b) in some.items()}
            p, holm, h = {}, {}, 0.0
            for k, v in d.items():
                v = np.round(v[1][1:], 12)                                   # equal shares differ by nothing
                p[k] = max(2 / R.S.B, min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))
            for i, k in enumerate(sorted(p, key=lambda k: p[k])):
                h = max(h, min(1.0, p[k] * (len(p) - i)))
                holm[k] = h
            for k in some:
                if (n, k) in X:
                    seen[prefix, n, k] = ends(d[k], R.level)
                    mine.append((seen[prefix, n, k], X[n, k]))
                    prob.append(([p[k], holm[k]], X[n, k]))
        between(R.log, f"D claims.csv, {what}: estimates and intervals", np.moveaxis(np.array([v for v, _ in mine]), 1, 0), [[float(x[prefix + c]) for c in ("estimate", "lo", "hi")] for _, x in mine])
        compare(R.log, f"D claims.csv, {what}: p values, Holm", [v for v, _ in prob], [[float(x[prefix + c]) for c in ("p_at_most", "p_holm")] for _, x in prob])
    old, same = [], []
    for (n, k), x in X.items():
        if (n, k) in want:
            b = next([float(y[c]) for c in ("estimate", "lo", "hi")] for y in table(folder(n) / "primary.csv") if y["id"] == k)
            old.append([b, [float(x[f"before_{c}"]) for c in ("estimate", "lo", "hi")]])
            same += [(side(*seen[p, n, k][1, 1:]) == side(*b[1:]), x[c]) for p, c in (("", "same_side_as_before"), ("new_chips_", "same_side_on_the_new_chips"))]
    compare(R.log, "D claims.csv: earlier values", [a for a, _ in old], [b for _, b in old])
    R.log.item("D claims.csv: same side of zero as before", len(same), sum(a != (b in ("1", "True")) for a, b in same))
    for part, n in (("online", "E17.4"), ("renewal", "E17.3"), ("noise", "E16.4"), ("reads", "E14.6")):
        P = R.table(f"{part}/primary")
        R.log.item(f"D {part}/primary.csv: the rows of claims.csv", len(P), sum((n, x["id"]) not in X or any(x[c] != X[n, x["id"]][c] for c in x) for x in P) + abs(len(P) - len(est[n])))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    log = Log()
    R = Run(Path(sys.argv[1]).resolve(), log)
    want = ALWAYS | ({} if R.smoke else FULL)
    log.item("A plan: seed, ages, chips, replicates, parts, rules of the centre, runs", len(want) + 3,
             sum(R.e[k] != v for k, v in want.items()) + (R.P["parts"] != PARTS) + (R.P["centres"] != CENTRES) + (R.P["runs"] != RUNS))
    for k, n in (("e16_4", "E16.4"), ("e14_6", "E14.6")):
        x = plan_of(folder(n))[k]
        other = ("chips", "n_boot") if R.smoke else ("chips",)
        log.item(f"A plan of {n}: as there, except the chips" + (" and the replicates" if R.smoke else ""), len(x), sum(R.P[k][i] != v for i, v in x.items() if i not in other) + (R.P[k]["chips"] != R.n))
    hashes(log, R.cfg, R.smoke)
    seen, est, fresh = Differences(), {}, {}
    for val, new in ((est, False), (fresh, True)):
        val["E17.4"] = online(R, seen, new)
        val["E17.3"], val["E17.7"] = renewal(R, seen, new)
        val["E17.8"] = shared(R, seen, new)
        val["E16.4"], val["E14.6"] = noise(R, seen, new), reads(R, seen, new)
    centre(R, seen)
    conditions(R)
    seen.report(log)
    print(f"windows of the renewal part that end at 6e4: {R.ended}")
    summary(R)
    claims(R, est, fresh)
    return log.end(R.path)


if __name__ == "__main__":
    sys.exit(main())
