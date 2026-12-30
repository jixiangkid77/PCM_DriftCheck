#!/usr/bin/env python3
"""Independent check of an E12.10 run, written from experiments/E12.10/E12_10_protocol.md and the plan; the experiment code is not used. Arrays, renewals, fault
sites, onsets and errors of the ResNet-18 are those of the check of E12.9, those of the transformer of the checks of E18 and E18.6. Window sums, levels, factors,
test reads, limits of the probe reads, verifications and tables are computed here.

  A  plan against the protocol, hashed inputs, shape of the records; limits of the window sums and tolerances from the development records of E17, E12.3 and
     E18.6; limits of the probe reads from those of E12.6 and of this run; windows and factors; every value of limits.csv
  B  development arrays of the transformer rebuilt from the seeds: largest change of the probe per group. Arrays of both networks rebuilt with every policy,
     age, fault and error; levels of the windows of the ResNet-18. The experiment runs no network: its inputs are the stored ones of E17, E17.2 and E18
  C  R0 against the records of E12.9 and E18.6; first report, catch and count fit together; windows against the reports of `quarter` and `fixed_equal`
  D  every table from the records, with intervals, p values and Holm

Counts and times have to be equal. Levels, limits and factors pass through single precision and may differ by 1e-6 of their size; a window of the transformer
whose stored level is no further than that from its limit can fall to either side. Tables are compared at 1e-9.

    python experiments/E12.10/independent/e1210_check.py results/E12.10/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.11", "E12.6", "E12.9", "E18", "E18.6")]
import e129_check as c129  # noqa: E402
import e18_check as c18  # noqa: E402
import e186_check as c186  # noqa: E402
from e17_check import M, adc, draws, read_state, site, ss  # noqa: E402
from e126_check import broken  # noqa: E402
from e1711_check import Log, compare, hashes, table  # noqa: E402

# ---- the protocol ----
RUNS = {"E17": "20261224_2358", "E17.2": "20261225_1413", "E12.3": "20261225_0145", "E12.4": "20261225_0541", "E12.6": "20261225_0833", "E17.6": "20261225_1704", "E12.7": "20261225_1731",
        "E12.9": "20261229_0220", "E18": "20261228_0318", "E18.6": "20261230_0035"}
FULL = {"t": [1.0, 1e2, 1e4, 1e6], "chips_resnet": 16, "chips_vit": 8, "dev_chips": 8, "n_boot": 1000}
ALWAYS = {"seed_base": 20261540, "dev_states": 4, "n_verify": 8, "horizon": [100, 1000, 7000], "quantiles": [0.5, 0.9], "t_primary": 1e4, "level": 0.95}
POLICIES = {"quarter": ["law", False], "fixed_quarter": ["t0", False], "fixed_equal": ["t0", True], "tests": ["reads", 1.0], "tests_quarter": ["reads", 0.25]}
NAMES, AGAINST = list(POLICIES), ["fixed_equal", "fixed_quarter", "tests_quarter", "tests"]
FAULTS = {"resnet": c129.FAULTS, "vit": c186.FAULTS}
COSTLY = {"resnet": ["adc_7_0", "adc_6_1"], "vit": ["adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1"]}
NINE = ["data_line_open"] + [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)]
ERRORS, BURSTS = ["flip_7", "flip_6"], [1, 5, 10, 20, 50, 100, 200]
QUARTER, READS = 0.00125, (0.0048, 0.0012)                                   # share of the healthy windows above each window sum; of the healthy groups in a probe read
STEP, REFS, OFF = 16, (85, -86), 4                                           # inferences between two test reads; codes of the references; steps that a reference may be off
ROWS, K, PROBE = c18.ROWS, c18.K, c18.PROBE
EXACT, SINGLE = 1e-9, 1e-6
ARRAYS, EVERY, DEV = 61, 2, 3                                                # formal run, part B: arrays of the ResNet-18; every which tile of the transformer and of its development tiles


def top(v, share):
    """Smallest value whose share of the values up to it reaches 1 - share."""
    v = np.sort(np.asarray(v, float), axis=None)
    return float(v[math.ceil(round((1 - share) * v.size, 7)) - 1])


def window_sums(z, single):
    """Windows of 100 x inference: running sum and running sum of squares. single: the residuals of the ResNet-18 are kept in single precision."""
    w = (z.astype(np.float32).astype(float) if single else np.asarray(z, float)).reshape(-1, 100)
    return np.cumsum(w, axis=1), np.cumsum(w * w, axis=1)


def passes(z, lim, single):
    """First inference of every window at which a sum passes its limit."""
    a, b = window_sums(z, single)
    hit = (np.abs(a) > 100 * lim[0]) | (b > 100 * lim[1])
    return [100 * i + int(h.argmax()) for i, h in enumerate(hit) if h.any()]


def levels(z, lim, single):
    a, b = window_sums(z, single)
    return np.maximum(np.abs(a).max(axis=1) / 100 / lim[0], np.sqrt(b[:, -1] / 100 / lim[1]))


def change(y, y0):
    """Largest change of the 16 data codes of every group against the probe read of the renewal."""
    y, y0 = np.asarray(y, float), np.asarray(y0, float)
    return (np.abs(y - (y @ y0) / (y0 @ y0) * y0) / np.abs(y0).mean()).reshape(-1, M).max(axis=1)


def bit(code, f):
    """A converter code with a stuck or an inverted bit."""
    v, b = int(code) % 256, 1 << int(f.split("_")[1])
    v = v ^ b if f.startswith("flip") else v | b if f.endswith("1") else v & ~b
    return v - 256 if v > 127 else v


# ---- arrays ----
class Resnet:
    """An array of the ResNet-18 as the check of E12.9 builds it."""
    single = True

    def __init__(self, G, b, d):
        self.G, self.C = G, c129.Chip(G.R9, G.net, G.des, b, d, None, None)
        C = self.C
        self.g, self.K, self.N, self.onset, self.starts, self.reads, self.part, self.tol = C.fp["g"], C.A.K, G.R9.N, C.onset, C.starts, C.reads, C.st, C.many

    def age(self, t):
        C = self.C
        i = self.G.R9.T.index(t)
        C.age(i)
        self.s0, self.rho, self.er = c129.spread(C.first["p1"]), float(C.law[i]), C.k["e"]

    def cols(self, g):
        return np.r_[g * M:(g + 1) * M, self.C.A.C + g]

    def see(self, f=""):
        """Residuals minus their centre, squared errors of the columns, change of the probe per group, whether the references tell."""
        C = self.C
        A, k = C.A, C.k
        cd, ck = A.with_fault(C.X, C.S, f, C.fp, 0.0)
        far = change(A.with_fault(A.p[None], C.S, f, C.fp, 0.0)[0][0], k["y"])
        refs = [bool(f) and abs(int(broken(np.array([r]), f)[0]) - r) > OFF for r in REFS]
        return A.z("p1", C.X, *A.parts(cd, ck), k, slice(None)), C.W.err(C.X, cd, ck, k["kap"]) ** 2, far, refs

    def faulty(self, f):
        u, E, far, refs = self.see(f)
        return u[:, self.g], E[:, self.cols(self.g)], far[self.g], refs


class Vit:
    """An array of the transformer as the check of E18.6 builds it, with its probe reads."""
    single = False

    def __init__(self, G, b, c):
        self.G, self.b, self.c, self.at = G, b, c, site(G.R18.seed, b, c, ROWS, K)
        s6 = G.p186["seed_base"]
        self.g, self.K, self.N, self.onset, r = self.at["g"], K, 8000, int(ss(s6, 4, b, c).integers(0, 1000)), ss(s6, 5, b, c)
        self.starts = [r.integers(0, 1000 - x + 1, 8) + 1000 * np.arange(8) for x in BURSTS]
        self.reads = np.arange(int(ss(G.e["seed_base"], 5, b, c).integers(STEP)), self.N, STEP)
        self.part, self.first = G.kind[1][b], c186.Rebuilt(G.net18, G.D, 1, b, c, 0)
        self.tol = G.tol[self.part]

    def age(self, t):
        G, i = self.G, self.G.R18.T.index(t)
        A = self.A = self.first if i == 0 else c186.Rebuilt(G.net18, G.D, 1, self.b, self.c, i)
        self.s0, self.rho, self.er = c18.own(self.first.ms["probe"]) * 16 / A.q, float(G.old[self.b]["rho"][PROBE, i, self.c]), A.e
        self.a, self.t = A.X @ A.u, t
        (S1, _, S3), self.noise = A.A.states(i, G.R18.e["corr"])
        self.y0, self.y = (adc(A.p @ S[:, :ROWS], A.q, 8) for S in (S1, S3))

    def cols(self, g):
        return np.r_[g * M:(g + 1) * M, ROWS + g]

    def see(self):
        A = self.A
        return A.r - self.a[:, None] * A.P, A.wrong(A.X, A.cd, A.ck, slice(None)) ** 2, change(self.y, self.y0), [False, False]

    def faulty(self, f):
        A, at, y = self.A, self.at, self.y.copy()
        k = at["g"] * M + at["j1"]
        r, e = A.faulty(f, at)
        refs = [f[:4] in ("adc_", "flip") and abs(bit(x, f) - x) > OFF for x in REFS]
        if f[:4] in ("adc_", "flip"):
            y[k] = bit(y[k], f)
        elif f == "data_line_open":
            G = [read_state(A.A.d[s][:, k], A.A.d[2 + s][:, k], self.t, self.noise[s][:, k]) for s in (0, 1)]
            G[at["pol"]] = np.zeros(ROWS)
            y[k] = adc(A.p @ (G[0] - G[1]), A.q, 8)
        return r - self.a * A.P[at["g"]], e ** 2, change(y, self.y0)[at["g"]], refs


def follow(X, g, lim, f, far, h, v=None, on=None, n=8):
    """Reports of the group g under every policy, in time: (inference, whether the verification fails). h: the array without a fault, v: the group with one, which is
    there where `on`. lim: the two limits of the window sums, f: factor of `fixed_equal`, far: limits of the probe reads of `tests` and `tests_quarter`."""
    cols, N = X.cols(g), X.N
    u, E, change_, refs = h[0][:, g], h[1][:, cols], np.full(len(X.reads), h[2][g]), np.zeros((2, len(X.reads)), bool)
    if v is not None:
        there = on[X.reads]
        u, E, change_ = np.where(on, v[0], u), np.where(on[:, None], v[1], E), np.where(there, v[2], change_)
        refs = np.array([there & bool(x) for x in v[3]])
    limit = X.tol * X.er[cols]

    def fails(j):
        a = min(j + 1, N - n)
        return bool((np.sqrt(E[a:a + n].mean(axis=0)) > limit).any())
    out = [[(j, fails(j)) for j in passes(z, l_, X.single)] for z, l_ in ((u / (X.s0[g] * X.rho), lim), (u / X.s0[g], lim), (u / X.s0[g], (f * lim[0], f * f * lim[1])))]
    kind = np.arange(len(X.reads)) % 3                                       # the probe, then the two references
    for limit_ in far:
        tell = np.where(kind == 0, change_ > limit_, np.where(kind == 1, refs[0], refs[1]))
        out.append([(int(j), fails(int(j))) for j in X.reads[tell]])
    return out


def rebuild(X, T, Lim, last, n=8):
    """Every record of an array. Lim[part, t]: limits, factor, limits of the probe reads."""
    nf, got = len(X.faults), {}
    for k, shape in (("reports", (len(NAMES), X.K)), ("failed", (len(NAMES), X.K)), ("first", (nf, len(NAMES))), ("caught", (nf, len(NAMES))), ("verified", (nf, len(NAMES))),
                     ("burst", (2, len(BURSTS), 8, len(NAMES)))):
        got[k] = np.zeros((len(T),) + shape, int)
    got["level"], got["reported"] = np.zeros((len(T), X.N // 100, X.K)), np.zeros((len(T), X.N // 100, X.K), bool)
    for ti, t in enumerate(T):
        X.age(t)
        lim, f, far = Lim[X.part, t]
        h, after = X.see(), np.arange(X.N) >= X.onset
        for g in range(X.K):
            rep = follow(X, g, lim, f, far, h)
            got["reports"][ti, :, g], got["failed"][ti, :, g] = [len(r) for r in rep], [sum(y for _, y in r) for r in rep]
            got["level"][ti, :, g] = levels(h[0][:, g] / X.s0[g], lim, X.single)
            got["reported"][ti, [j // 100 for j, _ in rep[0]], g] = True
        for fi, name in enumerate(X.faults):
            for p, rep in enumerate(follow(X, X.g, lim, f, far, h, X.faulty(name), after)):
                rep = [(j - X.onset, y) for j, y in rep if j >= X.onset]
                bad = [m for m, (_, y) in enumerate(rep) if y]
                c = rep[bad[0]][0] + n if bad else -1
                got["first"][ti, fi, p], got["caught"][ti, fi, p] = rep[0][0] if rep else -1, c
                got["verified"][ti, fi, p] = bad[0] + 1 if 0 <= c <= last else sum(j + n <= last for j, _ in rep)
        for fi, name in enumerate(ERRORS):
            v = X.faulty(name)
            for li, (length, starts) in enumerate(zip(BURSTS, X.starts)):
                on = np.zeros(X.N, bool)
                on[(starts[:, None] + np.arange(length)).ravel()] = True
                for p, rep in enumerate(follow(X, X.g, lim, f, far, h, v, on)):
                    got["burst"][ti, fi, li, :, p] = [any(y and s <= j < s + length for j, y in rep) for s in starts]
    return got


# ---- averages ----
class Side:
    """One network in the tables: tiles with their part, weight of a tile among the arrays with a fault, group checks per image of the parts, replicates."""

    def __init__(self, name, Z, part, tw, checks, key, B, chips, N):
        self.name, self.Z, self.tiles, self.part, self.chips, self.N = name, Z, sorted(Z), np.array(part), chips, N
        self.parts = [s for s in checks if s in part]
        self.checks, self.W = np.array([checks[s] for s in self.parts], float), draws(list(part), B, *key)
        self.Wt, self.faults = self.W * np.asarray(tw, float), FAULTS[name]
        self.sets = {f: [f] for f in self.faults} | {"costly": COSTLY[name], "nine": NINE}

    def tiled(self, v):
        return (self.Wt @ v) / self.Wt.sum(axis=1)

    def cost(self, v, s="network"):
        if s == "network":
            return sum(c * self.cost(v, x) for c, x in zip(self.checks, self.parts)) / self.checks.sum()
        on = self.part == s
        return (self.W[:, on] @ v[on]) / self.W[:, on].sum(axis=1)

    def get(self, key, ti, fs, p):
        """tile x chip x fault"""
        return np.array([self.Z[b][key][ti][:, [self.faults.index(f) for f in fs], NAMES.index(p)] for b in self.tiles])

    def found(self, ti, s, p, h):
        c = self.get("caught", ti, self.sets[s], p)
        return self.tiled(((c >= 0) & (c <= h)).mean(axis=(1, 2)))

    def healthy(self, key, ti, p, s="network"):
        return self.cost(np.array([self.Z[b][key][ti][:, NAMES.index(p)].mean() for b in self.tiles]) / self.N * 1000, s)

    def reach(self, x, q):
        """Smallest value at which the weight of the arrays up to it reaches the share q, in the sample and every replicate. x: tile x chip."""
        o = np.argsort(x, axis=None, kind="stable")
        mass = np.cumsum(self.Wt[:, o // x.shape[1]], axis=1)
        return x.ravel()[o][(mass >= q * mass[:, -1:] * (1 - 1e-12)).argmax(axis=1)]


def ends(v, level, nearest=False):
    """Estimate and percentile interval over the replicates; nearest: the nearer replicate, for times."""
    x = np.sort(v[1:])
    if nearest:
        return [v[0]] + [x[round(q * (len(x) - 1))] for q in ((1 - level) / 2, (1 + level) / 2)]
    return [v[0], *np.quantile(x, [(1 - level) / 2, (1 + level) / 2])]


def number(x):
    try:
        return float(x)
    except ValueError:
        return np.nan


def against(log, what, run, name, key, val, cols, level, nearest=False):
    """A table against the values of the check. val: key of a row: estimate and replicates."""
    rows = table(run / f"{name}.csv")
    keys = [key(r) for r in rows]
    log.item(f"D {name}.csv: every row once", len(val), len(set(keys) ^ set(val)) + len(keys) - len(set(keys)))
    rows = [r for r in rows if key(r) in val]
    compare(log, f"D {name}.csv: {what}", [ends(val[key(r)], level, nearest) for r in rows], [[number(r[c]) for c in cols] for r in rows])
    return rows


# ---- the run ----
class Given:
    pass


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log, G = Path(sys.argv[1]).resolve(), Log(), Given()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke = P["e12_10"], P["smoke"]
    G.e, T, B, level, last, n = e, e["t"], e["n_boot"], e["level"], e["horizon"][-1], e["n_verify"]
    res = REPO / "results"
    G.R9, G.R18 = c129.Run(res / "E12.9" / RUNS["E12.9"]), c18.Run(res / "E18" / RUNS["E18"])
    G.net, G.des, G.net18 = c129.c17.Net(), np.load(G.R9.r17 / "partial" / "design.npz"), c18.Net(G.R18)
    G.D = {m: {"q": G.R18.design()[m + ".step"], "p": G.R18.design()[m + ".probe"] / 127.0} for m in G.net18.names}
    G.kind = [[m.split(".")[-1] for m, *_ in G.net18.tiles[s]] for s in (0, 1)]
    G.p186 = json.loads((res / "E18.6" / RUNS["E18.6"] / "config.json").read_text(encoding="utf-8"))["plan"]["e18_6"]
    R9, R18 = G.R9, G.R18
    # A
    want = ALWAYS | ({} if smoke else FULL)
    x = [P["policies"] == POLICIES, P["against"] == AGAINST, P["faults"] == FAULTS, P["costly"] == COSTLY, P["burst_faults"] == ERRORS, P["bursts"] == BURSTS, P["runs"] == RUNS, P["e18"] == R18.e]
    log.item("A plan: numbers, policies, faults, errors, source runs, plan of E18", len(want) + len(x), sum(e[k] != v for k, v in want.items()) + x.count(False))
    hashes(log, cfg, smoke)
    Z = {s: {int(p.stem.split("_")[1]): dict(np.load(p)) for p in (run / "records").glob(f"{s}_*.npz")} for s in ("resnet", "vit", "windows", "dev")}
    chips, bad = {"resnet": e["chips_resnet"], "vit": e["chips_vit"]}, 0
    for s in ("resnet", "vit"):
        for b, z in Z[s].items():
            k_ = R9.bu[b][3] // M if s == "resnet" else K
            lead, nf = (len(T), chips[s]), len(FAULTS[s])
            shape = {"reports": (*lead, 5, k_), "failed": (*lead, 5, k_), "first": (*lead, nf, 5), "caught": (*lead, nf, 5), "verified": (*lead, nf, 5), "burst": (*lead, 2, 7, 8, 5)}
            bad += len(set(shape) ^ set(z)) + sum(z[k].shape != v for k, v in shape.items() if k in z)
            if s == "resnet":
                w = Z["windows"].get(b, {})
                bad += sum(k not in w or w[k].shape != (*lead, R9.N // 100, k_) for k in ("level", "reported"))
    n_dev = len(G.net18.tiles[0])
    bad += sum(b not in Z["dev"] or Z["dev"][b]["far"].shape != (len(T), e["dev_chips"], e["dev_states"], K) for b in range(n_dev)) + len(set(Z["windows"]) ^ set(Z["resnet"]))
    if not smoke:
        bad += len(set(Z["resnet"]) ^ set(range(len(R9.bu)))) + len(set(Z["vit"]) ^ set(range(len(G.net18.tiles[1]))))
    log.item("A records: tiles of both networks, windows, development tiles, shapes", len(Z["resnet"]) * 8 + len(Z["vit"]) * 6 + n_dev, bad)
    d, m = 0.0, 0
    for f in sorted((run / "chips" / "law" / "records").glob("law_*.npz")):
        b = int(f.stem.split("_")[1])
        with np.load(f) as z:
            x = z["rho17"][R9.arm, 1, 1]
        y = np.concatenate([c129.record("E17.2", f"law_{b}")["rho17"][R9.arm, 1, 1], c129.record("E17.2", f"tile_{b}")["rho"][1, 1]], axis=1)
        d, m = max(d, float(np.abs(x[:, :16] - y).max())), m + y.size
    log.item("A widths of the law that the run has put together for the chips of the ResNet-18: those of E17 and E17.2", m, int(d > 0 or not m), d)
    # limits of the window sums and tolerances
    stage9, parts = {b: R9.stage[b] for b in Z["resnet"]}, {"resnet": [s for s in c129.c17.STAGES if s in {R9.stage[b] for b in Z["resnet"]}]}
    parts["vit"] = [k for k in dict.fromkeys(G.kind[1][b] for b in sorted(Z["vit"]))]
    sd = [b[0].split(".")[0] for b in R9.bd]
    lim, tol, far = {}, {}, {}
    many = {r["stage"]: float(r["many"]) for r in table(res / "E12.3" / RUNS["E12.3"] / "tolerances.csv")}
    dev6, t6 = [c129.record("E12.6", f"dev_{b}")["far"][0] for b in range(len(R9.bd))], c129.plan_of("E12.6")["e12_6"]["t"]
    for s in parts["resnet"]:
        v = np.concatenate([c129.record("E17", f"cal_{b}")["cal"][R9.arm][R9.names.index("p1_shrunk")].reshape(-1, 3) for b in range(len(R9.bd)) if sd[b] == s])
        lim["resnet", s], tol["resnet", s] = [top(v[:, j], QUARTER) for j in (0, 1)], many[s]
        for t in T:
            v = np.concatenate([dev6[b][t6.index(t)].ravel() for b in range(len(R9.bd)) if sd[b] == s])
            far["resnet", s, t] = [top(v, a) for a in READS]
    old6 = {r["stage"]: r for r in table(res / "E12.6" / RUNS["E12.6"] / "limits.csv") if float(r["noise"]) == 0}
    compare(log, "A R0: limits of the probe reads of `tests` in the ResNet-18 against limits.csv of E12.6", [far["resnet", s, t][0] for s in parts["resnet"] for t in T],
            [float(old6[s][f"spread_48_{t:g}"]) for s in parts["resnet"] for t in T], SINGLE, True)
    dev186 = [np.load(res / "E18.6" / RUNS["E18.6"] / "records" / f"dev_{b}.npz") for b in range(n_dev)]
    G.tol = {}
    for s in c18.KINDS:
        on = [b for b in range(n_dev) if G.kind[0][b] == s]
        v = np.concatenate([dev186[b]["cal_probe"].reshape(-1, 3) for b in on])
        lim["vit", s], G.tol[s] = [top(v[:, j], QUARTER) for j in (0, 1)], top(np.concatenate([dev186[b]["many"].ravel() for b in on]), G.p186["alpha_verify"])
        tol["vit", s] = G.tol[s]
        for ti, t in enumerate(T):
            v = np.concatenate([Z["dev"][b]["far"][ti].ravel() for b in on])
            far["vit", s, t] = [top(v, a) for a in READS]
    # windows, reports of `quarter`, factors
    G.old = {b: R18.record(1, b) for b in Z["vit"]}
    lev, rep = {}, {}
    for b, w in Z["windows"].items():
        for ti, t in enumerate(T):
            lev["resnet", b, t], rep["resnet", b, t] = w["level"][ti], w["reported"][ti]
    for b, o in G.old.items():
        l_ = lim["vit", G.kind[1][b]]
        for t in T:
            i = R18.T.index(t)
            h, w = o["healthy"][PROBE, i, :e["chips_vit"]].astype(float), o["rho"][PROBE, i, :e["chips_vit"], None, None]
            lev["vit", b, t] = np.maximum(h[..., 0] / l_[0], np.sqrt(h[..., 1] / l_[1]))
            rep["vit", b, t] = (h[..., 0] / w > l_[0]) | (h[..., 1] / w ** 2 > l_[1])
    part_of = {"resnet": stage9, "vit": {b: G.kind[1][b] for b in Z["vit"]}}
    Lim, mine, ties = {}, {}, 0
    for net in ("resnet", "vit"):
        for s in parts[net]:
            on = [b for b in sorted(Z[net]) if part_of[net][b] == s]
            for t in T:
                v, k = np.sort(np.concatenate([lev[net, b, t].ravel() for b in on]))[::-1], int(sum(rep[net, b, t].sum() for b in on))
                f = 1.001 * v[0] if k == 0 else (v[k - 1] + v[k]) / 2
                ties += int(k > 0 and v[k - 1] == v[k])
                Lim[net, s, t] = (lim[net, s], f, far[net, s, t])
                mine[net, s, t] = [*lim[net, s], tol[net, s], v.size, k, f, *far[net, s, t]]
    rows = table(run / "limits.csv")
    key = lambda r: (r["network"], r["part"], float(r["t_rel"]))  # noqa: E731
    log.item("A limits.csv: every row once", len(mine), len(set(mine) ^ {key(r) for r in rows}) + abs(len(rows) - len(mine)))
    rows = [r for r in rows if key(r) in mine]
    cols = ["running_sum", "sum_of_squares", "verification", "windows", "reported_by_quarter", "factor", "probe_tests", "probe_tests_quarter"]
    for name, pick in (("limits of the window sums, tolerance", [0, 1, 2]), ("windows, windows reported by `quarter`", [3, 4]), ("factor of `fixed_equal`", [5]), ("limits of the probe reads", [6, 7])):
        compare(log, f"A limits.csv: {name}", [[mine[key(r)][j] for j in pick] for r in rows], [[float(r[cols[j]]) for j in pick] for r in rows], 0.0 if pick == [3, 4] else SINGLE, pick != [3, 4])
    log.say(f"    {ties} parts and ages in which the two levels around the factor are equal")
    log.say(f"  {time.time() - log.t0:.0f} s")
    # B
    ages18, d, m = [R18.T.index(t) for t in T], 0.0, 0
    some = list(range(n_dev)) if smoke else list(range(0, n_dev, DEV))
    for mat in dict.fromkeys(G.net18.tiles[0][b][0] for b in some):
        for c in range(e["dev_chips"]):
            dv = G.net18.devices(0, c, mat)
            for ti, (t, i) in enumerate(zip(T, ages18)):
                codes = []
                for role, a in [(1 + 2 * i, max(t / 2, 1.0))] + [(100 + 4 * i + q, t) for q in range(e["dev_states"])]:
                    z = G.net18.noise(0, c, mat, role)
                    codes.append({b: (lambda at, p, q: adc(p @ (read_state(dv[0][at], dv[2][at], a, z[0][at]) - read_state(dv[1][at], dv[3][at], a, z[1][at])), q, 8))(
                        (slice(r, r + ROWS), slice(k, k + ROWS)), G.D[mat]["p"][r:r + ROWS], float(G.D[mat]["q"][r // ROWS, k])) for b in some for x, r, k in [G.net18.tiles[0][b]] if x == mat})
                for b in codes[0]:
                    v = np.array([change(y[b], codes[0][b]) for y in codes[1:]])
                    d, m = max(d, float(np.abs(v - Z["dev"][b]["far"][ti, c]).max())), m + v.size
    log.item(f"B {len(some)} development tiles of the transformer, every chip and age: largest change of the probe per group", m, int(not d <= EXACT), d)
    log.say(f"  {time.time() - log.t0:.0f} s")
    diff = {}

    def note(net, k, a, b, tol_=0.0):
        dd = np.abs(np.asarray(a, float) - np.asarray(b, float)) / (np.maximum(np.abs(np.asarray(b, float)), 1e-12) if tol_ else 1.0)
        o = diff.setdefault((net, k), [0, 0, 0.0])
        o[0], o[1], o[2] = o[0] + dd.size, o[1] + int((~(dd <= tol_)).sum()), max(o[2], float(dd.max()))
    ids = sorted(Z["resnet"])
    nc = chips["resnet"]
    if smoke:
        which = sorted({(b, c) for j, b in enumerate(ids) for c in ((2 * j) % nc, nc - 1 - j % nc)})
    else:
        which = sorted({(ids[int(x)], (5 * j + j // nc) % nc) for j, x in enumerate(np.linspace(0, len(ids) - 1, ARRAYS).round())})
    for b, c in which:
        X = Resnet(G, b, c)
        X.faults = FAULTS["resnet"]
        got = rebuild(X, T, {(s, t): v for (net, s, t), v in Lim.items() if net == "resnet"}, last, n)
        for k in ("reports", "failed", "first", "caught", "verified", "burst"):
            note("resnet", k, got[k], Z["resnet"][b][k][:, c])
        note("resnet", "windows reported by `quarter`", got["reported"], Z["windows"][b]["reported"][:, c])
        note("resnet", "levels of the windows", got["level"], Z["windows"][b]["level"][:, c], SINGLE)
    log.say(f"  {time.time() - log.t0:.0f} s")
    ids = sorted(Z["vit"])
    which = {"resnet": which, "vit": [(b, j % chips["vit"]) for j, b in enumerate(ids if smoke else ids[::EVERY])]}
    for b, c in which["vit"]:
        X = Vit(G, b, c)
        X.faults = FAULTS["vit"]
        got = rebuild(X, T, {(s, t): v for (net, s, t), v in Lim.items() if net == "vit"}, last, n)
        for k in ("reports", "failed", "first", "caught", "verified", "burst"):
            note("vit", k, got[k], Z["vit"][b][k][:, c])
    for (net, k), (size, off, most) in diff.items():
        w = which[net]
        log.item(f"B {net}, {len(w)} arrays of {len({x[0] for x in w})} tiles rebuilt, every policy and age: {k}", size, off, most)
    log.say(f"  {time.time() - log.t0:.0f} s")
    # C
    cnt = {}

    def same(what, a, b):
        o = cnt.setdefault(what, [0, 0])
        o[0], o[1] = o[0] + np.size(a), o[1] + int((np.asarray(a) != np.asarray(b)).sum())
    i9, i6 = [R9.T.index(t) for t in T], [G.p186["t"].index(t) for t in T]
    p9 = [c129.POLICIES.index(p) for p in ("quarter", "tests")]
    for b, z in Z["resnet"].items():
        o = R9.R[b]
        same("C R0, ResNet-18, `quarter` and `tests` against E12.9: reports", z["reports"][:, :, [0, 3]], o["reports"][i9][:, :nc][:, :, p9])
        for k in ("first", "caught", "verified", "burst"):
            same(f"C R0, ResNet-18, `quarter` and `tests` against E12.9: {k}", z[k][..., [0, 3]], o[k][i9][:, :nc][..., p9])
        same("C windows of the ResNet-18 reported by `quarter` against its reports", Z["windows"][b]["reported"].sum(axis=2), z["reports"][:, :, 0])
        for ti, t in enumerate(T):
            same("C windows of the ResNet-18 above the factor against the reports of `fixed_equal`", (Z["windows"][b]["level"][ti] > Lim["resnet", stage9[b], t][1]).sum(axis=1), z["reports"][ti, :, 2])
    q6, edge = list(c186.POLICIES).index("quarter"), [0, 0, 0]
    for b, z in Z["vit"].items():
        with np.load(res / "E18.6" / RUNS["E18.6"] / "records" / f"tile_{b}.npz") as o:
            for k in ("reports", "failed"):
                same(f"C R0, transformer, `quarter` against E18.6: {k}", z[k][:, :, 0], o[k][i6][:, :chips["vit"], q6])
            for k in ("first", "caught", "verified", "burst"):
                same(f"C R0, transformer, `quarter` against E18.6: {k}", z[k][..., 0], o[k][i6][:, :chips["vit"]][..., q6])
        for ti, t in enumerate(T):                                           # the windows of E18 are stored in single precision
            i, (l_, f, _) = R18.T.index(t), Lim["vit", G.kind[1][b], t]
            h, w = G.old[b]["healthy"][PROBE, i, :chips["vit"]].astype(float), G.old[b]["rho"][PROBE, i, :chips["vit"], None, None]
            for p, x in ((0, np.maximum(h[..., 0] / w / l_[0], np.sqrt(h[..., 1] / l_[1]) / w)), (2, lev["vit", b, t] / f)):
                lo, hi, r = (x > 1 + SINGLE).sum(axis=1), (x > 1 - SINGLE).sum(axis=1), z["reports"][ti, :, p]
                edge = [edge[0] + r.size, edge[1] + int(((r < lo) | (r > hi)).sum()), edge[2] + int((lo != hi).sum())]
    for net in ("resnet", "vit"):
        for b, z in Z[net].items():
            f, c, v = z["first"], z["caught"], z["verified"]
            yes = (c >= 0) & (c <= last)
            off = ((f < 0) & ((v != 0) | (c >= 0))) | ((f >= 0) & (f <= last - n) & (v == 0)) | (yes & ((v < 1) | (c < f + n) | ((v == 1) & (c != f + n)))) | (z["failed"] > z["reports"]).any()
            same("C first report, catch and number of verifications fit together; no more verifications fail than there are", np.zeros(f.shape, bool), off)
    for what, (size, off) in cnt.items():
        log.item(what, size, off)
    log.item("C windows of E18 against the reports of `quarter` and `fixed_equal` in the transformer", edge[0], edge[1], None, f"{edge[2]} groups with a window at its limit")
    # D
    layer = [R9.bu[b][0] for b in sorted(Z["resnet"])]
    S = {"resnet": Side("resnet", Z["resnet"], [stage9[b] for b in sorted(Z["resnet"])], [R9.J["tiles"][x] / layer.count(x) for x in layer], {s: float(R9.J["checks"][s]) for s in c129.c17.STAGES},
                        (R9.e["seed_base"], 11, 0), B, nc, R9.N)}
    every = [x[0] for x in G.net18.tiles[1]]                                 # a short run keeps the weights that its tiles have among all tiles of E18
    layer = [every[b] for b in sorted(Z["vit"])]
    counts = {k: sum(math.ceil(v.shape[0] / ROWS) * v.shape[1] / M * c18.TOKENS for x, v in G.net18.V.items() if x in G.net18.count and x.endswith("." + k)) for k in c18.KINDS}
    S["vit"] = Side("vit", Z["vit"], [G.kind[1][b] for b in sorted(Z["vit"])], [G.net18.count[x] / every.count(x) for x in layer], counts, (G.p186["seed_base"], 11, 1), B, chips["vit"], 8000)
    found, cost, failed, bursts, times, means, differences = {}, {}, {}, {}, {}, {}, {}
    for net, s in S.items():
        for ti, t in enumerate(T):
            for p in NAMES:
                for part in ["network", *s.parts]:
                    cost[net, p, t, part], failed[net, p, t, part] = s.healthy("reports", ti, p, part), s.healthy("failed", ti, p, part)
                for name, fs in s.sets.items():
                    for h in e["horizon"]:
                        found[net, p, t, name, h] = s.found(ti, name, p, h)
                    if len(fs) == 1:
                        c, v = s.get("caught", ti, fs, p)[..., 0], s.get("verified", ti, fs, p)[..., 0]
                        yes = (c >= 0) & (c <= last)
                        for q in e["quantiles"]:
                            times[net, p, t, name, q] = s.reach(np.where(yes, c, 10 ** 9), q)                      # later than any time, also in the order of the replicates
                        w = s.Wt[0][:, None] * yes
                        means[net, p, t, name] = float((w * v).sum() / w.sum()) if w.sum() else np.nan
                for fi, f in enumerate(ERRORS):
                    for li, length in enumerate(BURSTS):
                        bursts[net, p, t, f, length] = s.tiled(np.array([s.Z[b]["burst"][ti, :, fi, li, :, NAMES.index(p)].mean() for b in s.tiles]))
            for p in AGAINST:
                for name, h in (("costly", 100), ("costly", 1000), ("nine", 1000)):
                    differences[net, t, p, name, str(h)] = found[net, "quarter", t, name, h] - found[net, p, t, name, h]
                differences[net, t, p, "verifications", ""] = cost[net, "quarter", t, "network"] - cost[net, p, t, "network"]
    tr = lambda r: float(r["t_rel"])  # noqa: E731
    against(log, "shares found, with intervals", run, "found", lambda r: (r["network"], r["policy"], tr(r), r["fault"], int(r["within"])), found, ("caught", "caught_lo", "caught_hi"), level)
    rows = against(log, "verifications without a fault, with intervals", run, "cost", lambda r: (r["network"], r["policy"], tr(r), r["part"]), cost, ("verifications", "verifications_lo", "verifications_hi"), level)
    compare(log, "D cost.csv: verifications that fail, with intervals", [ends(failed[r["network"], r["policy"], tr(r), r["part"]], level) for r in rows], [[float(r[c]) for c in ("failed", "failed_lo", "failed_hi")] for r in rows])
    against(log, "errors caught, with intervals", run, "bursts", lambda r: (r["network"], r["policy"], tr(r), r["error"], int(r["inferences"])), bursts, ("caught", "caught_lo", "caught_hi"), level)
    against(log, "differences, with intervals", run, "differences", lambda r: (r["network"], tr(r), r["minus"], r["quantity"], r["within"]), differences, ("difference", "difference_lo", "difference_hi"), level)
    rows = table(run / "times.csv")
    key = lambda r: (r["network"], r["policy"], tr(r), r["fault"])  # noqa: E731
    log.item("D times.csv: every row once", len(means), len({key(r) for r in rows} ^ set(means)) + abs(len(rows) - len(means)))
    rows = [r for r in rows if key(r) in means]
    compare(log, "D times.csv: quantiles of the inferences until a fault is found, with intervals", [[[-1 if x > last else x for x in ends(times[*key(r), q], level, True)] for q in e["quantiles"]] for r in rows],
            [[[float(r[f"q{q:g}{x}"]) for x in ("", "_lo", "_hi")] for q in e["quantiles"]] for r in rows], 0.0)
    a, b = np.array([means[key(r)] for r in rows]), np.array([number(r["verifications_up_to_the_catch"]) for r in rows])
    none = np.isnan(a)
    log.item("D times.csv: verifications up to the catch", len(a), int((~(np.abs(a - b)[~none] <= EXACT)).sum() + (np.isfinite(b[none]) & (b[none] != 0)).sum()), float(np.abs(a - b)[~none].max()) if (~none).any() else 0.0,
             f"{int(none.sum())} without an array in which the fault is found" if none.any() else "")
    t = e["t_primary"]
    est = {"P1": differences["resnet", t, "fixed_equal", "costly", "1000"], "P2": differences["vit", t, "fixed_equal", "costly", "1000"], "P3": differences["resnet", t, "tests_quarter", "costly", "100"],
           "P4": differences["vit", t, "tests_quarter", "costly", "100"], "P5": differences["resnet", t, "fixed_equal", "nine", "1000"], "P6": differences["vit", t, "fixed_equal", "nine", "1000"],
           "P7": differences["resnet", t, "fixed_quarter", "costly", "1000"], "P8": differences["vit", t, "fixed_quarter", "costly", "1000"]}
    rows = table(run / "primary.csv")
    log.item("D primary.csv: the eight claims, in order", len(est), int([r["id"] for r in rows] != list(est)))
    rows = [r for r in rows if r["id"] in est]
    compare(log, "D primary.csv: estimates and intervals", [ends(est[r["id"]], level) for r in rows], [[float(r[c]) for c in ("estimate", "lo", "hi")] for r in rows])
    dd = {k: np.round(v[1:], 12) for k, v in est.items()}                    # equal shares differ by nothing
    p = {k: max(2 / B, min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))) for k, v in dd.items()}
    holm, h = {}, 0.0
    for j, k in enumerate(sorted(p, key=lambda k: p[k])):
        h = max(h, min(1.0, p[k] * (len(p) - j)))
        holm[k] = h
    compare(log, "D primary.csv: p values, Holm", [[p[r["id"]], holm[r["id"]]] for r in rows], [[float(r[c]) for c in ("p_at_most", "p_holm")] for r in rows])
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
