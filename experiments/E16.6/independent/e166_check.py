#!/usr/bin/env python3
"""Independent check of an E16.6 run, written from experiments/E16.6/E16_6_protocol.md, the protocols of E16.5 and E18.7 and the plan; the experiment code is not used.
Tiles, devices, draws and sites are those of the checks of E17 (ResNet-18) and of E18 and E18.7 (transformer), the averages of the tables those of the check of E18.7.
The drift with its second exponent, the reads, the statistics and the faults are written here, once for both networks.

  A  plan against the protocol, hashed inputs, files, names, shapes and finite values of the records, group with the fault
  B  every record: ages before the end of the first day equal to `base`
     every array rebuilt from the draws and the stored input codes, every condition at every age after the first day: mean squares of the test inferences, windows
     of the healthy groups, both centres, and the group with every fault (transformer: windows; ResNet-18: shares reported under every setting). `base` at t0 as
     well, and with it the mean squares that set the width of t0. A sum at the edge between two codes can fall to either side: a value that differs and has such a
     sum is counted apart
  C  `base` against the condition `base` of E16.5 and E18.7: every record, and the estimates of kept.csv (a run with all tiles, chips and ages)
  D  every table from the records, with intervals, verdicts, p values and Holm, and the replicates that the run keeps. A window within rounding of its limit can
     fall to either side: a value between those with every limit raised and lowered is accepted and counted

    python -B experiments/E16.6/independent/e166_check.py results/E16.6/<runstamp> [workers, 2 if not given]
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["OPENBLAS_CORETYPE"] = "Haswell"                                  # one code path of the matrix library, as in the run

import json  # noqa: E402
import math  # noqa: E402
import multiprocessing  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.2", "E17.11", "E17.12", "E18", "E18.7")]
import e17_check as c17  # noqa: E402
import e18_check as c18  # noqa: E402
import e187_check as c187  # noqa: E402
from e17_check import GMIN, M, drift_exponent, q_noise, s_prog, set_bit, site, ss  # noqa: E402
from e1711_check import LIMIT, Above, Log, compare, rows_once, table  # noqa: E402
from e1712_check import Differences, ends  # noqa: E402
from e187_check import holm, load, own, three  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

# ---- the protocol ----
DAY = 432.0                                                                  # end of the first day in units of t0
LATE = {"base": 1.0, "stops": 0.0, "faster": 1.5, "new": "new"}              # exponent after the first day: a factor on that of the device, or drawn again
CORR = 0.65                                                                  # read noise of the test inferences with that of the probe; that in use is new
CONDITIONS = [[k, {"noise_corr": [CORR, 0.0]} | ({} if k == "base" else {"late": v})] for k, v in LATE.items()]
SHARES, WIDTHS = {"full": 0.005, "quarter": 0.00125}, ["law", "median", "constant"]
SETTINGS = [(w, s) for w in WIDTHS for s in SHARES]                          # order of the shares with a fault in the records of the ResNet-18
NETS = ("resnet", "vit")
CLAIMS = [[n, c] for n in NETS for c in ("stops", "faster", "new")]
RUNS = {"E16.5": "results/E16.5/20261227_1700", "E18.7": "results/E18.7/20261230_2141", "E17": "results/E17/20261224_2358", "E18": "results/E18/20261228_0318"}
E172 = "results/E17.2/20261225_1413"                                         # input codes of the ResNet-18 from chip 8 on, as in E16.5
BEFORE = {"resnet": RUNS["E16.5"], "vit": RUNS["E18.7"]}
FULL = {"t": [1.0, 1e2, 1e4, 1e6], "resnet_chips": list(range(4, 13)), "vit_chips": 8, "n_boot": 1000}
ALWAYS = {"seed_base": 20261522, "level_kept": 0.01, "t_primary": 1e4, "level": 0.95}
TILES, ALPHA = {"resnet": 61, "vit": 84}, 0.01                               # ALPHA: share of the healthy windows that `matched` leaves
SEED, FAULTS, NINE, CENTRES = ALWAYS["seed_base"], c18.FAULTS, c18.NINE, 2   # centres: scaled probe read, zero
ROWS, TEST, WINDOW, WINDOWS = 128, 256, 100, 80
T0, READ = 200.0, 512e-9                                                     # first read and length of a read (s)
OPEN = ("experiments/E16.6/E16_6_protocol.md", "experiments/E16.6/independent/e166_check.py")         # files that are still written at the time of a smoke run

# ---- what may differ ----
EXACT, SINGLE = 1e-9, 1e-6        # 64 and 32 bits
TOP = 6e4                         # the records end the sums here and keep them in 16 bits; the sums of this check are rounded in the same way
EDGE = 1e-9                       # a sum is at the edge between two codes if it is less than this from it, in steps
# LIMIT, of the check of E17.11: four roundings to 32 bits; a window that is no further from its limit can fall to either side


# ---- arrays ----
class ConvPlace:
    """A tile of the ResNet-18 on a chip: targets, devices, converter step, probe, site of the faults, draws and inputs of an age."""

    def __init__(self, S, b, c):
        n, r, k, w = S.blocks["use"][b]
        A = c17.Tile(S.net.V[n][r:r + ROWS, k:k + w], S.design[f"use{b}"] / 255.0, (S.seed, 1, 1, b, c))
        self.S, self.key, self.kept, self.K = S, (b, c), {}, A.K
        self.targets, self.g, self.nu, self.q, self.p = (A.tp, A.tn), (A.gp, A.gn), (A.np, A.nn), A.q, A.p
        self.u = np.array([np.ones(ROWS) / A.p.sum(), np.zeros(ROWS)]).T     # x.u: amplitude at which the probe read is subtracted, for both centres
        self.site = site(S.seed, b, c, ROWS, A.K)

    def age(self, t):
        """Read noise of the probe, of the test inferences and in use, and the inputs of the last two."""
        if t not in self.kept:
            (b, c), i = self.key, self.S.T17.index(t)
            rng = ss(self.S.seed, 2, 1, b, c, i)
            z = [rng.standard_normal((2, ROWS, 17 * self.K)) for _ in range(3)]
            z[1] = CORR * z[0] + math.sqrt(1 - CORR ** 2) * z[1]
            self.kept[t] = z, self.S.codes(c, f"store_{i}_{b}")[-TEST:] / 255.0, self.S.codes(c, f"use_{i}_{b}") / 255.0
        return self.kept[t]


class TokenPlace:
    """The same for a tile of the transformer. The devices of the data columns are kept in single precision."""

    def __init__(self, S, b, c):
        self.A, self.R, self.K = c187.Place(S.net, S.design, 1, b, c), S.R, c18.K
        V, z = self.A.V, self.A.z
        self.targets = GMIN + (1 - GMIN) * np.maximum(V, 0), GMIN + (1 - GMIN) * np.maximum(-V, 0)
        self.g, self.nu = [np.maximum(t + s_prog(t) * x, 0) for t, x in zip(self.targets, z[:2])], [drift_exponent(t, x) for t, x in zip(self.targets, z[2:])]
        for y in (*self.g, *self.nu):
            y[:, :ROWS] = y[:, :ROWS].astype(np.float32)
        self.q, self.p, self.site = self.A.q, self.A.p, self.A.site
        self.u = np.array([np.sign(self.p) / np.abs(self.p).sum(), np.zeros(ROWS)]).T

    def age(self, t):
        return self.A.noise(self.R.T.index(t))


class Array:
    """An array under a condition: every device follows its own exponent during the first day and another one after it."""

    def __init__(self, place, late, rng):
        self.A, self.K, self.C = place, place.K, place.K * M
        self.step, self.end = np.repeat([place.q, place.q / 4], [self.C, self.K]), np.repeat([128, 512], [self.C, self.K])       # data columns 8 bits, checksum columns 10
        rng.standard_normal(self.C + self.K)                                 # gain errors, zero here, are drawn first under every condition
        if late == "new":
            self.late = [drift_exponent(t, z) for t, z in zip(place.targets, rng.standard_normal((2, ROWS, self.C + self.K)))]
        else:
            self.late = [late * nu for nu in place.nu]

    def read(self, t, e):
        """Conductances of both polarities read at the age t with the noise e."""
        grown, out = math.sqrt(math.log((T0 * t + READ) / (2 * READ))), []
        for g, nu, late, x in zip(self.A.g, self.A.nu, self.late, e):
            d = g * min(t, DAY) ** -nu
            if t > DAY:
                d = d * (t / DAY) ** -late
            out.append(np.maximum(d * (1 + q_noise(g) * grown * x), 0))
        return out

    def codes(self, y, on=slice(None)):
        """Codes of the sums of the columns `on`, and where a sum lies at an edge."""
        x = y / self.step[on]
        k = np.rint(x)
        return np.clip(k, -self.end[on], self.end[on] - 1), np.abs(x - k) > 0.5 - EDGE

    def residual(self, X, G):
        """Checksum code minus the sum of its group, in sixteenths of a data step; the codes; where a sum of the group lies at an edge."""
        k, e = self.codes(X @ (G[0] - G[1]))
        return 4 * k[:, self.C:] - k[:, :self.C].reshape(-1, self.K, M).sum(axis=2), k, e[:, :self.C].reshape(-1, self.K, M).any(axis=2) | e[:, self.C:]

    def renewal(self, t):
        """Renewal before the use at the age t: residual of the probe, mean squares of the test inferences around both centres, sum at an edge."""
        (z, x, _), before = self.A.age(t), max(t / 2, 1.0)
        P, _, e = self.residual(self.A.p[None], self.read(before, z[0]))
        n, _, f = self.residual(x, self.read(before, z[1]))
        return P, np.array([((n - a[:, None] * P) ** 2).mean(axis=0) * (self.A.q / 16) ** 2 for a in (x @ self.A.u).T]), bool(e.any() or f.any())

    def fault(self, X, G, k, f):
        """Residual of the group with the fault f from the codes k without it, and where a changed sum lies at an edge."""
        at, g = self.A.site, self.A.site["g"]
        cols = np.r_[g * M:(g + 1) * M, self.C + g]
        kg = k[:, cols].copy()
        if f.startswith("adc"):
            kg[:, at["j1"]] = set_bit(kg[:, at["j1"]], int(f[4]), int(f[6]))
            return 4 * kg[:, M] - kg[:, :M].sum(axis=1), np.zeros(len(X), bool)
        P, N = [x[:, cols] for x in G]
        if f.endswith("open"):
            on = np.array([M if f.startswith("checksum") else at["j1"]])
            for x in (P, N) if f == "data_pair_open" else ((P, N)[at["pol"]],):
                x[:, on] = 0
        else:                                                                # stuck at the end of the range that is further away from the target
            i, j = (at["i8"], at["j8"]) if f == "data_group8_stuck" else (np.array([at["i1"]]), np.array([M]))
            x, on = self.A.targets[0][i, cols[j]], np.unique(j)
            P[i, j] = np.where(x - GMIN < 1 - x, 1.0, GMIN)
        kg[:, on], e = self.codes(X @ (P - N)[:, on], cols[on])
        return 4 * kg[:, M] - kg[:, :M].sum(axis=1), e.any(axis=1)

    def use(self, t, first):
        """Mean squares at the renewal; windows of the healthy groups (window x group x centre x 2) and of the group with every fault (window x fault x centre x 2)
        over the width of t0, which the mean squares `first` set; where a sum at an edge can have moved them."""
        A, g, (z, _, X) = self.A, self.A.site["g"], self.A.age(t)
        P, ms, soft = self.renewal(t)
        G = self.read(t, z[2])
        n, k, e = self.residual(X, G)
        w, a = own(first) * 16 / A.q, (X @ A.u).T
        bad, f = [np.stack(v, axis=1) for v in zip(*[self.fault(X, G, k, f) for f in FAULTS])]
        e = e.reshape(-1, WINDOW, self.K).any(axis=1)
        return (ms, np.stack([three((n - y[:, None] * P) / v) for y, v in zip(a, w)], axis=-2), np.stack([three((bad - y[:, None] * P[0, g]) / v[g]) for y, v in zip(a, w)], axis=-2),
                soft, e, f.reshape(-1, WINDOW, len(FAULTS)).any(axis=1) | e[:, [g]])


# ---- the networks ----
class ResNet:
    """Tiles, stages, development windows and inputs of the ResNet-18 (E17, E17.2)."""
    place, what = ConvPlace, "ResNet-18"

    def __init__(self):
        r = REPO / RUNS["E17"]
        p, J = [json.loads((r / x).read_text(encoding="utf-8")) for x in ("config.json", "partial/blocks.json")]
        p, arms = p["plan"], [x[0] for x in p["plan"]["arms"]]
        rules, self.seed, self.T17, self.blocks, self.J, self.files = [x[0] for x in p["rules"]], p["e17"]["seed_base"], p["e17"]["t"], J["blocks"], J, {}
        self.net, self.design, self.stage = c17.Net(), load(r / "partial" / "design.npz"), {s: [x[0].split(".")[0] for x in J["blocks"][s]] for s in ("dev", "use")}
        at = arms.index("timed"), [rules.index("p1_shrunk"), rules.index("none_shrunk")]
        cal = []
        for b in range(len(J["blocks"]["dev"])):
            with np.load(r / "records" / f"cal_{b}.npz") as z:
                cal.append(z["cal"][at][..., :2].reshape(CENTRES, -1, 2))
        self.cal, self.checks, self.parts = cal, {s: float(J["checks"][s]) for s in c17.STAGES}, c17.STAGES

    def groups(self, b):
        return self.blocks["use"][b][3] // M

    def codes(self, c, key):
        """Stored input codes: those of E17 up to chip 7, of E17.2 from there on."""
        if c not in self.files:
            self.files[c] = np.load(REPO / (RUNS["E17"] if c < 8 else E172) / "partial" / f"{'use' if c < 8 else 'chip'}_{c}.npz")
        return self.files[c][key]

    def weights(self, tiles):
        """Full tiles of the layer over those of the run."""
        layer = [self.blocks["use"][b][0] for b in tiles]
        return [self.J["tiles"][x] / layer.count(x) for x in layer]

    def sites(self, b, chips):
        return [site(self.seed, b, c, ROWS, self.groups(b))["g"] for c in chips]


class Transformer:
    """The same for the transformer (E18)."""
    place, what = TokenPlace, "transformer"

    def __init__(self):
        self.R = R = c18.Run(REPO / RUNS["E18"])
        self.net = net = c18.Net(R)
        self.design = {n: {"q": R.design()[n + ".step"], "p": R.design()[n + ".probe"] / float(c18.LEVELS)} for n in net.names}
        self.stage = {s: [x[0].split(".")[-1] for x in y] for s, y in zip(("dev", "use"), net.tiles)}
        self.cal = []
        for b in range(len(net.tiles[0])):
            with np.load(R.path / "records" / f"dev_{b}.npz") as z:
                self.cal.append(z["healthy"][:CENTRES, 0].reshape(CENTRES, -1, 2))
        self.parts = c18.KINDS
        self.checks = {k: sum(math.ceil(v.shape[0] / ROWS) * v.shape[1] / M * c18.TOKENS for n, v in net.V.items() if n in net.count and n.endswith("." + k)) for k in c18.KINDS}

    def groups(self, b):
        return c18.K

    def weights(self, tiles):
        layer = [x[0] for x in self.net.tiles[1]]
        return [self.net.count[layer[b]] / layer.count(layer[b]) for b in tiles]

    def sites(self, b, chips):
        return [site(self.R.seed, b, c, ROWS, c18.K)["g"] for c in chips]

    def law(self, b, T, chips):
        """Width of the law of the fitted devices over that of t0, from the records of E18: age x chip."""
        with np.load(self.R.path / "records" / f"use_{b}.npz") as z:
            return z["rho"][0][[self.R.T.index(t) for t in T]][:, chips]


# ---- arrays against the records ----
NET = {}                                                                     # what the workers share: networks, ages, chips, number of arrays, folder of the run, limits


def short(x):
    """Window sums as the records keep them."""
    return np.minimum(x, TOP).astype(np.float16)


def rebuild(job):
    """Every condition of a tile on every chip."""
    net, b = job
    S, T, chips, z, seen = NET[net], NET["T"], NET["chips"][net], load(NET["run"] / net / "records" / f"tile_{b}.npz"), Differences()
    head, after = f"B {S.what}, {NET['arrays'][net]} arrays", [i for i, t in enumerate(T) if t > DAY]
    for d, c in enumerate(chips):
        place = S.place(S, b, c)
        base = Array(place, LATE["base"], ss(SEED, 1, b, c, 0))
        first, soft0 = base.renewal(T[0])[1:]
        seen.add(f"{head}: mean squares that set the width of t0, every condition", np.stack([first] * len(LATE)), z["first"][:, d], EXACT, soft0)
        for j, (name, late) in enumerate(LATE.items()):
            A = base if j == 0 else Array(place, late, ss(SEED, 1, b, c, j))
            for i in after if j else [0, *after]:
                ms, healthy, bad, soft, e, f = A.use(T[i], first)
                soft = soft or soft0
                what = f"{head}, `{name}`" + (" at t0 and" if j == 0 else "") + " after the first day"
                seen.add(f"{what}: mean squares of the test inferences", ms, z["ms"][j, i, d], EXACT, soft)
                seen.add(f"{what}: windows of the healthy groups, both centres", short(healthy), z["healthy"][j, i, d], EXACT, (e | soft)[..., None, None])
                if net == "vit":
                    seen.add(f"{what}: windows of the group with every fault", short(bad), z["faulty"][j, i, d], EXACT, (f | soft)[..., None, None])
                    continue
                wide = {"law": z["law"][i, d], "median": np.median(np.sqrt(ms[0] / first[0])), "constant": 1.0}
                hit = np.empty((3, len(SETTINGS), len(FAULTS)))
                for k, (w, s) in enumerate(SETTINGS):
                    o = int(w == "constant")
                    x, lim = bad[:, :, o] / [wide[w], wide[w] ** 2], NET["limits"][net][o][s][S.stage["use"][b]][0]
                    hit[:, k] = [(x > lim * (1 + near)).any(axis=-1).mean(axis=0) for near in (LIMIT, 0.0, -LIMIT)]
                rec = z["faulty"][j, i, d].astype(float)                     # a share between those with the limits raised and lowered is accepted
                seen.add(f"{what}: shares of the windows with every fault, every setting", np.clip(rec, hit[0] - SINGLE / 10, hit[2] + SINGLE / 10), rec, SINGLE, f.any(axis=0) | soft)
    return seen.seen


# ---- tables ----
class Shares(c187.Tables):
    """Averages of the check of E18.7 for the ResNet-18: the records hold the share of the windows with a fault that is reported, and there are no limits `matched`."""

    def age(self, H, F, wide, name, lim, near=0.0):
        """F: of every tile the shares, setting of this width x fault, in the order of SHARES. The limits of the faults are fixed."""
        rate = {s: np.empty((len(self.W[1]), len(H))) for s in lim}
        for m, h in enumerate(H):
            f, k = wide[m][:, None, None], self.kind[1][m]
            for s, v in lim.items():
                if (name, s, k) not in self.above:
                    self.above[name, s, k] = Above(v[k])
                rate[s][:, m] = self.above[name, s, k](h[..., 0].astype(float) / f, h[..., 1].astype(float) / f ** 2, near)
        det = {s: np.array([(self.tiles * np.array([x[k, f] for x in F])).sum(axis=1) for f in range(len(FAULTS))]) / self.tiles.sum(axis=1) for k, s in enumerate(lim)}
        return {s: self.network(h) for s, h in rate.items()}, det


def agree(log, what, rows, value, cols, tol=EXACT):
    """Rows of a table against this check; value(row, near): its values with every limit raised by the share near, none if the row does not belong there. A row that
    differs has to lie between the values with the limits raised and lowered."""
    rows = [(x, value(x, 0.0)) for x in rows]
    rows, lost = [(x, v) for x, v in rows if v is not None], sum(v is None for _, v in rows)
    if not rows:
        return log.item(what, 0, max(lost, 1))
    old, new = np.array([[float(x[k]) for k in cols] for x, _ in rows]), np.array([v for _, v in rows], float)
    off, soft = ~(np.abs(old - new) <= tol), np.zeros(old.shape, bool)
    for k in np.nonzero(off.any(axis=1))[0]:
        y = np.sort([new[k], value(rows[k][0], LIMIT), value(rows[k][0], -LIMIT)], axis=0)
        soft[k] = off[k] & (old[k] >= y[0] - tol) & (old[k] <= y[-1] + tol)
    log.item(what, old.size, int((off & ~soft).sum()) + lost, float(np.abs(old - new).max()), f"{int(soft.sum())} from a window at its limit" if soft.any() else "")


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    run, workers, log = Path(sys.argv[1]).resolve(), int(sys.argv[2]) if len(sys.argv) == 3 else 2, Log()
    lap = lambda: log.say(f"  ({time.time() - log.t0:.0f} s)")  # noqa: E731
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke, names = P["e16_6"], P["smoke"], list(LATE)
    T, B, chips, nt = e["t"], e["n_boot"], {"resnet": e["resnet_chips"], "vit": list(range(e["vit_chips"]))}, len(e["t"])
    # A
    want = ALWAYS | ({} if smoke else FULL)
    there = {"day": DAY, "conditions": CONDITIONS, "shares": SHARES, "widths": WIDTHS, "claims": CLAIMS, "runs": list(RUNS.values())}
    log.item("A plan: numbers, first day, conditions, shares, widths, claims, runs", len(want) + len(there), sum(e.get(k) != v for k, v in want.items()) + sum(P.get(k) != v for k, v in there.items()))
    if smoke:
        log.item("A plan of a short run: ages and chips of the protocol, t0 first and an age after the first day", 4, int(not set(T) <= set(FULL["t"])) + int(T[0] != 1.0 or T[-1] <= DAY or T != sorted(T))
                 + int(not set(chips["resnet"]) <= set(FULL["resnet_chips"])) + int(not 1 <= e["vit_chips"] <= FULL["vit_chips"]))
    H = cfg["input_sha256"]
    bad = [k for k, v in H.items() if not same_version(REPO, k, v)]
    later = [k for k in bad if smoke and k in OPEN]
    log.item("A hashed inputs of the run equal the files or a version of them in the history", len(H), len(bad) - len(later), None, f"short run: {len(later)} of protocol and check written since" if later else "")
    nets, tiles, Z, sound = {"resnet": ResNet(), "vit": Transformer()}, {}, {}, len(log.bad)
    for net, S in nets.items():
        folder = run / net / "records"
        tiles[net] = ids = sorted(int(x.stem[5:]) for x in folder.glob("tile_*.npz"))
        files = {f"tile_{b}.npz" for b in ids} | (set() if net == "resnet" else {f"case_{j}.npz" for j in range(len(LATE))} | {"limits.npz"})
        log.item(f"A {S.what}: files of the records, " + ("tiles of the protocol" if smoke else "every tile") + ", and no others", len(files),
                 len(files ^ {x.name for x in folder.iterdir()}) + (not (ids and set(ids) <= set(range(TILES[net]))) if smoke else ids != list(range(TILES[net]))))
        Z[net], bad, lead = {b: load(folder / f"tile_{b}.npz") for b in ids}, 0, (len(LATE), nt, len(chips[net]))
        for b, z in Z[net].items():
            K = S.groups(b)
            shape = {"healthy": (*lead, WINDOWS, K, CENTRES, 2), "ms": (*lead, CENTRES, K), "first": (lead[0], lead[2], CENTRES, K), "group": lead[2:], "law_own": (0, *lead[1:]),
                     "faulty": (*lead, len(SETTINGS), len(FAULTS)) if net == "resnet" else (*lead, WINDOWS, len(FAULTS), CENTRES, 2)} | ({"law": lead[1:]} if net == "resnet" else {})
            bad += int(set(z) != set(shape)) + sum(z[k].shape != v or not np.isfinite(z[k]).all() for k, v in shape.items() if k in z) + int([int(g) for g in z["group"]] != S.sites(b, chips[net]))
        log.item(f"A {S.what}: names, shapes (condition, age, chip, ...) and finite values of the records, group with the fault", len(ids), bad)
    if len(log.bad) > sound:
        log.say("B to D need records with the files, names and shapes of the plan and finite values: not done")
        return log.end(run)
    # B, every record
    early = [i for i, t in enumerate(T) if t <= DAY]
    for net, S in nets.items():
        n, bad, most = 0, 0, 0.0
        for z in Z[net].values():
            for x in [z[k][:, early].astype(float) for k in ("healthy", "faulty", "ms")] + [z["first"]]:
                d = np.abs(x[1:] - x[:1])
                n, bad, most = n + d.size, bad + int((~(d == 0)).sum()), max(most, float(d.max()))
        log.item(f"B {S.what}, every record: ages before the end of the first day and the width of t0 equal to `base`", n, bad, most)
    # limits of the development arrays, every replicate
    tab, L = {}, {}
    for net, S in nets.items():
        kind = [S.stage["dev"], [S.stage["use"][b] for b in tiles[net]]]
        tab[net] = (Shares if net == "resnet" else c187.Tables)(kind, S.weights(tiles[net]), {k: S.checks[k] for k in S.parts}, SEED, B, T, (e["level_kept"], e["level"]), ALPHA)
        L[net] = [{s: tab[net].limits([x[o] for x in S.cal], a) for s, a in SHARES.items()} for o in range(CENTRES)]          # centre: share: part: replicate x 2
    lap()
    # B, arrays
    NET.update(nets, T=T, chips=chips, run=run, limits=L, arrays={n: len(tiles[n]) * len(chips[n]) for n in NETS})
    seen = Differences()
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for x in pool.imap(rebuild, [(net, b) for net in NETS for b in tiles[net]], chunksize=1):
            for what, (n, bad, soft, most) in x.items():
                v = seen.seen.setdefault(what, [0, 0, 0, 0.0])
                seen.seen[what] = [v[0] + n, v[1] + bad, v[2] + soft, max(v[3], most)]
    seen.report(log)
    lap()
    # C
    for net, S in nets.items():
        there, seen = REPO / BEFORE[net], Differences()
        p = json.loads((there / "config.json").read_text(encoding="utf-8"))["plan"]
        old = p["e16_5" if net == "resnet" else "e18_7"]
        name, at, on = there.parent.name, [old["t"].index(t) for t in T], chips[net] if net == "vit" else [old["chips"].index(c) for c in chips[net]]
        for b, z in Z[net].items():
            w = load(there / "records" / f"tile_{b}.npz")
            grid = np.ix_(at, on)
            pairs = [("windows of the healthy groups", w["healthy"][0][grid], z["healthy"][0]), ("mean squares at the renewals", w["ms"][0][grid], z["ms"][0]),
                     ("mean squares that set the width of t0", w["first"][0][on], z["first"][0])]
            if net == "resnet":
                place = [p["settings"].index(list(x)) for x in SETTINGS]
                pairs += [("shares of the windows with every fault", w["faulty"][0][grid][:, :, place], z["faulty"][0]), ("width of the law", w["law"][grid], z["law"])]
            else:
                pairs += [("windows of the group with every fault", w["faulty"][0][grid], z["faulty"][0])]
            for what, x, y in pairs:
                seen.add(f"C {S.what}, `base` of every record against {name}: {what}", x, y, EXACT)
        seen.report(log)
    # D
    law = {"resnet": lambda b: Z["resnet"][b]["law"], "vit": lambda b: nets["vit"].law(b, T, chips["vit"])}
    law = {net: {b: law[net](b) for b in tiles[net]} for net in NETS}

    def mine(net, name, w, near=0.0):
        """Every table value of a condition with a width; none if there is no such condition or width."""
        if net not in nets or name not in names or w not in WIDTHS:
            return None
        j, o, y = names.index(name), int(w == "constant"), Z[net]

        def of(i):
            if w == "median":
                wide = [np.median(np.sqrt(z["ms"][j, i, :, 0] / z["first"][j, :, 0]), axis=-1) for z in y.values()]
            else:
                wide = [law[net][b][i] if w == "law" else np.ones(len(chips[net])) for b in y]
            if net == "resnet":                                              # mean over the chips of the shares under the settings of this width
                bad = [z["faulty"][j, i].astype(float).mean(axis=0)[[k for k, x in enumerate(SETTINGS) if x[0] == w]] for z in y.values()]
            else:
                bad = [z["faulty"][j, i][..., o, :] for z in y.values()]
            return [z["healthy"][j, i][..., o, :] for z in y.values()], bad, wide, o, L[net][o]
        return tab[net].all((name, w), of, near)
    at, t_ = lambda x: (x["network"], x["condition"], x["width"]), lambda x: float(x["t_rel"])  # noqa: E731
    every, kinds = [(n, c, w) for n in NETS for c in names for w in WIDTHS], {n: (*SHARES, *["matched"] * (n == "vit")) for n in NETS}
    parts = {n: (*tab[n].parts, "network") for n in NETS}

    def pick(name, key):
        """Values of a row: its own in the dictionary `name` of its condition and width."""
        def f(x, near):
            v = mine(*at(x), near)
            return None if v is None else v[name].get(key(x))
        return f
    for name, rows, key, cols, interval in (
            ("rates", [(*k, s, t, p) for k in every for s in SHARES for t in T for p in parts[k[0]]], lambda x: (x["limits"], t_(x), x["part"]), ["windows_reported", "lo", "hi"], True),
            ("detection", [(*k, s, t, f) for k in every for s in kinds[k[0]] for t in T for f in FAULTS], lambda x: (x["limits"], t_(x), x["fault"]), ["tiles", "lo", "hi"], False),
            ("nine", [(*k, s, t) for k in every for s in kinds[k[0]] for t in T], lambda x: (x["limits"], t_(x)), ["nine_tiles", "lo", "hi"], True),
            ("kept", [(*k, s, p) for k in every for s in SHARES for p in parts[k[0]]], lambda x: (x["limits"], x["part"]), ["largest_rate", "lo", "hi", "at_t_rel"], None)):
        X, get = table(run / f"{name}.csv"), pick(name, key)                 # kept.csv comes last: X holds its rows below
        rows_once(log, f"D {name}.csv: every row once", [(*at(x), *key(x)) for x in X], rows)

        def value(x, near, get=get, interval=interval):
            v = get(x, near)
            return v if v is None or interval is False else [*ends(v[0], e["level"]), v[1]] if interval is None else ends(v, e["level"])
        for net in NETS:
            agree(log, f"D {name}.csv, {nets[net].what}: estimates and intervals" + ", age of the largest rate" * (name == "kept"), [x for x in X if x["network"] == net], value, cols,
                  SINGLE if net == "resnet" and name in ("detection", "nine") else EXACT)                     # shares with a fault of the ResNet-18 are averaged in 32 bits
    ages = [next((k for k in X[0] if k.startswith("at_") and k.endswith("_t0") and float(k[3:-3]) == t), None) for t in T] if X else []
    n, said = [0, 0], lambda x, near: (mine(*at(x), near) or {"verdict": {}})["verdict"].get((x["limits"], x["part"]))  # noqa: E731
    for x in X:
        v = [x["every_age"], *[x.get(k) for k in ages]]
        if v != said(x, 0.0):
            n[any(v == said(x, near) for near in (LIMIT, -LIMIT))] += 1
    log.item("D kept.csv: what holds over every age and at each of them", len(X) * (1 + nt), n[0], None, f"{n[1]} from a window at its limit" if n[1] else "")
    for net, S in nets.items():
        there = BEFORE[net].split("/")[1]
        if smoke:
            log.say(f"C {S.what}, `base` of kept.csv against {there}: not compared, a short run has fewer tiles, chips and ages")
            continue
        key = lambda x: (x["width"], x["limits"], x["part"])  # noqa: E731
        old = {key(x): x for x in table(REPO / BEFORE[net] / "kept.csv") if (x["run"], x["condition"]) == ("E16.1", "base") and x["width"] in WIDTHS and x["limits"] in SHARES}
        new = {key(x): x for x in X if (x["network"], x["condition"]) == (net, "base")}
        log.item(f"C {S.what}, `base` of kept.csv: the rows of {there}", len(old), len(set(old) ^ set(new)))
        pairs = [[[float(x[k][c]) for c in ("largest_rate", "at_t_rel")] for k in sorted(set(old) & set(new))] for x in (old, new)]
        compare(log, f"C {S.what}, `base` of kept.csv against {there}: largest rates and their ages", *pairs)
    new, old = [], []                                                        # what the run keeps of the replicates, transformer
    for j, name in enumerate(names):
        for k, v in load(run / "vit" / "records" / f"case_{j}.npz").items():
            what, w, s, *i = k.split("|")
            got = mine("vit", name, w)
            new.append(got["kept"][s, "network"][0] if what == "largest" else got["nine"][s, T[int(i[0])]])
            old.append(v)
    compare(log, "D transformer, replicates that the run keeps: largest rate over the network, nine faults", new, old)
    kept = load(run / "vit" / "records" / "limits.npz")
    compare(log, "D transformer, limits of every replicate that the run keeps", [[[L["vit"][o][s][p] for o in range(CENTRES)] for p in tab["vit"].kind[1]] for s in SHARES], [np.moveaxis(kept[f"limits|{s}"], 0, 2) for s in SHARES])
    X, est = table(run / "primary.csv"), {f"P{k + 1}": x for k, x in enumerate(CLAIMS)}
    bad = sum(not x["claim"].startswith(f"{net}, {name}: ") or not x["claim"].endswith("width median, limits quarter") or "largest over the ages" not in x["claim"] for x, (net, name) in zip(X, CLAIMS))
    log.item("D primary.csv: every claim once, in order, with its network, condition, width and limits", len(est), int([x["id"] for x in X] != list(est)) + bad)
    value = lambda k, near=0.0: mine(*est[k], "median", near)["kept"]["quarter", "network"][0] - e["level_kept"]  # noqa: E731
    X = [x for x in X if x["id"] in est]
    agree(log, "D primary.csv: estimates and intervals", X, lambda x, near: ends(value(x["id"], near), e["level"]), ["estimate", "lo", "hi"])
    p = holm({k: value(k) for k in est})
    compare(log, "D primary.csv: p values, Holm over the six", [p[x["id"]] for x in X], [[float(x[k]) for k in ("p_at_most", "p_holm")] for x in X])
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
