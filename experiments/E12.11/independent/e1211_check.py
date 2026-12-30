#!/usr/bin/env python3
"""Independent check of an E12.11 run, written from experiments/E12.11/E12_11_protocol.md and the plan; the experiment code is not used. Networks, chips, arrays
and renewals are those of the checks of E17, E12.3, E12.4, E12.9, E18 and E18.6; read states of the parts, reports, the three checks, counts, tolerances and
tables are computed here.

  A  plan against the protocol, hashed inputs, shape of the records; limits and tolerances of tolerances.csv; development tiles of the transformer rebuilt:
     largest error of a group on the stored inferences
  B  the tiles whose inputs the run keeps, rebuilt from these inputs: every count has to be equal
  C  a part of each network carried through a network of its own: inputs of the kept tiles, right predictions, counts of the tiles. A sum at an edge between
     two codes can fall to either side in another order of summation and every later layer passes the step on: of the input codes of the ResNet-18 up to a
     fifth may differ (the allowance of the check of E17 for its last stage); those of the transformer may be twice as far from the run as two orders of
     summation of this check are from each other (the rule of the check of E18); of the counts up to 5 % by at most 2 (the checks of E12.7 and E12.9)
  D  counts fit together; every table from the records, with intervals, p values and Holm, at 1e-9

    python experiments/E12.11/independent/e1211_check.py results/E12.11/<runstamp>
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
from scipy.stats import chi2  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E17.11", "E12.3", "E12.4", "E12.9", "E18", "E18.6")]
import e129_check as c129  # noqa: E402
import e18_check as c18  # noqa: E402
import e186_check as c186  # noqa: E402
from e17_check import GMIN, M, adc, draws, read_state, ss  # noqa: E402
from e123_check import World  # noqa: E402
from e124_check import kept  # noqa: E402
from e1711_check import Log, compare, hashes, table  # noqa: E402

c17 = c129.c17

# ---- the protocol ----
RUNS = {"E17": "20261224_2358", "E17.2": "20261225_1413", "E12.3": "20261225_0145", "E12.4": "20261225_0541", "E12.6": "20261225_0833", "E17.6": "20261225_1704", "E12.7": "20261225_1731",
        "E12.9": "20261229_0220", "E18": "20261228_0318", "E18.6": "20261230_0035"}
FULL = {"t_resnet": [1e6], "t_vit": [1.0, 1e2, 1e4, 1e6], "chips_resnet": 9, "chips_vit": 8, "images": 1000, "segments": 4, "dev_chips": 8, "n_boot": 1000}
ALWAYS = {"seed_base": 20261550, "first_image": 4000, "pool": 4000, "n_verify": 8, "delay": 1000, "alpha_stored": 0.001, "dev_states": 4, "declared_bound": 1.0, "failed_bound": 0.1, "t_primary": 1e6, "level": 0.95}
POLICIES, COUNTS = ["quarter", "band_quarter"], ["inferences", "reported", "failed", "failed_short", "failed_stored", "declared"]
QUANTITIES = {"reported": 1, "failed": 2, "declared": 5}
SHARES = (0.00125, 0.00125, 0.00025)                                         # of the healthy windows of t0 above each limit, a quarter of those of E17
EARLIER = [1.0, 1e2, 1e4]                                                    # ages of the whole images of E12.9
ROWS, K, PROBE, TOKENS, TEST, LEVELS = c18.ROWS, c18.K, c18.PROBE, c18.TOKENS, c18.TEST, c18.LEVELS
EXACT, SINGLE = 1e-9, 1e-6
CODES, TWICE, FEW = 0.2, c18.TWICE, (0.05, 2)                                # part C: share of the input codes of the ResNet-18 that may differ; transformer; counts
DEV = 6                                                                      # formal run: every which development tile of the transformer is rebuilt
HALF, STORED, FAILED = "groups that cause half of the reports", "groups that fail on the stored inferences in a read state", "reports whose first verification fails"


def top(v, share):
    """Smallest value whose share of the values up to it reaches 1 - share."""
    v = np.sort(np.asarray(v, float), axis=None)
    return float(v[math.ceil(round((1 - share) * v.size, 7)) - 1])


def counts_of(z, E, er, lim, many, one, bad, single, n=8, delay=1000):
    """The six counts of a group for both policies. z: statistic, E: squared errors of its 17 columns, er: their errors at the renewal, bad: whether the group
    fails on the stored inferences in this read state."""
    N = len(z)
    last, out = N - delay - n - 1, np.zeros((2, 6), int)

    def fails(j):
        a = min(j + 1, N - n)
        return bool((np.sqrt(E[a:a + n].mean(axis=0)) > many * er).any())
    w = (z.astype(np.float32).astype(float) if single else z)[:N // 100 * 100].reshape(-1, 100)                  # whole windows
    hit = (np.abs(np.cumsum(w, axis=1)) > 100 * lim[0]) | (np.cumsum(w * w, axis=1) > 100 * lim[1])
    rep = [(j, fails(j)) for j in (100 * i + int(h.argmax()) for i, h in enumerate(hit) if h.any()) if j <= last]
    third = [(int(j), bool((np.sqrt(E[j]) > one * er).any())) for j in np.nonzero(np.abs(z) > lim[2])[0] if j <= last]
    for p, r in enumerate((rep, rep + third)):
        again = [y and fails(j + delay) for j, y in r]
        out[p] = max(last + 1, 0), len(r), sum(y for _, y in r), sum(again), sum(y and bool(bad) for _, y in r), sum(a and bool(bad) for a in again)
    return out


class Given:
    pass


# ---- the ResNet-18 ----
def resnet_images(G, c, s):
    """Positions of the images of a part in E14's permutation."""
    size = G.e["images"] // G.e["segments"]
    first = G.p4["first_image"] + (c * G.e["images"] + s * size) % G.p4["pool"]
    return G.order[first:first + size]


def resnet_inputs(G, c, t, s, tiles):
    """Input codes of the tiles on the images of a part, through the network on this chip."""
    net, R9 = G.net, G.R9
    i17, s17 = R9.p17["e17"]["t"].index(t), R9.p17["e17"]["seed_base"]
    gain, S = c17.gain_of(G.ranges, c17.chip_state(net, (s17, 9, 1, c), max(t / 2, 1.0), 1 + 2 * i17)), c17.chip_state(net, (s17, 9, 1, c), t, 2 + 2 * i17)
    X, idx = {b: [] for b in tiles}, resnet_images(G, c, s)

    def tap(n, inp):
        on = [b for b in tiles if R9.bu[b][0] == n]
        if on:
            u = net.cols(n, inp)[0]
            for b in on:
                X[b].append(np.rint(np.clip(u[:, R9.bu[b][1]:R9.bu[b][1] + 128] / G.ranges.a[n], 0, 1) * 255).astype(np.uint8))
    for j in range(0, len(idx), 50):
        net.run(net.x(idx[j:j + 50]), c17.analog(net, G.ranges, S, gain, tap))
    return {b: np.concatenate(v) for b, v in X.items()}


def resnet_tile(G, b, c, t, s, x):
    """Counts (policy x group x count) and the check on the stored inferences of a tile in a part, from its input codes."""
    R9, p4 = G.R9, G.p4
    T17, nl, corr = R9.p17["e17"]["t"], R9.p17["e15"]["n_learn"], R9.p172["e17_2"]["corr"]
    W, U, age = World(G.net, G.des, R9.bu, "use", b, c, R9.p17["e17"]["seed_base"]), R9.codes(c), lambda a: p4["t"].index(a) if a in p4["t"] else len(p4["t"])  # noqa: E731
    A, st = W.A, W.st
    Xs = [U[f"store_{T17.index(a)}_{b}"] / 255.0 for a in (1.0, t)]
    k0, k = [W.renew(max(a / 2, 1.0), v[:nl], v[nl:], ss(p4["seed_base"], 3, b, c, age(a)), corr) for a, v in zip((1.0, t), Xs)]
    S = A.state(t, ss(p4["seed_base"], 4, b, c, age(t), s).standard_normal((2,) + A.gp.shape))
    width, z, E = c129.spread(k0["ms"]["p1"]) * R9.law(b, c)[R9.T.index(t)], [], []
    for j in range(0, len(x), 20000):
        y = x[j:j + 20000] / 255.0
        cd, ck = A.codes(y, S)
        z.append(A.z("p1", y, *A.parts(cd, ck), k, slice(None)))
        E.append(W.err(y, cd, ck, k["kap"]) ** 2)
    z, E, bad = np.concatenate(z), np.concatenate(E), kept(W, Xs[1][nl:], S, k) > G.tol["resnet", st][2]
    out = np.zeros((2, 8, 6), int)
    for g in range(A.K):
        cols = np.r_[g * M:(g + 1) * M, A.C + g]
        out[:, g] = counts_of(z[:, g] / width[g], E[:, cols], k["e"][cols], G.lim["resnet", st], *G.tol["resnet", st][:2], bad[g], True, G.e["n_verify"], G.e["delay"])
    return out, np.r_[bad, np.zeros(8 - A.K, bool)]


# ---- the transformer ----
def vit_images(G, c, s):
    size = G.e["images"] // G.e["segments"]
    first = G.e["first_image"] + (c * G.e["images"] + s * size) % G.e["pool"]
    return G.order18[first:first + size]


def vit_inputs(G, c, t, s, tiles, turned=False):
    """Input codes of the tiles and the predictions on the images of a part, the network in the read state of the part. turned: rows summed in the opposite order."""
    net, R18 = G.net18, G.R18
    i, got = R18.T.index(t), {b: [] for b in tiles}
    state, gain = {}, R18.partial(1, c, f"gain_{i}")
    for m in net.names:
        d, z = net.devices(1, c, m), net.noise(1, c, m, 100 + 4 * i + s)
        state[m] = net.parts((read_state(d[0], d[2], t, z[0]) - read_state(d[1], d[3], t, z[1])).astype(np.float32), turned, 1 / LEVELS)

    def f(m, u):
        k = net.codes(m, u)
        for b in tiles:
            x, r, _ = net.tiles[1][b]
            if x == m:
                got[b].append(k[:, r:r + ROWS].astype(np.int8))
        y = 0.0
        for x, q in zip(net.sums(k, state[m], turned), G.D[m]["q"]):
            x /= q
            y = y + np.clip(np.rint(x, out=x), -128, 127, out=x) * q
        return y * np.float32(gain[net.names.index(m)] * net.a[m] * net.big[m] / (1 - GMIN))
    idx = vit_images(G, c, s)
    scores = net.run(idx, f)
    return {b: np.concatenate(v) for b, v in got.items()}, int((scores.argmax(axis=1) == net.y[idx]).sum())


def renewal(G, b, c, t):
    """The renewals of E18 at t0 and before the age t."""
    i = G.R18.T.index(t)
    first = c186.Rebuilt(G.net18, G.D, 1, b, c, 0)
    return first, first if i == 0 else c186.Rebuilt(G.net18, G.D, 1, b, c, i)


def vit_tile(G, b, c, t, s, x, both=None):
    R18, net = G.R18, G.net18
    i, kind = R18.T.index(t), G.kind[1][b]
    first, A = both or renewal(G, b, c, t)
    T_ = A.A
    z = ss(G.e["seed_base"], 4, b, c, i, s).standard_normal((2,) + T_.V.shape)
    z[:, :, :ROWS] = net.noise(1, c, T_.n, 100 + 4 * i + s)[(slice(None), *T_.at)]
    S = read_state(T_.d[0], T_.d[2], t, z[0]) - read_state(T_.d[1], T_.d[3], t, z[1])
    X = x / float(LEVELS)
    r, cd, ck, _ = T_.whole(X @ S, A.q)
    u = (r - (X @ A.u)[:, None] * A.P) / (c18.own(first.ms["probe"]) * 16 / A.q * float(G.old[b]["rho"][PROBE, i, c]))
    E = A.wrong(X, cd, ck, slice(None)) ** 2
    xs = R18.inputs(1, c, b, i, "store")[-TEST:]
    _, cd, ck, _ = T_.whole(xs @ S, A.q)
    e = np.sqrt((A.wrong(xs, cd, ck, slice(None)) ** 2).mean(axis=0)) / A.e
    bad = np.maximum(e[:ROWS].reshape(K, M).max(axis=1), e[ROWS:]) > G.tol["vit", kind][2]
    out = np.zeros((2, 8, 6), int)
    for g in range(K):
        cols = np.r_[g * M:(g + 1) * M, ROWS + g]
        out[:, g] = counts_of(u[:, g], E[:, cols], A.e[cols], G.lim["vit", kind], *G.tol["vit", kind][:2], bad[g], False, G.e["n_verify"], G.e["delay"])
    return out, bad


def dev_stored(G, b, c, t, states):
    """A development tile of the transformer: largest error of every group on the stored inferences over that of the renewal, in each of the read states."""
    R18, net = G.R18, G.net18
    i, A = R18.T.index(t), c18.Tile(net, 0, b, c)
    m, r, k = net.tiles[0][b]
    q, p, corr = float(G.D[m]["q"][r // ROWS, k]), G.D[m]["p"], R18.e["corr"]
    rng, d = ss(R18.seed, 8, 0, b, c, 1 + i), net.devices(0, c, m)
    z = [rng.standard_normal((2,) + A.V.shape) for _ in range(2)]                                    # probe and test inferences of the renewal; the read states go on from here
    z[0][:, :, :ROWS] = net.noise(0, c, m, 1 + 2 * i)[(slice(None), *A.at)]
    z[1] = corr * z[0] + math.sqrt(1 - corr ** 2) * z[1]
    old = max(t / 2, 1.0)
    e0 = net.noise(0, c, m, 1 + 2 * i)
    y = np.array([p[j:j + ROWS] @ (read_state(d[0][j:j + ROWS], d[2][j:j + ROWS], old, e0[0][j:j + ROWS]) - read_state(d[1][j:j + ROWS], d[3][j:j + ROWS], old, e0[1][j:j + ROWS])).astype(np.float32)
                  for j in range(0, len(p), ROWS)])
    steps = G.D[m]["q"].astype(float)
    gain = net.reference(m, p) / float(np.abs(adc(y, steps, 8) * steps).sum())
    x = R18.inputs(0, c, b, 0, "store")[-TEST:]
    Wt = net.V[m][A.at].astype(float) * (1 - GMIN)
    Wt = np.concatenate([Wt, Wt.reshape(ROWS, K, M).mean(axis=2)], axis=1)

    def errors(noise, age):
        _, cd, ck, _ = A.whole(x @ (read_state(A.d[0], A.d[2], age, noise[0]) - read_state(A.d[1], A.d[3], age, noise[1])), q)
        return ((gain * q * np.concatenate([cd, ck / 4], axis=1) - x @ Wt) ** 2).mean(axis=0)
    e2 = errors(z[1], old)
    e, out = np.sqrt((e2 + np.repeat([e2[:ROWS].mean(), e2[ROWS:].mean()], [ROWS, K])) / 2), []
    for j in range(states):
        zq = rng.standard_normal((2,) + A.V.shape)
        zq[:, :, :ROWS] = net.noise(0, c, m, 100 + 4 * i + j)[(slice(None), *A.at)]
        v = np.sqrt(errors(zq, t)) / e
        out.append(np.maximum(v[:ROWS].reshape(K, M).max(axis=1), v[ROWS:]))
    return np.array(out)


# ---- tables ----
class Side:
    """A network in the tables: tiles with their part, groups per tile, inferences per image, group checks per image of the parts, replicates."""

    def __init__(self, tiles, part, groups, positions, checks, key, B, chips, images):
        self.tiles, self.part, self.k, self.pos, self.chips, self.images = tiles, np.array(part), np.array(groups), np.array(positions, float), chips, images
        self.parts = [s for s in checks if s in part]
        self.checks, self.W = {s: float(checks[s]) for s in self.parts}, draws(list(part), B, *key)
        self.groups = {s: self.checks[s] / self.pos[self.part == s][0] for s in self.parts}               # of the part in the network
        self.all = sum(self.groups.values())
        self.stands = np.array([self.groups[s] / self.k[self.part == s].sum() for s in self.part])       # groups of the network that a watched one stands for

    def rate(self, ev, n, s):
        """Events per counted group inference of a part, in the sample and every replicate. ev, n: per tile."""
        on = self.part == s
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.W[:, on] @ ev[on]) / (self.W[:, on] @ n[on])

    def per_image(self, ev, n, s="network"):
        return sum(self.checks[x] * self.rate(ev, n, x) for x in self.parts) if s == "network" else self.checks[s] * self.rate(ev, n, s)

    def half(self, r, n):
        """Share of the groups that cause half of the reports. r: chip x tile x group, n: counted inferences per tile."""
        o = np.argsort(-r.ravel(), kind="stable")
        tile = (np.arange(r.size) // r.shape[2] % r.shape[1])[o]
        there = (np.arange(r.shape[2])[None, None] < self.k[None, :, None]).repeat(r.shape[0], axis=0).ravel()[o]
        scale = np.stack([np.where(self.part == s, self.checks[s] / np.maximum(self.W[:, self.part == s] @ n[self.part == s], 1)[:, None], 0.0) for s in self.parts]).sum(axis=0)
        w = (self.W * scale)[:, tile] * r.ravel()[o]
        stands = (self.W * self.stands)[:, tile] * there
        cum, total = np.cumsum(w, axis=1), w.sum(axis=1)
        at = (cum >= 0.5 * total[:, None] * (1 - 1e-12)).argmax(axis=1)
        return np.where(total > 0, np.cumsum(stands, axis=1)[np.arange(len(at)), at] / stands.sum(axis=1), 0.0)


def ends(v, level):
    x = v[1:][~np.isnan(v[1:])]
    return [v[0], *(np.quantile(x, [(1 - level) / 2, (1 + level) / 2]) if x.size else (np.nan, np.nan))]


def gamma(x, w, level, bound=None):
    """Rate, its interval and the p value of a bound for a weighted sum of Poisson counts. x, w: counts and weights."""
    y, v, m, a = float((w * x).sum()), float((w * w * x).sum()), float(w.max()), (1 - level) / 2
    lo = v / (2 * y) * chi2.ppf(a, 2 * y * y / v) if y > 0 else 0.0
    hi = (v + m * m) / (2 * (y + m)) * chi2.ppf(1 - a, 2 * (y + m) ** 2 / (v + m * m))
    p = None
    if bound is not None:
        below = chi2.sf(2 * y * bound / v, 2 * y * y / v) if y > 0 else 0.0                              # share at which the lower limit falls on the bound, from above
        above = chi2.cdf(2 * (y + m) * bound / (v + m * m), 2 * (y + m) ** 2 / (v + m * m))
        tails = [1 - below if y > 0 else 1.0, 1 - above]
        p = min(1.0, 2 * min(tails))
    return y, lo, hi, p


def number(x):
    try:
        return float(x)
    except ValueError:
        return np.nan


def rows_of(log, run, name, key, need, may):
    rows = table(run / f"{name}.csv")
    keys = [key(r) for r in rows]
    log.item(f"D {name}.csv: every row once", len(need), len(set(need) - set(keys)) + len(set(keys) - set(need) - set(may)) + len(keys) - len(set(keys)))
    return [r for r in rows if key(r) in need or key(r) in may]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log, G = Path(sys.argv[1]).resolve(), Log(), Given()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke = P["e12_11"], P["smoke"]
    G.e, B, level, nseg = e, e["n_boot"], e["level"], e["segments"]
    res = REPO / "results"
    G.R9, G.R18 = c129.Run(res / "E12.9" / RUNS["E12.9"]), c18.Run(res / "E18" / RUNS["E18"])
    R9, R18 = G.R9, G.R18
    G.net, G.des, G.net18, G.p4 = c17.Net(), np.load(R9.r17 / "partial" / "design.npz"), c18.Net(R18), c129.plan_of("E12.4")["e12_4"]
    G.order, G.order18 = ss(20261236, 1).permutation(len(G.net.y)), ss(R18.seed, 0).permutation(len(G.net18.y))
    G.D = {m: {"q": R18.design()[m + ".step"], "p": R18.design()[m + ".probe"] / 127.0} for m in G.net18.names}
    G.kind = [[m.split(".")[-1] for m, *_ in G.net18.tiles[s]] for s in (0, 1)]
    n_dev, n18 = len(G.net18.tiles[0]), len(G.net18.tiles[1])
    stage_first = [R9.stage.index(s) for s in c17.STAGES]
    tiles = {"resnet": stage_first if smoke else list(range(len(R9.bu))), "vit": list(range(0, n18, 10)) if smoke else list(range(n18))}
    T, chips = {"resnet": e["t_resnet"], "vit": e["t_vit"]}, {"resnet": e["chips_resnet"], "vit": e["chips_vit"]}
    G.old = {b: R18.record(1, b) for b in tiles["vit"]}
    # A
    want = ALWAYS | ({} if smoke else FULL)
    x = [P["policies"] == POLICIES, P["counts"] == COUNTS, P["runs"] == RUNS, P["e18"] == R18.e, P["e12_4"] == G.p4]
    log.item("A plan: numbers, policies, counts, source runs, plans of E18 and E12.4", len(want) + len(x), sum(e[k] != v for k, v in want.items()) + x.count(False))
    hashes(log, cfg, smoke)
    Z, bad = {}, 0
    for c in range(chips["resnet"]):
        for ti in range(len(T["resnet"])):
            for s in range(nseg):
                p = run / "records" / f"resnet_{c}_{ti}_{s}.npz"
                Z["resnet", c, ti, s] = dict(np.load(p)) if p.exists() else {}
                z = Z["resnet", c, ti, s]
                bad += "counts" not in z or z["counts"].shape != (len(tiles["resnet"]), 2, 8, 6) or "stored" not in z or z["stored"].shape != (len(tiles["resnet"]), 8)
    for c in range(chips["vit"]):
        for ti in range(len(T["vit"])):
            p = run / "records" / f"vit_{c}_{ti}.npz"
            Z["vit", c, ti] = z = dict(np.load(p)) if p.exists() else {}
            bad += "counts" not in z or z["counts"].shape != (nseg, len(tiles["vit"]), 2, 8, 6) or "stored" not in z or z["stored"].shape != (nseg, len(tiles["vit"]), 8) or "right" not in z
    dev = {}
    for b in range(n_dev):
        p = run / "records" / f"dev_{b}.npz"
        dev[b] = np.load(p)["stored"] if p.exists() else np.zeros(0)
        bad += dev[b].shape != (len(T["vit"]), e["dev_chips"], e["dev_states"], K)
    log.item("A records: one of every chip, age and part, one of every development tile, shapes", len(Z) + n_dev, int(bad))
    # limits and tolerances
    sd = [b[0].split(".")[0] for b in R9.bd]
    G.lim, G.tol, checks = {}, {}, {"resnet": {s: float(R9.J["checks"][s]) for s in c17.STAGES}}
    t3, t4 = ({r["stage"]: r for r in table(res / k / RUNS[k] / "tolerances.csv")} for k in ("E12.3", "E12.4"))
    for s in c17.STAGES:
        v = np.concatenate([c129.record("E17", f"cal_{b}")["cal"][R9.arm][R9.names.index("p1_shrunk")].reshape(-1, 3) for b in range(len(R9.bd)) if sd[b] == s])
        G.lim["resnet", s], G.tol["resnet", s] = [top(v[:, j], a) for j, a in enumerate(SHARES)], [float(t3[s]["many"]), float(t3[s]["one"]), float(t4[s]["stored"])]
    dev186, a186 = [np.load(res / "E18.6" / RUNS["E18.6"] / "records" / f"dev_{b}.npz") for b in range(n_dev)], json.loads((res / "E18.6" / RUNS["E18.6"] / "config.json").read_text(encoding="utf-8"))["plan"]["e18_6"]["alpha_verify"]
    checks["vit"] = {k: sum(math.ceil(v.shape[0] / ROWS) * v.shape[1] / M * TOKENS for x, v in G.net18.V.items() if x in G.net18.count and x.endswith("." + k)) for k in c18.KINDS}
    for s in c18.KINDS:
        on = [b for b in range(n_dev) if G.kind[0][b] == s]
        v, many = np.concatenate([dev186[b]["cal_probe"].reshape(-1, 3) for b in on]), top(np.concatenate([dev186[b]["many"].ravel() for b in on]), a186)
        G.lim["vit", s], G.tol["vit", s] = [top(v[:, j], a) for j, a in enumerate(SHARES)], [many, many, top(np.concatenate([dev[b].ravel() for b in on]), e["alpha_stored"])]
    rows = table(run / "tolerances.csv")
    mine = {(net, s): [*G.lim[net, s], *G.tol[net, s], checks[net][s]] for net, s in G.lim}
    key = lambda r: (r["network"], r["part"])  # noqa: E731
    log.item("A tolerances.csv: every part once", len(mine), len(set(mine) ^ {key(r) for r in rows}) + abs(len(rows) - len(mine)))
    rows = [r for r in rows if key(r) in mine]
    compare(log, "A tolerances.csv: limits, tolerances of the three checks, group checks per image", [mine[key(r)] for r in rows],
            [[float(r[c]) for c in ("running_sum", "sum_of_squares", "one_inference", "verification", "verification_one", "stored", "group_checks_per_image")] for r in rows], SINGLE, True)
    d, m, off, some = 0.0, 0, 0, list(range(0, n_dev, 1 if smoke else DEV))
    for j, b in enumerate(some):
        for c in range(e["dev_chips"]) if smoke else [j % e["dev_chips"], (j + 3) % e["dev_chips"]]:
            for ti, t in enumerate(T["vit"]):
                v = dev_stored(G, b, c, t, e["dev_states"])
                dd = np.abs(v / dev[b][ti, c] - 1)
                d, m, off = max(d, float(dd.max())), m + v.size, off + int((~(dd <= SINGLE)).sum())
    log.item(f"A {len(some)} development tiles of the transformer rebuilt: largest error of a group on the stored inferences", m, off, d)
    log.say(f"  {time.time() - log.t0:.0f} s")
    # B
    tp = e["t_primary"]
    kept_ = {"resnet": [tiles["resnet"][-1]], "vit": [tiles["vit"][0], tiles["vit"][-1]]}
    i9, i18 = T["resnet"].index(tp), T["vit"].index(tp)
    for net, z, pick in (("resnet", Z["resnet", 0, i9, 0], lambda v, j: v[j]), ("vit", Z["vit", 0, i18], lambda v, j: v[0, j])):
        there = [b for b in kept_[net] if f"inputs_{b}" in z]
        log.item(f"B {net}: the run keeps the inputs of {len(kept_[net])} tiles in the first part of chip 0 at t/t0 {tp:g}", len(kept_[net]), len(kept_[net]) - len(there))
        for b in there:
            mine, bad = (resnet_tile if net == "resnet" else vit_tile)(G, b, 0, tp, 0, z[f"inputs_{b}"])
            j = tiles[net].index(b)
            log.item(f"B {net}, tile {b} from the kept inputs: counts of both policies; groups that fail on the stored inferences", mine.size + bad.size,
                     int((mine != pick(z["counts"], j)).sum() + (bad != pick(z["stored"], j)).sum()), float(np.abs(mine - pick(z["counts"], j)).max()))
    log.say(f"  {time.time() - log.t0:.0f} s")
    # C
    G.ranges = c17.Ranges(G.net, G.order[:500], R9.p17["e17"]["n_store"])
    c, s = (0, 0) if smoke else (chips["resnet"] - 1, nseg - 1)
    some = tiles["resnet"] if smoke else sorted({*tiles["resnet"][1::3], tiles["resnet"][-1]})
    X = resnet_inputs(G, 0, tp, 0, kept_["resnet"]) if (c, s) != (0, 0) else None
    Xc = resnet_inputs(G, c, tp, s, some)
    X = X or Xc
    for b in kept_["resnet"]:
        if f"inputs_{b}" in Z["resnet", 0, i9, 0]:
            old = Z["resnet", 0, i9, 0][f"inputs_{b}"]
            off = (X[b] != old).mean() if X[b].shape == old.shape else 1.0
            log.item(f"C resnet, chip 0, part 0, tile {b}: input codes through a network of its own", old.size, int(off > CODES), None, f"{off:.1e} of them changed by rounding")

    def counted(net, what, mine, old):
        dd = np.abs(mine - old)
        off, most = int((dd > 0).sum()), int(dd.max())
        few = off <= FEW[0] * dd.size and most <= FEW[1]
        log.item(f"C {net}, {what}: counts of both policies through a network of its own", dd.size, 0 if few else off, float(most), f"{off} changed by rounding of the inputs")
    got = [resnet_tile(G, b, c, tp, s, Xc[b]) for b in some]
    j = [tiles["resnet"].index(b) for b in some]
    counted("resnet", f"chip {c}, part {s}, {len(some)} tiles", np.array([x[0] for x in got]), Z["resnet", c, i9, s]["counts"][j])
    log.item(f"C resnet, chip {c}, part {s}: groups that fail on the stored inferences (no input of the images in them)", len(some) * 8, int((np.array([x[1] for x in got]) != Z["resnet", c, i9, s]["stored"][j]).sum()))
    log.say(f"  {time.time() - log.t0:.0f} s")
    some = tiles["vit"] if smoke else sorted({*tiles["vit"][::4], tiles["vit"][-1]})
    X, right = vit_inputs(G, 0, tp, 0, some)
    other, z = vit_inputs(G, 0, tp, 0, kept_["vit"], True)[0], Z["vit", 0, i18]
    for b in kept_["vit"]:                                                   # as in the check of E18: against the difference between two orders of summation
        if f"inputs_{b}" in z:
            old = z[f"inputs_{b}"].astype(float)
            rms = [float(np.sqrt(np.mean((X[b] - v) ** 2))) if X[b].shape == v.shape else np.inf for v in (old, other[b].astype(float))]
            log.item(f"C vit, chip 0, part 0, tile {b}: input codes through a network of its own", old.size, int(not rms[0] <= TWICE * rms[1]), None,
                     f"root mean square difference {rms[0]:.2g} codes, two orders of summation {rms[1]:.2g}, up to twice that allowed")
    size = e["images"] // nseg
    log.item("C vit, chip 0, part 0: right predictions, up to one image in a hundred may change", size, int(abs(right - int(z["right"][0])) > size / 100), float(abs(right - int(z["right"][0]))))
    got = [vit_tile(G, b, 0, tp, 0, X[b]) for b in some]
    j = [tiles["vit"].index(b) for b in some]
    counted("vit", f"chip 0, part 0, {len(some)} tiles", np.array([x[0] for x in got]), z["counts"][0][j])
    log.item("C vit, chip 0, part 0: groups that fail on the stored inferences (no input of the images in them)", len(some) * 8, int((np.array([x[1] for x in got]) != z["stored"][0][j]).sum()))
    log.say(f"  {time.time() - log.t0:.0f} s")
    # D
    seen = {}
    G.net.run(G.net.x(np.arange(1)), G.net.plain(lambda n, x: seen.setdefault(n, G.net.cols(n, x)[1:])))
    S = {"resnet": Side(tiles["resnet"], [R9.stage[b] for b in tiles["resnet"]], [R9.bu[b][3] // M for b in tiles["resnet"]], [seen[R9.bu[b][0]][0] * seen[R9.bu[b][0]][1] for b in tiles["resnet"]],
                        checks["resnet"], (e["seed_base"], 11, 0), B, chips["resnet"], e["images"]),
         "vit": Side(tiles["vit"], [G.kind[1][b] for b in tiles["vit"]], [K] * len(tiles["vit"]), [TOKENS] * len(tiles["vit"]), checks["vit"], (e["seed_base"], 11, 1), B, chips["vit"], e["images"])}
    C, St = {}, {}                                                           # counts: chip x tile x policy x group x count, summed over the parts; stored: chip x part x tile x group
    for ti, t in enumerate(T["resnet"]):
        C["resnet", t] = np.array([sum(Z["resnet", c, ti, s]["counts"] for s in range(nseg)) for c in range(chips["resnet"])])
        St["resnet", t] = np.array([[Z["resnet", c, ti, s]["stored"] for s in range(nseg)] for c in range(chips["resnet"])])
    for ti, t in enumerate(T["vit"]):
        C["vit", t] = np.array([Z["vit", c, ti]["counts"].sum(axis=0) for c in range(chips["vit"])])
        St["vit", t] = np.array([Z["vit", c, ti]["stored"] for c in range(chips["vit"])])
    fit = 0
    for (net, t), x in C.items():
        k = S[net].k[None, :, None, None]
        there = np.arange(8)[None, None, None] < k
        n_ = nseg * np.maximum(S[net].pos * (e["images"] // nseg) - e["delay"] - e["n_verify"], 0)
        fit += int((x[..., 0] != np.where(there, n_[None, :, None, None], 0)).sum() + (x[..., 2] > x[..., 1]).sum() + (x[..., 3] > x[..., 2]).sum() + (x[..., 4] > x[..., 2]).sum() + (x[..., 5] > np.minimum(x[..., 3], x[..., 4])).sum()
                   + (x[:, :, 1] < x[:, :, 0]).sum() + (~there & (x.sum(axis=-1) > 0)).sum())
    log.item("D counted inferences; no more events of a later check than of an earlier one; every report of `quarter` is one of `band_quarter`", sum(x.size for x in C.values()), fit)
    earlier = [] if smoke else EARLIER
    for ti, t in enumerate(R9.e["t_images"]):                                # E12.9: its `quarter` has the three limits
        if t in earlier:
            x = np.array([sum(R9.counts("images", c, ti, s)[:, c129.WATCHED["images"].index("quarter")] for s in range(R9.P["segments"])) for c in range(chips["resnet"])])[:, tiles["resnet"]]
            C["resnet", t] = np.stack([np.zeros((*x.shape[:3], 6), int)] * 2, axis=2)
            for q, j in ((0, 0), (1, 1), (2, 2), (5, 3)):
                C["resnet", t][:, :, 1, :, q] = x[..., j]
    images, shares, need = {}, {}, {"images": [], "shares": []}
    for (net, t), x in C.items():
        s_ = S[net]
        for pi, p in enumerate(POLICIES):
            if (net, t) not in St and p == "quarter":
                continue
            n_ = x[:, :, pi, :, 0].sum(axis=(0, 2)).astype(float)
            ev = {q: x[:, :, pi, :, j].sum(axis=(0, 2)).astype(float) for q, j in QUANTITIES.items()}
            for part in ["network", *s_.parts]:
                on = np.ones(len(s_.tiles), bool) if part == "network" else s_.part == part
                for q, j in QUANTITIES.items():
                    v = s_.per_image(ev[q], n_, part)
                    images[net, p, t, part, q] = [(s_.k[on].sum() * s_.chips, n_[on].sum(), ev[q][on].sum(), (x[:, on, pi, :, j] > 0).sum()), v, v / (sum(s_.checks.values()) if part == "network" else s_.checks[part]) * 1000]
                    need["images"].append((net, p, t, part, q))
            with np.errstate(invalid="ignore", divide="ignore"):
                shares[net, p, t, FAILED] = s_.per_image(ev["failed"], n_) / s_.per_image(ev["reported"], n_)
            shares[net, p, t, HALF] = s_.half(x[:, :, pi, :, 1], n_)
            if (net, t) in St and p == "quarter":
                w = s_.W * s_.stands
                shares[net, p, t, STORED] = (w @ St[net, t].sum(axis=(0, 1, 3))) / (w @ s_.k) / s_.chips / nseg
            need["shares"] += [k for k in shares if k[:3] == (net, p, t)]
    may = {k for k in need["images"] + need["shares"] if k[0] == "resnet" and k[2] in EARLIER}
    key = lambda r: (r["network"], r["policy"], number(r["t_rel"]), r["part"], r["quantity"])  # noqa: E731
    rows = rows_of(log, run, "images", key, [k for k in need["images"] if smoke or k not in may or k[1] == "band_quarter"], may)
    compare(log, "D images.csv: groups, group inferences, events, groups concerned", [images[key(r)][0] for r in rows], [[float(r[c]) for c in ("groups", "group_inferences", "events", "groups_concerned")] for r in rows], 0.0)
    for j, name in ((1, "per_image"), (2, "per_group_and_1000")):
        compare(log, f"D images.csv: events {name.replace('_', ' ')}, with intervals", [ends(images[key(r)][j], level) for r in rows], [[number(r[name + x]) for x in ("", "_lo", "_hi")] for r in rows], EXACT, True)
    key = lambda r: (r["network"], r["policy"], number(r["t_rel"]), r["quantity"])  # noqa: E731
    rows = rows_of(log, run, "shares", key, [k for k in need["shares"] if k not in may], may)
    a, b = np.array([ends(shares[key(r)], level) for r in rows]), np.array([[number(r[c]) for c in ("share", "lo", "hi")] for r in rows])
    none = np.isnan(a)
    log.item("D shares.csv: the three shares, with intervals", a.size, int((~(np.abs(a - b)[~none] <= EXACT)).sum() + (np.isfinite(b[none]) & (b[none] != 0)).sum()), float(np.abs(a - b)[~none].max()), f"{int(none.sum())} without a report" if none.any() else "")
    # declared
    decl, est, pv = {}, {}, {}
    for net, s_ in S.items():
        ages = sorted(t for n_, t in C if n_ == net)
        for pi, p in enumerate(POLICIES):
            xs, ws = {}, {}
            for t in ages:
                src = pi if (net, t) in St else 1
                x = C[net, t][:, :, src]
                xs[t] = (x[..., 5] > 0).sum(axis=(0, 2)).astype(float)
                ws[t] = s_.stands * (s_.images * s_.pos / (x[0, :, 0, 0])) * 1000 / (s_.images * s_.chips) * 1000 / s_.all
            for name, on in [(t, [t]) for t in ages if (net, t) in St or p == "band_quarter"] + [("mean of the ages", ages)]:
                y, lo, hi, pv_ = gamma(np.concatenate([xs[t] for t in on]), np.concatenate([ws[t] for t in on]) / len(on), level, e["declared_bound"])
                decl[net, p, name] = [len(on), s_.k.sum() * s_.chips * len(on), sum(xs[t].sum() for t in on), y, lo, hi, *(v * s_.all / 1000 for v in (y, lo, hi))]
            y, lo, hi, pv_ = decl[net, p, "mean of the ages"][3:6] + [pv_]
            if p == "quarter":
                k = "P1" if net == "resnet" else "P2"
                est[k], pv[k] = [v - e["declared_bound"] for v in (y, lo, hi)], pv_
    may = {k for k in decl if k[0] == "resnet" and k[2] in EARLIER}
    key = lambda r: (r["network"], r["policy"], number(r["t_rel"]) if r["t_rel"][0].isdigit() else r["t_rel"])  # noqa: E731
    rows = rows_of(log, run, "declared", key, [k for k in decl if k not in may], may)
    cols = ("ages", "groups", "groups_declared", "per_1000_groups", "lo", "hi", "groups_per_1000_images", "groups_per_1000_images_lo", "groups_per_1000_images_hi")
    compare(log, "D declared.csv: ages, groups, groups declared, rates with intervals", [decl[key(r)] for r in rows], [[float(r[c]) for c in cols] for r in rows], EXACT, True)
    for k, net in (("P3", "resnet"), ("P4", "vit")):
        v = np.round(shares[net, "quarter", tp, FAILED] - e["failed_bound"], 12)
        x = v[1:][~np.isnan(v[1:])]
        est[k], pv[k] = ends(v, level), max(2 / max(x.size, 1), min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean()))) if x.size else 1.0
    holm, h = {}, 0.0
    for j, k in enumerate(sorted(pv, key=lambda k: pv[k])):
        h = max(h, min(1.0, pv[k] * (len(pv) - j)))
        holm[k] = h
    rows = table(run / "primary.csv")
    ids = ["P1", "P2", "P3", "P4"]
    log.item("D primary.csv: the four claims, in order", 4, int([r["id"] for r in rows] != ids))
    rows = [r for r in rows if r["id"] in ids]
    compare(log, "D primary.csv: estimates and intervals", [est[r["id"]] for r in rows], [[float(r[c]) for c in ("estimate", "lo", "hi")] for r in rows], EXACT, True)
    compare(log, "D primary.csv: p values, Holm", [[pv[r["id"]], holm[r["id"]]] for r in rows], [[float(r[c]) for c in ("p_at_most", "p_holm")] for r in rows], EXACT, True)
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
