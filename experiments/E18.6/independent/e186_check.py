#!/usr/bin/env python3
"""Independent check of an E18.6 run, written from experiments/E18.6/E18_6_protocol.md and the plan; the experiment code is not used. Devices, draws and converters
are those of the check of E18, averages those of the check of E17.12.

  A  plan against the protocol, hashed inputs, shape of the records
  B  every development array rebuilt: window statistics, errors of a verification; every limit, factor and tolerance of tolerances.csv
  C  arrays rebuilt (every fifth tile, chips in turn, every age): reports, verifications and times of every policy, for the healthy groups, every fault and
     every error that ends
  D  every table from the records, with intervals, p values and Holm

    python experiments/E18.6/independent/e186_check.py results/E18.6/<runstamp>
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
from e17_check import GMIN, adc, draws, read_state, site, ss  # noqa: E402
from e1711_check import Log, compare, hashes, table  # noqa: E402
from e1712_check import Sample, check_table, claims, ends  # noqa: E402

# ---- the protocol ----
RUNS = ["results/E17/20261224_2358", "results/E18/20261228_0318"]
FULL = {"chips": 8, "t": [1.0, 1e2, 1e4, 1e6], "n_boot": 1000}
ALWAYS = {"seed_base": 20261440, "n_verify": 8, "alpha_verify": 0.001, "alpha_equal": 0.01, "horizon": [100, 1000, 7000], "quantiles": [0.5, 0.9], "t_primary": 1e4, "level": 0.95}
POLICIES = {"constant": ["zero", "t0", "full", 2, False], "law": ["probe", "law", "full", 2, False], "quarter": ["probe", "law", "quarter", 2, False], "median_quarter": ["probe", "median", "quarter", 2, False],
            "band_quarter": ["probe", "law", "quarter", 3, False], "constant_equal": ["zero", "t0", "full", 2, True], "law_equal": ["probe", "law", "full", 2, True]}
SHARES = {"full": [0.005, 0.005, 0.001], "quarter": [0.00125, 0.00125, 0.00025]}
FAULTS = ["data_line_open"] + [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)] + ["checksum_line_open", "checksum_device_stuck"]
COSTLY, SHORT, BURSTS = ["adc_7_0", "adc_7_1", "adc_6_0", "adc_6_1"], ["flip_7", "flip_6"], [1, 5, 10, 20, 50, 100, 200]
ROWS, K, M, TEST, KINDS, PROBE = c18.ROWS, c18.K, c18.M, c18.TEST, c18.KINDS, c18.PROBE
SOME = 5


def top(x, share):
    """Smallest value that at most this share of x exceeds."""
    x = np.sort(np.asarray(x).ravel())
    return float(x[max(math.ceil(len(x) * (1 - share) - 1e-9) - 1, 0)])


class Rebuilt:
    """A tile of a chip after the renewal before an age, and in use."""

    def __init__(self, net, D, s, b, c, i):
        R = net.R
        A = self.A = c18.Tile(net, s, b, c)
        n, r, k = net.tiles[s][b]
        self.q, self.p = float(D[n]["q"][r // ROWS, k]), D[n]["p"][r:r + ROWS]
        (S1, S2, S3), self.z = A.states(i, R.e["corr"])
        self.t, self.gain = R.T[i], float(R.partial(s, c, f"gain_{i}")[net.names.index(n)])
        x, self.X = R.inputs(s, c, b, i, "store")[-TEST:], R.inputs(s, c, b, i, "use")
        W = net.V[n][A.at].astype(float) * (1 - GMIN)
        self.W, self.u = np.concatenate([W, W.reshape(ROWS, K, M).mean(axis=2)], axis=1), np.sign(self.p) / np.abs(self.p).sum()
        P, *_ = A.whole(self.p[None] @ S1, self.q)
        self.P = P[0]
        m, cd, ck, _ = A.whole(x @ S2, self.q)
        unit = (self.q / 16) ** 2
        self.ms = {"probe": ((m - (x @ self.u)[:, None] * self.P) ** 2).mean(axis=0) * unit, "zero": (m.astype(float) ** 2).mean(axis=0) * unit}
        e2 = (self.wrong(x, cd, ck, slice(None)) ** 2).mean(axis=0)
        self.e = np.sqrt((e2 + np.repeat([e2[:ROWS].mean(), e2[ROWS:].mean()], [ROWS, K])) / 2)
        self.r, self.cd, self.ck, _ = A.whole(self.X @ S3, self.q)

    def wrong(self, x, cd, ck, cols):
        """Outputs of these columns with the factor of the matrix, minus the products with the stored weights."""
        return self.gain * self.q * np.concatenate([cd, ck / 4], axis=1) - x @ self.W[:, cols]

    def faulty(self, f, at):
        """Residual of the group with the fault f and the errors of its 17 columns."""
        g, j, A = at["g"], at["j1"], self.A
        cols = np.r_[g * M:(g + 1) * M, ROWS + g]
        cd, ck = self.cd[:, cols[:M]].copy(), self.ck[:, [g]].copy()
        if f[:4] in ("adc_", "flip"):
            v = cd[:, j].astype(int) % 256
            bit = 1 << int(f.split("_")[1])
            v = v ^ bit if f[0] == "f" else (v | bit if f[-1] == "1" else v & ~bit)
            cd[:, j] = np.where(v > 127, v - 256, v)
        else:
            k = cols[M] if f.startswith("checksum") else cols[j]
            G = [read_state(A.d[s][:, k], A.d[2 + s][:, k], self.t, self.z[s][:, k]) for s in (0, 1)]
            if f.endswith("open"):
                G[at["pol"]] = np.zeros(ROWS)
            else:
                i = at["i1"]
                G[0] = G[0].copy()
                G[0][i] = 1.0 if A.tp[i, k] - GMIN < 1 - A.tp[i, k] else GMIN
            y = self.X @ (G[0] - G[1])
            if k >= ROWS:
                ck = adc(y[:, None], self.q / 4, 10)
            else:
                cd[:, j] = adc(y[:, None], self.q, 8)[:, 0]
        return 4 * ck[:, 0] - cd.sum(axis=1), self.wrong(self.X, cd, ck, cols)


def follow(r, a, E, e, P, width, lim, factor, tol, n):
    """Per policy: inference of every report, whether its verification fails, and how long it takes, in the order in which the verifications end.
    r: residuals in sixteenths, a: input over that of the probe, E: errors of the 17 columns, width: of t0 per centre, times the growth per rule."""
    sums, out = np.concatenate([np.zeros((1, 17)), np.cumsum(E.astype(float) ** 2, axis=0)]), []
    single = (np.abs(E) > tol * e).any(axis=1)
    for centre, rule, share, k, equal in POLICIES.values():
        z = (r - (a * P if centre == "probe" else 0)) / (width[centre] * width[rule])
        f = factor[centre] if equal else 1.0
        w = z.reshape(-1, 100)
        hit = (np.abs(np.cumsum(w, axis=1)) > 100 * f * lim[centre, share][0]) | (np.cumsum(w * w, axis=1) > 100 * f * f * lim[centre, share][1])
        at = [100 * i + int(np.argmax(h)) for i, h in enumerate(hit) if h.any()]
        begin = np.minimum(np.array(at, int) + 1, len(E) - n)
        bad = [(np.sqrt((sums[b + n] - sums[b]) / n) > tol * e).any() for b in begin]
        rep = [(x + n, x, y, n) for x, y in zip(at, bad)]
        if k == 3:
            rep += [(int(x), int(x), bool(single[x]), 0) for x in np.nonzero(np.abs(z) > lim[centre, share][2])[0]]
        rep.sort(key=lambda v: v[0])                                         # stable: those of the window sums first
        out.append(rep)
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run, log = Path(sys.argv[1]).resolve(), Log()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    e, smoke = P["e18_6"], P["smoke"]
    R = c18.Run(REPO / RUNS[1])
    net = c18.Net(R)
    D = {n: {"q": R.design()[n + ".step"], "p": R.design()[n + ".probe"] / 127.0} for n in net.names}
    want = ALWAYS | ({} if smoke else FULL)
    log.item("A plan: numbers, policies, shares, faults, errors, runs, plan of E18", len(want) + 8, sum(e[k] != v for k, v in want.items()) + (P["policies"] != POLICIES) + (P["shares"] != SHARES) + (P["faults"] != FAULTS) + (P["costly"] != COSTLY)
             + (P["burst_faults"] != SHORT) + (P["bursts"] != BURSTS) + (P["runs"] != RUNS) + (P["e18"] != R.e))
    hashes(log, cfg, smoke)
    T, chips, names, n_dev = e["t"], e["chips"], list(POLICIES), len(net.tiles[0])
    Z = {int(p.stem[5:]): dict(np.load(p)) for p in (run / "records").glob("tile_*.npz")}
    tiles = sorted(Z)
    lead = (len(T), chips)
    shape = {"reports": (*lead, 7, K), "failed": (*lead, 7, K), "burst": (*lead, 2, 7, 8, 7), "first": (*lead, 11, 7), "caught": (*lead, 11, 7), "verified": (*lead, 11, 7)}
    log.item("A records: tiles, shapes", len(Z) * 6, sum(z[k].shape != v for z in Z.values() for k, v in shape.items()) + (0 if smoke else len(set(tiles) ^ set(range(len(net.tiles[1]))))))
    # B
    kind = [[n.split(".")[-1] for n, *_ in net.tiles[s]] for s in (0, 1)]
    cal, many, off = {(k, c): [] for k in KINDS for c in ("probe", "zero")}, {k: [] for k in KINDS}, [0, 0.0]
    n = e["n_verify"]
    for b in range(n_dev):
        rec, k = np.load(run / "records" / f"dev_{b}.npz"), kind[0][b]
        for c in range(R.e["dev_chips"]):
            A = Rebuilt(net, D, 0, b, c, 0)
            for centre in ("probe", "zero"):
                z = (A.r - (A.X @ A.u)[:, None] * (A.P if centre == "probe" else 0)) * (A.q / 16) / c18.own(A.ms[centre])
                v = np.concatenate([c18.three(z), np.abs(z).reshape(-1, 100, K).max(axis=1)[..., None]], axis=-1)
                cal[k, centre].append(v)
                off = [off[0] + v.size, max(off[1], float(np.abs(v / rec[f"cal_{centre}"][c] - 1).max()))]
            E = (A.wrong(A.X, A.cd, A.ck, slice(None)) / A.e) ** 2
            E = np.sqrt(E.reshape(-1, n, ROWS + K).mean(axis=1))
            v = np.maximum(E[:, :ROWS].reshape(len(E), K, M).max(axis=2), E[:, ROWS:])
            many[k].append(v)
            off = [off[0] + v.size, max(off[1], float(np.abs(v.ravel() / rec["many"].reshape(R.e["dev_chips"], -1)[c] - 1).max()))]
    log.item("B development arrays rebuilt: window statistics, errors of a verification", off[0], int(off[1] > 1e-5), None, f"largest relative difference {off[1]:.0e}")
    ages18 = [R.T.index(t) for t in T]
    lim = {k: {(c, s): [top(np.concatenate(cal[k, c])[..., q], a) for q, a in enumerate(v)] for c in ("probe", "zero") for s, v in SHARES.items()} for k in KINDS}
    tol, factor = {k: top(np.concatenate(many[k]), e["alpha_verify"]) for k in KINDS}, {}
    old = {b: R.record(1, b) for b in range(len(net.tiles[1]))}
    for k in KINDS:
        for c, ci in (("probe", PROBE), ("zero", 1 - PROBE)):
            for t, i in zip(T, ages18):
                level = []
                for b in [b for b in old if kind[1][b] == k]:
                    h, w = old[b]["healthy"][ci, i].astype(float), old[b]["rho"][PROBE, i][:, None, None] if c == "probe" else 1.0
                    level.append(np.maximum(h[..., 0] / w / lim[k][c, "full"][0], np.sqrt(h[..., 1] / w ** 2 / lim[k][c, "full"][1])).ravel())
                factor[k, c, t] = top(np.concatenate(level), e["alpha_equal"])
    X = table(run / "tolerances.csv")
    log.item("B tolerances.csv: kinds of matrix", 4, int([x["kind"] for x in X] != list(KINDS)))
    mine = [[tol[k]] + [lim[k][c, s][q] for c in ("probe", "zero") for s in SHARES for q in range(3)] + [factor[k, c, t] for c in ("probe", "zero") for t in T] for k in KINDS]
    compare(log, "B tolerances.csv: every limit, factor and tolerance", mine, [[float(x["verification"])] + [float(x[f"{c}_{s}_{q}"]) for c in ("probe", "zero") for s in SHARES for q in ("running_sum", "squares", "one")] + [float(x[f"factor_{c}_{t:g}"]) for c in ("probe", "zero") for t in T] for x in X], 1e-5)
    # C
    diff, last = {k: [0, 0, 0] for k in shape}, e["horizon"][-1]
    for m, b in enumerate(tiles if smoke else tiles[::SOME]):
        c, k, z = m % chips, kind[1][b], Z[b]
        at = site(R.seed, b, c, ROWS, K)
        onset, r = int(ss(e["seed_base"], 4, b, c).integers(0, 1000)), ss(e["seed_base"], 5, b, c)
        starts = [r.integers(0, 1000 - x + 1, 8) + 1000 * np.arange(8) for x in BURSTS]
        first = Rebuilt(net, D, 1, b, c, 0)
        for ti, (t, i) in enumerate(zip(T, ages18)):
            A = first if i == 0 else Rebuilt(net, D, 1, b, c, i)
            a, E0 = A.X @ A.u, A.wrong(A.X, A.cd, A.ck, slice(None))
            grow = {"t0": 1.0, "law": float(old[b]["rho"][PROBE, i, c]), "median": float(np.median(np.sqrt(A.ms["probe"] / first.ms["probe"])))}
            fac = {x: factor[k, x, t] for x in ("probe", "zero")}
            own = {x: c18.own(first.ms[x]) * 16 / A.q for x in ("probe", "zero")}

            def see(g, res, E):
                cols = np.r_[g * M:(g + 1) * M, ROWS + g]
                return follow(res, a, E, A.e[cols], A.P[g], {x: v[g] for x, v in own.items()} | grow, lim[k], fac, tol[k], n)                    # noqa: B023
            got = {x: np.zeros_like(z[x][ti, c]) for x in shape}
            healthy = lambda g: (A.r[:, g].astype(float), E0[:, np.r_[g * M:(g + 1) * M, ROWS + g]])  # noqa: E731,B023
            for g in range(K):
                for p, rep in enumerate(see(g, *healthy(g))):
                    got["reports"][p, g], got["failed"][p, g] = len(rep), sum(y for *_, y, _ in rep)
            r0, e0 = healthy(at["g"])
            for f in FAULTS + SHORT:
                r1, e1 = A.faulty(f, at)
                for li, length in enumerate(BURSTS if f in SHORT else [None]):
                    on = np.arange(len(r1)) >= onset
                    if length:
                        on = np.zeros(len(r1), bool)
                        for x in starts[li]:
                            on[x:x + length] = True
                    for p, rep in enumerate(see(at["g"], np.where(on, r1, r0), np.where(on[:, None], e1, e0))):
                        if length:
                            got["burst"][SHORT.index(f), li, :, p] = [any(y and x <= s < x + length for _, s, y, _ in rep) for x in starts[li]]
                            continue
                        rep = [(end - onset, s - onset, y) for end, s, y, _ in rep if s >= onset]
                        bad = [v[0] for v in rep if v[2]]
                        q = FAULTS.index(f), p
                        got["first"][q] = min((v[1] for v in rep), default=-1)
                        got["caught"][q] = bad[0] if bad else -1
                        got["verified"][q] = 1 + [v[2] for v in rep].index(True) if bad and bad[0] <= last else sum(v[0] <= last for v in rep)
            for x, v in got.items():
                w = z[x][ti, c]
                diff[x] = [diff[x][0] + v.size, diff[x][1] + int((v != w).sum()), diff[x][2] + 1]
    for x, (size, bad, arrays) in diff.items():
        log.item(f"C arrays rebuilt, {x}", size, bad if bad > 1e-3 * size else 0, None, f"{arrays} arrays and ages, {bad} differ, up to one in a thousand allowed (a sum at an edge)")
    # D
    counts = {k: sum(math.ceil(v.shape[0] / ROWS) * v.shape[1] / M * 65 for m, v in net.V.items() if m in net.count and m.endswith("." + k)) for k in KINDS}
    layers = [x[0] for x in net.tiles[1]]
    S = Sample([kind[0], kind[1]], [net.count[m] / layers.count(m) for m in layers], counts, e["seed_base"], e["n_boot"])
    if len(tiles) < len(layers):
        S.stage[1], S.tw = S.stage[1][tiles], S.tw[tiles]
        S.W[1] = draws(list(S.stage[1]), e["n_boot"], e["seed_base"], 11, 1)
        here = [k for k in S.parts if k in set(S.stage[1])]
        S.checks = np.array([S.checks[S.parts.index(k)] for k in here])
        S.checks, S.parts = S.checks / S.checks.sum(), here
    three = lambda v: np.repeat(np.asarray(v)[None], 3, axis=0)  # noqa: E731
    w = S.W[1] * S.tw
    found, cost, bursts, times = {}, {}, {}, {}
    sets = {f: [f] for f in FAULTS} | {"costly": COSTLY, "nine": FAULTS[:9]}
    for ti, t in enumerate(T):
        for p, name in enumerate(names):
            cost[name, t] = [S.rates(three(np.broadcast_to([Z[b][x][ti, :, p].mean() / 8 for b in tiles], S.W[1].shape)))["network"] for x in ("reports", "failed")]
            for s, fs in sets.items():
                v = np.array([Z[b]["caught"][ti][:, [FAULTS.index(f) for f in fs], p] for b in tiles])
                for h in e["horizon"]:
                    found[name, t, s, h] = S.tiles(three(np.broadcast_to(((v >= 0) & (v <= h)).mean(axis=(1, 2)), S.W[1].shape)))
                if len(fs) == 1:
                    v, u = v[..., 0], np.array([Z[b]["verified"][ti][:, FAULTS.index(fs[0]), p] for b in tiles])
                    long, row = np.where(v < 0, 10 ** 6, v), []
                    o = np.argsort(long.ravel(), kind="stable")
                    mass = np.cumsum(np.repeat(w, chips, axis=1)[:, o], axis=1)
                    for q in e["quantiles"]:
                        x = np.array([long.ravel()[o][min(int(np.searchsorted(c, q * c[-1] * (1 - 1e-12))), len(o) - 1)] for c in mass])
                        lo, hi = [np.sort(x[1:])[int(round(a * (len(x) - 2)))] for a in ((1 - e["level"]) / 2, (1 + e["level"]) / 2)]
                        row += [int(y) if y <= last else -1 for y in (x[0], lo, hi)]
                    ok = (v >= 0) & (v <= last)
                    times[name, t, fs[0]] = row, float((S.tw[:, None] * u * ok).sum() / max((S.tw[:, None] * ok).sum(), 1e-12))
            for bi, f in enumerate(SHORT):
                for li, length in enumerate(BURSTS):
                    bursts[name, t, f, length] = S.tiles(three(np.broadcast_to([Z[b]["burst"][ti, :, bi, li, :, p].mean() for b in tiles], S.W[1].shape)))
    level = e["level"]
    check_table(log, run, "found", lambda x: (x["policy"], float(x["t_rel"]), x["fault"], int(x["within"])), found, ("caught", "lo", "hi"), level=level)
    check_table(log, run, "cost", lambda x: (x["policy"], float(x["t_rel"])), {k: v[0] for k, v in cost.items()}, ("verifications", "lo", "hi"), level=level)
    X = table(run / "cost.csv")
    compare(log, "D cost.csv: verifications that fail without a fault", [ends(cost[x["policy"], float(x["t_rel"])][1], level)[1] for x in X], [[float(x[f"failed{s}"]) for s in ("", "_lo", "_hi")] for x in X])
    check_table(log, run, "bursts", lambda x: (x["policy"], float(x["t_rel"]), x["error"], int(x["inferences"])), bursts, ("caught", "lo", "hi"), level=level)
    X = table(run / "times.csv")
    key = lambda x: (x["policy"], float(x["t_rel"]), x["fault"])  # noqa: E731
    log.item("D times.csv: every row once", len(times), len({key(x) for x in X} ^ set(times)) + abs(len(X) - len(times)))
    log.item("D times.csv: quantiles with their intervals", 6 * len(X), sum(int(float(x[f"q{q:g}{s}"])) != times[key(x)][0][3 * i + j] for x in X for i, q in enumerate(e["quantiles"]) for j, s in enumerate(("", "_lo", "_hi"))))
    compare(log, "D times.csv: verifications up to the catch", [times[key(x)][1] for x in X], [float(x["verifications_up_to_the_catch"]) for x in X])
    t = e["t_primary"]
    est = [found["law_equal", t, s, 1000] - found["constant_equal", t, s, 1000] for s in ("costly", "nine")]
    est += [np.max([cost["quarter", x][0] for x in T], axis=0) - 0.1, found["quarter", t, "costly", 1000] - found["law", t, "costly", 1000]]
    claims(log, run / "primary.csv", {f"P{i + 1}": v for i, v in enumerate(est)}, level)
    return log.end(run)


if __name__ == "__main__":
    sys.exit(main())
