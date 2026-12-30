#!/usr/bin/env python3
"""Independent check of an E18.5 run, written from experiments/E18.5/E18_5_protocol.md and the plan; the experiment code is not used. Network, chips, devices and
sites are those of the checks of E18 and E18.1.

  A  hashed inputs, plan against the protocol, classes without a fault against E18 and E18.1, which case took the second look
  B  a sample of cases through a network of its own, in two orders of summation: size of the recorded change of the lead over the change here (1 if the fault
     is the same), and the same with the fault in the next row
  C  windows of every group with every fault, and the row reads, of some arrays; row reads of some development arrays
  D  every table with its intervals from the records

    python experiments/E18.5/independent/e185_check.py --run results/E18.5/<runstamp>
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments" / "E18.1" / "independent"))
sys.path.insert(0, str(REPO / "experiments" / "E18" / "independent"))
import e18_check as c18  # noqa: E402  (first: it sets the number of threads)
from e18_check import GMIN, K, KINDS, M, ROWS, adc, draws, own, read_state, same_version, site, ss, table, three  # noqa: E402
import e181_check as c181  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import binom  # noqa: E402

FAULTS = ["word_line_open", "dac_7_0", "dac_7_1", "dac_6_0", "dac_6_1"]
ALL, NF = FAULTS + ["dac_0_1"], len(FAULTS)
RULES = {"law": (0, "law"), "median": (0, "median"), "constant": (1, "constant")}                     # centre in the sums of the run, width
SHARES, AGES = {"full": 0.005, "quarter": 0.00125}, [1.0, 1e2, 1e4, 1e6]
CASES, BATCHES = 4, 3                                                                               # part B, per chip: cases with the largest change in the second look, batches of images
bad = []


def line(what, n, off, note=""):
    print(f"{what:<104s} {n:>9d} values, {off} differ {note}{' ok' if not off else ' FAIL'}", flush=True)
    if off:
        bad.append(what)


def close(what, a, b, tol=1e-6):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    line(what, a.size, int((~(np.abs(a - b) <= tol * np.maximum(np.abs(a), 1.0))).sum()) + abs(a.size - b.size))


def wrong_code(k, f):
    """Code that the driver applies in place of k."""
    k = np.asarray(k)
    if f == "word_line_open":
        return 0 * k
    b, v = int(f[4]), int(f[6])
    n = np.where(k < 0, k + 256, k).astype(int)
    has = (n // 2 ** b) % 2
    n = n + (v - has) * 2 ** b
    n = np.where(n >= 128, n - 256, n)
    return np.where(n == -128, -127, n)


class Chip(c181.Chip):
    """The chip of the check of E18.1 with a fault in a row of a tile: matrix, first row and column of the tile, row, name."""

    def layer(self, n, u, o, fault):
        k, y, q = self.net.codes(n, u.reshape(-1, u.shape[-1])), 0.0, self.D[n]
        if self.sorted[o] is None:
            self.sorted[o] = {m: [self.order(o, g[0][r:r + ROWS]) for r in range(0, len(g[0]), ROWS)] for m, g in self.G.items()}
        for i, r in enumerate(range(0, k.shape[1], ROWS)):
            x = adc(self.order(o, k[:, r:r + ROWS], 1) @ self.sorted[o][n][i], q[i], 8)
            if fault and fault[:2] == (n, r):
                _, _, c, row, f = fault
                v = k[:, r:r + ROWS].copy()
                v[:, row] = wrong_code(v[:, row], f)
                x[:, c:c + ROWS] = adc(self.order(o, v, 1) @ self.sorted[o][n][i], q[i], 8)[:, c:c + ROWS]
            y = y + x * q[i]
        return (y * self.f[n]).reshape(*u.shape[:-1], -1) + self.net.w[n + ".bias"]


def looks(path, look, c, n):
    z = [np.load(path / "partial" / f"{look}_{c}_{i}.npz") for i in range(n)]
    return z[0]["cases"], {k: np.concatenate([x[k] for x in z], axis=-1) for k in ("ref", "pred", "ref_lead", "pred_lead", "label")}, sum(int(x["whole"][1]) for x in z), all(np.array_equal(x["cases"], z[0]["cases"]) for x in z)


def gain_value(D, T):
    """Largest deviation of the gain of a row from the median row over its standard error."""
    w = (T * T).sum(axis=1)
    g = (D * T).sum(axis=1) / w
    s = np.sqrt((((D - g[:, None] * T) * T) ** 2).sum(axis=1)) / w
    return (np.abs(g - np.median(g)) / np.maximum(s, 1e-3)).max()


def reads(G, V, q, p, row, f):
    """The two values of the row reads of an array with the read matrix G (rows x data columns)."""
    T, out = V * (1 - GMIN), []

    def y(k):
        k = k.copy()
        if f:
            k[:, row] = wrong_code(k[:, row], f)
        return adc(k / 127 @ G, q, 8) * q
    h = np.abs(p @ T).sum() / np.abs(y(np.rint(127 * p)[None])).sum()
    for s in (1, -1):
        out.append(gain_value(s * h * y(s * 127 * np.eye(ROWS)) - T, T))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    t0, run = time.time(), Path(ap.parse_args().run)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e18_5"]
    h = cfg["input_sha256"]
    line("A hashed inputs of config.json equal the files or a version of them in the history", len(h), sum(not same_version(REPO, k, v) for k, v in h.items()))
    want = {"chips": 6, "floor_every": 8, "t": 1e4, "t_all": AGES, "n_first": 250, "n_further": 2000, "second_look": 0.008, "lead": -0.03, "harm": 0.01, "harm_other": [0.005, 0.02], "harm_sure": 0.005, "dev_draws": 48, "alpha": 0.01, "n_boot": 1000}
    line("A plan against the protocol", len(want) + 2, 0 if P["smoke"] else sum(e[k] != v for k, v in want.items()) + (P["faults"] != FAULTS) + (P["shares"] != SHARES))
    R18 = c18.Run(REPO / P["runs"][1])
    net, sb, nc = c18.Net(R18), e["seed_base"], e["chips"]
    tiles, ids = net.tiles[1], sorted(int(p.stem.split("_")[1]) for p in (run / "records").glob("tile_*.npz"))
    kind = np.array([t[0].split(".")[-1] for t in tiles])
    n1, n2 = math.ceil(e["n_first"] / e["batch"]), math.ceil(e["n_further"] / e["batch"])
    # losses
    c1, seen, lead1 = np.zeros((len(tiles), nc, 6, e["n_first"]), int), np.zeros((len(tiles), nc, 6), bool), np.zeros((len(tiles), nc, 6))
    c2, ran, off, whole, n = np.zeros((len(tiles), nc, 6, e["n_further"]), int), np.zeros((len(tiles), nc, 6), bool), 0, 0, 0
    L1 = {}
    for c in range(nc):
        cases, z, w, same = L1[c] = looks(run, "use", c, n1)
        off, whole, n = off + (not same), whole + w, n + n1
        mine = [(b, f) for b in ids for f in range(6 if b % e["floor_every"] == 0 else 5)]
        off += [tuple(x) for x in cases] != mine
        ok = z["ref"] == z["label"]
        for (b, f), p, a in zip(cases, z["pred"], z["pred_lead"].astype(float)):
            c1[b, c, f], seen[b, c, f], lead1[b, c, f] = ok.astype(int) - (p == z["label"]), True, (a - z["ref_lead"].astype(float)).mean()
        off += int((z["ref"] != R18.partial(1, c, "pred_2")[:e["n_first"]]).sum())
        take = seen[:, c] & ((c1[:, c].sum(axis=-1) >= e["second_look"] * e["n_first"] - 1e-9) | (lead1[:, c] < e["lead"]) | (np.arange(6) == 5))
        cases, z, w, same = looks(run, "further", c, n2)
        whole, n = whole + w, n + n2
        off += (not same) + ({tuple(x) for x in cases} != set(zip(*np.nonzero(take)))) + int((z["ref"] != np.concatenate([np.load(REPO / P["runs"][2] / "partial" / f"further_{c}_{i}.npz")["ref"] for i in range(n2)])).sum())
        ok = z["ref"] == z["label"]
        for (b, f), p in zip(cases, z["pred"]):
            c2[b, c, f], ran[b, c, f] = ok.astype(int) - (p == z["label"]), True
    line("A cases of both looks, classes without a fault, whole passes", int(seen.sum() + ran.sum()) + nc * (e["n_first"] + e["n_further"]) + n, off + n - whole)
    # B
    d = R18.design()                                                                                  # steps and probes, which the check of E18 computes anew
    D = {k: {"q": d[f"{k}.step"].astype(float), "p": d[f"{k}.probe"] / 127} for k in net.names if f"{k}.step" in d}
    R = types.SimpleNamespace(e18=R18, net=net, age=2, e={"t": e["t"]})
    order, a0, cls, x, y = ss(R18.seed, 0).permutation(len(net.y)), sum(len(v) for v in net.images) + len(net.cal), [0, 0, 0], [], []
    edge = [0, 0.0, 0]
    for c in sorted({0, nc // 2, nc - 1}):
        cases, z, *_ = looks(run, "further", c, n2)
        chip, rec = Chip(R, {k: v["q"] for k, v in D.items()}, c), z["pred_lead"].astype(float) - z["ref_lead"]
        size = np.sqrt((rec ** 2).mean(axis=1)) * (cases[:, 1] < 5)
        sums = np.zeros((5, CASES))
        for bt in range(min(BATCHES, n2)):
            part = slice(bt * e["batch"], (bt + 1) * e["batch"])
            idx = order[a0:a0 + e["n_further"]][part]
            y_, keep = net.y[idx], [[], []]
            base = [chip.run(chip.start(idx, o), o, keep=keep[o]) for o in (0, 1)]
            L, two = c181.lead(base[0], y_) - z["ref_lead"][part], np.sort(base[0], axis=1)
            edge = [*edge[:2], edge[2] + int(((base[0].argmax(axis=1) != z["ref"][part]) & (two[:, -1] - two[:, -2] > 4 * np.sqrt((L ** 2).mean()))).sum())]
            cls = [cls[0] + int((base[0].argmax(axis=1) != z["ref"][part]).sum()), cls[1] + len(idx), cls[2] + int((base[0].argmax(axis=1) != base[1].argmax(axis=1)).sum())]
            for i, k in enumerate(np.argsort(-size)[:CASES]):
                b, f = map(int, cases[k])
                m, r, k0 = tiles[b]
                row, first = site(R18.seed, b, c, ROWS, K)["i1"], int(m.split(".")[1])
                d = [c181.lead(chip.run(keep[o][first], o, (m, r, k0, w, ALL[f])), y_) - c181.lead(base[o], y_) for o, w in ((0, row), (1, row), (0, (row + 1) % ROWS))]
                sums[:, i] += (rec[k, part] * d[0]).sum(), (d[0] * d[1]).sum(), (rec[k, part] * d[2]).sum(), ((rec[k, part] - d[0]) ** 2).sum(), ((rec[k, part] - d[2]) ** 2).sum()
        x.append(sums[0].sum() / sums[1].sum())
        y.append(sums[2].sum() / sums[1].sum())
        edge[0], edge[1] = edge[0] + int(sums[3].sum() > 0.5 * sums[4].sum()), max(edge[1], sums[3].sum() / sums[4].sum())
        print(f"B   chip {c}: change of the lead {np.sort(size)[::-1][:CASES].round(2)}, recorded over here {x[-1]:.3f}; with the fault in the next row {y[-1]:.3f}")
    # a wrong row in the same matrix also lowers the leads, so the recorded changes are compared image by image: they lie closer to those of the row of the protocol
    far = (np.abs(np.array(x) - 1) > 0.15).sum() + edge[0]
    line("B recorded change of the lead has the size of the fault of the protocol, and the next row does not give it", 2 * len(x), 0 if P["smoke"] else int(far),
         "[not judged in a pipeline check]" if P["smoke"] else f"[squared distance to the row of the protocol over that to the next row at most {edge[1]:.2f}]")
    line("B classes without a fault (another class only where two scores are closer than the scatter of rounding)", cls[1], edge[2], f"[{cls[0]} differ, {cls[2]} between two orders of summation here, {edge[2]} of them not at an edge]")
    # C
    n = off = m = moff = 0
    for i, b in enumerate(ids[:: max(len(ids) // 5, 1)]):
        c = i % nc
        z, T = np.load(run / "records" / f"tile_{b}.npz"), c18.Tile(net, 1, b, c)
        q, p, row = float(D[T.n]["q"][tiles[b][1] // ROWS, tiles[b][2]]), D[T.n]["p"][tiles[b][1]:tiles[b][1] + ROWS], site(R18.seed, b, c, ROWS, K)["i1"]
        off += row != z["row"][c]
        x = R18.record(1, b)["ms"]
        w = [own(x[o, 0, c]) * 16 / q for o in (0, 1)]
        for ti in range(len(AGES)):
            (S1, _, S3), _ = T.states(ti, R18.e["corr"])
            Pr = T.whole(p[None] @ S1, q)[0]
            X = np.rint(127 * R18.inputs(1, c, b, ti, "use"))
            for fi, f in enumerate([None] + FAULTS):
                Z = X.copy()
                if f:
                    Z[:, row] = wrong_code(X[:, row], f)
                r = T.whole(Z / 127 @ S3, q)[0]
                a = (X if f == "word_line_open" else Z) / 127 @ np.sign(p) / np.abs(p).sum()
                for o, v in enumerate((r - a[:, None] * Pr, r)):
                    mine, rec = three(v / w[o]), z["sums"][o, ti, c, fi]
                    n, off = n + rec.size, off + int((np.abs(mine - rec) > 2e-5 * np.maximum(np.abs(mine), 1)).sum())
            g, t = ss(sb, 1, b, c, ti), max(AGES[ti] / 2, 1.0)
            u = g.standard_normal((2, ROWS, ROWS))
            G = read_state(T.d[0][:, :ROWS], T.d[2][:, :ROWS], t, u[0]) - read_state(T.d[1][:, :ROWS], T.d[3][:, :ROWS], t, u[1])
            for fi, f in enumerate([None] + ALL):
                mine, rec = np.array(reads(G, T.V[:, :ROWS], q, p, row, f)), z["rows"][ti, c, fi]
                m, moff = m + 2, moff + int((np.abs(mine - rec) > 1e-6 * np.abs(mine)).sum())
    line("C windows of every group without and with every fault", n, off)
    for i in (0, len(net.tiles[0]) // 2, len(net.tiles[0]) - 1):
        name, r, k = net.tiles[0][i]
        v, z = net.V[name][r:r + ROWS, k:k + ROWS], np.load(run / "records" / f"dev_{i}.npz")["rows"]
        A = np.concatenate([v, np.clip(v.reshape(ROWS, K, M).sum(axis=2) / M, -1, 1)], axis=1)
        tp, tn = GMIN + (1 - GMIN) * np.maximum(A, 0), GMIN + (1 - GMIN) * np.maximum(-A, 0)
        for d in range(min(4, len(z))):
            x = np.random.default_rng(np.random.SeedSequence([sb, 2, i, d]).spawn(3)[0]).standard_normal((4,) + A.shape)
            gp, gn, nup, nun = np.maximum(tp + c18.s_prog(tp) * x[0], 0), np.maximum(tn + c18.s_prog(tn) * x[1], 0), c18.drift_exponent(tp, x[2]), c18.drift_exponent(tn, x[3])
            rng = ss(sb, 3, i, d)
            for ti, t in enumerate(AGES):
                u = rng.standard_normal((2,) + A.shape)
                G = (read_state(gp, nup, max(t / 2, 1.0), u[0]) - read_state(gn, nun, max(t / 2, 1.0), u[1]))[:, :ROWS]
                mine = np.array(reads(G, v, float(D[name]["q"][r // ROWS, k]), D[name]["p"][r:r + ROWS], 0, None))
                m, moff = m + 2, moff + int((np.abs(mine - z[d, ti]) > 1e-6 * np.abs(mine)).sum())
    line("C row reads", m, moff)
    # D
    B, on = e["n_boot"], np.array(ids)
    kd, ku = np.array([t[0].split(".")[-1] for t in net.tiles[0]]), kind[on]
    Wd, Wu = draws(list(kd), B, sb, 11, 0), draws(list(ku), B, sb, 11, 1)
    layer = [t[0] for t in tiles]
    full = np.array([net.count[layer[b]] / layer.count(layer[b]) for b in on])
    fin = lambda v: v[np.isfinite(v)]  # noqa: E731   replicates without a tile of the set are left out
    ends = lambda v: [v[0], *np.quantile(fin(v)[1:], [0.025, 0.975])]  # noqa: E731
    avg = lambda h: (Wu * h) @ full / (Wu @ full)  # noqa: E731
    rng, V = ss(sb, 12), {}
    m1 = np.vstack([np.ones(e["n_first"]), rng.multinomial(e["n_first"], np.full(e["n_first"], 1 / e["n_first"]), B)])
    c1, c2, seen, ran, lead1 = c1[on], c2[on], seen[on], ran[on], lead1[on]
    net_, gross = c2.sum(axis=-1), np.abs(c2).sum(axis=-1)
    chosen = (c1.sum(axis=-1) >= e["second_look"] * e["n_first"] - 1e-9) | (lead1 < e["lead"])
    fl = (np.arange(6) == 5) & ran
    up, dn = [np.array([(s * c2[:, c][fl[:, c]] > 0).sum() for c in range(nc)]) for s in (1, -1)]
    p_up = up / np.maximum(up + dn, 1)
    lim_ = round(e["harm"] * e["n_further"])
    chance = np.array([[[binom.sf((gross[b, c, f] + lim_) // 2, gross[b, c, f], p_up[c]) if ran[b, c, f] else 0.0 for f in range(6)] for c in range(nc)] for b in range(len(on))])
    se = np.sqrt(np.maximum(gross - net_ ** 2 / e["n_further"], 0)) / e["n_further"]
    harm = {x: ran & chosen & (net_ > x * e["n_further"] + 1e-9) for x in (e["harm"], *e["harm_other"])}
    sure = ran & chosen & (net_ / e["n_further"] - 1.96 * se > e["harm_sure"])
    loss1 = c1 @ m1.T / e["n_first"] * 100
    block = np.array([t[0].split(".")[1] for t in tiles])[on]
    mine, rec = [], []
    for name in ("faults", "kinds"):
        for r in table(run / f"{name}.csv"):
            key = r.get("fault") or r["kind"]
            s = np.zeros(seen.shape, bool)
            if name == "faults":
                s[..., ALL.index(key)] = True
            else:
                s[ku == key if key in KINDS else block == key[6:]] = True
                s[..., 5] = False
            s &= seen
            w = Wu[:, :, None, None] * s
            with np.errstate(invalid="ignore"):
                V[key] = np.einsum("rbcf,bcfr->r", w.astype(float), loss1) / w.sum(axis=(1, 2, 3))
            q = s & ran
            mine.append([s.sum(), q.sum(), *ends(V[key]), lead1[s].mean(), gross[q].mean() if q.any() else -1, *[(x & s).sum() for x in harm.values()], chance[q & chosen].sum(), (sure & s).sum(), 100 * net_[q].max() / e["n_further"] if q.any() else -1])
            rec.append([float(v) if v != "" else -1 for v in list(r.values())[1:]])
    close("D faults.csv, kinds.csv", mine, rec)
    line("D rows of faults.csv and kinds.csv", len(rec), int(len(rec) != 6 + len(set(ku)) + len(set(block))))
    lim = {}
    dev = [np.load(R18.path / "records" / f"dev_{i}.npz")["healthy"] for i in range(len(kd))]
    for k in set(ku):
        i_ = np.nonzero(kd == k)[0]
        for o, j in np.ndindex(2, 2):
            v = [dev[i][o, 0, ..., j].ravel().astype(float) for i in i_]
            of, v = np.repeat(i_, [x.size for x in v]), np.concatenate(v)
            s = np.argsort(v, kind="stable")
            v, of = v[s], of[s]
            for r in range(B + 1):
                cum = np.cumsum(Wd[r][of])
                for sh, a in SHARES.items():
                    lim.setdefault((k, sh, o), np.empty((B + 1, 2)))[r, j] = v[np.searchsorted(cum, (1 - a) * cum[-1] - 1e-9)]
    Z, old = [np.load(run / "records" / f"tile_{b}.npz") for b in on], [R18.record(1, b) for b in on]
    mine, rec, runs_, got = [], [], np.zeros((len(on), nc, NF)), {}
    for rule, (o, width) in RULES.items():
        for ti in range(len(AGES)):
            S = []
            for z, x in zip(Z, old):
                a = x["ms"][o]
                s = {"law": x["rho"][o][:, :, None] * np.ones(K), "constant": np.ones(a.shape), "median": np.median(np.sqrt(a / a[:1]), axis=-1)[..., None] * np.ones(K)}[width][ti, :nc]
                v = z["sums"][o, ti].astype(float)
                S.append((v[..., 0] / s[:, None, None], v[..., 1] / s[:, None, None] ** 2))
            for sh in SHARES:
                for fi in range(1 + NF):
                    H = np.empty((3, B + 1, len(on)))
                    for b, (u, v) in enumerate(S):
                        U, back = np.unique(lim[ku[b], sh, o], axis=0, return_inverse=True)
                        X = np.empty((3, len(U)))
                        for i, (a, d) in enumerate(U):
                            g = (u[:, fi] > a) | (v[:, fi] > d)                                       # chips x windows x groups
                            t = g.any(axis=2)
                            X[:, i] = g.mean(), t.mean(), t.reshape(nc, -1, 10).any(axis=2).mean()
                            if i == back.ravel()[0] and fi and (rule, sh, AGES[ti]) == ("law", "quarter", e["t"]):
                                runs_[b, :, fi - 1] = t.reshape(nc, -1, 10).any(axis=2).mean(axis=1)
                            if i == back.ravel()[0]:
                                got[rule, sh, ti, fi, b] = t.reshape(nc, -1, 10).any(axis=2).mean(axis=1)
                        H[:, :, b] = X[:, back.ravel()]
                    v = [avg(x) for x in H]
                    V[rule, sh, ti, fi] = v[0]
                    bh = harm[e["harm"]][..., fi - 1] if fi and AGES[ti] == e["t"] else None
                    mine.append([*ends(v[0]), *ends(v[1]), *ends(v[2]), *([-1, -1] if bh is None else [bh.sum(), np.array([got[rule, sh, ti, fi, b] for b in range(len(on))])[bh].mean() if bh.any() else -1])])
                    rec.append((rule, sh, AGES[ti], (["none"] + FAULTS)[fi]))
    T = {(r["rule"], r["limits"], float(r["t_rel"]), r["fault"]): [float(x) if x != "" else -1 for x in list(r.values())[4:]] for r in table(run / "reports.csv")}
    close("D reports.csv with its intervals", mine, [T[k] for k in rec], 2e-5)
    line("D reports.csv: every row once", len(rec), len(set(T) ^ set(rec)) + len(table(run / "reports.csv")) - len(rec))
    rows, off = table(run / "cases.csv"), 0
    for r in rows:
        b, c, f = int(np.nonzero(on == int(r["tile"]))[0][0]), int(r["chip"]), ALL.index(r["fault"])
        v = [c1[b, c, f].sum(), np.abs(c1[b, c, f]).sum(), lead1[b, c, f], net_[b, c, f] if ran[b, c, f] else -999, gross[b, c, f] if ran[b, c, f] else -999, runs_[b, c, f] if f < NF else -999]
        off += int((np.abs(np.array(v, float) - [float(r[k]) if r[k] != "" else -999 for k in ("loss_first", "changed_first", "change_of_lead", "loss_further", "changed_further", "runs_reported_law_quarter")]) > 2e-5).any()) + (r["matrix"] != layer[on[b]])
    line("D cases.csv", 6 * len(rows), off + abs(len(rows) - int(seen.sum())))
    dv, Lr, mine, rec = [np.load(run / "records" / f"dev_{i}.npz")["rows"] for i in range(len(kd))], {}, [], []
    top = lambda v, a: np.sort(v)[math.ceil(len(v) * (1 - a) - 1e-9) - 1]  # noqa: E731
    for r in table(run / "read_limits.csv"):
        v, a = np.concatenate([dv[i] for i in np.nonzero(kd == r["kind"])[0]])[:, AGES.index(float(r["t_rel"]))], e["alpha"]
        Lr[r["kind"], float(r["t_rel"])] = [top(v[:, 0], a), top(v[:, 0], a / 2), top(v[:, 1], a / 2)]
        mine.append([len(v), *Lr[r["kind"], float(r["t_rel"])]])
        rec.append([float(r[k]) for k in ("arrays", "positive_alone", "positive", "negative")])
    close("D read_limits.csv", mine, rec)
    mine, rec = [], table(run / "reads.csv")
    for r in rec:
        t, f = float(r["t_rel"]), (["none"] + ALL).index(r["fault"])
        x = [z["rows"][AGES.index(t), :, f] for z in Z]
        h = np.array([(v[:, 0] > Lr[k, t][0]).mean() if r["reads"] == "positive" else ((v[:, 0] > Lr[k, t][1]) | (v[:, 1] > Lr[k, t][2])).mean() for v, k in zip(x, ku)])
        V["reads", r["fault"], r["reads"], t] = avg(h[None])
        mine.append(ends(V["reads", r["fault"], r["reads"], t]))
    close("D reads.csv with its intervals", mine, [[float(r[k]) for k in ("arrays_found", "lo", "hi")] for r in rec])
    line("D reads.csv: every row once", len(rec), abs(len(rec) - 4 * 7 * 2) + len(rec) - len({(r["t_rel"], r["fault"], r["reads"]) for r in rec}))
    ti = AGES.index(e["t"])
    G = [(V["dac_7_0"] + V["dac_7_1"]) / 2 - V["dac_0_1"], (V["law", "quarter", ti, 2] + V["law", "quarter", ti, 3]) / 2 - V["law", "quarter", ti, 0],
         V["reads", "dac_7_0", "both", e["t"]] - V["reads", "dac_7_0", "positive", e["t"]], V["reads", "none", "both", e["t"]] - e["alpha"]]
    p = [max(2 / B, min(1.0, 2 * min((np.round(fin(v)[1:], 9) <= 0).mean(), (np.round(fin(v)[1:], 9) >= 0).mean()))) for v in G]
    order, hp, k = np.argsort(p, kind="stable"), np.zeros(4), 0.0
    for i, j in enumerate(order):
        k = max(k, min(1.0, (4 - i) * p[j]))
        hp[j] = k
    close("D primary.csv", [[*ends(v), a, b] for v, a, b in zip(G, p, hp)], [[float(r[k]) for k in ("estimate", "lo", "hi", "p_at_most", "p_holm")] for r in table(run / "primary.csv")], 2e-5)
    A = table(run / "accuracy.csv")
    right = [[int((L1[c][1]["ref"] == L1[c][1]["label"]).sum())] for c in range(nc)]
    close("D accuracy.csv, first look", right, [[int(r["right_first"])] for r in A])
    print(f"R3 independent check: {'PASS' if not bad else 'FAIL'} ({time.time() - t0:.0f} s)")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
