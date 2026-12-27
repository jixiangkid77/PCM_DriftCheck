#!/usr/bin/env python3
"""Independent check of an E17.8 run, written from experiments/E17.8/E17_8_protocol.md and the plan; the experiment code is not used.
Arrays, converters, renewals and window sums are those of the check of E17.

  A  hashed inputs of the run, its plan; references.csv, what the chips 16 to 23 show without a fault, from the records of E17.6
  B  tiles of every stage in turn (--tiles for more or fewer), two chips each, rebuilt with every case and age: windows and mean squares.
     A sum at the edge between two codes can fall to either side, here and in the run; every value that differs has to come from such a sum.
     The window statistics end at 6e4, as in the records; windows that this changes are counted
  C  every tile: the group of E17.2's site against the records of E17.3, with a fault of `across` and of `checksum`
  D  detection.csv, healthy.csv, groups.csv, renewal.csv and conditions.csv from the records, with their intervals; the changed
     conditions against the table of E17.7
  E  primary.csv

    python experiments/E17.8/independent/e178_check.py --run results/E17.8/<runstamp> [--tiles 4]
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "E17" / "independent")]
import e17_check as c17  # noqa: E402
from e17_check import M, adc, close, draws, line, set_bit, ss, table  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

BITS, CHECK = [f"adc_{b}_{v}" for b in (7, 6, 5, 4) for v in (0, 1)], [f"ckadc_{b}_1" for b in (9, 8, 7, 6)]
CASES = [[c, f] for c in ("across", "tile") for f in [*BITS, "offset_8", "gain_20", "data_dead"]] + [["checksum", f] for f in CHECK]
MEANS = [["across", "bits", BITS], ["tile", "bits", BITS], ["checksum", "bits", CHECK]]
WIDTHS, LIMITS, WHEN = ["law", "median", "capped", "measured", "t0", "table", "capped_table"], ["t0", "matched", "matched_tile"], ["after", "before"]
PLAN = {"seed_base": 20261340, "t": [1e2, 1e4, 1e6], "t_primary": 1e4, "alpha_window": 0.01, "alpha_cap": 0.01, "n_boot": 1000, "level": 0.95}
ROUND, EXACT = 1e-6, 1e-9         # windows, stored in 32 bits (6e-8); mean squares and tables, 64 bits
EDGE = 1e-9                       # a sum is at the edge between two codes if it is less than this from it, in steps: another order of summation moves it by about 1e-13
LIMIT = 3e-7                      # four roundings to 32 bits; a window that is no further from its limit can fall to either side
TOP = 6e4                         # the code of E17 ends the window statistics here, below the largest 16-bit float
NINE = lambda f: f == "data_line_open" or f.startswith("adc")  # noqa: E731
OWN = lambda q: np.sqrt((q + q.mean(axis=-1, keepdims=True)) / 2)  # noqa: E731


def known(rows, keys, val):
    """Rows of a table that belong there, and their keys; the others are counted where the rows are."""
    both = [(x, k) for x, k in zip(rows, keys) if k in val]
    return [x for x, _ in both], [k for _, k in both]


def within(what, val, old):
    """Table values against the shares with every limit raised by LIMIT, as it is, and lowered by it (first axis)."""
    val, old = np.moveaxis(np.array(val, float), 1, 0), np.array(old, float)
    bad, other = (old < val[0] - EXACT) | (old > val[2] + EXACT), np.abs(old - val[1]) > EXACT
    line(what, old.size, int(bad.sum()) + int((~np.isfinite(old)).sum()), f"[{int((other & ~bad).sum())} from a window at its limit]")


def growth(now, first, law, ref):
    """Width in use over that of t0 for every width, and whether the median exceeds cap times the law, and most; the last axis holds the
    groups. ref: cap, typical and most of the stage and age."""
    cap, typical, most = ref
    law = np.broadcast_to(np.asarray(law, float)[..., None], now.shape)
    med = np.broadcast_to(np.median(np.sqrt(now) / np.sqrt(first), axis=-1, keepdims=True), now.shape)
    k = {"law": law, "median": med, "capped": np.minimum(med, cap * law), "measured": OWN(now) / OWN(first), "t0": np.ones(now.shape),
         "table": np.full(now.shape, typical), "capped_table": np.minimum(med, most)}
    return k, {"law": med[..., 0] > cap * law[..., 0], "table": med[..., 0] > most}


def served(A, columns, j1):
    """Columns of the data converter and of the checksum converter that fail."""
    data = {"across": np.arange(A.K) * M + j1, "tile": np.arange(A.C)}.get(columns, np.arange(0))
    return data, np.arange(A.K) if columns == "checksum" else np.arange(0)


def read(A, y, columns, f, j1):
    """Codes of all columns with the fault f in every column that the converter serves; whether a sum is at an edge (row x group)."""
    d, k = served(A, columns, j1)
    kind, *n = f.split("_")
    y = y.copy()
    if kind == "offset":
        y[:, d] += int(n[0]) * A.q
    if kind == "gain":
        y[:, d] *= 1 - int(n[0]) / 100
    x = np.concatenate([y[:, :A.C] / A.q, y[:, A.C:] / (A.q / 4)], axis=1)
    e = np.abs(x - np.floor(x) - 0.5) < EDGE
    cd, ck = adc(y[:, :A.C], A.q, 8), adc(y[:, A.C:], A.q / 4, 10)
    if kind == "data":
        cd[:, d] = 0
    if kind == "adc":
        cd[:, d] = set_bit(cd[:, d], int(n[0]), int(n[1]))
    if kind == "ckadc":
        ck[:, k] = set_bit(ck[:, k], int(n[0]), int(n[1]), 10)
    return (cd, ck), e[:, :A.C].reshape(len(e), A.K, M).any(axis=2) | e[:, A.C:]


def rebuild(net, des, bu, b, c, U, first, L, s17, T, e2, t17, nl):
    """Windows (when x age x window x case x group), mean squares (age x case x group), which of them a sum at an edge can have moved,
    and the number of windows whose sum of squares the records end at TOP."""
    ln, r0, c0, cb = bu[b]
    A = c17.Tile(net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"use{b}"] / 255.0, (s17, 1, 1, b, c))
    fp, s0, corr, out = c17.site(s17, b, c, A.R, A.K), OWN(first), e2["corr"], [[], [], [], []]
    ended = 0
    residual = lambda codes: np.subtract(*A.parts(*codes))  # noqa: E731
    for t in T:
        i, rng = e2["t"].index(t), ss(s17, 2, 1, b, c, t17.index(t))
        Xt, X = U[f"store_{i}_{b}"][nl:] / 255.0, U[f"use_{i}_{b}"] / 255.0
        n1 = rng.standard_normal((2,) + A.gp.shape)
        n2 = corr * n1 + math.sqrt(1 - corr ** 2) * rng.standard_normal((2,) + A.gp.shape)
        y = [x @ np.subtract(*A.state(age, n)) for x, age, n in ((A.p[None], t / 2, n1), (Xt, t / 2, n2), (X, t, rng.standard_normal((2,) + A.gp.shape)))]
        at, a = Xt.sum(axis=1, keepdims=True) / A.p.sum(), X.sum(axis=1, keepdims=True) / A.p.sum()
        sound, e0 = read(A, y[0], "", "", 0)
        w, ms, ew, em = [], [], [], []
        for columns, f in CASES:
            (p, ep), (q, eq), (u, eu) = [read(A, v, columns, f, fp["j1"]) for v in y]
            r = residual(u)
            both = [c17.three((r - a * residual(z)) / s0)[..., :2] for z in (sound, p)]
            ended += sum(int((z > TOP).any(axis=-1).sum()) for z in both)
            both = [np.minimum(z, TOP) for z in both]
            w.append([np.maximum(z[..., 0] / L[0], np.sqrt(z[..., 1] / L[1])) for z in both])
            ms.append(((residual(q) - at * residual(p)) ** 2).mean(axis=0))
            eu = eu.reshape(-1, 100, A.K).any(axis=1)
            ew.append([eu | e0, eu | ep])
            em.append((eq | ep).any(axis=0))
        for o, v in zip(out, (np.moveaxis(np.array(w), 0, 2), ms, np.moveaxis(np.array(ew), 0, 2), em)):
            o.append(v)
    return np.array(out[0]).swapaxes(0, 1), np.array(out[1]), np.array(out[2]).swapaxes(0, 1), np.array(out[3]), ended


def reach(v, b, W, q):
    """Smallest value at which the weight of the values up to it reaches the share q, per replicate."""
    k = np.argsort(v, kind="stable")
    v, b = v[k], b[k]
    out = np.empty(len(W))
    for i, w in enumerate(W):
        c = np.cumsum(w[b])
        out[i] = v[np.argmax(c >= q * c[-1] - 1e-9)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tiles", type=int, default=4, help="tiles rebuilt in B")
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e17_8"]
    D = {k: REPO / "results" / k / v for k, v in P["runs"].items()}
    p17, p172, p173, p176, p163, p161 = (json.loads((D[k] / "config.json").read_text(encoding="utf-8"))["plan"] for k in ("E17", "E17.2", "E17.3", "E17.6", "E16.3", "E16.1"))
    J = json.loads((D["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bu, ids, T, B, e2 = J["blocks"]["use"], P["tiles"], e["t"], e["n_boot"], p172["e17_2"]
    stage, chips = np.array([x[0].split(".")[0] for x in bu]), range(e2["first_chip"], e2["first_chip"] + e2["chips"])
    # A
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
        line("A plan: tiles, seed, ages, shares, replicates", 1 + len(PLAN), (ids != list(range(len(bu)))) + sum(e[k] != v for k, v in PLAN.items()))
    names = json.loads((D["E17.7"] / "config.json").read_text(encoding="utf-8"))["plan"]["runs"]
    line("A plan: earlier runs, those of E17.7", len(names), sum(P["runs"].get(k) != v for k, v in names.items()))
    line("A plan: cases, means, widths, limits, before and after the renewal", 5, (P["cases"] != CASES) + (P["means"] != MEANS) + (P["widths"] != WIDTHS) + (P["limits"] != LIMITS) + (P["when"] != WHEN))
    lim = {r["stage"]: np.array([float(r["running_sum"]), float(r["sum_of_squares"])]) for r in table(D["E17"] / "limits.csv") if (r["arm"], r["rule"], r["limits"]) == ("timed", "p1_shrunk", "stage")}
    i2 = [e2["t"].index(t) for t in T]
    old = [dict(np.load(D["E17.2"] / "records" / f"tile_{b}.npz")) for b in range(len(bu))]
    top = lambda v: np.sort(v, axis=None)[v.size - 1 - math.floor(e["alpha_cap"] * v.size + 1e-9)]  # noqa: E731
    t6, grown, ref = p176["e17_2"]["t"], {}, {}
    for b, s in enumerate(stage):
        z = np.load(D["E17.6"] / "records" / f"tile_{b}.npz")
        grown.setdefault(s, []).append([np.median(np.sqrt(z["ms"][1]) / np.sqrt(z["ms"][1, :1]), axis=-1), z["rho"][1, 1]])
    for s, v in grown.items():
        v = np.array(v)[:, :, [t6.index(t) for t in PLAN["t"]]]                       # tile x (median, law) x age x chip
        ref |= {(s, t): (top(v[:, 0] / v[:, 1]), np.median(v[:, 0, i]), top(v[:, 0, i])) for i, t in enumerate(PLAN["t"])}
    x = table(run / "references.csv")
    line("A references.csv: every stage and age once", len(ref), len({(r["stage"], float(r["t_rel"])) for r in x} ^ set(ref)) + abs(len(x) - len(ref)))
    x, _ = known(x, [(r["stage"], float(r["t_rel"])) for r in x], ref)
    close("A references.csv: cap, typical, most", [ref[r["stage"], float(r["t_rel"])] for r in x], [[float(r[c]) for c in ("cap", "typical", "most")] for r in x])
    R = {b: dict(np.load(run / "records" / f"tile_{b}.npz")) for b in ids}
    shape = lambda b: (len(T), len(chips), len(CASES), bu[b][3] // M)  # noqa: E731
    line("A records: one of every tile, all values finite", len(ids), sum(z["ms"].shape != shape(b) or z["windows"].shape != (2, *shape(b)[:2], 80, *shape(b)[2:]) or not all(np.isfinite(v).all() for v in z.values()) for b, z in R.items()))
    # B
    net, des = c17.Net(), np.load(D["E17"] / "partial" / "design.npz")
    by = {s: sorted((b for b in ids if stage[b] == s), key=lambda b: (0.6180339887 * b + 0.5) % 1) for s in c17.STAGES}         # spread over the layers
    for m, b in enumerate([by[s][n] for n in range(len(ids)) for s in c17.STAGES if n < len(by[s])][:a_.tiles]):
        n, ended = [0, 0, 0, 0, 0, 0], 0
        for c in (chips[m % 4], chips[m % 4 + 4]):
            d, L = c - chips[0], lim[stage[b]]
            with np.load(D["E17.2"] / "partial" / f"chip_{c}.npz") as U:
                w, ms, ew, em, k9 = rebuild(net, des, bu, b, c, U, old[b]["ms"][1, 0, d], L, p17["e17"]["seed_base"], T, e2, p17["e17"]["t"], p17["e15"]["n_learn"])
            ended += k9
            for k, (mine, rec, edge, tol) in enumerate(((w, R[b]["windows"][:, :, d], ew, ROUND), (ms, R[b]["ms"][:, d], em, EXACT))):
                off = np.abs(mine - rec) > tol * np.maximum(np.abs(mine), 1e-3)
                n[3 * k:3 * k + 3] = n[3 * k] + mine.size, n[3 * k + 1] + int((off & ~edge).sum()), n[3 * k + 2] + int((off & edge).sum())
        name = f"B tile {b} ({bu[b][0]}), chips {chips[m % 4]} and {chips[m % 4 + 4]}"
        line(f"{name}: windows, every case and age", n[0], n[1], f"[{n[2]} from a sum at an edge{f', {ended} with a sum of squares above {TOP:g}' if ended else ''}]")
        line(f"{name}: mean squares of the test inferences", n[3], n[4], f"[{n[5]} from a sum at an edge]")
    # C
    n, F3, i3 = [0, 0, 0, 0], p173["faults"], [p173["e17_3"]["t"].index(t) for t in T]
    one = [i for i, (c, _) in enumerate(CASES) if c != "tile"]
    for b in ids:
        z, g, L = np.load(D["E17.3"] / "records" / f"tile_{b}.npz"), old[b]["group"], lim[stage[b]]
        f3, d = [F3.index(CASES[i][1]) for i in one], np.arange(len(g))
        x = z["faulty"][1:][:, i3][..., f3, :].astype(float)
        x = np.maximum(x[..., 0] / L[0], np.sqrt(x[..., 1] / L[1]))
        w, ms = np.stack([R[b]["windows"][:, :, k, :, :, g[k]] for k in d], axis=2)[..., one], np.stack([R[b]["ms"][:, k, :, g[k]] for k in d], axis=1)[..., one]
        y = np.stack([z["ms"][i3][:, k, :, g[k]] for k in d], axis=1)[..., f3]
        n = [n[0] + w.size, n[1] + int((np.abs(w - x) > ROUND * np.maximum(x, 1e-3)).sum()), n[2] + ms.size, n[3] + int((np.abs(ms - y) > EXACT * np.maximum(y, 1e-3)).sum())]
    line(f"C {len(ids)} tiles, group of E17.2's site: windows of E17.3", n[0], n[1])
    line(f"C {len(ids)} tiles, group of E17.2's site: mean squares of E17.3", n[2], n[3])
    # D
    su, layer = stage[ids], [bu[b][0] for b in ids]
    stages, tw, K = [s for s in c17.STAGES if s in su], np.array([J["tiles"][x] / layer.count(x) for x in layer]), np.array([bu[b][3] // M for b in ids])
    chk = {s: J["checks"][s] / sum(J["checks"][x] for x in stages) for s in stages}
    Wu, q = draws(list(su), B, e["seed_base"], 11, 0), ((1 - e["level"]) / 2, (1 + e["level"]) / 2)
    ends = lambda v: np.concatenate([v[..., :1], np.moveaxis(np.quantile(v[..., 1:], q, axis=-1), 0, -1)], axis=-1)  # noqa: E731
    row = lambda x, *c: [float(x[k + s]) for k in c for s in ("", "_lo", "_hi")]  # noqa: E731

    def tiled(v, on=slice(None), W=Wu, tw=tw):
        """Mean over the tiles, weighted by the tiles of their layer; the last two axes of v: replicates (or none) and tiles."""
        return (W * tw * v)[..., on].sum(axis=-1) / (W * tw)[:, on].sum(axis=1)

    def network(v, su=su, W=Wu):
        return sum(chk[s] * (W * v)[..., su == s].sum(axis=-1) / W[:, su == s].sum(axis=1) for s in stages)
    parts = {"t0": slice(0, 1), "matched": slice(1, B + 2), "matched_tile": slice(B + 2, None)}
    found, healthy, some, seen, bits = {}, {}, {}, {}, {c: [i for i, (x, f) in enumerate(CASES) if x == c and f in m] for c, _, m in MEANS}
    for i, t in enumerate(T):
        k0, k1, hit, H = [], [], [], []
        for b in ids:
            z, r, c = old[b], R[b], ref[stage[b], t]
            x = z["healthy"][1, i2[i]].astype(float)
            H.append(np.maximum(x[..., 0] / lim[stage[b]][0], np.sqrt(x[..., 1] / lim[stage[b]][1])))                 # chip x window x group
            first, law = z["ms"][1, 0], z["rho"][1, 1, i2[i]]
            k, h = growth(z["ms"][1, i2[i]], first, law, c)
            kf, hf = growth(r["ms"][i], first[:, None], np.repeat(law[:, None], len(CASES), axis=1), c)                # chip x case x group
            k0, k1, hit = k0 + [k], k1 + [kf], hit + [[np.concatenate([h[x][:, None], hf[x]], axis=1).mean(axis=0) for x in ("law", "table")]]
        for a, h in zip(("law", "table"), np.moveaxis(np.array(hit), 1, 0)):
            seen |= {(a, *x, i): tiled(h[:, j]) for j, x in enumerate([["none", "none"], *CASES])} | {(a, c, "bits", i): np.mean([tiled(h[:, 1 + j]) for j in m], axis=0) for c, m in bits.items()}
        for w in WIDTHS:
            # above 1, above the factor for the groups, above that for the tiles: columns of `share`
            v, fac = [h / k[w][:, None] for h, k in zip(H, k0)], np.ones((2 * B + 3, len(ids)))
            for s, (cols, get) in ((s, x) for s in stages for x in ((parts["matched"], lambda x: x), (parts["matched_tile"], lambda x: x.max(axis=-1)))):
                on = np.nonzero(su == s)[0]
                fac[cols, on[0]] = reach(np.concatenate([get(v[m]).ravel() for m in on]), np.concatenate([np.full(get(v[m]).size, m) for m in on]), Wu, 1 - e["alpha_window"])
                fac[cols, on[0]:on[-1] + 1] = fac[cols, on[0]:on[0] + 1]

            def share(x, m, near=LIMIT):
                """Share of the values above every limit (columns), the limit raised, as it is, and lowered (rows)."""
                y, by = np.sort(x, axis=None), np.array([1 + near, 1, 1 - near])[:, None]
                return 1 - np.searchsorted(y, by * fac[:, m], side="right") / y.size  # noqa: B023
            for kind, get in (("group", lambda x: x), ("tile", lambda x: x.max(axis=-1))):
                # a factor is one of the healthy windows themselves: no allowance
                h = np.stack([np.stack([share(get(x), m)[:, 0], *share(get(x), m, 0)[:, 1:].T], axis=1) for m, x in enumerate(v)], axis=-1)
                healthy |= {(w, i, how, kind): network(h[:, c]) for how, c in parts.items()}
                for wi, when in enumerate(WHEN):
                    for j, x in enumerate(CASES):
                        h = np.stack([share(get(R[b]["windows"][wi, i, :, :, j] / (k0[m][w] if wi == 0 else k1[m][w][:, j])[:, None]), m) for m, b in enumerate(ids)], axis=-1)
                        found |= {(w, i, *x, when, how, kind): tiled(h[:, c]) for how, c in parts.items()}
                    for (c, name, m), how in ((x, y) for x in MEANS for y in LIMITS):
                        found[w, i, c, name, when, how, kind] = np.mean([found[w, i, c, f, when, how, kind] for f in m], axis=0)
            # the fault in n groups of the tile, from that of the site on
            for c in ("across", "tile"):
                for k_ in dict.fromkeys(K):
                    for n in range(1, k_ + 1):
                        v = np.zeros((3, B + 1, len(ids)))
                        for m in np.nonzero(K == k_)[0]:
                            z, r = old[ids[m]], R[ids[m]]
                            d, g = np.arange(len(chips))[:, None], (z["group"][:, None] + np.arange(n)) % k_
                            for j in bits[c]:
                                now = z["ms"][1, i2[i]].copy()
                                now[d, g] = r["ms"][i, :, j][d, g]
                                k = growth(now, z["ms"][1, 0], z["rho"][1, 1, i2[i]], ref[su[m], t])[0][w]
                                v[..., m] += share(np.moveaxis(r["windows"][1, i, :, :, j], 1, 2)[d, g] / k[d, g][..., None], m)[:, parts["matched"]] / len(bits[c])
                        some[w, i, c, k_, n] = tiled(v, K == k_)
    at = lambda x: T.index(float(x["t_rel"]))  # noqa: E731
    F, H, G, N = [table(run / f"{x}.csv") for x in ("detection", "healthy", "groups", "renewal")]
    rows = [[(x["width"], at(x), x["columns"], x["fault"], x["fault_present"], x["limits"]) for x in F], [(x["width"], at(x), x["limits"]) for x in H],
            [(x["width"], at(x), x["columns"], int(x["groups_of_the_tile"]), int(x["groups_with_the_fault"])) for x in G], [(x["against"], x["columns"], x["fault"], at(x)) for x in N]]
    want = [{x[:-1] for x in found}, {x[:-1] for x in healthy}, set(some), set(seen)]
    line("D detection, healthy, groups, renewal: every row once", sum(map(len, want)), sum(len(set(x) ^ y) + len(x) - len(set(x)) for x, y in zip(rows, want)))
    (F, H, G, N), rows = zip(*(known(*x) for x in zip((F, H, G, N), rows, want)))
    for name, X, r, val in (("detection", F, rows[0], found), ("healthy", H, rows[1], healthy)):
        for kind in ("group", "tile"):
            within(f"D {name}.csv: {kind} windows with their intervals", [ends(val[*x, kind]) for x in r], [row(x, f"{kind}_windows") for x in X])
    within("D groups.csv with its intervals", [ends(some[x]) for x in rows[2]], [row(x, "group_windows") for x in G])
    close("D renewal.csv with its intervals", [ends(seen[x]) for x in rows[3]], [row(x, "tiles_reported") for x in N])
    # changed conditions, all tiles
    rule, tc, cond, Wc, layer = p161["rules"].index("p1_shrunk"), p163["t"], {}, draws(list(stage), B, e["seed_base"], 12, 0), [x[0] for x in bu]
    tw, nine = np.array([J["tiles"][x] / layer.count(x) for x in layer]), [i for i, f in enumerate(p172["faults"]) if NINE(f)]
    Z = [dict(np.load(D["E16.3"] / "records" / f"tile_{b}.npz")) for b in range(len(bu))]
    W = {r: [{k: np.load(D[r] / "records" / f"tile_{b}.npz")[k][:, rule] for k in ("healthy", "faulty")} for b in range(len(bu))] for r in ("E16.1", "E16.2")}
    for ci, (r, j, name) in enumerate(p163["cases"]):
        for i, t in enumerate(tc):
            v, widths = np.empty((len(WIDTHS), 3, len(bu))), WIDTHS if t in PLAN["t"] else WIDTHS[:5]                # at t0 no table
            for b, z in enumerate(Z):
                k, h = growth(z["ms"][ci, i], z["first"][ci], z["law"][i], ref.get((stage[b], t), (ref[stage[b], PLAN["t"][0]][0], np.nan, np.nan)))
                for wi, w in enumerate(widths):
                    x = OWN(z["first"][ci]) * k[w] / OWN(z["ms"][ci, i])                       # over the width that the record was divided by
                    v[wi, :, b] = (W[r][b]["healthy"][j, i] / x[:, None] > 1).mean(), (W[r][b]["faulty"][j, i][..., nine] / x[np.arange(len(x)), z["group"]][:, None, None] > 1).mean(), h["law"].mean()
            for w, x in zip(widths, v):
                cond[r, name, w, t] = network(x[0], stage, Wc), tiled(x[1], W=Wc, tw=tw), tiled(x[2], W=Wc, tw=tw)
    C = table(run / "conditions.csv")
    key = [(x["run"], x["condition"], x["width"], float(x["t_rel"])) for x in C]
    line("D conditions.csv: every case, width and age once", len(cond), len(set(key) ^ set(cond)) + len(key) - len(set(key)))
    C, key = known(C, key, cond)
    for m, (what, c) in enumerate((("healthy windows", "windows_reported"), ("nine faults", "nine_tiles"), ("tiles reported at the renewal", "tiles_reported_at_the_renewal"))):
        close(f"D conditions.csv: {what} with their intervals", [ends(cond[x][m]) for x in key], [row(x, c) for x in C])
    X = {(x["run"], x["condition"], x["width"], float(x["t_rel"])): x for x in table(D["E17.7"] / "conditions.csv")}
    close("D conditions.csv, law, median and measured: the table of E17.7", [[float(x[c]) for c in ("windows_reported", "nine_tiles")] for x, k in zip(C, key) if k in X], [[float(X[k][c]) for c in ("windows_reported", "nine_tiles")] for k in key if k in X])
    # E
    N, i = lambda w, c, when="before": found[w, T.index(e["t_primary"]), c, "bits", when, "matched", "group"], table(run / "primary.csv")
    est = {f"P{n + 1}": N("law", c) - N("median", c)[::-1] for n, c in enumerate(("across", "tile", "checksum"))} | {"P4": N("capped", "across") - N("median", "across")[::-1], "P5": N("law", "across") - N("law", "across", "after")[::-1]}
    est = {k: np.round(v, 9) for k, v in est.items()}
    p_ = {k: max(2 / B, min(1.0, 2 * min((v[1, 1:] <= 0).mean(), (v[1, 1:] >= 0).mean()))) for k, v in est.items()}
    holm, h = {}, 0.0
    for n, k in enumerate(sorted(p_, key=lambda k: p_[k])):
        h = max(h, min(1.0, p_[k] * (len(p_) - n)))
        holm[k] = h
    line("E primary.csv: the five claims", 5, int([x["id"] for x in i] != list(est)))
    i, _ = known(i, [x["id"] for x in i], est)
    within("E primary.csv: estimates and intervals", [ends(est[x["id"]]) for x in i], [[float(x[c]) for c in ("estimate", "lo", "hi")] for x in i])
    close("E primary.csv: p values", [[p_[x["id"]], holm[x["id"]]] for x in i], [[float(x[c]) for c in ("p_at_most", "p_holm")] for x in i])
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return int(bool(c17.BAD))


if __name__ == "__main__":
    sys.exit(main())
