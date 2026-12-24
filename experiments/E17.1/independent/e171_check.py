#!/usr/bin/env python3
"""Independent check of an E17.1 run, written from experiments/E17.1/E17_1_protocol.md and the plan; the experiment code is
not used. Network, chips and arrays are those of the check of E17.

  A  hashed inputs of the run
  B  tile inputs of the development chip 0, first images
  C  window values of one development tile and two evaluation tiles on one chip each: every rule, age, group and fault
  D  limits and every table from the records, with intervals and the primary claims

    python experiments/E17.1/independent/e171_check.py --run results/E17.1/<runstamp> [--e17 results/E17/<runstamp>]
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "E17" / "independent")]
import e17_check as c17  # noqa: E402
from e17_check import close, draws, line, ss, table  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

RULE = {"none_const": ("none", "const"), "p1_shrunk": ("p1", "shrunk"), "dig_p1_shrunk": ("dig_p1", "shrunk")}


def ten_and_one(z):
    """z: inferences x columns -> thousands x columns x (ten windows of 100: largest of each sum; one of 1000) x 2."""
    a, b = c17.three(z, 100)[..., :2], c17.three(z, 1000)[..., :2]
    return np.stack([np.array([a[i:i + 10].max(axis=0) for i in range(0, len(a), 10)]), b], axis=-2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--e17", default=None)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e17_1"]
    r17 = Path(a_.e17).resolve() if a_.e17 else REPO / "results" / "E17" / P["e17_run"]
    p17 = json.loads((r17 / "config.json").read_text(encoding="utf-8"))["plan"]
    e17, plan, nl, seed, T, B = p17["e17"], p17["e15"]["eval_runs"], p17["e15"]["n_learn"], e["seed_base"], e["t"], e["n_boot"]
    s17, faults = e17["seed_base"], [f for f in p17["faults"] if not f.startswith("flip")]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    J = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bd, bu = J["blocks"]["dev"], J["blocks"]["use"]
    net = c17.Net()
    order = ss(20261236, 1).permutation(len(net.y))
    cal, use = order[:500], order[500:500 + e17["n_use"]]
    # B
    R, seq, hw = c17.Ranges(net, cal, e17["n_store"]), (s17, 9, 0, 0), {}
    gain, G, rec = c17.gain_of(R, c17.chip_state(net, seq, 1.0, 1)), c17.chip_state(net, seq, 1.0, 2), np.load(run / "partial" / "dev_0.npz")
    net.run(net.x(use[:1]), net.plain(lambda n, v: hw.setdefault(n, net.cols(n, v)[1:])))
    pos = [(ss(seed, 7, 0, b).integers(0, len(use) * hw[x[0]][0] * hw[x[0]][1] - plan[1] + 1, (plan[0], 1)) + np.arange(plan[1])).ravel() for b, x in enumerate(bd)]
    cnt = {s: [0, 0] for s in c17.STAGES}

    def tap(n, inp):
        for b in [b for b in range(len(bd)) if bd[b][0] == n]:
            u, h, w = net.cols(n, inp)
            sel = np.nonzero(pos[b] < len(inp) * h * w)[0]
            mine = np.rint(np.clip(u[pos[b][sel], bd[b][1]:bd[b][1] + 128] / R.a[n], 0, 1) * 255)
            c = cnt[n.split(".")[0]]
            c[0], c[1] = c[0] + int((mine != rec[f"use_0_{b}"][sel]).sum()), c[1] + mine.size
    net.run(net.x(use[:100]), c17.analog(net, R, G, gain, tap))
    for s, allow in zip(c17.STAGES, (1e-3, 1e-2, 5e-2, 0.2)):
        line(f"B development chip 0: tile inputs of {s} in the first 100 images", cnt[s][1], 0 if cnt[s][0] <= allow * cnt[s][1] else cnt[s][0], f"[{cnt[s][0]} changed by rounding]")
    # C
    des = np.load(r17 / "partial" / "design.npz")
    for kind, b, c in (("cal", len(bd) // 2, e17["dev_chips"] - 1), ("ev", 0, 1), ("ev", len(bu) - 1, e17["chips"] - 1)):
        dev = kind == "cal"
        ln, r0, c0, cb = (bd if dev else bu)[b]
        U = np.load((run if dev else r17) / "partial" / f"{'dev' if dev else 'use'}_{c}.npz")
        base, Z = seed if dev else s17, np.load(run / "records" / f"{kind}_{b}.npz")
        A = c17.Tile(net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"{'dev' if dev else 'use'}{b}"] / 255.0, (base, 1, int(not dev), b, c))
        fp, first, n = c17.site(base, b, c, 128, cb // 16), None, [0, 0, 0, 0]
        for i, t in enumerate([1.0] if dev else T):
            k17 = e17["t"].index(t)
            g_, Xs, X = ss(base, 2, int(not dev), b, c, k17), U[f"store_{k17}_{b}"] / 255.0, U[f"use_{k17}_{b}"] / 255.0
            k = A.renew(max(t / 2, 1.0), Xs[:nl], Xs[nl:], 0.65, g_)
            first = first or k
            S = A.state(t, g_.standard_normal((2,) + A.gp.shape))
            cd, ck = A.codes(X, S)
            sp = {r: np.sqrt(np.full(A.K, first["ms"][o].mean()) if s == "const" else (k["ms"][o] + k["ms"][o].mean()) / 2) for r, (o, s) in RULE.items()}
            for f in [None] + ([] if dev else faults):
                if f is None:
                    x, (x_c, x_s), g = X, A.parts(cd, ck), slice(None)
                else:
                    (x, x_c, x_s), g = A.fault(X, S, f, fp, cd, ck, None), slice(fp["g"], fp["g"] + 1)
                for ri, r in enumerate(P["rules"]):
                    v = ten_and_one(A.z(RULE[r][0], x, x_c, x_s, k, g) / sp[r][g])
                    old = Z["healthy"][c, i, ri] if f is None else Z["faulty"][c, i, faults.index(f), ri][:, None]
                    m = 0 if f is None else 2
                    n[m] += v.size
                    n[m + 1] += int((np.abs(v - old) > 1e-5 * np.maximum(np.abs(v), 1e-3)).sum())
        line(f"C {'development' if dev else 'evaluation'} tile {b}, chip {c}: healthy groups", n[0], n[1])
        if not dev:
            line(f"C evaluation tile {b}, chip {c}: faults", n[2], n[3])
    # D
    sd, su, layer = [x[0].split(".")[0] for x in bd], [x[0].split(".")[0] for x in bu], [x[0] for x in bu]
    stages, Wd, Wu = [s for s in c17.STAGES if s in su], draws(sd, B, seed, 11, 0), draws(su, B, seed, 11, 1)
    cals, evs = [np.load(run / "records" / f"cal_{b}.npz")["healthy"].astype(float) for b in range(len(bd))], [dict(np.load(run / "records" / f"ev_{b}.npz")) for b in range(len(bu))]
    tw, ck = np.array([J["tiles"][x] / layer.count(x) for x in layer]), np.array([J["checks"][s] for s in stages], float)
    three = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    lim = {}
    for ri, r in enumerate(P["rules"]):
        for s in stages:
            ids = [b for b in range(len(bd)) if sd[b] == s]
            for w in (0, 1):
                for j in (0, 1):
                    v = np.concatenate([cals[b][:, 0, ri, ..., w, j].ravel() for b in ids])
                    own = np.repeat(ids, [cals[b][:, 0, ri, ..., w, j].size for b in ids])
                    o = np.argsort(v, kind="stable")
                    v, own = v[o], own[o]
                    for a, q in ((0, 0.995), (1, 0.9975)):
                        L = np.empty(B + 1)
                        for x in range(B + 1):
                            cum = np.cumsum(Wd[x][own])
                            L[x] = v[np.argmax(cum >= q * cum[-1] - 1e-9)]
                        lim[r, s, w, a, j] = L
    rows = table(run / "limits.csv")
    key = lambda x: (x["rule"], x["stage"], int(x["window"] == "1000"), int(float(x["share"]) < 0.0075))  # noqa: E731
    close("D limits.csv", [[lim[key(x) + (j,)][0] for j in (0, 1)] for x in rows], [[float(x["running_sum"]), float(x["sum_of_squares"])] for x in rows])

    def reported(x, r):
        """decision -> replicates x tiles."""
        out = {d: np.empty((B + 1, len(bu))) for d in P["decisions"]}
        for b, v in enumerate(x):
            v = v.reshape(-1, 4).astype(float)
            L = {(w, a): np.stack([lim[r, su[b], w, a, j] for j in (0, 1)]) for w in (0, 1) for a in (0, 1)}
            _, one, back = np.unique(np.vstack([L[k_] for k_ in sorted(L)]).T, axis=0, return_index=True, return_inverse=True)
            part = {d: np.empty(len(one)) for d in out}
            for m, x_ in enumerate(one):
                up = {k_: (v[:, 2 * k_[0]] > L[k_][0, x_]) | (v[:, 2 * k_[0] + 1] > L[k_][1, x_]) for k_ in L}
                part["short"][m], part["long"][m], part["both"][m] = up[0, 0].mean(), up[1, 0].mean(), (up[0, 1] | up[1, 1]).mean()
            for d in out:
                out[d][:, b] = part[d][back.ravel()]
        return out
    H = {(r, i): reported([z["healthy"][:, i, ri] for z in evs], r) for ri, r in enumerate(P["rules"]) for i in range(len(T))}
    F = {(r, i, f): reported([z["faulty"][:, i, fi, ri] for z in evs], r) for ri, r in enumerate(P["rules"]) for i in range(len(T)) for fi, f in enumerate(faults)}
    nine = [f for f in faults if f == "data_line_open" or f.startswith("adc")]
    mine, old = [], []
    for x in table(run / "rates.csv"):
        h = H[x["rule"], T.index(float(x["t_rel"]))][x["decision"]]
        st = {s: (Wu * h)[:, [y == s for y in su]].sum(axis=1) / Wu[:, [y == s for y in su]].sum(axis=1) for s in stages}
        st["network"] = sum(st[s] * w for s, w in zip(stages, ck / ck.sum()))
        mine, old = mine + three(st[x["part"]]), old + [float(x[k_]) for k_ in ("groups_reported", "lo", "hi")]
    close("D rates.csv with its intervals", mine, old, 1e-8)

    def by_tiles(r, i, f, d):
        h = np.mean([F[r, i, y][d] for y in nine], axis=0) if f == "nine" else F[r, i, f][d]
        return (Wu * h * tw).sum(axis=1) / (Wu * tw).sum(axis=1)
    mine, old = [], []
    for x in table(run / "detection.csv"):
        mine += three(by_tiles(x["rule"], T.index(float(x["t_rel"])), x["fault"], x["decision"]))
        old += [float(x[k_]) for k_ in ("tiles", "lo", "hi")]
    close("D detection.csv with its intervals", mine, old, 1e-8)
    i, est = T.index(e["t_primary"]), {}
    for k_, f, d in (("P1", "data_line_open", "long"), ("P2", "adc_5_1", "long"), ("P3", "nine", "long"), ("P4", "nine", "both")):
        est[k_] = by_tiles("p1_shrunk", i, f, d) - by_tiles("p1_shrunk", i, f, "short")
    p_ = {k_: max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for k_, v in est.items()}
    holm, m = {}, 0.0
    for n, k_ in enumerate(sorted(p_, key=lambda k_: p_[k_])):
        m = max(m, min(1.0, p_[k_] * (len(p_) - n)))
        holm[k_] = m
    prim = table(run / "primary.csv")
    close("D primary.csv: estimates, intervals, p values", [three(est[x["id"]]) + [p_[x["id"]], holm[x["id"]]] for x in prim],
          [[float(x[c]) for c in ("estimate", "lo", "hi", "p_at_most", "p_holm")] for x in prim], 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
