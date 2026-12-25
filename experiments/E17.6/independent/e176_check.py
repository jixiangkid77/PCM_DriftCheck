#!/usr/bin/env python3
"""Independent check of an E17.6 run, written from experiments/E17.6/E17_6_protocol.md and the plan; the experiment code is not
used. Network, chips, arrays and the variance law are those of the checks of E17 and E17.2.

  A  hashed inputs of the run
  B  one new chip at one age: predictions and tile inputs of the first images
  C  window statistics, mean squares and widths of the law of two tiles on one new chip each, every age and fault
  D  every table from the records of this run and of E17.2, with intervals and the primary claims

    python experiments/E17.6/independent/e176_check.py --run results/E17.6/<runstamp>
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
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "E17" / "independent"), str(REPO / "experiments" / "E17.2" / "independent")]
import e17_check as c17  # noqa: E402
from e17_check import close, differ, draws, line, ss, table  # noqa: E402
from e172_check import CENTRE, TOL, Law, shrink  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

HARM = lambda f: f == "data_line_open" or f.startswith("adc")  # noqa: E731


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e, e2 = cfg["plan"], cfg["plan"]["e17_6"], cfg["plan"]["e17_2"]
    r17, r172 = REPO / "results" / "E17" / P["e17_run"], REPO / "results" / "E17.2" / P["e17_2_run"]
    p17 = json.loads((r17 / "config.json").read_text(encoding="utf-8"))["plan"]
    e17, nl, plan, seed, s17, T, B = p17["e17"], p17["e15"]["n_learn"], p17["e15"]["eval_runs"], e2["seed_base"], p17["e17"]["seed_base"], e["t"], e["n_boot"]
    rules, faults, i17 = [tuple(r) for r in P["rules"]], P["faults"], [e17["t"].index(t) for t in T]
    timed, names17 = [x[0] for x in p17["arms"]].index("timed"), [r[0] for r in p17["rules"]]
    u17 = {"none": names17.index("none_shrunk"), "p1": names17.index("p1_shrunk")}
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    J = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bd, bu = J["blocks"]["dev"], J["blocks"]["use"]
    # B
    net, chips = c17.Net(), list(range(e2["first_chip"], e2["first_chip"] + e2["chips"]))
    order, a = ss(20261236, 1).permutation(len(net.y)), e17["first_image"]
    cal, use, hw = order[:500], order[a + e17["n_store"]:a + e17["n_store"] + e17["n_use"]], {}
    R, i, c = c17.Ranges(net, cal, e17["n_store"]), T.index(e["t_primary"]), chips[len(chips) // 2]
    k, sq = i17[i], (s17, 9, 1, c)
    gain, G = c17.gain_of(R, c17.chip_state(net, sq, max(T[i] / 2, 1.0), 1 + 2 * i)), c17.chip_state(net, sq, T[i], 2 + 2 * i)
    rec = np.load(run / "partial" / f"chip_{c}.npz")
    net.run(net.x(use[:1]), net.plain(lambda n, v: hw.setdefault(n, net.cols(n, v)[1:])))
    pos = [(ss(seed, 7, c, b).integers(0, len(use) * hw[x[0]][0] * hw[x[0]][1] - plan[1] + 1, (plan[0], 1)) + np.arange(plan[1])).ravel() for b, x in enumerate(bu)]
    cnt = {s: [0, 0] for s in c17.STAGES}

    def tap(n, inp):
        for b in [b for b in range(len(bu)) if bu[b][0] == n]:
            u, h, w = net.cols(n, inp)
            sel = np.nonzero(pos[b] < len(inp) * h * w)[0]
            mine, q = np.rint(np.clip(u[pos[b][sel], bu[b][1]:bu[b][1] + 128] / R.a[n], 0, 1) * 255), cnt[n.split(".")[0]]
            q[0], q[1] = q[0] + int((mine != rec[f"use_{i}_{b}"][sel]).sum()), q[1] + mine.size
    pred = net.run(net.x(use[:100]), c17.analog(net, R, G, gain, tap)).argmax(axis=1)
    line(f"B chip {c}, t/t0 {T[i]:g}: predictions of the first images", 100, 0 if (pred != rec[f"pred_{i}"][:100]).sum() <= 1 else 1)
    for s, allow in zip(c17.STAGES, (1e-3, 1e-2, 5e-2, 0.2)):
        line(f"B chip {c}, t/t0 {T[i]:g}: tile inputs of {s}", cnt[s][1], 0 if cnt[s][0] <= allow * cnt[s][1] else cnt[s][0], f"[{cnt[s][0]} changed by rounding, {cnt[s][0] / max(cnt[s][1], 1):.1e}]")
    # C
    des = np.load(r17 / "partial" / "design.npz")
    for b, c in ((len(bu) // 4, chips[0]), (len(bu) - 3, chips[-1])):
        ln, r0, c0, cb = bu[b]
        Z, U, d = np.load(run / "records" / f"tile_{b}.npz"), np.load(run / "partial" / f"chip_{c}.npz"), c - chips[0]
        A = c17.Tile(net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"use{b}"] / 255.0, (s17, 1, 1, b, c))
        stores, n, ms, fp, first = [U[f"store_{j}_{b}"] / 255.0 for j in range(len(T))], [0, 0, 0, 0], [], c17.site(s17, b, c, A.R, A.K), None
        close(f"C tile {b}, chip {c}: widths of the law", Law(net.V[ln][r0:r0 + 128, c0:c0 + cb], A, T, e2["law_draws"], (seed, 5, b)).widths(stores), Z["rho"][..., d], TOL)
        for j, t in enumerate(T):
            rng, X = ss(s17, 2, 1, b, c, i17[j]), U[f"use_{j}_{b}"] / 255.0
            k = A.renew(max(t / 2, 1.0), stores[j][:nl], stores[j][nl:], e2["corr"], rng)
            ms.append([k["ms"][o] for o in CENTRE])
            first = first or {o: shrink(k["ms"][o]) for o in CENTRE}
            S = A.state(t, rng.standard_normal((2,) + A.gp.shape))
            cd, ck = A.codes(X, S)
            x_c, x_s = A.parts(cd, ck)
            for oi, o in enumerate(CENTRE):
                mine = c17.three(A.z(o, X, x_c, x_s, k, slice(None)) / first[o])
                n[0], n[1] = n[0] + mine.size, n[1] + differ(mine, Z["healthy"][oi, j, d])
            at = np.arange(plan[0] * plan[1] // 100) * 100
            for fi, f in enumerate(faults):
                Xf, cf, sf = A.fault(X, S, f, fp, cd, ck, at)
                for oi, o in enumerate(CENTRE):
                    mine = c17.three(A.z(o, Xf, cf, sf, k, slice(fp["g"], fp["g"] + 1)) / first[o][fp["g"]])[:, 0]
                    n[2], n[3] = n[2] + mine.size, n[3] + differ(mine, Z["faulty"][oi, j, d, :, fi])
        line(f"C tile {b}, chip {c}: healthy windows, both centres, every age", n[0], n[1])
        line(f"C tile {b}, chip {c}: group with a fault, both centres, every age and fault", n[2], n[3])
        close(f"C tile {b}, chip {c}: mean squares of the test inferences", np.moveaxis(np.array(ms), 0, 1), Z["ms"][:, :, d], 1e-8)
    # D
    sd, su, layer = [x[0].split(".")[0] for x in bd], np.array([x[0].split(".")[0] for x in bu]), [x[0] for x in bu]
    stages = [s for s in c17.STAGES if s in su]
    Wd, Wu = draws(sd, B, e["seed_base"], 11, 0), draws(list(su), B, e["seed_base"], 11, 1)
    tw, sw = np.array([J["tiles"][x] / layer.count(x) for x in layer]), np.array([J["checks"][s] for s in stages], float)
    sw = sw / sw.sum()
    ends = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    one, two = [[np.load(r / "records" / f"tile_{b}.npz") for b in range(len(bu))] for r in (run, r172)]
    axis = {"healthy": 2, "faulty": 2, "ms": 2, "rho": 3, "group": 0}
    recs = {"new": [{k: z[k] for k in axis} for z in one], "all": [{k: np.concatenate([y[k], z[k]], axis=x) for k, x in axis.items()} for y, z in zip(two, one)]}
    cals = [np.load(r17 / "records" / f"cal_{b}.npz")["cal"][timed] for b in range(len(bd))]
    lim = {}
    for share, alpha in P["shares"].items():
        for o in CENTRE:
            L = np.empty((B + 1, len(bu), 2))
            for s in stages:
                ids = [b for b in range(len(bd)) if sd[b] == s]
                for j in (0, 1):
                    v, own = np.concatenate([cals[b][u17[o], ..., j].ravel() for b in ids]), np.concatenate([np.full(cals[b][u17[o], ..., j].size, b) for b in ids])
                    k = np.argsort(v, kind="stable")
                    v, own = v[k], own[k]
                    for r in range(B + 1):
                        cum = np.cumsum(Wd[r][own])
                        L[r, su == s, j] = v[np.argmax(cum >= (1 - alpha) * cum[-1] - 1e-9)]
            lim[share, o] = L.astype(np.float32)
    off = {r[0]: r[1:] for r in rules}

    def scaled(z, rule, i, fault=None):
        """Sums of the healthy windows, or of the group with a fault, over the width in use."""
        o, w = off[rule]
        oi = CENTRE.index(o)
        s = shrink(z["ms"][oi])
        k = s[i] / s[0] if w == "measured" else np.repeat((np.ones_like(z["rho"][oi, 0, i]) if w == "t0" else z["rho"][oi, ("law_in0", "law").index(w), i])[:, None], s.shape[-1], axis=1)
        x, k = (z["healthy"][oi, i], k[:, None, :]) if fault is None else (z["faulty"][oi, i, :, :, fault], k[np.arange(len(k)), z["group"]][:, None])
        return np.stack([x[..., 0] / k, x[..., 1] / k ** 2], axis=-1).astype(np.float32)

    def above(x, L):
        x = x.reshape(-1, 2)
        q, back = np.unique(L, axis=0, return_inverse=True)
        return np.array([((x[:, 0] > l0) | (x[:, 1] > l1)).mean() for l0, l1 in q])[back.ravel()]
    keep = {}

    def share_of(where, share, rule, i, f=None):
        key = where, share, rule, i, f
        if key not in keep:
            L = lim[share, off[rule][0]]
            keep[key] = np.stack([above(scaled(z, rule, i, f), L[:, b]) for b, z in enumerate(recs[where])], axis=1)
        return keep[key]

    def rate(where, share, rule, i):
        h = share_of(where, share, rule, i)
        st = {s: (Wu * h)[:, su == s].sum(axis=1) / Wu[:, su == s].sum(axis=1) for s in stages}
        return {**st, "network": sum(st[s] * w for s, w in zip(stages, sw))}
    found = lambda *k: (share_of(*k) * Wu * tw).sum(axis=1) / (Wu * tw).sum(axis=1)  # noqa: E731
    nine = lambda *k: np.mean([found(*k, fi) for fi, f in enumerate(faults) if HARM(f)], axis=0)  # noqa: E731
    key = lambda x: (x["chips"], x["limits"], x["rule"], T.index(float(x["t_rel"])))  # noqa: E731
    # a value at a limit may fall on either side after the change of units
    for name, tol, get, cols in (("rates", 2e-6, lambda x: rate(*key(x))[x["part"]], "windows_reported"), ("detection", 2e-4, lambda x: found(*key(x), faults.index(x["fault"])), "tiles"),
                                 ("nine", 2e-4, lambda x: nine(*key(x)), "nine_tiles")):
        mine, old = [], []
        for x in table(run / f"{name}.csv"):
            mine, old = mine + ends(get(x)), old + [float(x[c]) for c in (cols, "lo", "hi")]
        close(f"D {name}.csv with its intervals", mine, old, tol)
    mine, old, over = [], [], {}
    for x in table(run / "spread.csv"):
        oi, i = int(x["centre"] == "probe"), T.index(float(x["t_rel"]))
        m = np.array([(np.sqrt(z["ms"][oi, i].mean(axis=-1) / z["ms"][oi, 0].mean(axis=-1)) / z["rho"][oi, 1, i]).mean() for z in recs[x["chips"]]])
        over[x["chips"], oi, i] = (Wu * m).sum(axis=1) / Wu.sum(axis=1)
        mine, old = mine + ends(over[x["chips"], oi, i]), old + [float(x[c]) for c in ("measured_over_law", "lo", "hi")]
    close("D spread.csv with its intervals", mine, old, 1e-8)
    mine, old = [], []
    for x in table(run / "groups.csv"):
        w, share, rule, i = key(x)
        L = lim[share, off[rule][0]][0]
        hit = [(lambda v: (v[..., 0] > L[b, 0]) | (v[..., 1] > L[b, 1]))(scaled(z, rule, i)) for b, z in enumerate(recs[w])]
        g = np.sort(np.concatenate([h.mean(axis=1).ravel() for h in hit]))[::-1]
        per = lambda v: sum(np.mean([y for y, s in zip(v, su) if s == q]) * r for q, r in zip(stages, sw))  # noqa: E731
        mine += [len(g), np.mean(g == 0), g[:round(len(g) / 10)].sum() / g.sum(), per([h.any(axis=2).mean() for h in hit]), per([1 - (1 - h.mean()) ** h.shape[2] for h in hit])]
        old += [float(x[c]) for c in ("groups", "never", "reports_from_top_tenth", "tile_window", "tile_window_if_independent")]
    close("D groups.csv", mine, old, 2e-4)
    y, mine, old = net.y[use], [], []
    for x in table(run / "accuracy.csv"):
        i = T.index(float(x["t_rel"]))
        ok = [np.mean(np.load(r / "partial" / f"chip_{c}.npz")[f"pred_{i}"] == y) for r, cs in ((r172, range(e2["first_chip"] - 8, e2["first_chip"]) if x["chips"] == "all" else ()), (run, chips)) for c in cs]
        mine, old = mine + [np.mean(ok), min(ok), max(ok)], old + [float(x[c]) for c in ("accuracy", "lowest_chip", "highest_chip")]
    close("D accuracy.csv", mine, old)
    ip, last, m = T.index(e["t_primary"]), len(T) - 1, "probe_law"
    est = {"P1": rate("new", "half", m, last)["network"] - 0.01, "P2": rate("new", "full", "zero_t0", last)["network"] - rate("new", "full", m, last)["network"],
           "P3": nine("new", "half", m, ip) - nine("new", "full", m, ip), "P4": over["new", 1, ip] - 1}
    p_ = {k: max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for k, v in est.items()}
    holm, h = {}, 0.0
    for n, k in enumerate(sorted(p_, key=lambda k: p_[k])):
        h = max(h, min(1.0, p_[k] * (len(p_) - n)))
        holm[k] = h
    prim = table(run / "primary.csv")
    close("D primary.csv: estimates and intervals", [ends(est[x["id"]]) for x in prim], [[float(x[c]) for c in ("estimate", "lo", "hi")] for x in prim], 2e-4)
    close("D primary.csv: p values", [[p_[x["id"]], holm[x["id"]]] for x in prim], [[float(x[c]) for c in ("p_at_most", "p_holm")] for x in prim], 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
