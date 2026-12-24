#!/usr/bin/env python3
"""Independent check of an E14.4 run, written from experiments/E14.4/E14_4_protocol.md and the plan; the experiment code
is not used. Network, devices, arrays and resampling are those of the independent check of E17.

  A  hashed inputs of the run
  B  tile inputs of one chip at one age, first images
  C  window statistics of two tiles: every chip, rule, age and fault
  D  every table from the records and the measured losses, with intervals and the primary claims

    python experiments/E14.4/independent/e144_check.py --run results/E14.4/<runstamp> [--e17 results/E17/<runstamp>]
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
from e17_check import close, draws, line, ss, table, three  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

M, OF = 16, {"none_const": ("none", "const"), "p1_shrunk": ("p1", "shrunk"), "dig_p1_shrunk": ("dig_p1", "shrunk")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--e17", default=None)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e14_4"]
    r17 = Path(a_.e17).resolve() if a_.e17 else REPO / "results" / "E17" / P["e17_run"]
    p17 = json.loads((r17 / "config.json").read_text(encoding="utf-8"))["plan"]
    e17, plan, nl = p17["e17"], p17["e15"]["eval_runs"], p17["e15"]["n_learn"]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    J = json.loads((run / "partial" / "blocks.json").read_text(encoding="utf-8"))
    ids, bl, T, seed, faults, rules = J["ids"], J["blocks"], e["t"], e["seed_base"], P["faults"], P["rules"]
    corr = {a[0]: a[2] for a in p17["arms"]}[p17["main"][0]]
    net = c17.Net()
    order = ss(20261236, 1).permutation(len(net.y))
    cal, a = order[:500], e17["first_image"]
    use = order[a + e17["n_store"]:a + e17["n_store"] + e17["n_use"]]
    # B
    R, ti = c17.Ranges(net, cal, e17["n_store"]), len(T) - 1
    i17, seq = e17["t"].index(T[ti]), (e17["seed_base"], 9, 1, 0)
    gain = c17.gain_of(R, c17.chip_state(net, seq, max(T[ti] / 2, 1.0), 1 + 2 * i17))
    G, rec, hw = c17.chip_state(net, seq, T[ti], 2 + 2 * i17), np.load(run / "partial" / "chip_0.npz"), {}
    net.run(net.x(use[:1]), net.plain(lambda n, v: hw.setdefault(n, net.cols(n, v)[1:])))
    pos = [(ss(seed, 7, 0, b).integers(0, len(use) * hw[x[0]][0] * hw[x[0]][1] - plan[1] + 1, (plan[0], 1)) + np.arange(plan[1])).ravel() for b, x in enumerate(bl)]
    cnt = {s: [0, 0] for s in c17.STAGES}

    def tap(n, inp):
        for b in [b for b in range(len(bl)) if bl[b][0] == n]:
            u, h, w = net.cols(n, inp)
            sel = np.nonzero(pos[b] < len(inp) * h * w)[0]
            mine = np.rint(np.clip(u[pos[b][sel], bl[b][1]:bl[b][1] + 128] / R.a[n], 0, 1) * 255)
            c = cnt[n.split(".")[0]]
            c[0], c[1] = c[0] + int((mine != rec[f"use_{T[ti]:g}_{b}"][sel]).sum()), c[1] + mine.size
    net.run(net.x(use[:100]), c17.analog(net, R, G, gain, tap))
    for s, allow in zip(c17.STAGES, (1e-3, 1e-2, 5e-2, 0.2)):
        line(f"B chip 0, t/t0 {T[ti]:g}: tile inputs of {s} in the first 100 images", cnt[s][1], 0 if cnt[s][0] <= allow * cnt[s][1] else cnt[s][0], f"[{cnt[s][0]} changed by rounding]")
    # C
    des = np.load(run / "partial" / "design.npz")
    for b in (0, len(bl) - 1):
        ln, r0, c0, cb = bl[b]
        E, n, bad = np.load(run / "records" / f"tile_{b}.npz"), 0, 0
        site = None
        for c in range(e["chips"]):
            A, U = c17.Tile(net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"x{b}"] / 255.0, (seed, 1, ids[b], c)), np.load(run / "partial" / f"chip_{c}.npz")
            site = site or fault_site(ids[b], A)
            first = None
            for i, t in enumerate(T):
                rng = ss(seed, 2, ids[b], c, i)
                Xs, X = U[f"store_{t:g}_{b}"] / 255.0, U[f"use_{t:g}_{b}"] / 255.0
                k = A.renew(max(t / 2, 1.0), Xs[:nl], Xs[nl:], corr, rng)
                first, S = first or k, A.state(t, rng.standard_normal((2,) + A.gp.shape))
                cd, ck = A.codes(X, S)
                cs, su = A.parts(cd, ck)
                for r, name in enumerate(rules):
                    o, sp = OF[name]
                    q = np.sqrt(np.full_like(k["ms"][o], first["ms"][o].mean()) if sp == "const" else (k["ms"][o].mean() + k["ms"][o]) / 2)
                    z = three(A.z(o, X, cs, su, k, slice(None)) / q)[..., :2]
                    n, bad = n + z.size, bad + int((np.abs(z - E["healthy"][r, i, c]) > 1e-5 * np.maximum(z, 1e-3)).sum())
                    g = site["g"]
                    for fi, f in enumerate(faults):
                        Xf, cf, sf = A.fault(X, S, f, site, cd, ck, None)
                        z = three(A.z(o, Xf, cf, sf, k, slice(g, g + 1)) / q[g])[:, 0, :2]
                        n, bad = n + z.size, bad + int((np.abs(z - E["faulty"][r, i, c, :, fi]) > 1e-5 * np.maximum(z, 1e-3)).sum())
        line(f"C tile {b}: window statistics, every chip, rule, age and fault", n, bad)
    # D
    lim = {(r["rule"], r["limits"], r["stage"]): (float(r["running_sum"]), float(r["sum_of_squares"])) for r in table(r17 / "limits.csv") if r["arm"] == p17["main"][0]}
    st = [x[0].split(".")[0] for x in bl]
    loss = {(int(r["block"]), r["fault"]): float(r["loss"]) for r in table(REPO / "results" / "E14.1" / "20261224_0223" / "sites.csv")}
    L = np.array([[loss[i, f] for f in faults] for i in ids])
    img = np.maximum(np.round(L * e["site_images"]), 0)
    wt = {"loss": img, "harmful": 1.0 * (img > e["harm"] * e["site_images"] + 1e-9), "equal": np.ones_like(L)}
    B, recs = e["n_boot"], [dict(np.load(run / "records" / f"tile_{b}.npz")) for b in range(len(bl))]
    W, store = draws(st, B, seed, 11, 0), {}

    def over(z, name, how, s):
        a, b = lim[name, how, s if how == "stage" else "all"]
        return (z[..., 0] > a) | (z[..., 1] > b)
    sites = {(int(r["block"]), r["fault"]): r for r in table(run / "sites.csv")}
    ms, os_, mine, old = [], [], [], []
    for r in table(run / "coverage.csv"):
        name, how, i = r["rule"], r["limits"], T.index(float(r["t_rel"]))
        key, ri = (name, how, i), rules.index(name)
        if key not in store:
            D = np.array([[over(z["faulty"][ri, i, :, :, fi], name, how, st[b]).mean() for fi in range(len(faults))] for b, z in enumerate(recs)])
            h = np.array([over(z["healthy"][ri, i], name, how, st[b]).mean() for b, z in enumerate(recs)])
            store[key] = D, h
            ms += list(D.ravel())
            os_ += [float(sites[ids[b], f][f"{name}_{how}_t{T[i]:g}"]) for b in range(len(bl)) for f in faults]
        D, h = store[key]
        w = wt[r["weights"]]
        v = (W @ (w * D).sum(axis=1)) / np.maximum(W @ w.sum(axis=1), 1e-12)
        store["v", r["weights"], *key] = v
        mine += [v[0], *np.quantile(v[1:], [0.025, 0.975]), (w > 0).sum(), h[np.array(st) == "layer1"].mean(), h[np.array(st) == "layer4"].mean()]
        old += [float(r[c]) for c in ("detected", "lo", "hi", "cases", "healthy_windows_first_stage", "healthy_windows_last_stage")]
    close("D sites.csv", ms, os_, 1e-8)
    close("D coverage.csv with its intervals", mine, old, 1e-8)
    i, V = T.index(e["t_primary"]), lambda name, how: store["v", "loss", name, how, T.index(e["t_primary"])]
    est = {"P1": V("p1_shrunk", "stage") - V("none_const", "stage"), "P2": V("p1_shrunk", "stage") - V("p1_shrunk", "pool"),
           "P3": V("dig_p1_shrunk", "stage") - V("p1_shrunk", "stage")}
    prim, p_ = {r["id"]: r for r in table(run / "primary.csv")}, {}
    for k, v in est.items():
        p_[k] = max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean())))
    holm, m = {}, 0.0
    for n, k in enumerate(sorted(p_, key=lambda k: p_[k])):
        m = max(m, min(1.0, p_[k] * (len(p_) - n)))
        holm[k] = m
    close("D primary.csv: estimates, intervals, p values", np.concatenate([[v[0], *np.quantile(v[1:], [0.025, 0.975]), p_[k], holm[k]] for k, v in est.items()]),
          np.concatenate([[float(prim[k][c]) for c in ("estimate", "lo", "hi", "p_at_most", "p_holm")] for k in est]), 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


def fault_site(i, A):
    """E14.1's site in tile i, first device draw: group, row, column and polarity."""
    r = ss(20261240, 3, i, 0)
    g, i1, j1 = int(r.integers(A.K)), int(r.integers(A.R)), int(r.integers(M))
    return {"g": g, "i1": i1, "j1": j1, "pol": i % 2, "j2": 0, "near": 0, "i8": [], "j8": []}     # the last four are not used here


if __name__ == "__main__":
    sys.exit(main())
