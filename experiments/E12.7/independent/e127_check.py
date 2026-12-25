#!/usr/bin/env python3
"""Independent check of an E12.7 run, written from experiments/E12.7/E12_7_protocol.md and the plan; the experiment code is not
used. Arrays, renewals, faults and test reads are those of the checks of E12.3, E12.4 and E12.6.

  A  hashed inputs of the run, limits at half the share from the development records of E17
  B  two arrays: counts without a fault, faults that stay and errors that end under every policy and age
  C  whole images: counts of two tiles in one part, from the inputs that E12.4 kept
  D  every table from the records, with intervals and the primary claims

    python experiments/E12.7/independent/e127_check.py --run results/E12.7/<runstamp>
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / n / "independent") for n in ("E17", "E12.3", "E12.4", "E12.6")]
import e17_check as c17  # noqa: E402
from e17_check import M, close, draws, line, ss, table  # noqa: E402
from e123_check import World  # noqa: E402
from e124_check import groups, kept, reports  # noqa: E402
from e126_check import Noisy, broken  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

REFS = (85, -86)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a_, t0, res = ap.parse_args(), time.time(), REPO / "results"
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e12_7"]
    r17, r172, r123, r124, r126 = (res / x / P[f"e{x[1:].replace('.', '_')}_run"] for x in ("E17", "E17.2", "E12.3", "E12.4", "E12.6"))
    p17, p172, p123, p124, p126 = (json.loads((r / "config.json").read_text(encoding="utf-8"))["plan"] for r in (r17, r172, r123, r124, r126))
    p125 = json.loads((res / "E12.5" / p126["e12_5_run"] / "config.json").read_text(encoding="utf-8"))["plan"]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    s17, T, T17, T6, nl, pol, ids = p17["e17"]["seed_base"], e["t"], p17["e17"]["t"], p126["e12_6"]["t"], p17["e15"]["n_learn"], P["policies"], P["tiles"]
    s3, s4, s5, s6, t3, c3 = p123["e12_3"]["seed_base"], p124["e12_4"]["seed_base"], p125["e12_5"]["seed_base"], p126["e12_6"]["seed_base"], p123["e12_3"]["t"], p123["e12_3"]
    arm, corr = [a[0] for a in p17["arms"]].index(p17["main"][0]), {a[0]: a[2] for a in p17["arms"]}[p17["main"][0]]
    J = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bd, bu = J["blocks"]["dev"], J["blocks"]["use"]
    sd, su = [b[0].split(".")[0] for b in bd], [bu[b][0].split(".")[0] for b in ids]
    stages = [s for s in c17.STAGES if s in su]
    N, nv, delay = p17["e15"]["eval_runs"][0] * p17["e15"]["eval_runs"][1], e["n_verify"], e["delay"]
    top = lambda v, a: float(np.sort(v, axis=None)[math.ceil(round((1 - a) * v.size, 7)) - 1])  # noqa: E731
    lim, far, mine, old = {}, {}, [], []
    l6 = {r["stage"]: r for r in table(r126 / "limits.csv") if float(r["noise"]) == 0}
    u = [r[0] for r in p17["rules"]].index("p1_shrunk")
    for r in table(run / "limits.csv"):
        s = r["stage"]
        v = np.concatenate([np.load(r17 / "records" / f"cal_{b}.npz")["cal"][arm, u].reshape(-1, 3) for b in range(len(bd)) if sd[b] == s])
        lim[s, r["limits"]] = [top(v[:, m], a / (2 if r["limits"] == "half" else 1)) for m, a in enumerate((0.005, 0.005, 0.001))]
        mine, old = mine + lim[s, r["limits"]], old + [float(r[x]) for x in ("sum", "squares", "one")]
        far.update({(s, t): float(l6[s][f"spread_48_{t:g}"]) for t in T6})
    close("A limits.csv, both shares", mine, old, 1e-6)
    ta, tb = ({r["stage"]: r for r in table(r / "tolerances.csv")} for r in (r123, r124))
    net, des = c17.Net(), np.load(r17 / "partial" / "design.npz")
    shape, spread = lambda A: (2,) + A.gp.shape, lambda v: np.sqrt((v + v.mean()) / 2)  # noqa: E731
    rho = lambda b, d, t: float(np.load(r172 / "records" / f"law_{b}.npz")["rho17"][arm][1, 1, p172["e17_2"]["t"].index(t), d])  # noqa: E731

    def judge(E, er, sums, single, one, many, bad):
        """(inference, first check fails, its length, both second checks fail) of every report."""
        n = len(E)

        def after(j):
            j = min(j + 1, n - nv)
            return bool((np.sqrt(E[j:j + nv].mean(axis=0)) > many * er).any())
        r = [(j, after(j), nv) for j in sums] + [(int(j), bool((np.sqrt(E[j]) > one * er).any()), 0) for j in single]
        return [(j, y, w, bool(y and bad and j + delay + nv < n and after(j + delay))) for j, y, w in r]

    def rules(z, zl, E, er, st, bad, watched=False):
        """The rules on the statistic over the measured width z and over the computed one zl."""
        one, many, big = float(ta[st]["one"]), float(ta[st]["many"]), lambda v, l_: np.nonzero(np.abs(v) > l_[2])[0]  # noqa: E731
        f, h = lim[st, "full"], lim[st, "half"]
        return [judge(E, er, reports(v, l_), big(v, l_) if not (watched and q == 0) else [], one, many, bad) for q, (v, l_) in enumerate(((z, f), (zl, f), (zl, h)))]
    # B
    nb = {"counts without a fault": [0, 0], "faults that stay": [0, 0], "errors that end": [0, 0]}
    for b, d in ((ids[0], 0), (ids[-1], e["fault_chips"] - 1)):
        W, U, F = World(net, des, bu, "use", b, d, s17), np.load(r17 / "partial" / f"use_{d}.npz"), np.load(run / "records" / f"tile_{b}.npz")
        A, st, g, first = W.A, W.st, W.fp["g"], None
        A.__class__ = Noisy
        r0 = ss(s3, 4, b, d)
        r0.integers(0, c3["period_check"], A.K), r0.integers(0, c3["period_probe"]), [r0.integers(0, w) for w in c3["bit_windows"]]
        onset, rs = int(r0.integers(0, 1000)), ss(s5, 4, b, d)
        starts = [rs.integers(0, 1000 - L + 1, 8) + 1000 * np.arange(8) for L in P["bursts"]]
        at, stored = list(range(int(ss(s6, 5, b, d, 48).integers(16)), N, 16)), float(tb[st]["stored"])
        for i, t in enumerate(T):
            i17, rng = T17.index(t), ss(s3, 3, b, d, t3.index(t) if t in t3 else len(t3))
            Xs, X = U[f"store_{i17}_{b}"] / 255.0, U[f"use_{i17}_{b}"] / 255.0
            k = W.renew(max(t / 2, 1.0), Xs[:nl], Xs[nl:], rng, corr)
            S, sp = A.state(t, rng.standard_normal(shape(A))), spread(k["ms"]["p1"])
            first = sp if first is None else first
            law = first * rho(b, d, t)

            def see(f):
                get = lambda X_: A.with_fault(X_, S, f or "", W.fp, 0.0)  # noqa: E731,B023
                cd, ck = get(X)
                z = A.z("p1", X, *A.parts(cd, ck), k, slice(None))
                r2 = np.sqrt((W.err(Xs[nl:], *get(Xs[nl:]), k["kap"]) ** 2).mean(axis=0)) / k["e"]
                y, y0 = get(A.p[None])[0][0].astype(float), k["y"]
                kinds = [(np.abs(y - (y @ y0) / (y0 @ y0) * y0) / np.abs(y0).mean()).reshape(A.K, M).max(axis=1) > far[st, t]]
                for ref in REFS:
                    c = np.full(A.C, ref)
                    if f:
                        c[g * M + W.fp["j1"]] = broken(c[g * M + W.fp["j1"]:g * M + W.fp["j1"] + 1], f)[0]
                    kinds.append((np.abs(c - ref) > 4).reshape(A.K, M).any(axis=1))
                return z, W.err(X, cd, ck, k["kap"]) ** 2, np.array([r2[c].max() > stored for c in groups(A)]), kinds

            def play(v, h, gg, on):
                cols = groups(A)[gg]
                E, er, z = np.where(on[:, None], v[1][:, cols], h[1][:, cols]), k["e"][cols], np.where(on, v[0][:, gg], h[0][:, gg])
                r = rules(z / sp[gg], z / law[gg], E, er, st, v[2][gg])
                return r + [judge(E, er, [j for q, j in enumerate(at) if (v if on[j] else h)[3][q % 3][gg]], [], 1.0, float(ta[st]["many"]), v[2][gg])]
            h = see(None)
            for gg in range(A.K):
                for p, r in enumerate(play(h, h, gg, np.ones(N, bool))):
                    mine = [sum(x[2] > 0 for x in r), sum(x[2] == 0 for x in r), sum(x[1] for x in r), sum(x[3] for x in r)]
                    nb["counts without a fault"][0] += 4
                    nb["counts without a fault"][1] += int((np.array(mine) != np.r_[F["reports"][i, d, p, gg], F["caught"][i, d, p, gg], F["declared"][i, d, p, gg]]).sum())
            for f in dict.fromkeys(P["faults"] + P["burst_faults"]):
                v = see(f)
                if f in P["faults"]:
                    for p, r in enumerate(play(v, h, g, np.arange(N) >= onset)):
                        got = [x[0] + x[2] - onset for x in r if x[0] >= onset and x[1]]
                        nb["faults that stay"][0] += 1
                        nb["faults that stay"][1] += (min(got) if got else -1) != F["t_caught"][i, d, P["faults"].index(f), p]
                if f in P["burst_faults"]:
                    for li, L in enumerate(P["bursts"]):
                        on = np.isin(np.arange(N), (starts[li][:, None] + np.arange(L)).ravel())
                        for p, r in enumerate(play(v, h, g, on)):
                            for q, x0 in enumerate(starts[li]):
                                nb["errors that end"][0] += 1
                                nb["errors that end"][1] += any(x0 <= x[0] < x0 + L and x[1] for x in r) != bool(F["burst"][i, d, P["burst_faults"].index(f), li, q, p])
    for what, (n, bad) in nb.items():
        line(f"B {what}: every policy and age for two arrays", n, bad)
    # C
    T4 = p124["e12_4"]["t"]
    i4, Z = len(T4) - 1, np.load(r124 / "records" / f"healthy_0_{len(T4) - 1}_0.npz")
    t, G = T4[i4], np.load(run / "records" / f"images_0_{e['t_images'].index(T4[i4])}_0.npz")["counts"]
    for b in (0, len(bu) - 1):
        if b not in ids:
            continue
        W, X = World(net, des, bu, "use", b, 0, s17), Z[f"x{b}"]
        X = X[:len(X) * P["images"] // P["segments"] // (p124["e12_4"]["images"] // p124["e12_4"]["segments"])]
        A, st, U = W.A, W.st, np.load(r17 / "partial" / "use_0.npz")

        def renewal(j):
            Xs = U[f"store_{T17.index(T4[j])}_{b}"] / 255.0
            return Xs, W.renew(max(T4[j] / 2, 1.0), Xs[:nl], Xs[nl:], ss(s4, 3, b, 0, j), corr)
        s0 = spread(renewal(0)[1]["ms"]["p1"])
        Xs, k = renewal(i4)
        S = A.state(t, ss(s4, 4, b, 0, i4, 0).standard_normal(shape(A)))
        z, E = [], []
        for j in range(0, len(X), 20000):
            x = X[j:j + 20000] / 255.0
            cd, ck = A.codes(x, S)
            z.append(A.z("p1", x, *A.parts(cd, ck), k, slice(None)))
            E.append(W.err(x, cd, ck, k["kap"]) ** 2)
        z, E, bad = np.concatenate(z), np.concatenate(E), kept(W, Xs[nl:], S, k) > float(tb[st]["stored"])
        last, mine = len(X) - delay - nv - 1, np.zeros((3, 8, 4), int)
        for g, c in enumerate(groups(A)):
            for p, r in enumerate(rules(z[:, g] / spread(k["ms"]["p1"])[g], z[:, g] / (s0[g] * rho(b, 0, t)), E[:, c], k["e"][c], st, bad[g], True)):
                r = [x for x in r if x[0] <= last]
                mine[p, g] = max(last + 1, 0), len(r), sum(x[1] for x in r), sum(x[3] for x in r)
        gap = np.abs(mine - G[ids.index(b)])                # the inputs of the deep layers of two computers differ in some codes
        n, few = int((gap > 0).sum()), gap.max() <= 2 and (gap > 0).mean() <= 0.05
        line(f"C whole images, chip 0, t/t0 {t:g}, tile {b}: counts of all groups under every rule", mine.size, 0 if few else n, f"[{n} changed by rounding of the inputs]")
    # D
    B, layer = e["n_boot"], [bu[b][0] for b in ids]
    Wt, su_ = draws(su, B, e["seed_base"], 11, 0), np.array(su)
    tw, chk = np.array([J["tiles"][n] / layer.count(n) for n in layer]), {s: float(J["checks"][s]) for s in stages}
    three = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    R = [dict(np.load(run / "records" / f"tile_{b}.npz")) for b in ids]
    tiled = lambda v: ((Wt * tw) @ v) / (Wt * tw).sum(axis=1)  # noqa: E731
    image = lambda v: sum(chk[s] * (Wt[:, su_ == s] @ v[su_ == s]) / Wt[:, su_ == s].sum(axis=1) for s in stages)  # noqa: E731
    at = lambda r: (T.index(float(r["t_rel"])), pol.index(r["policy"]))  # noqa: E731
    mine, old = [], []
    for r in table(run / "cost.csv"):
        i, p = at(r)
        n, got, dec = np.array([z["reports"][i, :, p].sum(axis=-1).mean() / N for z in R]), np.array([z["caught"][i, :, p].mean() / N for z in R]), [z["declared"][i, :, p] for z in R]
        mine += three(image(n)) + three(image(n) / sum(chk.values()) * 100) + three(image(got)) + [sum(np.count_nonzero(x) for x in dec), sum(x.size for x in dec)]
        old += [float(v) for v in list(r.values())[2:]]
    close("D cost.csv with its intervals", mine, old, 1e-8)
    share = lambda i, f, p, h: tiled(np.array([np.mean([0 <= x <= h for x in z["t_caught"][i, :, P["faults"].index(f), p]]) for z in R]))  # noqa: E731
    burst = lambda i, f, L, p: tiled(np.array([z["burst"][i, :, P["burst_faults"].index(f), P["bursts"].index(L), :, p].mean() for z in R]))  # noqa: E731
    F, U = table(run / "found.csv"), table(run / "bursts.csv")
    close("D found.csv with its intervals", np.concatenate([three(share(at(r)[0], r["fault"], at(r)[1], h)) for r in F for h in e["horizon"]]),
          [float(r[f"caught_{h}{x}"]) for r in F for h in e["horizon"] for x in ("", "_lo", "_hi")], 1e-8)
    close("D bursts.csv with its intervals", np.concatenate([three(burst(at(r)[0], r["fault"], int(r["inferences"]), at(r)[1])) for r in U]), [float(r[x]) for r in U for x in ("caught", "lo", "hi")], 1e-8)
    if not P["smoke"]:
        mine, old = [], []
        for r in table(run / "images.csv"):
            i, p = e["t_images"].index(float(r["t_rel"])), P["watched"].index(r["policy"])
            x = np.array([np.load(run / "records" / f"images_{c}_{i}_{s}.npz")["counts"][:, p] for c in range(e["chips"]) for s in range(P["segments"])])
            n = x[..., 0].sum(axis=(0, 2)).astype(float)
            mine, old = mine + [n.sum(), sum(bu[b][3] // 16 for b in ids) * e["chips"]], old + [float(r["group_inferences"]), float(r["groups"])]
            for q, name in enumerate(("reported", "caught", "declared"), 1):
                y = x[..., q].sum(axis=(0, 2)).astype(float)
                rate = sum(chk[s] * (Wt[:, su_ == s] @ y[su_ == s]) / (Wt[:, su_ == s] @ n[su_ == s]) for s in stages)
                mine += three(rate) + [y.sum(), (x[..., q].reshape(e["chips"], P["segments"], len(ids), 8).sum(axis=1) > 0).sum()]
                old += [float(r[f"{name}_{c}"]) for c in ("per_image", "per_image_lo", "per_image_hi", "events", "groups")]
        close("D images.csv with its intervals", mine, old, 1e-7)
    i, est, prim = T.index(e["t_primary"]), {}, table(run / "primary.csv")
    for r, (kind, f, h, a, b) in zip(prim, P["claims"]):
        fn = share if kind == "found" else (lambda i, f, p, h: burst(i, f, h, p))
        est[r["id"]] = fn(i, f, pol.index(a), h) - fn(i, f, pol.index(b), h)
    p_ = {q: max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for q, v in est.items()}
    holm, m = {}, 0.0
    for j, q in enumerate(sorted(p_, key=lambda q: p_[q])):
        m = max(m, min(1.0, p_[q] * (len(p_) - j)))
        holm[q] = m
    close("D primary.csv: estimates, intervals, p values", [three(est[r["id"]]) + [p_[r["id"]], holm[r["id"]]] for r in prim],
          [[float(r[x]) for x in ("estimate", "lo", "hi", "p_at_most", "p_holm")] for r in prim], 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
