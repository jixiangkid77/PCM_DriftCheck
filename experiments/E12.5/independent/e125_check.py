#!/usr/bin/env python3
"""Independent check of an E12.5 run, written from experiments/E12.5/E12_5_protocol.md and the plan; the experiment code is
not used. Arrays, renewals and faults are those of the checks of E17 and E12.3.

  A  hashed inputs of the run
  B  two arrays: counts without a fault, faults that stay and errors that end under every policy
  C  every table from the records, with intervals and the primary claims

    python experiments/E12.5/independent/e125_check.py --run results/E12.5/<runstamp> [--e17 results/E17/<runstamp>]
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
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / n / "independent") for n in ("E17", "E12.3", "E12.4")]
import e17_check as c17  # noqa: E402
from e17_check import M, close, draws, line, ss, table  # noqa: E402
from e123_check import World, fault_codes  # noqa: E402
from e124_check import groups, moved, reports  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

OF = {"p1_shrunk": "p1", "dig_p1_shrunk": "dig_p1"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--e17", default=None)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e12_5"]
    res = REPO / "results"
    r17, r123, r124 = Path(a_.e17).resolve() if a_.e17 else res / "E17" / P["e17_run"], res / "E12.3" / P["e12_3_run"], res / "E12.4" / P["e12_4_run"]
    p17, p123, p124 = (json.loads((r / "config.json").read_text(encoding="utf-8"))["plan"] for r in (r17, r123, r124))
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    seed, s17, T, T17, nl, pol = e["seed_base"], p17["e17"]["seed_base"], e["t"], p17["e17"]["t"], p17["e15"]["n_learn"], P["policies"]
    s3, s4 = (20261249, 20261249) if P["smoke"] else (p123["e12_3"]["seed_base"], p124["e12_4"]["seed_base"])
    corr = {a[0]: a[2] for a in p17["arms"]}[p17["main"][0]]
    J = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bu = J["blocks"]["use"]
    su = [b[0].split(".")[0] for b in bu]
    stages = [s for s in c17.STAGES if s in su]
    lim = {(r["rule"], r["stage"]): [float(r[c]) for c in ("running_sum", "sum_of_squares", "one_inference")] for r in table(r17 / "limits.csv")
           if r["arm"] == p17["main"][0] and r["limits"] == "stage"}
    ta, tb = ({r["stage"]: r for r in table(r / "tolerances.csv")} for r in (r123, r124))
    N, nv = p17["e15"]["eval_runs"][0] * p17["e15"]["eval_runs"][1], e["n_verify"]
    net, des = c17.Net(), np.load(r17 / "partial" / "design.npz")
    # B
    nb = {"counts without a fault": [0, 0], "faults that stay": [0, 0], "errors that end": [0, 0]}
    for b, d in ((0, 0), (len(bu) - 1, e["fault_chips"] - 1)):
        W, U, F = World(net, des, bu, "use", b, d, s17), np.load(r17 / "partial" / f"use_{d}.npz"), np.load(run / "records" / f"tile_{b}.npz")
        A, st, g = W.A, W.st, W.fp["g"]
        r0, c3 = ss(s3, 4, b, d), p123["e12_3"]
        r0.integers(0, c3["period_check"], A.K), r0.integers(0, c3["period_probe"]), [r0.integers(0, w) for w in c3["bit_windows"]]
        onset, rs = int(r0.integers(0, 1000)), ss(seed, 4, b, d)
        starts = [rs.integers(0, 1000 - L + 1, 8) + 1000 * np.arange(8) for L in P["bursts"]]
        begin = [int((ss(s4, 5, b, d) if q == 100 else ss(seed, 5, b, d, q)).integers(q)) for q in P["intervals"]]
        one, many, far = float(ta[st]["one"]), float(ta[st]["many"]), float(tb[st]["move"])
        for i, t in enumerate(T):
            i17, rng = T17.index(t), ss(s3, 3, b, d, ([1.0, 1e4] if P["smoke"] else c3["t"]).index(t))
            Xs, X = U[f"store_{i17}_{b}"] / 255.0, U[f"use_{i17}_{b}"] / 255.0
            k = W.renew(max(t / 2, 1.0), Xs[:nl], Xs[nl:], rng, corr)
            S = A.state(t, rng.standard_normal((2,) + A.gp.shape))

            def codes(X_, f):
                cd, ck = A.codes(X_, S)
                if f is None:
                    return cd, ck
                j = g * M + W.fp["j1"]
                if f[:4] == "flip":
                    u = cd[:, j].astype(int) % 256
                    w = 2 ** int(f[5])
                    u = np.where((u // w) % 2 == 1, u - w, u + w)
                    cd = cd.copy()
                    cd[:, j] = np.where(u >= 128, u - 256, u)
                    return cd, ck
                Xf, cf, _ = A.fault(X_, S, f, W.fp, cd, ck, None)
                cd1, ck1 = cd.copy(), ck.copy()
                ck1[:, g] = np.rint(cf[:, 0] * 4 / A.q)
                cd1[:, g * M:g * M + M] = fault_codes(A, Xf, S, f, W.fp, cd)
                return cd1, ck1

            def see(f):
                cd, ck = codes(X, f)
                parts = A.parts(cd, ck)
                z = {r: A.z(o, X, *parts, k, slice(None)) / np.sqrt((k["ms"][o] + k["ms"][o].mean()) / 2) for r, o in OF.items()}
                hit = moved(W, codes(A.p[None], f)[0][0], k) > far
                for ref in P["references"]:
                    u = ref
                    if f and f[:3] == "adc":
                        u = int(c17.set_bit(np.array([ref]), int(f[4]), int(f[6]))[0])
                    if f and f[:4] == "flip":
                        u = ref + 5                                           # any change of more than 4 steps
                    hit[g] = hit[g] or abs({"offset_8": ref + 8, "data_dead": 0}.get(f, u) - ref) > 4
                return z, W.err(X, cd, ck, k["kap"]) ** 2, hit

            def play(v, h, gg, on):
                cols = groups(A)[gg]
                E, er, out = np.where(on[:, None], v[1][:, cols], h[1][:, cols]), k["e"][cols], []

                def after(j):
                    j = min(j + 1, N - nv)
                    return bool((np.sqrt(E[j:j + nv].mean(axis=0)) > many * er).any())
                for r in OF:
                    z = np.where(on, v[0][r][:, gg], h[0][r][:, gg])
                    a = [(j, after(j), nv) for j in reports(z, lim[r, st])]
                    out += [a, a + [(int(j), bool((np.sqrt(E[j]) > one * er).any()), 0) for j in np.nonzero(np.abs(z) > lim[r, st][2])[0]]]
                for q, s0 in zip(P["intervals"], begin):
                    out.append([(j, after(j), nv) for j in range(s0, N, q) if (v[2][gg] if on[j] else h[2][gg])])
                return out
            h = see(None)
            for gg in range(A.K):
                for p, r in enumerate(play(h, h, gg, np.ones(N, bool))):
                    mine = [sum(x[2] > 0 for x in r), sum(x[2] == 0 for x in r), sum(x[1] for x in r)]
                    nb["counts without a fault"][0] += 3
                    nb["counts without a fault"][1] += int((np.array(mine) != np.r_[F["reports"][i, d, p, gg], F["caught"][i, d, p, gg]]).sum())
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
                            for si, s0 in enumerate(starts[li]):
                                nb["errors that end"][0] += 1
                                nb["errors that end"][1] += any(s0 <= x[0] < s0 + L and x[1] for x in r) != bool(F["burst"][i, d, P["burst_faults"].index(f), li, si, p])
    for what, (n, bad) in nb.items():
        line(f"B {what}: every policy for two arrays", n, bad)
    # C
    B, layer = e["n_boot"], [b[0] for b in bu]
    Wt, su_ = draws(su, B, seed, 11, 0), np.array(su)
    tw, chk = np.array([J["tiles"][n] / layer.count(n) for n in layer]), {s: float(J["checks"][s]) for s in stages}
    three = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    R = [dict(np.load(run / "records" / f"tile_{b}.npz")) for b in range(len(bu))]
    tiled = lambda v: ((Wt * tw) @ v) / (Wt * tw).sum(axis=1)  # noqa: E731
    image = lambda v: sum(chk[s] * (Wt[:, su_ == s] @ v[su_ == s]) / Wt[:, su_ == s].sum(axis=1) for s in stages)  # noqa: E731
    mine, old = [], []
    for r in table(run / "cost.csv"):
        i, p, name = T.index(float(r["t_rel"])), pol.index(r["policy"]), r["policy"]
        n8, n1 = (np.array([z["reports"][i, :, p, :, q].mean() / N for z in R]) for q in (0, 1))
        got = np.array([z["caught"][i, :, p].mean() / N for z in R])
        every = image(8 * n8 + n1)[0] / sum(chk.values())
        mine += [1.0 if name[:6] == "online" else 48 / int(name[6:]) if name[:5] == "tests" else 0.0,
                 {"o": 3.0, "d": 131.0, "t": 0.0}[name[0]] + every * 17 * 128] + three(image(n8 + n1)) + three(image(got))
        old += [float(v) for v in list(r.values())[2:]]
    close("C cost.csv with its intervals", mine, old, 1e-8)
    share = lambda i, f, p, h: tiled(np.array([np.mean([0 <= x <= h for x in z["t_caught"][i, :, P["faults"].index(f), pol.index(p)]]) for z in R]))  # noqa: E731
    burst = lambda i, f, L, p: tiled(np.array([z["burst"][i, :, P["burst_faults"].index(f), P["bursts"].index(L), :, pol.index(p)].mean() for z in R]))  # noqa: E731
    mine, old = [], []
    for r in table(run / "found.csv"):
        for h in e["horizon"]:
            mine, old = mine + three(share(T.index(float(r["t_rel"])), r["fault"], r["policy"], h)), old + [float(r[f"caught_{h}{x}"]) for x in ("", "_lo", "_hi")]
    close("C found.csv with its intervals", mine, old, 1e-8)
    mine, old = [], []
    for r in table(run / "bursts.csv"):
        mine, old = mine + three(burst(T.index(float(r["t_rel"])), r["fault"], int(r["inferences"]), r["policy"])), old + [float(r[x]) for x in ("caught", "lo", "hi")]
    close("C bursts.csv with its intervals", mine, old, 1e-8)
    i, est, prim = T.index(e["t_primary"]), {}, table(run / "primary.csv")
    for r in prim:
        w = r["claim"].replace(",", "").split()                               # fault, caught within | present for, h, inferences, a, minus, b
        q, h, a, b = share if w[1] == "caught" else (lambda i, f, p, h: burst(i, f, h, p)), int(w[3]), w[5], w[7]
        est[r["id"]] = q(i, w[0], a, h) - q(i, w[0], b, h)
    p_ = {q: max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for q, v in est.items()}
    holm, m = {}, 0.0
    for j, q in enumerate(sorted(p_, key=lambda q: p_[q])):
        m = max(m, min(1.0, p_[q] * (len(p_) - j)))
        holm[q] = m
    close("C primary.csv: estimates, intervals, p values", [three(est[r["id"]]) + [p_[r["id"]], holm[r["id"]]] for r in prim],
          [[float(r[x]) for x in ("estimate", "lo", "hi", "p_at_most", "p_holm")] for r in prim], 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
