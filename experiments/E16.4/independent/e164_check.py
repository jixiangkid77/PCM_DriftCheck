#!/usr/bin/env python3
"""Independent check of an E16.4 run, written from experiments/E16.4/E16_4_protocol.md and the plan; the experiment code is not
used. The array under a condition is that of the check of E16.2.

  A  hashed inputs of the run
  B  mean squares and window values of two tiles on one chip each under every condition, age and fault
  C  every table from the records, with intervals and the primary claims

    python experiments/E16.4/independent/e164_check.py --run results/E16.4/<runstamp>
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
sys.path[:0] = [str(REPO / "src")] + [str(REPO / "experiments" / x / "independent") for x in ("E17", "E16", "E16.2")]
import e17_check as c17  # noqa: E402
from e17_check import close, draws, line, table  # noqa: E402
import e16_check as c16  # noqa: E402
from e162_check import RULE, Chip  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

FAULTS, P1 = c16.FAULTS, RULE["p1_shrunk"]
NINE = [i for i, f in enumerate(FAULTS) if f.startswith("adc") or f == "data_line_open"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e16_4"]
    r17, r172, T, B = REPO / "results" / "E17" / P["e17_run"], REPO / "results" / "E17.2" / P["e17_2_run"], e["t"], e["n_boot"]
    p17, t172 = json.loads((r17 / "config.json").read_text(encoding="utf-8"))["plan"], json.loads((r172 / "config.json").read_text(encoding="utf-8"))["plan"]["e17_2"]["t"]
    nl, s17, names = p17["e15"]["n_learn"], p17["e17"]["seed_base"], [c[0] for c in P["conditions"]]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    J = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bl, ids = J["blocks"]["use"], P["tiles"]
    net, des = c17.Net(), np.load(r17 / "partial" / "design.npz")
    lim = {r["stage"]: (float(r["running_sum"]), float(r["sum_of_squares"])) for r in table(r17 / "limits.csv") if (r["arm"], r["limits"], r["rule"]) == (p17["main"][0], "stage", "p1_shrunk")}
    # B
    for b, c in ((ids[1], 0), (ids[-1], e["chips"] - 1)):
        ln, r0, c0, cb = bl[b]
        W, Xd, U, E = net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"use{b}"] / 255.0, np.load(r17 / "partial" / f"use_{c}.npz"), np.load(run / "records" / f"tile_{b}.npz")
        n, ms, l0, l1 = [0, 0, 0, 0], [], *lim[ln.split(".")[0]]
        for ci, (_, cond) in enumerate(P["conditions"]):
            A = Chip(W, Xd, {k: tuple(v) if isinstance(v, list) else v for k, v in cond.items()}, c16.plan15.E15Config(), c16.plan_file.E16Config(), c16.ss(s17, 1, 1, b, c), c16.ss(e["seed_base"], 1, b, c, ci), c16.E9Config().g_ref)
            f = c17.site(s17, b, c, 128, cb // 16)
            for i, t in enumerate(T):
                k17 = p17["e17"]["t"].index(t)
                gen, Xs, X = c17.ss(s17, 2, 1, b, c, k17), U[f"store_{k17}_{b}"] / 255.0, U[f"use_{k17}_{b}"] / 255.0
                k = A.renewal(max(t / 2, 1.0), Xs[:nl], Xs[nl:], False, gen)
                six = A.six[P1]
                ms.append(six)
                S, k = A.working(t, Xs[:nl], Xs[nl:], k, gen)
                cd, ck, z = A.out(X, S, False, None)
                fk, fs = A.broken(X, S, False, z, cd, ck, (f["g"], f["i1"], f["j1"], f["i8"], f["j8"], f["pol"]))
                q = np.sqrt((six + six.mean()) / 2)
                for m, (u, s_, key) in enumerate(((A.after(X, *A.net(cd, ck), k, None), q, "healthy"), (A.after(X, fk, fs, k, f["g"]), q[f["g"]], "faulty"))):
                    v = c17.three(u[P1] / s_)[..., :2]
                    v = np.maximum(v[..., 0] / l0, np.sqrt(v[..., 1] / l1))
                    n[2 * m], n[2 * m + 1] = n[2 * m] + v.size, n[2 * m + 1] + int((np.abs(v - E[key][ci, i, c]) > 1e-5 * np.maximum(v, 1e-3)).sum())
                A.dT, A.sc = 0.0, 1.0
        close(f"B tile {b}, chip {c}: mean squares at the last renewal", np.array(ms).reshape(len(names), len(T), -1), E["ms"][:, :, c], 1e-8)
        line(f"B tile {b}, chip {c}: healthy groups, every condition and age", n[0], n[1])
        line(f"B tile {b}, chip {c}: faults, every condition and age", n[2], n[3])
    # C
    su, layer = np.array([bl[b][0].split(".")[0] for b in ids]), [bl[b][0] for b in ids]
    stages = [s for s in c17.STAGES if s in su]
    Wt, tw, ck = draws(list(su), B, e["seed_base"], 11, 0), np.array([J["tiles"][n] / layer.count(n) for n in layer]), np.array([J["checks"][s] for s in stages], float)
    recs, arm = [np.load(run / "records" / f"tile_{b}.npz") for b in ids], [x[0] for x in p17["arms"]].index(p17["main"][0])
    recs = [{k: z[k] for k in z.files} for z in recs]
    law = [np.load(r172 / "records" / f"law_{b}.npz")["rho17"][arm][1, 1][[t172.index(t) for t in T]][:, :e["chips"]] for b in ids]
    three = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    width = lambda m: np.sqrt((m + m.mean(axis=-1, keepdims=True)) / 2)  # noqa: E731
    keep = {}

    def values(name, w, i):
        if (name, w, i) not in keep:
            ci, h, d = names.index(name), [], []
            for z, r in zip(recs, law):
                f = np.ones(z["ms"].shape[2:]) if w == "measured" else width(z["ms"][ci, i]) / width(z["ms"][ci, 0]) / r[i][:, None]
                h.append((z["healthy"][ci, i].astype(float) * f[:, None] > 1).mean())
                d.append((z["faulty"][ci, i].astype(float) * np.array([f[c, g] for c, g in enumerate(z["group"])])[:, None, None] > 1).mean(axis=(0, 1)))
            keep[name, w, i] = np.array(h), np.array(d)
        return keep[name, w, i]

    def rate(name, w, i):
        h = values(name, w, i)[0]
        st = {q: (Wt * h)[:, su == q].sum(axis=1) / Wt[:, su == q].sum(axis=1) for q in stages}
        return {**st, "network": sum(st[q] * x for q, x in zip(stages, ck / ck.sum()))}

    def found(name, w, i, f):
        d = values(name, w, i)[1][:, NINE if f == "nine" else [FAULTS.index(f)]].mean(axis=1)
        return (Wt @ (tw * d)) / (Wt @ tw)
    key = lambda r: (r["new_in_every_input"], r["width"], T.index(float(r["t_rel"])))  # noqa: E731
    R, D = table(run / "rates.csv"), table(run / "detection.csv")
    close("C rates.csv with its intervals", np.concatenate([three(rate(*key(r))[r["part"]]) for r in R]), [float(r[q]) for r in R for q in ("windows_reported", "lo", "hi")], 2e-6)
    close("C detection.csv with its intervals", np.concatenate([three(found(*key(r), r["fault"])) for r in D]), [float(r[q]) for r in D for q in ("tiles", "lo", "hi")], 2e-4)
    i = T.index(e["t_primary"])
    est = {"P1": rate("all", "law", i)["network"] - rate("state", "law", i)["network"], "P2": found("all", "law", i, "nine") - found("state", "law", i, "nine")}
    p_ = {k: max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for k, v in est.items()}
    lo = min(p_, key=lambda k: p_[k])
    holm = {k: min(1.0, 2 * p_[lo]) if k == lo else max(min(1.0, 2 * p_[lo]), p_[k]) for k in p_}
    prim = table(run / "primary.csv")
    close("C primary.csv: estimates, intervals, p values", [three(est[r["id"]]) + [p_[r["id"]], holm[r["id"]]] for r in prim], [[float(r[c]) for c in ("estimate", "lo", "hi", "p_at_most", "p_holm")] for r in prim], 2e-4)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
