#!/usr/bin/env python3
"""Independent check of an E16.2 run, written from experiments/E16.2/E16_2_protocol.md and the plan; the experiment code is
not used. The array is that of the check of E16 with noisy conversions, line resistance and another checksum converter.

  A  hashed inputs of the run
  B  window decisions of two arrays under every condition: every rule, age, group and fault
  C  every table from the records, with intervals and the primary claims

    python experiments/E16.2/independent/e162_check.py --run results/E16.2/<runstamp> [--e17 results/E17/<runstamp>]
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
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "E17" / "independent"), str(REPO / "experiments" / "E16" / "independent")]
import e17_check as c17  # noqa: E402
from e17_check import close, draws, line, table  # noqa: E402
import e16_check as c16  # noqa: E402
from e141_check import to_code  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

FAULTS = c16.FAULTS
RULE = {"none_const": 0, "p1_shrunk": 1, "dig_p1_shrunk": 5}                 # position of the offset among E15's six


class Chip(c16.Chip):
    """Codes of the checksum columns in quarters of a data step, also for the converter of 8 bits."""
    kept = None

    def codes(self, y, col=None):
        c, g, o = self.c, self.gain, self.o
        if col is not None:
            g, o = g[col], o[col]
        v = y
        if "out_noise" in c:
            if col is None:
                self.kept = np.hstack([self.x.standard_normal((len(y), self.C)), self.x.standard_normal((len(y), self.K))])
            v = v + c["out_noise"] * self.q * (self.kept if col is None else self.kept[:, col])
        v = v * (self.sc * g)
        if "compress" in c:
            v = v * (1 - c["compress"] * (v / (128 * self.q)) ** 2)
        v = v + o
        last = (lambda u: 4 * to_code(u, self.q, 8)) if c.get("ck_bits") == 8 else (lambda u: to_code(u, self.q / 4, 10))
        if col is not None:
            return last(v) if col >= self.C else to_code(v, self.q, 8)
        return to_code(v[:, :self.C], self.q, 8), last(v[:, self.C:])

    def new_offsets(self):
        n = self.C + self.K
        self.o = self.c["offset"] * self.q * self.x.standard_normal(n) if "offset" in self.c else np.zeros(n)
        self.z0 = 0, 0
        if self.c.get("zero"):
            cd, ck = self.codes(np.zeros((self.c.get("zero_reads", 1), n)))
            self.z0 = ck.mean(axis=0)[None], self.total(cd).mean(axis=0)[None]

    def state(self, t, g):
        S = super().state(t, g)
        if "line" in self.c:
            R = self.gp.shape[0]
            k = np.arange(1, R + 1)
            r = self.c["line"] / ((self.gp.mean() + self.gn.mean()) / 2 * R * (R + 1) / 2)
            out = []
            for G, v in S:
                below = np.cumsum(k[:, None] * G, axis=0)                     # rows nearer to the converter share their own length
                beyond = G.sum(axis=0) - np.cumsum(G, axis=0)                 # rows farther away share this row's
                f = 1 - r * (below + k[:, None] * beyond)
                out.append((G * f, v * f * f))
            S = out
        return S

    def after(self, *a):
        v = super().after(*a)
        self.six = np.array([np.mean(x ** 2, axis=0) for x in v])
        return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--e17", default=None)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e16_2"]
    r17 = Path(a_.e17).resolve() if a_.e17 else REPO / "results" / "E17" / P["e17_run"]
    p17 = json.loads((r17 / "config.json").read_text(encoding="utf-8"))["plan"]
    nl, s17, seed, T = p17["e15"]["n_learn"], p17["e17"]["seed_base"], e["seed_base"], e["t"]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    J = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bl, cases, net, des = J["blocks"]["use"], [c[0] for c in P["conditions"]], c17.Net(), np.load(r17 / "partial" / "design.npz")
    lim = {(r["rule"], r["stage"]): (float(r["running_sum"]), float(r["sum_of_squares"])) for r in table(r17 / "limits.csv")
           if r["arm"] == p17["main"][0] and r["limits"] == "stage"}
    # B
    for b, c in ((2, 0), (len(bl) - 1, e["chips"] - 1)):
        ln, r0, c0, cb = bl[b]
        W, Xd = net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"use{b}"] / 255.0
        E, U, n = np.load(run / "records" / f"tile_{b}.npz"), np.load(r17 / "partial" / f"use_{c}.npz"), [0, 0, 0, 0]
        for ci in range(len(cases)):
            cond = {k: tuple(v) if isinstance(v, list) else v for k, v in P["conditions"][ci][1].items()}
            A = Chip(W, Xd, cond, c16.plan15.E15Config(), c16.plan_file.E16Config(), c16.ss(s17, 1, 1, b, c), c16.ss(seed, 1, b, c, ci), c16.E9Config().g_ref)
            f = c17.site(s17, b, c, 128, cb // 16)
            place, first = (f["g"], f["i1"], f["j1"], f["i8"], f["j8"], f["pol"]), None
            for i, t in enumerate(T):
                k17 = p17["e17"]["t"].index(t)
                gen, Xs, X = c17.ss(s17, 2, 1, b, c, k17), U[f"store_{k17}_{b}"] / 255.0, U[f"use_{k17}_{b}"] / 255.0
                kr = A.renewal(max(t / 2, 1.0), Xs[:nl], Xs[nl:], False, gen)
                six = A.six
                first = six if first is None else first
                S, kr = A.working(t, Xs[:nl], Xs[nl:], kr, gen)
                cd, ck, z = A.out(X, S, False, None)
                fk, fs = A.broken(X, S, False, z, cd, ck, place)
                x, s = A.net(cd, ck)
                h, bad = A.after(X, x, s, kr, None), A.after(X, fk, fs, kr, f["g"])
                for r, name in enumerate(P["rules"]):
                    o = RULE[name]
                    q = np.sqrt(np.full(len(six[o]), first[o].mean()) if name.endswith("const") else (six[o] + six[o].mean()) / 2)
                    l0, l1 = lim[name, ln.split(".")[0]]
                    for m, (u, s_, key) in enumerate(((h, q, "healthy"), (bad, q[f["g"]], "faulty"))):
                        v = c17.three(u[o] / s_)[..., :2]
                        v = np.maximum(v[..., 0] / l0, np.sqrt(v[..., 1] / l1))
                        n[2 * m] += v.size
                        n[2 * m + 1] += int((np.abs(v - E[key][ci, r, i, c]) > 1e-5 * np.maximum(v, 1e-3)).sum())
                A.dT, A.sc = 0.0, 1.0
        line(f"B tile {b}, chip {c}, {len(cases)} conditions: healthy groups", n[0], n[1])
        line(f"B tile {b}, chip {c}, {len(cases)} conditions: faults", n[2], n[3])
    # C
    su, layer = [x[0].split(".")[0] for x in bl], [x[0] for x in bl]
    stages, B = [s for s in c17.STAGES if s in su], e["n_boot"]
    Wt, recs = draws(su, B, seed, 11, 0), [dict(np.load(run / "records" / f"tile_{b}.npz")) for b in range(len(bl))]
    tw, ck = np.array([J["tiles"][n] / layer.count(n) for n in layer]), np.array([J["checks"][s] for s in stages], float)
    three = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    V, mine, old = {}, [], []
    for r in table(run / "rates.csv"):
        ci, ri, i = cases.index(r["condition"]), P["rules"].index(r["rule"]), T.index(float(r["t_rel"]))
        v = np.array([np.mean(z["healthy"][ci, ri, i] > 1) for z in recs])
        st = {s: (Wt[:, [x == s for x in su]] @ v[[x == s for x in su]]) / Wt[:, [x == s for x in su]].sum(axis=1) for s in stages}
        st["network"] = sum(st[s] * w for s, w in zip(stages, ck / ck.sum()))
        V[r["condition"], r["rule"], i] = st["network"]
        mine += three(st[r["part"]]) + [v.max() if r["part"] == "network" else max(y for y, z in zip(v, su) if z == r["part"])]
        old += [float(r[q]) for q in ("windows_reported", "lo", "hi", "largest_tile")]
    close("C rates.csv with its intervals", mine, old, 1e-8)
    D, mine, old = {}, [], []
    for r in table(run / "detection.csv"):
        ci, ri, i = cases.index(r["condition"]), P["rules"].index(r["rule"]), T.index(float(r["t_rel"]))
        fs = [f for f in FAULTS if f.startswith("adc") or f == "data_line_open"] if r["fault"] == "nine" else [r["fault"]]
        v = np.array([np.mean([np.mean(z["faulty"][ci, ri, i][..., FAULTS.index(f)] > 1) for f in fs]) for z in recs])
        D[r["condition"], r["rule"], i, r["fault"]] = (Wt @ (tw * v)) / (Wt @ tw)
        mine += three(D[r["condition"], r["rule"], i, r["fault"]])
        old += [float(r[q]) for q in ("tiles", "lo", "hi")]
    close("C detection.csv with its intervals", mine, old, 1e-8)
    prim, i, p_ = table(run / "primary.csv"), T.index(e["t_primary"]), {}
    est = {}
    for r in prim:
        c = next(c for c in cases if f", {c} minus base" in r["claim"])
        est[r["id"]] = D[c, "p1_shrunk", i, "nine"] - D["base", "p1_shrunk", i, "nine"] if r["claim"].startswith("nine") else V[c, "p1_shrunk", i] - V["base", "p1_shrunk", i]
    for k, v in est.items():
        p_[k] = max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean())))
    holm, m = {}, 0.0
    for n, k in enumerate(sorted(p_, key=lambda k: p_[k])):
        m = max(m, min(1.0, p_[k] * (len(p_) - n)))
        holm[k] = m
    close("C primary.csv: estimates, intervals, p values", np.concatenate([three(est[r["id"]]) + [p_[r["id"]], holm[r["id"]]] for r in prim]),
          np.concatenate([[float(r[c]) for c in ("estimate", "lo", "hi", "p_at_most", "p_holm")] for r in prim]), 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
