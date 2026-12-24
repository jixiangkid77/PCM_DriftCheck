#!/usr/bin/env python3
"""Independent check of an E16.1 run, written from experiments/E16.1/E16_1_protocol.md and the plan; the experiment code
is not used. The network is that of the independent check of E17, the array under a condition that of the check of E16.

  A  hashed inputs of the run
  B  tile inputs of one chip for every change of the images, first images
  C  window decisions of two arrays under every condition: every rule, age, group and fault
  D  every table from the records, with intervals and the primary claims

    python experiments/E16.1/independent/e161_check.py --run results/E16.1/<runstamp> [--e17 results/E17/<runstamp>]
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
from pcm_drift.provenance import same_version  # noqa: E402

FAULTS = c16.FAULTS
RULE = {"none_const": 0, "p1_shrunk": 1, "dig_p1_shrunk": 5}                 # position of the offset among E15's six


class Chip(c16.Chip):
    """Keeps the mean square per group of all six statistics at the last evaluation."""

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
    P, e = cfg["plan"], cfg["plan"]["e16_1"]
    r17 = Path(a_.e17).resolve() if a_.e17 else REPO / "results" / "E17" / P["e17_run"]
    p17 = json.loads((r17 / "config.json").read_text(encoding="utf-8"))["plan"]
    e17, plan, nl = p17["e17"], p17["e15"]["eval_runs"], p17["e15"]["n_learn"]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    J = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bl, T, seed, s17 = J["blocks"]["use"], e["t"], e["seed_base"], e17["seed_base"]
    cases = [c[0] for c in P["conditions"]] + P["images"]
    net = c17.Net()
    order = c17.ss(20261236, 1).permutation(len(net.y))
    cal, a = order[:500], e17["first_image"]
    use = order[a + e17["n_store"]:a + e17["n_store"] + e17["n_use"]]
    # B
    R, ti = c17.Ranges(net, cal, e17["n_store"]), len(T) - 1
    i17, seq, hw = e17["t"].index(T[ti]), (s17, 9, 1, 0), {}
    gain, G = c17.gain_of(R, c17.chip_state(net, seq, max(T[ti] / 2, 1.0), 1 + 2 * i17)), c17.chip_state(net, seq, T[ti], 2 + 2 * i17)
    net.run(net.x(use[:1]), net.plain(lambda n, v: hw.setdefault(n, net.cols(n, v)[1:])))
    pos = [(c17.ss(seed, 7, 0, b).integers(0, len(use) * hw[x[0]][0] * hw[x[0]][1] - plan[1] + 1, (plan[0], 1)) + np.arange(plan[1])).ravel() for b, x in enumerate(bl)]
    for kind in P["images"]:
        idx = np.full(50, use[0]) if kind == "repeat" else use[:50]
        x = net.img[idx].astype(np.float32)
        if kind in ("dim", "bright"):
            x = np.clip(x * {"dim": np.float32(0.7), "bright": np.float32(1.3)}[kind], 0, 255)
        if kind == "noisy":
            x = np.clip(x + np.float32(25) * np.array([c17.ss(seed, 8, i).standard_normal(x.shape[1:]) for i in idx], np.float32), 0, 255)
        x, rec, cnt = ((x / 255.0 - net.mean) / net.std).transpose(0, 3, 1, 2).astype(np.float32), np.load(run / "partial" / f"{kind}_0.npz"), [0, 0]

        def tap(n, inp):
            for b in [b for b in range(len(bl)) if bl[b][0] == n]:
                u, h, w = net.cols(n, inp)
                sel = np.nonzero(pos[b] < len(inp) * h * w)[0]
                mine = np.rint(np.clip(u[pos[b][sel], bl[b][1]:bl[b][1] + 128] / R.a[n], 0, 1) * 255)
                cnt[0], cnt[1] = cnt[0] + int((mine != rec[f"{T[ti]:g}_{b}"][sel]).sum()), cnt[1] + mine.size
        net.run(x, c17.analog(net, R, G, gain, tap))
        line(f"B chip 0, t/t0 {T[ti]:g}, images {kind}: tile inputs in the first 50 images", cnt[1], 0 if cnt[0] <= 0.06 * cnt[1] else cnt[0], f"[{cnt[0]} changed by rounding]")
    # C
    des = np.load(r17 / "partial" / "design.npz")
    lim = {(r["rule"], r["stage"]): (float(r["running_sum"]), float(r["sum_of_squares"])) for r in table(r17 / "limits.csv")
           if r["arm"] == p17["main"][0] and r["limits"] == "stage"}
    for b, c in ((1, 0), (len(bl) - 2, e["chips"] - 1)):
        ln, r0, c0, cb = bl[b]
        W, Xd = net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"use{b}"] / 255.0
        E, U = np.load(run / "records" / f"tile_{b}.npz"), np.load(r17 / "partial" / f"use_{c}.npz")
        n = [0, 0, 0, 0]
        for ci, case in enumerate(cases):
            j = ci if ci < len(P["conditions"]) else 0
            cond = {k: tuple(v) if isinstance(v, list) else v for k, v in P["conditions"][j][1].items()}
            Z = np.load(run / "partial" / f"{case}_{c}.npz") if case in P["images"] else None
            A = Chip(W, Xd, cond, c16.plan15.E15Config(), c16.plan_file.E16Config(), c16.ss(s17, 1, 1, b, c), c16.ss(seed, 1, b, c, j), c16.E9Config().g_ref)
            f = c17.site(s17, b, c, 128, cb // 16)
            place, first = (f["g"], f["i1"], f["j1"], f["i8"], f["j8"], f["pol"]), None
            for i, t in enumerate(T):
                k17 = e17["t"].index(t)
                gen, Xs = c17.ss(s17, 2, 1, b, c, k17), U[f"store_{k17}_{b}"] / 255.0
                X = (U[f"use_{k17}_{b}"] if Z is None else Z[f"{t:g}_{b}"]) / 255.0
                kr = A.renewal(max(t / 2, 1.0), Xs[:nl], Xs[nl:], False, gen)
                six = A.six
                first = six if first is None else first
                S, kr = A.working(t, Xs[:nl], Xs[nl:], kr, gen)
                if cond.get("renew"):
                    six = A.six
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
        line(f"C tile {b}, chip {c}, {len(cases)} conditions: healthy groups", n[0], n[1])
        line(f"C tile {b}, chip {c}, {len(cases)} conditions: faults", n[2], n[3])
    # D
    su, layer = [x[0].split(".")[0] for x in bl], [x[0] for x in bl]
    stages, B = [s for s in c17.STAGES if s in su], e["n_boot"]
    Wt, recs = draws(su, B, seed, 11, 0), [dict(np.load(run / "records" / f"tile_{b}.npz")) for b in range(len(bl))]
    tw, ck = np.array([J["tiles"][n] / layer.count(n) for n in layer]), np.array([J["checks"][s] for s in stages], float)
    three = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    V, mine, old, tab = {}, [], [], {}
    for r in table(run / "rates.csv"):
        tab[r["condition"], r["rule"], float(r["t_rel"]), r["part"]] = r
    for ci, case in enumerate(cases):
        for ri, name in enumerate(P["rules"]):
            for i, t in enumerate(T):
                v = np.array([np.mean(z["healthy"][ci, ri, i] > 1) for z in recs])
                st = {s: (Wt[:, [x == s for x in su]] @ v[[x == s for x in su]]) / Wt[:, [x == s for x in su]].sum(axis=1) for s in stages}
                st["network"] = sum(st[s] * w for s, w in zip(stages, ck / ck.sum()))
                V[case, name, i] = st["network"]
                for s, x in st.items():
                    r = tab[case, name, t, s]
                    mine += three(x) + [v.max() if s == "network" else max(y for y, z in zip(v, su) if z == s)]
                    old += [float(r[q]) for q in ("windows_reported", "lo", "hi", "largest_tile")]
    close("D rates.csv with its intervals", mine, old, 1e-8)
    mine, old = [], []
    for r in table(run / "detection.csv"):
        ci, ri, i = cases.index(r["condition"]), P["rules"].index(r["rule"]), T.index(float(r["t_rel"]))
        fs = [f for f in FAULTS if f.startswith("adc") or f == "data_line_open"] if r["fault"] == "nine" else [r["fault"]]
        v = np.array([np.mean([np.mean(z["faulty"][ci, ri, i][..., FAULTS.index(f)] > 1) for f in fs]) for z in recs])
        mine += three((Wt @ (tw * v)) / (Wt @ tw))
        old += [float(r[q]) for q in ("tiles", "lo", "hi")]
    close("D detection.csv with its intervals", mine, old, 1e-8)
    prim, i, p_ = table(run / "primary.csv"), T.index(e["t_primary"]), {}
    who = {r["id"]: next(c for c in cases if f", {c} minus base" in r["claim"]) for r in prim}
    est = {k: V[c, "p1_shrunk", i] - V["base", "p1_shrunk", i] for k, c in who.items()}
    for k, v in est.items():
        p_[k] = max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean())))
    holm, m = {}, 0.0
    for n, k in enumerate(sorted(p_, key=lambda k: p_[k])):
        m = max(m, min(1.0, p_[k] * (len(p_) - n)))
        holm[k] = m
    close("D primary.csv: estimates, intervals, p values", np.concatenate([three(est[r["id"]]) + [p_[r["id"]], holm[r["id"]]] for r in prim]),
          np.concatenate([[float(r[c]) for c in ("estimate", "lo", "hi", "p_at_most", "p_holm")] for r in prim]), 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
