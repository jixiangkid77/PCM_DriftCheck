#!/usr/bin/env python3
"""Independent check of an E17.3 run, written from experiments/E17.3/E17_3_protocol.md and the plan; the experiment code is
not used. Arrays, faults and window sums are those of the check of E17.

  A  hashed inputs of the run
  C  three tiles on one new chip each: a renewal with every fault, and the windows in use, every age
  D  every table from the records of E17, E17.2 and this run, with intervals and the primary claims

    python experiments/E17.3/independent/e173_check.py --run results/E17.3/<runstamp> [--e172 results/E17.2/<runstamp>] [--e17 results/E17/<runstamp>]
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
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "E17" / "independent")]
import e17_check as c17  # noqa: E402
from e17_check import M, close, draws, line, ss, table  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

EVERY_GROUP = {"word_line_open", "word_line_break", "dac_7_1", "dac_7_0"}


def shrink(ms):
    return np.sqrt((ms + ms.mean(axis=-1, keepdims=True)) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--e172", default=None)
    ap.add_argument("--e17", default=None)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e, smoke = cfg["plan"], cfg["plan"]["e17_3"], cfg["plan"]["smoke"]
    r2 = Path(a_.e172).resolve() if a_.e172 else REPO / "results" / "E17.2" / P["e17_2_run"]
    r17 = Path(a_.e17).resolve() if a_.e17 else REPO / "results" / "E17" / P["e17_run"]
    p2, p17 = [json.loads((r / "config.json").read_text(encoding="utf-8"))["plan"] for r in (r2, r17)]
    e2, e17, nl, s17, T, B, faults = p2["e17_2"], p17["e17"], p17["e15"]["n_learn"], p17["e17"]["seed_base"], e["t"], e["n_boot"], P["faults"]
    names17, arm = [r[0] for r in p17["rules"]], [x[0] for x in p17["arms"]].index("timed")
    if not smoke:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    J = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bd, bu = J["blocks"]["dev"], J["blocks"]["use"]
    # C
    net, des = c17.Net(), np.load(r17 / "partial" / "design.npz")
    for b, c in ((1, e2["first_chip"]), (len(bu) // 2, e2["first_chip"] + 1), (len(bu) - 2, e2["first_chip"] + e2["chips"] - 1)):
        ln, r0, c0, cb = bu[b]
        d, U, Z, Z2 = c - e2["first_chip"], np.load(r2 / "partial" / f"chip_{c}.npz"), np.load(run / "records" / f"tile_{b}.npz"), np.load(r2 / "records" / f"tile_{b}.npz")
        A = c17.Tile(net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"use{b}"] / 255.0, (s17, 1, 1, b, c))
        fp, s0, n = c17.site(s17, b, c, A.R, A.K), shrink(Z2["ms"][:, 0, d]), [0, 0, 0, 0]
        g = fp["g"]
        for i, t in enumerate(T):
            i2, rng = e2["t"].index(t), ss(s17, 2, 1, b, c, e17["t"].index(t))
            Xt, X = U[f"store_{i2}_{b}"][nl:] / 255.0, U[f"use_{i2}_{b}"] / 255.0
            n1 = rng.standard_normal((2,) + A.gp.shape)
            n2 = e2["corr"] * n1 + math.sqrt(1 - e2["corr"] ** 2) * rng.standard_normal((2,) + A.gp.shape)
            probe, tests, use = A.state(t / 2, n1), A.state(t / 2, n2), A.state(t, rng.standard_normal((2,) + A.gp.shape))
            sound = {k: A.codes(x, S) for k, x, S in (("p", A.p[None], probe), ("t", Xt, tests), ("u", X, use))}

            def seen(k, x, S, f, q):
                """Scale of the input and residual of the group q['g'] with the fault f."""
                y, a, b_ = A.fault(x, S, f, q, *sound[k], None)
                return y.sum(axis=1) / A.p.sum(), (a - b_)[:, 0]
            x_c, x_s = A.parts(*sound["p"])
            P0 = (x_c - x_s)[0]
            x_c, x_s = A.parts(*sound["t"])
            ms0 = ((x_c - x_s - (Xt.sum(axis=1) / A.p.sum())[:, None] * P0) ** 2).mean(axis=0)
            for fi, f in enumerate(faults):
                a, r = seen("u", X, use, f, fp)
                ms = ms0.copy()
                for k in range(A.K) if f in EVERY_GROUP else (g,):
                    q = {**fp, "g": k}
                    Pk = seen("p", A.p[None], probe, f, q)[1][0]
                    at, rt = seen("t", Xt, tests, f, q)
                    ms[k] = np.mean((rt - at * Pk) ** 2)
                    Pf = Pk if k == g else (Pf if k > g else None)
                n[2], n[3] = n[2] + ms.size, n[3] + int((np.abs(ms - Z["ms"][i, d, fi]) > 1e-8 * np.maximum(1.0, ms)).sum())
                for v, (o, centre) in enumerate(((0, 0.0), (1, P0[g]), (1, Pf))):
                    mine, old = c17.three(((r - a * centre) / s0[o, g])[:, None])[:, 0, :2], Z["faulty"][v, i, d, :, fi]
                    n[0], n[1] = n[0] + mine.size, n[1] + int((np.abs(mine - old) > 1e-5 * np.maximum(np.abs(mine), 1e-3)).sum())
        line(f"C tile {b}, chip {c}: windows of the group with a fault, every age, fault and centre", n[0], n[1])
        line(f"C tile {b}, chip {c}: mean squares of the test inferences with the fault", n[2], n[3])
    # D
    sd, su, layer = [x[0].split(".")[0] for x in bd], [x[0].split(".")[0] for x in bu], [x[0] for x in bu]
    stages = [s for s in c17.STAGES if s in su]
    Wd, Wu, tw = draws(sd, B, e["seed_base"], 11, 0), draws(su, B, e["seed_base"], 11, 1), np.array([J["tiles"][x] / layer.count(x) for x in layer])
    old, new = [[dict(np.load(r / "records" / f"tile_{b}.npz")) for b in range(len(bu))] for r in (r2, run)]
    cals = [np.load(r17 / "records" / f"cal_{b}.npz")["cal"][arm] for b in range(len(bd))]

    def wq(v, own, W, q):
        k = np.argsort(v, kind="stable")
        v, own = v[k], own[k]
        out = np.empty(len(W))
        for r, w in enumerate(W):
            cum = np.cumsum(w[own])
            out[r] = v[np.argmax(cum >= q * cum[-1] - 1e-9)]
        return out
    lim = {}
    for o, u in ((0, "none_shrunk"), (1, "p1_shrunk")):
        for s in stages:
            ids = [b for b in range(len(bd)) if sd[b] == s]
            v = [cals[b][names17.index(u)] for b in ids]
            lim[o, s] = np.stack([wq(np.concatenate([x[..., j].ravel() for x in v]), np.concatenate([np.full(x[..., j].size, b) for x, b in zip(v, ids)]), Wd, 1 - e17["alpha_pair"])
                                  for j in (0, 1)], axis=1).astype(np.float32)
    centre, law = {r[0]: int(r[1] == "p1") for r in p2["rules"]}, {r[0]: r[2] == "law" for r in p2["rules"]}
    units = lambda x, k: np.stack([x[..., 0] / k, x[..., 1] / k ** 2], axis=-1).astype(np.float32)  # noqa: E731
    level = lambda x, q: np.maximum(x[..., 0] / q[0], np.sqrt(x[..., 1] / q[1]))  # noqa: E731
    val = {}
    for rule in P["rules"]:
        o = centre[rule]
        for i, t in enumerate(T):
            i2, factor = e2["t"].index(t), {}
            for s in stages:
                ids, v = [b for b in range(len(bu)) if su[b] == s], []
                for b in ids:
                    z = old[b]
                    k = np.repeat(z["rho"][o, 1, i2][:, None], z["ms"].shape[-1], axis=1) if law[rule] else shrink(z["ms"][o, i2]) / shrink(z["ms"][o, 0])
                    v.append(level(units(z["healthy"][o, i2].astype(float), k[:, None, :]), lim[o, s][0]).ravel())
                factor[s] = wq(np.concatenate(v), np.concatenate([np.full(x.size, b) for x, b in zip(v, ids)]), Wu, 1 - e["alpha_window"])
            for wi, when in enumerate(P["when"]):
                for fi, f in enumerate(faults):
                    h, m = np.empty((B + 1, len(bu))), np.empty((B + 1, len(bu)))
                    for b in range(len(bu)):
                        z, g = old[b], old[b]["group"]
                        n_ = np.arange(len(g))
                        ms = new[b]["ms"][i, :, fi] if when == "before" else z["ms"][o, i2]
                        k = z["rho"][o, 1, i2] if law[rule] else shrink(ms)[n_, g] / shrink(z["ms"][o, 0])[n_, g]
                        x = units(new[b]["faulty"][0 if o == 0 else 1 + wi, i, :, :, fi].astype(float), k[:, None]).reshape(-1, 2)
                        L = lim[o, su[b]]
                        one, back = np.unique(L, axis=0, return_inverse=True)
                        h[:, b] = np.array([((x[:, 0] > q[0]) | (x[:, 1] > q[1])).mean() for q in one])[back.ravel()]
                        y = np.sort(level(x, L[0]))
                        m[:, b] = 1 - np.searchsorted(y, factor[su[b]], side="right") / y.size
                    for how, v in (("t0", h), ("matched", m)):
                        val[rule, when, how, t, f] = (v * Wu * tw).sum(axis=1) / (Wu * tw).sum(axis=1)
                for how in ("t0", "matched"):
                    val[rule, when, how, t, "nine"] = np.mean([val[rule, when, how, t, f] for f in faults if f == "data_line_open" or f.startswith("adc_")], axis=0)
    ends = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    mine, tab = [], []
    for x in table(run / "detection.csv"):
        for how, k in (("t0", ""), ("matched", "matched_")):
            mine, tab = mine + ends(val[x["rule"], x["fault_present"], how, float(x["t_rel"]), x["fault"]]), tab + [float(x[k + c]) for c in ("tiles", "lo", "hi")]
    close("D detection.csv with its intervals", mine, tab, 2e-4, 2e-3)
    mine, tab = [], []
    for x in table(run / "nine.csv"):
        mine, tab = mine + ends(val[x["rule"], x["fault_present"], x["limits"], float(x["t_rel"]), "nine"]), tab + [float(x[c]) for c in ("nine_tiles", "lo", "hi")]
    close("D nine.csv with its intervals", mine, tab, 2e-4)
    sw, mine, tab = np.array([J["checks"][s] for s in stages], float), [], []
    for x in table(run / "groups.csv"):
        rule, i2 = x["rule"], e2["t"].index(float(x["t_rel"]))
        o, up = centre[rule], []
        for b in range(len(bu)):
            z = old[b]
            k = np.repeat(z["rho"][o, 1, i2][:, None], z["ms"].shape[-1], axis=1) if law[rule] else shrink(z["ms"][o, i2]) / shrink(z["ms"][o, 0])
            y, L = units(z["healthy"][o, i2].astype(float), k[:, None, :]), lim[o, su[b]][0]
            up.append((y > L).any(axis=-1))
        per = np.sort(np.concatenate([u.mean(axis=1).ravel() for u in up]))
        mean = lambda v: sum(np.mean([v[b] for b in range(len(bu)) if su[b] == s]) * w for s, w in zip(stages, sw)) / sw.sum()  # noqa: E731,B023
        mine += [per.size, np.mean(per == 0), np.mean(per > 0.05), np.mean(per > 0.5), per[-1], per[per.size - round(0.1 * per.size):].sum() / max(per.sum(), 1e-12),
                 mean([u.mean() for u in up]), mean([u.max(axis=2).mean() for u in up]), mean([1 - (1 - u.mean()) ** u.shape[2] for u in up])]
        tab += [float(x[c]) for c in ("groups", "never", "above_0.05", "above_0.5", "largest", "reports_from_top_tenth", "group_window", "tile_window", "tile_window_if_independent")]
    close("D groups.csv", mine, tab, 2e-6, 0.05)
    N = lambda r, w, f: val[r, w, "matched", e["t_primary"], f]  # noqa: E731
    est = {k: N("probe_law", "before", f) - N("probe_measured", "before", f) for k, f in (("P1", "nine"), ("P2", "adc_5_1"), ("P3", "checksum_device_stuck"))}
    est.update({k: N("probe_law", "before", f) - N("probe_law", "after", f) for k, f in (("P4", "data_line_open"), ("P5", "nine"))})
    p_ = {k: max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for k, v in est.items()}
    holm, m = {}, 0.0
    for n, k in enumerate(sorted(p_, key=lambda k: p_[k])):
        m = max(m, min(1.0, p_[k] * (len(p_) - n)))
        holm[k] = m
    prim = table(run / "primary.csv")
    close("D primary.csv: estimates and intervals", [ends(est[x["id"]]) for x in prim], [[float(x[c]) for c in ("estimate", "lo", "hi")] for x in prim], 2e-4)
    close("D primary.csv: p values", [[p_[x["id"]], holm[x["id"]]] for x in prim], [[float(x[c]) for c in ("p_at_most", "p_holm")] for x in prim], 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
