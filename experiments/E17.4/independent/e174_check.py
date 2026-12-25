#!/usr/bin/env python3
"""Independent check of an E17.4 run, written from experiments/E17.4/E17_4_protocol.md and the plan; the experiment code is
not used. Arrays, faults and window sums are those of the check of E17.

  A  hashed inputs of the run
  C  exact equality in three tiles on one new chip each, every age and fault
  D  every table from the records of E17, E17.2 and this run, with intervals and the primary claims

    python experiments/E17.4/independent/e174_check.py --run results/E17.4/<runstamp> [--e172 results/E17.2/<runstamp>] [--e17 results/E17/<runstamp>]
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
from e17_check import close, draws, line, ss, table  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

WHAT = {"sound groups, inferences reported": "differ", "sound groups, mean of the residual in steps, at most 1": "bound",
        "sound groups, mean magnitude of the residual in steps": "size", "nine faults, inferences reported": "nine"}


def shrink(ms):
    return np.sqrt((ms + ms.mean(axis=-1, keepdims=True)) / 2)


def follow(q, keep, m):
    """Online estimate that each window of q (first axis) is compared with, and the one after the last window."""
    seen = []
    for v in q:
        seen.append(m)
        m = keep * m + (1 - keep) * v
    return np.array(seen), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--e172", default=None)
    ap.add_argument("--e17", default=None)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e, smoke = cfg["plan"], cfg["plan"]["e17_4"], cfg["plan"]["smoke"]
    r2 = Path(a_.e172).resolve() if a_.e172 else REPO / "results" / "E17.2" / P["e17_2_run"]
    r17 = Path(a_.e17).resolve() if a_.e17 else REPO / "results" / "E17" / P["e17_run"]
    p2, p17 = [json.loads((r / "config.json").read_text(encoding="utf-8"))["plan"] for r in (r2, r17)]
    e2, e17, nl, s17, T, B, faults = p2["e17_2"], p17["e17"], p17["e15"]["n_learn"], p17["e17"]["seed_base"], e["t"], e["n_boot"], P["faults"]
    names17, arm = [r[0] for r in p17["rules"]], [x[0] for x in p17["arms"]].index("timed")
    nine = [i for i, f in enumerate(faults) if f == "data_line_open" or f.startswith("adc_")]
    if not smoke:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    J = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bd, bu = J["blocks"]["dev"], J["blocks"]["use"]
    # C
    net, des = c17.Net(), np.load(r17 / "partial" / "design.npz")
    for b, c in ((2, e2["first_chip"]), (len(bu) // 2 - 3, e2["first_chip"] + 1), (len(bu) - 1, e2["first_chip"] + e2["chips"] - 1)):
        ln, r0, c0, cb = bu[b]
        d, U, Z = c - e2["first_chip"], np.load(r2 / "partial" / f"chip_{c}.npz"), np.load(run / "records" / f"tile_{b}.npz")
        A = c17.Tile(net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"use{b}"] / 255.0, (s17, 1, 1, b, c))
        fp, n = c17.site(s17, b, c, A.R, A.K), [0, 0, 0, 0]
        for i, t in enumerate(T):
            i2, rng = e2["t"].index(t), ss(s17, 2, 1, b, c, e17["t"].index(t))
            X, n1 = U[f"use_{i2}_{b}"] / 255.0, rng.standard_normal((2,) + A.gp.shape)
            n1 = e2["corr"] * n1 + math.sqrt(1 - e2["corr"] ** 2) * rng.standard_normal((2,) + A.gp.shape)       # the two reads of the renewal
            S = A.state(t, rng.standard_normal((2,) + A.gp.shape))
            cd, ck = A.codes(X, S)
            a, s = [v / A.q for v in A.parts(cd, ck)]
            for mine, old in (((np.rint(a) != np.rint(s)).mean(axis=0), Z["differ"][i, d]), (np.abs(a - s).mean(axis=0), Z["size"][i, d])):
                n[0], n[1] = n[0] + mine.size, n[1] + int((np.abs(mine - old) > 2.5e-4).sum())
            for fi, f in enumerate(faults):
                if f.startswith("flip"):
                    at = np.arange(len(X) // 100) * 100
                    _, a, s = A.fault(X, S, f, fp, cd, ck, at)
                    all_ = A.fault(X, S, f, fp, cd, ck, np.arange(len(X)))
                    ok = any(abs(float((np.rint(u / A.q) != np.rint(v / A.q)).mean()) - Z["faulty"][i, d, fi]) <= 2.5e-4 for u, v in ((a, s), all_[1:]))
                else:
                    _, a, s = A.fault(X, S, f, fp, cd, ck, None)
                    ok = abs(float((np.rint(a / A.q) != np.rint(s / A.q)).mean()) - Z["faulty"][i, d, fi]) <= 2.5e-4
                n[2], n[3] = n[2] + 1, n[3] + int(not ok)
        line(f"C tile {b}, chip {c}: exact equality and size of the residual, sound groups, every age", n[0], n[1])
        line(f"C tile {b}, chip {c}: exact equality, group with a fault, every age and fault", n[2], n[3])
    # D
    sd, su, layer = [x[0].split(".")[0] for x in bd], [x[0].split(".")[0] for x in bu], [x[0] for x in bu]
    stages = [s for s in c17.STAGES if s in su]
    of = {s: [b for b in range(len(bu)) if su[b] == s] for s in stages}
    Wd, Wu, tw = draws(sd, B, e["seed_base"], 11, 0), draws(su, B, e["seed_base"], 11, 1), np.array([J["tiles"][x] / layer.count(x) for x in layer])
    sw = np.array([J["checks"][s] for s in stages], float)
    sw /= sw.sum()
    old, new = [[dict(np.load(r / "records" / f"tile_{b}.npz")) for b in range(len(bu))] for r in (r2, run)]
    cals = [np.load(r17 / "records" / f"cal_{b}.npz")["cal"][arm] for b in range(len(bd))]
    per = p17["e15"]["window"]

    def wq(v, own, W, q):
        k = np.argsort(v, kind="stable")
        v, own = v[k], own[k]
        out = np.empty(len(W))
        for r, w in enumerate(W):
            cum = np.cumsum(w[own])
            out[r] = v[np.argmax(cum >= q * cum[-1] - 1e-9)]
        return out

    def over(x, width, tile):
        """Second pass of the online width through chips x windows x groups x 2: statistics over it, estimates at its start."""
        keep = (1 - 1 / width) ** per
        q = np.moveaxis(x[..., 1], 1, 0)
        q = np.repeat(q.mean(axis=2, keepdims=True), q.shape[2], axis=2) if tile else q
        start = follow(q, keep, np.ones(q.shape[1:]))[1]
        m = np.moveaxis(follow(q, keep, start)[0], 0, 1)
        return np.stack([x[..., 0] / np.sqrt(m), x[..., 1] / m], axis=-1), start

    level = lambda x, q: np.maximum(x[..., 0] / q[0], np.sqrt(x[..., 1] / q[1]))  # noqa: E731
    ends = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    phases = {k: (min(a, old[0]["faulty"].shape[3] // 2), min(b, old[0]["faulty"].shape[3])) for k, (a, b) in P["phases"].items()}
    val, net_, curve = {}, {}, {}
    for rule, off, width in P["rules"]:
        o, online, lim = int(off == "p1"), isinstance(width, list), {}
        for s in stages:
            ids = [b for b in range(len(bd)) if sd[b] == s]
            v = [cals[b][names17.index(("none", "p1")[o] + "_shrunk")][..., :2].astype(float) for b in ids]
            v = [over(x, width[1], width[0] == "tile")[0] for x in v] if online else v
            own = np.concatenate([np.full(x[..., 0].size, b) for x, b in zip(v, ids)])
            lim[s] = np.stack([wq(np.concatenate([x[..., j].ravel() for x in v]), own, Wd, 1 - e17["alpha_pair"]) for j in (0, 1)], axis=1).astype(np.float32)
        for i, t in enumerate(T):
            i2, H, F = e2["t"].index(t), [], []
            for z in old:
                x, y, g = z["healthy"][o, i2, ..., :2].astype(float), z["faulty"][o, i2, ..., :2].astype(float), z["group"]
                n_ = np.arange(len(g))
                if online:
                    H.append(over(x, width[1], width[0] == "tile"))
                    x, start = H.pop()
                    keep, yq = (1 - 1 / width[1]) ** per, np.moveaxis(y[..., 1], 1, 0)
                    if width[0] == "tile":
                        others = z["healthy"][o, i2, ..., 1].astype(float)
                        others = np.stack([np.delete(others[k], g[k], axis=1).sum(axis=1) for k in n_], axis=1)[..., None]
                        yq = (others + yq) / z["ms"].shape[-1]
                    m = np.moveaxis(follow(yq, keep, np.repeat(start[n_, g][:, None], y.shape[2], axis=1))[0], 0, 1)
                    y = np.stack([y[..., 0] / np.sqrt(m), y[..., 1] / m], axis=-1)
                elif width == "law":
                    k = z["rho"][o, 1, i2]
                    x = np.stack([x[..., 0] / k[:, None, None], x[..., 1] / k[:, None, None] ** 2], axis=-1)
                    y = np.stack([y[..., 0] / k[:, None, None], y[..., 1] / k[:, None, None] ** 2], axis=-1)
                H.append(x.astype(np.float32))
                F.append(y.astype(np.float32))
            net_[rule, t, "network"] = 0.0
            for s, share in zip(stages, sw):
                L = lim[s]
                h = np.stack([[((H[b][..., 0] > q[0]) | (H[b][..., 1] > q[1])).mean() for q in L] for b in of[s]], axis=1)
                net_[rule, t, s] = (h * Wu[:, of[s]]).sum(axis=1) / Wu[:, of[s]].sum(axis=1)
                net_[rule, t, "network"] = net_[rule, t, "network"] + share * net_[rule, t, s]
                v = [level(H[b], L[0]).ravel() for b in of[s]]
                lim["factor", s] = wq(np.concatenate(v), np.concatenate([np.full(x.size, b) for x, b in zip(v, of[s])]), Wu, 1 - e["alpha_window"])
            lev = [level(F[b], lim[su[b]][0]) for b in range(len(bu))]
            for name, fi in [(f, [k]) for k, f in enumerate(faults)] + [("nine", nine)]:
                curve[rule, t, name] = np.average([(lev[b][:, :, fi] > lim["factor", su[b]][0]).mean(axis=(0, 2)) for b in range(len(bu))], axis=0, weights=tw)
                for ph, (a, z_) in phases.items():
                    h, m = np.empty((B + 1, len(bu))), np.empty((B + 1, len(bu)))
                    for b in range(len(bu)):
                        y, L = F[b][:, a:z_][:, :, fi].reshape(-1, 2), lim[su[b]]
                        one, back = np.unique(L, axis=0, return_inverse=True)
                        h[:, b] = np.array([((y[:, 0] > q[0]) | (y[:, 1] > q[1])).mean() for q in one])[back.ravel()]
                        y = np.sort(lev[b][:, a:z_][:, :, fi].ravel())
                        m[:, b] = 1 - np.searchsorted(y, lim["factor", su[b]], side="right") / y.size
                    for how, v in (("t0", h), ("matched", m)):
                        val[rule, t, name, ph, how] = (v * Wu * tw).sum(axis=1) / (Wu * tw).sum(axis=1)
    R = table(run / "rates.csv")
    close("D rates.csv with its intervals", [ends(net_[x["rule"], float(x["t_rel"]), x["part"]]) for x in R], [[float(x[c]) for c in ("windows_reported", "lo", "hi")] for x in R], 2e-6)
    R = table(run / "transient.csv")
    close("D transient.csv", [curve[x["rule"], float(x["t_rel"]), x["fault"]][int(x["window"]) - 1] for x in R], [float(x["matched_tiles"]) for x in R], 2e-4, 2e-3)
    mine, tab = [], []
    for x in table(run / "phases.csv"):
        for how, k in (("t0", ""), ("matched", "matched_")):
            mine, tab = mine + ends(val[x["rule"], float(x["t_rel"]), x["fault"], x["phase"], how]), tab + [float(x[k + c]) for c in ("tiles", "lo", "hi")]
    close("D phases.csv with its intervals", mine, tab, 2e-4, 2e-3)
    mine, tab = [], []
    for x in table(run / "exact.csv"):
        i, k = T.index(float(x["t_rel"])), WHAT[x["quantity"]]
        if k == "nine":
            v = np.array([r["faulty"][i][:, nine].mean() for r in new])
            v = (v * Wu * tw).sum(axis=1) / (Wu * tw).sum(axis=1)
        else:
            v = np.array([np.minimum(r["size"][i], 1).mean() if k == "bound" else r[k][i].mean() for r in new])
            v = sum(share * (v[of[s]] * Wu[:, of[s]]).sum(axis=1) / Wu[:, of[s]].sum(axis=1) for s, share in zip(stages, sw))
        mine, tab = mine + ends(v), tab + [float(x[c]) for c in ("value", "lo", "hi")]
    close("D exact.csv with its intervals", mine, tab, 2e-6)
    N = lambda r, ph: val[r, e["t_primary"], "nine", ph, "matched"]  # noqa: E731
    est = {"P1": N("band", "late") - N("online_group", "late"), "P2": N("band", "first") - N("online_group", "first"), "P3": N("online_group", "late") - N("online_group", "first"),
           "P4": N("band", "late") - N("online_tile", "late"), "P5": net_["band", e["t_primary"], "network"] - net_["online_group", e["t_primary"], "network"]}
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
