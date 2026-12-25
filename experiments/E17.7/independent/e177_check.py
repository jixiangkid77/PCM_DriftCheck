#!/usr/bin/env python3
"""Independent check of an E17.7 run, written from experiments/E17.7/E17_7_protocol.md and the plan; the experiment code is not used.
Every table is computed again from the records of E17, E17.2, E17.3, E17.6, E16.1, E16.2 and E16.3.

  A  hashed inputs of the run
  B  rates.csv, groups.csv, detection.csv, nine.csv: chips 8 to 23, limits set again in every replicate
  C  conditions.csv
  D  primary.csv

    python experiments/E17.7/independent/e177_check.py --run results/E17.7/<runstamp>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src"), str(REPO / "experiments" / "E17" / "independent")]
import e17_check as c17  # noqa: E402
from e17_check import close, draws, line, table  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

NINE = lambda f: f == "data_line_open" or f.startswith("adc")  # noqa: E731
OWN = lambda q: np.sqrt((q + q.mean(axis=-1, keepdims=True)) / 2)  # noqa: E731


def growth(width, now, first, law):
    """Width in use over that of t0 (chips x groups)."""
    if width == "law":
        return np.tile(law[:, None], (1, now.shape[1]))
    if width == "measured":
        return OWN(now) / OWN(first)
    return np.tile(np.median(np.sqrt(now) / np.sqrt(first), axis=1)[:, None], (1, now.shape[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e17_7"]
    D = {k: REPO / "results" / k / v for k, v in P["runs"].items()}
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    p17 = json.loads((D["E17"] / "config.json").read_text(encoding="utf-8"))["plan"]
    J = json.loads((D["E17"] / "partial" / "blocks.json").read_text(encoding="utf-8"))
    bd, bu, T, B, F = J["blocks"]["dev"], J["blocks"]["use"], e["t"], e["n_boot"], P["faults"]
    ia, iu = [x[0] for x in p17["arms"]].index("timed"), [x[0] for x in p17["rules"]].index("p1_shrunk")
    sd, su, layer = [x[0].split(".")[0] for x in bd], np.array([x[0].split(".")[0] for x in bu]), [x[0] for x in bu]
    stages = [s for s in c17.STAGES if s in su]
    tw, sw = np.array([J["tiles"][x] / layer.count(x) for x in layer]), np.array([J["checks"][s] for s in stages], float)
    sw = sw / sw.sum()
    ends = lambda v: [v[0], *np.quantile(v[1:], [0.025, 0.975])]  # noqa: E731
    seen = {tuple(map(str, x)) for x in bd}
    own = np.array([tuple(map(str, x)) not in seen for x in bu])
    Wd, Wu, Wo = draws(sd, B, e["seed_base"], 11, 0), draws(list(su), B, e["seed_base"], 11, 1), draws([f"{s} {o}" for s, o in zip(su, own)], B, e["seed_base"], 11, 2)

    def reach(v, b, W, q):
        """Smallest value at which the weight of the values up to it reaches the share q, per replicate."""
        k = np.argsort(v, kind="stable")
        v, b = v[k], b[k]
        out = np.empty(len(W))
        for i, w in enumerate(W):
            c = np.cumsum(w[b])
            out[i] = v[np.argmax(c >= q * c[-1] - 1e-9)]
        return out
    # limits
    cal = [np.load(D["E17"] / "records" / f"cal_{b}.npz")["cal"][ia, iu] for b in range(len(bd))]
    L = np.empty((B + 1, len(bu), 2), np.float32)
    for s in stages:
        ids = [b for b in range(len(bd)) if sd[b] == s]
        for j in (0, 1):
            v, b = np.concatenate([cal[b][..., j].ravel() for b in ids]), np.concatenate([np.full(cal[b][..., j].size, b) for b in ids])
            L[:, su == s, j] = reach(v, b, Wd, 1 - p17["e17"]["alpha_pair"])[:, None]
    A, N, M = [[dict(np.load(D[k] / "records" / f"tile_{b}.npz")) for b in range(len(bu))] for k in ("E17.2", "E17.3", "E17.6")]

    def over(x, k):
        """Window sums over the width in use, 32 bits as in the records."""
        r = 1.0 / k
        return x * np.stack([r, r * r], axis=-1).astype(np.float32)

    def level(x, lim):
        return np.maximum(x[..., 0].astype(np.float32) / lim[0], np.sqrt(x[..., 1].astype(np.float32) / lim[1]))
    healthy, found, G = {}, {}, {}
    for w in P["widths"]:
        for i, t in enumerate(T):
            sh, some, eight = np.empty((B + 1, len(bu))), [], []
            for b in range(len(bu)):
                hit = []
                for Z in (A[b], M[b]):
                    k = growth(w, Z["ms"][1, i], Z["ms"][1, 0], Z["rho"][1, 1, i])
                    hit.append(over(Z["healthy"][1, i][..., :2], np.broadcast_to(k[:, None, :], Z["healthy"][1, i].shape[:-1])))
                eight.append(hit[0])
                x = np.concatenate(hit)
                some.append(((x[..., 0] > L[0, b, 0]) | (x[..., 1] > L[0, b, 1])).mean(axis=1).ravel())
                x = x.reshape(-1, 2)
                q, back = np.unique(L[:, b], axis=0, return_inverse=True)
                sh[:, b] = np.array([((x[:, 0] > l0) | (x[:, 1] > l1)).mean() for l0, l1 in q])[back.ravel()]
            st = {s: (Wu * sh)[:, su == s].sum(axis=1) / Wu[:, su == s].sum(axis=1) for s in stages}
            healthy |= {(w, i, "all", s): v for s, v in st.items()} | {(w, i, "all", "network"): sum(st[s] * c for s, c in zip(stages, sw))}
            healthy |= {(w, i, "other", s): (Wo * sh)[:, (su == s) & own].sum(axis=1) / Wo[:, (su == s) & own].sum(axis=1) for s in stages if ((su == s) & own).any()}
            G[w, i] = np.concatenate(some)
            if i == 0:
                continue
            fac = np.empty((B + 1, len(bu)))
            for s in stages:
                ids = np.nonzero(su == s)[0]
                v = [level(eight[b], L[0, b]).ravel() for b in ids]
                fac[:, ids] = reach(np.concatenate(v), np.concatenate([np.full(x.size, b) for x, b in zip(v, ids)]), Wu, 1 - e["alpha_window"])[:, None]
            for wi, when in enumerate(P["when"]):
                for fi, f in enumerate(F):
                    m = np.empty((B + 1, len(bu)))
                    for b in range(len(bu)):
                        now = A[b]["ms"][1, i] if when == "after" else N[b]["ms"][i - 1, :, fi]
                        k = growth(w, now, A[b]["ms"][1, 0], A[b]["rho"][1, 1, i])[np.arange(len(now)), A[b]["group"]]
                        x = N[b]["faulty"][1 + wi, i - 1, :, :, fi]
                        v = level(over(x, np.broadcast_to(k[:, None], x.shape[:-1])), L[0, b]).ravel()
                        m[:, b] = 1.0 - np.searchsorted(np.sort(v), fac[:, b], side="right") / v.size
                    found[w, i, when, f] = (m * Wu * tw).sum(axis=1) / (Wu * tw).sum(axis=1)
                found[w, i, when, "nine"] = np.mean([found[w, i, when, f] for f in F if NINE(f)], axis=0)
    at = lambda x: (x["width"], T.index(float(x["t_rel"])))  # noqa: E731
    # a value at a limit may fall on either side after the change of units
    for name, tol, get, col in (("rates", 2e-6, lambda x: healthy[(*at(x), x["tiles"], x["part"])], "windows_reported"),
                                ("detection", 2e-4, lambda x: found[(*at(x), x["fault_present"], x["fault"])], "matched_tiles"), ("nine", 2e-4, lambda x: found[(*at(x), x["fault_present"], "nine")], "matched_tiles")):
        R = table(run / f"{name}.csv")
        close(f"B {name}.csv with its intervals", [ends(get(x)) for x in R], [[float(x[c]) for c in (col, "lo", "hi")] for x in R], tol)
    R = table(run / "groups.csv")
    close("B groups.csv", [[len(G[at(x)]), (G[at(x)] == 0).mean(), (G[at(x)] > e["often"]).mean(), G[at(x)][G[at(x)] > e["often"]].sum() / G[at(x)].sum(), G[at(x)].max()] for x in R],
          [[float(x[c]) for c in ("groups", "never", "often", "reports_from_often", "largest")] for x in R], 2e-4)
    # changed conditions
    p163 = json.loads((D["E16.3"] / "config.json").read_text(encoding="utf-8"))["plan"]
    p161 = json.loads((D["E16.1"] / "config.json").read_text(encoding="utf-8"))["plan"]
    rule, tc = p161["rules"].index("p1_shrunk"), p163["t"]
    Z = [np.load(D["E16.3"] / "records" / f"tile_{b}.npz") for b in range(len(bu))]
    Z = [{k: z[k] for k in ("ms", "first", "law", "group")} for z in Z]
    old = {n: [{k: np.load(D[n] / "records" / f"tile_{b}.npz")[k][:, rule] for k in ("healthy", "faulty")} for b in range(len(bu))] for n in ("E16.1", "E16.2")}
    Wc, faults, cond = draws(list(su), B, e["seed_base"], 12, 0), json.loads((D["E17.2"] / "config.json").read_text(encoding="utf-8"))["plan"]["faults"], {}
    nine = [i for i, f in enumerate(faults) if NINE(f)]
    for ci, (r, j, name) in enumerate(p163["cases"]):
        for w in P["widths"]:
            for i, t in enumerate(tc):
                h, d = np.empty(len(bu)), np.empty(len(bu))
                for b, z in enumerate(Z):
                    k = OWN(z["first"][ci]) * growth(w, z["ms"][ci, i], z["first"][ci], z["law"][i]) / OWN(z["ms"][ci, i])        # over the width that the record was divided by
                    h[b] = (old[r][b]["healthy"][j, i] / k[:, None, :] > 1).mean()
                    d[b] = (old[r][b]["faulty"][j, i][..., nine] / k[np.arange(len(k)), z["group"]][:, None, None] > 1).mean()
                rate = sum((Wc * h)[:, su == s].sum(axis=1) / Wc[:, su == s].sum(axis=1) * c for s, c in zip(stages, sw))
                cond[r, name, w, i] = rate, (Wc * tw * d).sum(axis=1) / (Wc * tw).sum(axis=1)
    R = table(run / "conditions.csv")
    line("C conditions.csv: every case, width and age", len(R), abs(len(R) - len(cond)))
    mine = [[*ends(cond[x["run"], x["condition"], x["width"], tc.index(float(x["t_rel"]))][0]), *ends(cond[x["run"], x["condition"], x["width"], tc.index(float(x["t_rel"]))][1])] for x in R]
    close("C conditions.csv with its intervals", mine, [[float(x[c]) for c in ("windows_reported", "lo", "hi", "nine_tiles", "nine_lo", "nine_hi")] for x in R], 2e-5)
    ip, last, ic = T.index(e["t_primary"]), len(T) - 1, tc.index(e["t_primary"])
    est = {"P1": found["median", ip, "before", "nine"] - found["law", ip, "before", "nine"], "P2": found["median", ip, "before", "nine"] - found["measured", ip, "before", "nine"],
           "P3": healthy["median", last, "all", "network"] - healthy["law", last, "all", "network"]}
    est |= {f"P{4 + i}": cond[r, n, "median", ic][0] - cond[r, n, "law", ic][0] for i, (r, n) in enumerate(P["claims"])}
    p_ = {k: max(2 / B, min(1.0, 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean()))) for k, v in est.items()}
    holm, h = {}, 0.0
    for n, k in enumerate(sorted(p_, key=lambda k: p_[k])):
        h = max(h, min(1.0, p_[k] * (len(p_) - n)))
        holm[k] = h
    R = table(run / "primary.csv")
    close("D primary.csv: estimates and intervals", [ends(est[x["id"]]) for x in R], [[float(x[c]) for c in ("estimate", "lo", "hi")] for x in R], 2e-4)
    close("D primary.csv: p values", [[p_[x["id"]], holm[x["id"]]] for x in R], [[float(x[c]) for c in ("p_at_most", "p_holm")] for x in R], 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
