#!/usr/bin/env python3
"""Independent check of an E17.5 run, written from experiments/E17.5/E17_5_protocol.md; the experiment code is not used. The
arrays are those of the check of E17.

  A  hashed inputs of the run
  B  the four terms of three tiles at every age, input by input
  C  the tables from the terms, with intervals

    python experiments/E17.5/independent/e175_check.py --run results/E17.5/<runstamp>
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
from e17_check import M, close, line, table  # noqa: E402
from pcm_drift.provenance import same_version  # noqa: E402

NAMES = ("applied", "read_state", "rounding", "product")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a_, t0 = ap.parse_args(), time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P, e = cfg["plan"], cfg["plan"]["e17_5"]
    r17 = REPO / "results" / "E17" / P["e17_run"]
    e17 = json.loads((r17 / "config.json").read_text(encoding="utf-8"))["plan"]["e17"]
    if not P["smoke"]:
        line("A hashed inputs of config.json equal the files or a version of them in the history", len(cfg["input_sha256"]),
             sum(not same_version(REPO, k, v) for k, v in cfg["input_sha256"].items()))
    bl = json.loads((r17 / "partial" / "blocks.json").read_text(encoding="utf-8"))["blocks"]["use"]
    net, des, U, rows = c17.Net(), np.load(r17 / "partial" / "design.npz"), np.load(r17 / "partial" / f"use_{e['chip']}.npz"), table(run / "terms.csv")
    for b in (P["tiles"][1], P["tiles"][len(P["tiles"]) // 2], P["tiles"][-1]):
        ln, r0, c0, cb = bl[b]
        A = c17.Tile(net.V[ln][r0:r0 + 128, c0:c0 + cb], des[f"use{b}"] / 255.0, (e17["seed_base"], 1, 1, b, e["chip"]))
        mine, his = [], []
        for i, t in enumerate(e["t"]):
            X = U[f"store_{e17['t'].index(t)}_{b}"] / 255.0
            a, v = X.sum(axis=1) / A.p.sum(), np.zeros(4)
            for d in range(e["arrays"]):
                r1, r2 = [np.random.default_rng(x) for x in np.random.SeedSequence([e["seed_base"], 1, b, i, d]).spawn(2)]
                z = r1.standard_normal((4,) + A.tp.shape)
                B = c17.Tile.__new__(c17.Tile)
                B.gp, B.gn = np.maximum(A.tp + c17.s_prog(A.tp) * z[0], 0), np.maximum(A.tn + c17.s_prog(A.tn) * z[1], 0)
                B.np, B.nn = c17.drift_exponent(A.tp, z[2]), c17.drift_exponent(A.tn, z[3])
                S = [B.state(u, r2.standard_normal((2,) + A.tp.shape)) for u in (t, max(t / 2, 1.0))]

                def res(V, s):
                    y = V @ (s[0] - s[1])
                    return y[:, A.C:] - y[:, :A.C].reshape(len(V), A.K, M).mean(axis=2)
                one, two = res(X - np.outer(a, A.p), S[0]), a[:, None] * (res(A.p[None], S[0]) - res(A.p[None], S[1]))
                v += [np.mean(one ** 2), np.mean(two ** 2), 0, 2 * np.mean(one * two)]
            v /= e["arrays"]
            v[2] = (1 + np.mean(a ** 2)) * A.q ** 2 / 96
            r = next(x for x in rows if int(x["tile"]) == b and float(x["t_rel"]) == t)
            mine, his = mine + list(v), his + [float(r[k]) for k in NAMES]
        close(f"B tile {b}: the four terms at every age", mine, his, 1e-8)
    V = np.array([[float(x[k]) for k in NAMES] for x in rows]).reshape(len(P["tiles"]), len(e["t"]), 4)
    law = V[..., :3].sum(axis=2)
    w = np.sqrt(1 + V[..., 3] / law) - 1
    close("C terms.csv: product over the law, change of the width", np.stack([V[..., 3] / law, w], axis=-1).ravel(), [float(x[k]) for x in rows for k in ("product_over_law", "width_change")], 1e-8)
    idx, mine, his = np.random.default_rng(np.random.SeedSequence([e["seed_base"], 11])).integers(0, len(w), (e["n_boot"], len(w))), [], []
    for i, x in enumerate(table(run / "summary.csv")):
        mine += [*(V[:, i, :3] / law[:, i, None]).mean(axis=0), w[:, i].mean(), *np.quantile([w[k, i].mean() for k in idx], [0.025, 0.975]), w[:, i].min(), w[:, i].max()]
        his += [float(x[k]) for k in ("share_applied", "share_read_state", "share_rounding", "width_change_mean", "lo", "hi", "width_change_low", "width_change_high")]
    close("C summary.csv with its intervals", mine, his, 1e-8)
    print(f"R3 independent check: {'FAIL' if c17.BAD else 'PASS'} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
