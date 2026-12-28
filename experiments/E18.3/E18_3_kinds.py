#!/usr/bin/env python3
"""E18.3, tables added after the run: the rules with the width of the law by kind of matrix, `either` against the second step alone, and the width of the law
over that of t0. Limits and replicates are those of the run.

    python experiments/E18.3/E18_3_kinds.py results/E18.3/<runstamp>      (writes kinds.csv, steps.csv and widths.csv there)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E18_3_two_steps as m  # noqa: E402

e17, KINDS, SOME = m.e17, ("qkv", "proj", "fc1", "fc2"), ("one", "first", "second", "either")


def main() -> int:
    run_dir = Path(sys.argv[1]).resolve()
    p = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["plan"]["e18_3"]
    e = m.E183Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in p.items()})
    _, e15, e14 = m.plan17(m.ROOT / m.E17_RUN)
    m.e18._LIB = m.e18.compiled()
    dev, part = [np.array([m.e18.kind_of(b[0]) for b in v]) for v in m.e18.Design(m.E18Config(), e14, e15).tiles()]
    n = len(part)
    R, C = [dict(np.load(run_dir / "records" / f"use_{i}.npz")) for i in range(n)], [np.load(run_dir / "records" / f"dev_{i}.npz")["healthy"] for i in range(len(dev))]
    Wd, W = e17.resamples(dev, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(part, e.n_boot, [e.seed_base, 11, 1])
    mean = lambda v, k=None: (v * W * ((part == k) if k else 1.0)).sum(axis=1) / (W * ((part == k) if k else 1.0)).sum(axis=1)  # noqa: E731
    put, o, S, rows, steps = lambda name, v: dict(zip((name, "lo", "hi"), e17.interval(v, e.level))), m.WIDTHS.index("law"), {}, [], []  # noqa: E731
    for rule, names in m.RULES:
        if rule not in SOME:
            continue
        J, limits = [m.RESIDUALS.index(x) for x in names], {}
        for share, alpha in m.SHARES.items():
            L = limits[share] = np.empty((e.n_boot + 1, n, len(J), 2))
            for k in KINDS:
                ids = np.nonzero(dev == k)[0]
                own = np.concatenate([np.full(C[i][0, o, ..., 0].size, i) for i in ids])
                for i_, j in enumerate(J):
                    for s in range(2):
                        L[:, part == k, i_, s] = e17.weighted_quantile(np.concatenate([C[i][j, o, ..., s].ravel() for i in ids]), own, Wd, 1.0 - alpha / len(J))[:, None]
        L = limits["full"][0]
        level = lambda x, i: np.max([np.maximum(x[j][..., 0] / L[i, n_, 0], np.sqrt(x[j][..., 1] / L[i, n_, 1])) for n_, j in enumerate(J)], axis=0)  # noqa: E731,B023
        for ti, t in enumerate(e.t):
            over = lambda x, r: x * np.stack([1.0 / r["rho"][:, o, ti], r["rho"][:, o, ti] ** -2.0], axis=-1)[:, :, None, None]  # noqa: E731,B023
            H, F = [over(r["healthy"][:, o, ti], r) for r in R], [over(r["faulty"][:, o, ti], r) for r in R]
            for share, M in limits.items():
                S[rule, ti, f"healthy windows, {share}"] = np.stack([m.reports(M[:, i], x, J) for i, x in enumerate(H)], axis=1)
            fac = np.empty((e.n_boot + 1, n))
            for k in KINDS:
                ids = np.nonzero(part == k)[0]
                v = [level(H[i], i).ravel() for i in ids]
                fac[:, ids] = e17.weighted_quantile(np.concatenate(v), np.concatenate([np.full(x.size, i) for x, i in zip(v, ids)]), W, 1.0 - e.alpha_window)[:, None]
            d = np.stack([[(np.sort(level(x[..., f, :], i).ravel())[None] > fac[:, [i]]).mean(axis=1) for f in range(len(m.FAULTS))] for i, x in enumerate(F)], axis=-1)
            for f, v in [*zip(m.FAULTS, d), ("nine", d[m.e18.NINE].mean(axis=0))]:
                S[rule, ti, f"{f}, matched"] = v
            for what in ("healthy windows, full", "healthy windows, quarter", "data_line_open, matched", "nine, matched"):
                rows += [{"rule": rule, "t_rel": t, "quantity": what, "kind": k, **put("share", mean(S[rule, ti, what], None if k == "all" else k))} for k in (*KINDS, "all")]
    ti = e.t.index(e.t_primary)
    for a, b in (("either", "second"), ("second", "first"), ("first", "one"), ("second", "one"), ("either", "one")):
        for f in (*m.FAULTS, "nine"):
            steps.append({"of": a, "minus": b, "t_rel": e.t_primary, "fault": f, **put("difference", mean(S[a, ti, f"{f}, matched"] - S[b, ti, f"{f}, matched"]))})
    rho = np.stack([r["rho"][:, o] for r in R])                                 # tiles x residuals x ages x chips
    widths = [{"residual": x, "t_rel": t, "kind": k, "median_width_over_t0": float(np.median(rho[(part == k) | (k == "all")][:, j, i]))} for j, x in enumerate(m.RESIDUALS) for i, t in enumerate(e.t) for k in (*KINDS, "all")]
    for name, x in (("kinds", rows), ("steps", steps), ("widths", widths)):
        m.net14.write_csv(run_dir / f"{name}.csv", x)
    return 0


if __name__ == "__main__":
    sys.exit(main())
