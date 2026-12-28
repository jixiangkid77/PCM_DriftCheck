#!/usr/bin/env python3
"""E17.10, table added after the run: paired differences at every age, between the intervals and between the two widths, with the limits and the replicates of
the run, and the differences in accuracy with the images in use drawn anew.

    python experiments/E17.10/E17_10_pairs.py results/E17.10/<runstamp>      (writes pairs.csv there)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E17_10_renewal_interval as m  # noqa: E402

e17, WHAT = m.e17, (("rates", "full"), ("rates", "quarter"), ("nine", "matched"))


def main() -> int:
    run_dir = Path(sys.argv[1]).resolve()
    p = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["plan"]
    e, run17, intervals = m.E1710Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in p["e17_10"].items()}), m.ROOT / m.E17_RUN, p["intervals"]
    e17c, e15, e14 = m.plan17(run17)
    J = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))
    use, S, Ts, rows = J["blocks"]["use"], {}, {}, []
    for share, alpha in m.SHARES.items():
        T = Ts[share] = e17.Tables(run17, m.dataclasses.replace(e17c, n_boot=e.n_boot, alpha_pair=alpha), e15, {"dev": J["blocks"]["dev"], "use": use}, J["tiles"], J["checks"])
        T.Wd, T.Wu = e17.resamples(T.sd, e.n_boot, [e.seed_base, 11, 0]), e17.resamples(T.su, e.n_boot, [e.seed_base, 11, 1])
    limits = {s: T.limits(m.AI, m.UI, "stage") for s, T in Ts.items()}
    R = [dict(np.load(run_dir / "records" / f"tile_{b}.npz")) for b in range(len(use))]
    put = lambda name, key, v, col: S.update({(name, *key.values()): v})  # noqa: E731
    for ri, r in enumerate(intervals):
        for w in ("law", "median"):
            for ti, t in enumerate(e.t):
                q = [m.width_of(w, z["ms"][ri, ti], z["ms0"], z["rho"][ri, ti]) for z in R]
                H = [m.scaled(z["healthy"][ri, ti], np.broadcast_to(v[:, None], z["healthy"][ri, ti].shape[:-1])) for z, v in zip(R, q)]
                F = [m.scaled(z["faulty"][ri, ti], np.broadcast_to(v[np.arange(len(v)), z["group"]][:, None, None], z["faulty"][ri, ti].shape[:-1])) for z, v in zip(R, q)]
                m.evaluate(T, limits, H, F, e, put, {"interval": r, "width": w, "t_rel": t}, {})
    get = lambda kind, lim, r, w, t: S[(kind, r, w, t, lim, "network") if kind == "rates" else (kind, r, w, t, lim)]  # noqa: E731
    name = {("rates", "full"): "healthy windows, full", ("rates", "quarter"): "healthy windows, quarter", ("nine", "matched"): "nine faults, matched"}
    band = m.band
    band._D = e17.Design(e17c, e14, e15)
    y, n = band._D.T["y"][band._D.images["use"][1]], e.chips
    I = np.vstack([np.ones(len(y)), np.random.default_rng(np.random.SeedSequence([e.seed_base, 12])).multinomial(len(y), np.full(len(y), 1.0 / len(y)), e.n_boot)]) / len(y)
    P = [np.load(run_dir / "partial" / f"pred_{e.first_chip + d}.npz") for d in range(n)]
    right = {(r, ti): np.mean([z[f"pred_{ti}_{r}"] == y for z in P], axis=0) for r in intervals for ti in range(len(e.t))}
    row = lambda what, a, b, w, t, v: rows.append({"quantity": what, "of": a, "minus": b, "width": w, "t_rel": t, **dict(zip(("difference", "lo", "hi"), e17.interval(v, e.level)))})  # noqa: E731
    for ti, t in enumerate(e.t):
        for x in WHAT:
            for r in intervals:
                if r != 2:
                    row(name[x], f"interval {r}", "interval 2", "law", t, get(*x, r, "law", t) - get(*x, 2, "law", t))
                row(name[x], "median", "law", f"interval {r}", t, get(*x, r, "median", t) - get(*x, r, "law", t))
        for r in intervals:
            if r != 2:
                row("accuracy", f"interval {r}", "interval 2", "", t, I @ (right[r, ti] - right[2, ti]))
    m.net14.write_csv(run_dir / "pairs.csv", rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
