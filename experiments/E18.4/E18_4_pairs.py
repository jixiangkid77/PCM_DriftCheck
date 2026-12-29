#!/usr/bin/env python3
"""E18.4, table added after the run: paired differences at every age, between the intervals and between the two widths, with the limits and the replicates of
the run, and the differences in accuracy with the images in use drawn anew. The same table as that of E17.10.

    python experiments/E18.4/E18_4_pairs.py results/E18.4/<runstamp>      (writes pairs.csv there)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E18_4_renewal_interval as m  # noqa: E402

e17, e1710, WHAT = m.e17, m.e1710, (("rates", "full"), ("rates", "quarter"), ("nine", "matched"))


def main() -> int:
    run_dir = Path(sys.argv[1]).resolve()
    p = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["plan"]
    e, intervals = m.E184Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in p["e18_4"].items()}), p["intervals"]
    _, e15, e14 = m.plan17(m.ROOT / m.E17_RUN)
    m.e18._LIB = m.e18.compiled()
    D = m.e18.Design(m.E18Config(), e14, e15)
    dev, use = D.tiles()
    T, S, rows = m.Tables(D, dev, use, e, e14), {}, []
    limits = {n: T.limits_at(a) for n, a in m.SHARES.items()}
    put = lambda name, key, v, col: S.update({(name, *key.values()): v})  # noqa: E731
    y, right = D.y[D.images["use"]], {}
    for ti, t in enumerate(e.t):
        Z = [np.load(run_dir / "records" / f"chip_{c}_{ti}.npz") for c in range(e.chips)]
        R = {k: np.stack([z[k] for z in Z], axis={"ms0": 1, "group": 1}.get(k, 2)) for k in ("healthy", "faulty", "ms", "ms0", "rho", "group")}                  # intervals x tiles x chips
        for ri, r in enumerate(intervals):
            right[r, ti] = np.mean([z["pred"][ri] == y for z in Z], axis=0)
            for w in ("law", "median"):
                H, F = [], []
                for b in range(len(use)):
                    q = e1710.width_of(w, R["ms"][ri, b], R["ms0"][b], R["rho"][ri, b])
                    h, f = R["healthy"][ri, b], R["faulty"][ri, b]
                    H.append(e1710.scaled(h, np.broadcast_to(q[:, None], h.shape[:-1])))
                    F.append(e1710.scaled(f, np.broadcast_to(q[np.arange(len(q)), R["group"][b]][:, None, None], f.shape[:-1])))
                e1710.evaluate(T, limits, H, F, e, put, {"interval": r, "width": w, "t_rel": t}, {})
    get = lambda kind, lim, r, w, t: S[(kind, r, w, t, lim, "network") if kind == "rates" else (kind, r, w, t, lim)]  # noqa: E731
    name = {("rates", "full"): "healthy windows, full", ("rates", "quarter"): "healthy windows, quarter", ("nine", "matched"): "nine faults, matched"}
    I = np.vstack([np.ones(len(y)), np.random.default_rng(np.random.SeedSequence([e.seed_base, 12])).multinomial(len(y), np.full(len(y), 1.0 / len(y)), e.n_boot)]) / len(y)
    row = lambda what, a, b, w, t, v: rows.append({"quantity": what, "of": a, "minus": b, "at": w, "t_rel": t, **dict(zip(("difference", "lo", "hi"), e17.interval(v, e.level)))})  # noqa: E731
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
