#!/usr/bin/env python3
"""E18.2, table added after the run: detection at equal shares of false reports. One factor per stage or kind of matrix on both limits, so that 1 % of the
healthy windows are reported at the age (`matched` of E18); intervals as in the run.

    python experiments/E18.2/E18_2_equal_shares.py results/E18.2/<runstamp>      (writes equal_shares.csv there)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import E18_2_input_signs as m  # noqa: E402

RULES, ALPHA = ("constant", "law"), 0.01


def main() -> int:
    run_dir = Path(sys.argv[1]).resolve()
    p = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["plan"]["e182"]
    e = m.E182Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in p.items()})
    J, rows, V, ti = m.tiles(*m.plan17(m.ROOT / m.E17_RUN)[1:]), [], {}, e.t.index(e.t_primary)
    put = lambda v: dict(zip(("found", "lo", "hi"), m.e17.interval(v, e.level)))  # noqa: E731
    for ni, net in enumerate(m.NETWORKS):
        ids = [i for i in range(len(J[net]["W"])) if (run_dir / "records" / f"{net}_{i}.npz").exists()]
        R, part = [dict(np.load(run_dir / "records" / f"{net}_{i}.npz")) for i in ids], np.array([J[net]["part"][i] for i in ids])
        W = m.e17.resamples(part, e.n_boot, [e.seed_base, 11, ni])
        for ai, (arm, *_) in enumerate([a for a in m.ARMS if a[1] == net]):
            for rule, centre, width in m.RULES:
                if rule not in RULES:
                    continue
                o, F = ("probe", "zero").index(centre), np.empty((e.n_boot + 1, len(R), len(m.FAULTS)))
                q = [np.ones(e.chips) if width == "constant" else 1.0 / r["rho"][ai, o, ti] for r in R]
                for k in set(part):
                    on = np.nonzero(part == k)[0]
                    L = [np.quantile(np.concatenate([R[i]["healthy"][ai, o, 0, ..., j].ravel() for i in on]), 1.0 - e.share, method="inverted_cdf") for j in (0, 1)]
                    level = lambda x, v: np.maximum(x[..., 0] * v / L[0], np.sqrt(x[..., 1]) * v / np.sqrt(L[1]))  # noqa: E731,B023
                    h = [level(R[i]["healthy"][ai, o, ti], q[i][:, None, None]) for i in on]
                    fac = m.e17.weighted_quantile(np.concatenate([x.ravel() for x in h]), np.concatenate([np.full(x.size, i) for x, i in zip(h, on)]), W, 1.0 - ALPHA)
                    for i in on:
                        y = np.sort(level(R[i]["faulty"][ai, o, ti], q[i][:, None, None]).reshape(-1, len(m.FAULTS)), axis=0)
                        F[:, i] = np.stack([1.0 - np.searchsorted(y[:, f], fac, side="right") / len(y) for f in range(len(m.FAULTS))], axis=1)
                D = (F * W[:, :, None]).sum(axis=1) / W.sum(axis=1)[:, None]
                for f, v in [*zip(m.FAULTS, D.T), ("nine", D[:, m.e18.NINE].mean(axis=1))]:
                    V[arm, rule, f] = v
                    rows.append({"arm": arm, "rule": rule, "t_rel": e.t_primary, "fault": f, **put(v)})
    for a, b in (("resnet", "resnet_signs"), ("vit_magnitudes", "vit"), ("vit_positive", "vit"), ("vit_on_resnet_inputs", "resnet"), ("resnet_on_vit_magnitudes", "vit_magnitudes")):
        rows.append({"arm": f"{a} minus {b}", "rule": "law", "t_rel": e.t_primary, "fault": "data_line_open", **put(V[a, "law", "data_line_open"] - V[b, "law", "data_line_open"])})
    m.net14.write_csv(run_dir / "equal_shares.csv", rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
