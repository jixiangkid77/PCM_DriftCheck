#!/usr/bin/env python3
"""E17.5: the terms of the variance law with a probe on modelled arrays of the 61 tiles, and the product that the law leaves out.

Run from the project root:

    python experiments/E17.5/E17_5_terms.py              (full run)
    python experiments/E17.5/E17_5_terms.py --smoke      (pipeline check, four tiles)

Needs the run of E17 with the inputs of its first chip. Outputs per run: results/E17.5/<runstamp>/{config.json, terms.csv, summary.csv},
logs/E17.5/E17.5_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
from pcm_drift.devices import MODELS  # noqa: E402
from E9_config import E9Config  # noqa: E402
import E14_workload as net14  # noqa: E402
from E14_4_costly_faults import base_inputs, plan17, start  # noqa: E402
import E17_running_network as e17  # noqa: E402
from E17_5_config import E17_RUN, TERMS, E175Config  # noqa: E402

EXP = "E17.5"


def terms(Wb, p, q, X, t, e14, e15, e9, arrays, seq):
    """Mean squares over inputs, groups and arrays: of the residual of the applied values x - a p, of the change of the probe residual
    since the renewal times a, of the rounding, and twice the mean product of the first two."""
    m, dev = e14.m, MODELS[e14.model]
    R, C = Wb.shape
    K, lam = C // m, e14.c / m
    a = X.sum(axis=1) / p.sum()
    Z = X - a[:, None] * p[None]
    G, h, a2 = Z.T @ Z / len(X), a @ Z / len(X), float((a * a).mean())
    out = np.zeros(len(TERMS))
    out[2] = (1.0 + a2) * q ** 2 * ((2.0 ** (e15.adc_bits_data - e15.adc_bits_ck)) ** 2 + lam ** 2 * m) / 12.0
    for d in range(arrays):
        rd, rr = [np.random.default_rng(s) for s in np.random.SeedSequence([*seq, d]).spawn(2)]
        b = net14.program_block(Wb, dev, e14.g_min, m, e14.c, rd, e9.g_ref)

        def defects(age):
            gp, gn = dev.drifted(b["gp"], b["nup"], age), dev.drifted(b["gn"], b["nun"], age)
            n = rr.standard_normal((2,) + gp.shape)
            y = dev.read(b["gp"], gp, age, n[0]) - dev.read(b["gn"], gn, age, n[1])
            return y[:, C:] - lam * y[:, :C].reshape(R, K, m).sum(axis=2)

        now, then = defects(t), defects(max(t / 2.0, 1.0))
        change = p @ (now - then)
        out[0] += float((now * (G @ now)).sum()) / K / arrays
        out[1] += a2 * float((change ** 2).mean()) / arrays
        out[3] += 2.0 * float(((h @ now) * change).mean()) / arrays
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E17.5")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()
    e, run17 = E175Config(), ROOT / E17_RUN
    e17c, e15, e14 = plan17(run17)
    use = json.loads((run17 / "partial" / "blocks.json").read_text(encoding="utf-8"))["blocks"]["use"]
    ids = list(range(len(use)))
    if args.smoke:
        ids, e = [0, 20, 40, 60], dataclasses.replace(e, arrays=8, n_boot=200)
    h0 = net14.file_hashes(base_inputs(("E17.5/E17_5_terms.py", "E17.5/E17_5_config.py", "E17.5/E17_5_protocol.md", "E17.5/independent/e175_check.py", "E14.4/E14_4_costly_faults.py", "E14.4/E14_4_config.py",
                                        "E9/E9_config.py")) + [run17 / "limits.csv"])
    missing = [k for k, v in h0.items() if v is None]
    if missing and not args.smoke:
        print("E17.5: inputs missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = json.loads(json.dumps({"e17_5": dataclasses.asdict(e), "e17_run": run17.name, "tiles": ids, "terms": TERMS, "smoke": args.smoke}))
    run_dir, log = start(EXP, args, plan, h0, e, f"{len(ids)} tiles, {e.arrays} arrays")
    if run_dir is None:
        return 1
    t0, D = time.perf_counter(), e17.Design(e17c, e14, e15)
    P, des, V, rows = np.load(run17 / "partial" / f"use_{e.chip}.npz"), np.load(run17 / "partial" / "design.npz"), np.zeros((len(ids), len(e.t), len(TERMS))), []

    def tile(bi):
        b = use[bi]
        Wb = D.V[b[0]][b[1]:b[1] + 128, b[2]:b[2] + b[3]].astype(np.float64)
        A = e17.Array(Wb, des[f"use{bi}"] / 255.0, MODELS[e14.model], e15, e14, E9Config(), np.random.SeedSequence([e17c.seed_base, 1, 1, bi, e.chip]))
        return np.array([terms(Wb, A.p, A.q, P[f"store_{e17c.t.index(t)}_{bi}"] / 255.0, t, e14, e15, E9Config(), e.arrays, (e.seed_base, 1, bi, ti)) for ti, t in enumerate(e.t)])

    for i, bi in enumerate(ids):
        V[i] = tile(bi)
        for ti, t in enumerate(e.t):
            v = V[i, ti]
            law = v[:3].sum()
            rows.append({"tile": bi, "layer": use[bi][0], "t_rel": t, **dict(zip(TERMS, v)), "product_over_law": v[3] / law, "width_change": np.sqrt(1.0 + v[3] / law) - 1.0})
        if i % 20 == 19:
            log.info("%d of %d tiles (%.0f s)", i + 1, len(ids), time.perf_counter() - t0)
    same = np.array_equal(tile(ids[0]), V[0])
    log.info("R2 first tile computed again, every term equal: %s", "PASS" if same else "FAIL")
    rng, summ = np.random.default_rng(np.random.SeedSequence([e.seed_base, 11])), []
    W = rng.integers(0, len(ids), (e.n_boot, len(ids)))
    law = V[..., :3].sum(axis=2)
    for ti, t in enumerate(e.t):
        w = np.sqrt(1.0 + V[:, ti, 3] / law[:, ti]) - 1.0
        lo, hi = np.quantile(w[W].mean(axis=1), [(1 - e.level) / 2, (1 + e.level) / 2])
        summ.append({"t_rel": t, **{f"share_{n}": float((V[:, ti, k] / law[:, ti]).mean()) for k, n in enumerate(TERMS[:3])}, "width_change_mean": float(w.mean()), "lo": float(lo), "hi": float(hi),
                     "width_change_low": float(w.min()), "width_change_high": float(w.max())})
        log.info("t/t0 = %g: shares %.3f applied, %.3f read state, %.3f rounding; the product changes the width by %+.4f on average (%+.4f to %+.4f), single tiles %+.4f to %+.4f", *summ[-1].values())
    net14.write_csv(run_dir / "terms.csv", rows)
    net14.write_csv(run_dir / "summary.csv", summ)
    log.info("R4 input files unchanged during the run: %s", "PASS" if net14.file_hashes([ROOT / k for k in h0]) == h0 else "FAIL")
    log.info("%s run %s finished (%.0f s)", EXP, run_dir.name, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
