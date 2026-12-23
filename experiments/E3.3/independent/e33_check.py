#!/usr/bin/env python3
"""Independent check of an E3.3 run, written from experiments/E3.3/E3_3_protocol.md and the plan; the
experiment code of E3.3 and E9.3 is not used. Arrays, scalar rules and intervals come from the
independent check of E9.3 (e93_check.py).

    python experiments/E3.3/independent/e33_check.py --run results/E3.3/<runstamp>
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "E9.3" / "independent"))
sys.path[:0] = [str(d) for d in sorted((REPO / "experiments").glob("E*"))]
import e93_check as base  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E9_measured_statistics import MeasuredLaw  # noqa: E402
import E3_3_config as plan_file  # noqa: E402

report, same, rows = base.report, base.same, base.rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    a_ = ap.parse_args()
    t0 = time.time()
    run = Path(a_.run).resolve()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    P = cfg["plan"]
    tup = lambda v: tuple(map(tup, v)) if isinstance(v, list) else v  # noqa: E731
    j = lambda x: json.loads(json.dumps(x))  # noqa: E731
    e = plan_file.E33Config(**{k: tup(v) for k, v in P["e3_3"].items()})
    report("A plan: factors, rules, readouts equal the plan file", 3, sum(P[k] != j(getattr(plan_file, k.upper())) for k in ("factors", "rules", "readouts")))
    if not P["smoke"]:
        report("A plan: parameters equal the plan file", 1, int(j(dataclasses.asdict(plan_file.E33Config())) != P["e3_3"]))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    bad = [k for k, v in cfg["input_sha256"].items() if v is None or not (REPO / k).exists() or sha(REPO / k) != v]
    report("A hashed inputs equal the files now", len(cfg["input_sha256"]), len(bad), note=", ".join(bad))
    e9 = E9Config()
    if P["smoke"]:
        e9 = dataclasses.replace(e9, law_rows=40_000)
    ages, F = P["t_grid"], P["factors"]
    Z = {k: v for k, v in np.load(run / "records" / "counts.npz").items()}
    law = MeasuredLaw(base.DEV, 0.05, e9.w_sigma, 128, e9.g_ref, e9.law_rows, e9.law_seed, read_noise=True)
    rho = np.zeros((2, len(ages), len(F)))
    for ro in (0, 1):
        one = float(law.sigma_r(16, 1, [1.0], bool(ro))[0])
        for f in range(len(F)):
            rho[ro, :, f] = np.asarray(law.sigma_r(16, 1, [max(1.0, t * F[f]) for t in ages], bool(ro))) / one
    same("B rho at the assumed ages", rho, Z["rho"], 1e-9)
    z = {"r": [], "u": []}
    for a in range(e.n_cal):
        A = base.Array(a, 31, [1.0], e9, e.seed_base)
        for k in z:
            z[k].append(A.stat(0, 0, k)[:, :8])
    x, s0 = {}, []
    for k in ("r", "u"):
        v = np.hstack(z[k])
        s0.append(np.sqrt((v ** 2).mean()))
        x[k] = v / s0[-1]
    L = Z["limits"]
    same("B root mean squares at t0", s0, Z["s0"], 1e-9)
    same("B thresholds", [np.quantile(np.abs(x["r"]), 1 - e.rate), np.quantile(np.abs(x["u"]), 1 - e.rate), np.quantile(np.abs(x["u"]), 1 - e.rate / 2)],
         [L[0, 0], L[1, 0], L[2, 1]], 1e-9)
    g = np.geomspace(*e.h_grid)
    i = int(np.nonzero(g >= L[2, 0] * (1 - 1e-12))[0][0])
    fine = np.linspace(g[i - 1], g[i], e.h_fine)
    q = int(np.argmin(np.abs(fine - L[2, 0])))
    report("B CUSUM limit: on the grid, rate at most 1 %, above one step lower", 3, int(abs(fine[q] - L[2, 0]) > 1e-9 * L[2, 0])
           + int(base.run_cusum(x["u"], e.cusum_k, L[2, 0], L[2, 1]).mean() > e.rate) + int(base.run_cusum(x["u"], e.cusum_k, fine[q - 1], L[2, 1]).mean() <= e.rate))
    c = [0, 0]
    pick = [0, e.n_eval // 2, e.n_eval - 1]
    for a in pick:
        A = base.Array(a, e.branch_eval, ages, e9, e.seed_base)
        for ui, (_, sn, kind) in enumerate(plan_file.RULES):
            for ro in (0, 1):
                for t in range(len(ages)):
                    v = A.stat(t, ro, sn)[:, :8] / s0[0 if sn == "r" else 1]
                    for f in range(len(F)):
                        w = v / rho[ro, t, f]
                        al = np.abs(w) > L[ui, 0] if kind == "band" else base.run_cusum(w, e.cusum_k, L[ui, 0], L[ui, 1])
                        c[0] += 1
                        c[1] += int(al.sum() != Z["cnt"][ui, ro, t, f, a])
    report(f"C false alarms per array, arrays {pick}", *c)
    n = e.n_eval
    idx = np.random.default_rng(np.random.SeedSequence([e.seed_base, 91])).integers(0, n, (e.n_boot, n))
    den = 16000.0
    ci = lambda v: (v.sum() / (n * den), v[idx].sum(axis=1) / (n * den), (v.sum() - v) / ((n - 1) * den))  # noqa: E731
    RU = [r[0] for r in plan_file.RULES]
    keep, ex, gt = {}, [], []
    for r in rows(run / "fpr.csv"):
        k = (RU.index(r["rule"]), plan_file.READOUTS.index(r["readout"]), ages.index(float(r["t_rel"])), F.index(float(r["factor"])))
        v = keep[k] = ci(Z["cnt"][k].astype(float))
        ex += [v[0], *base.bca(v[1], v[0], v[2])[:2], rho[k[1:]], rho[k[1], k[2], F.index(1.0)]]
        gt += [float(r[c_]) for c_ in ("fpr", "fpr_lo", "fpr_hi", "rho_used", "rho_true_age")]
    same("D fpr.csv", ex, gt, 1e-9)
    ex, gt = [], []
    for r in rows(run / "range.csv"):
        v = [keep[(RU.index(r["rule"]), plan_file.READOUTS.index(r["readout"]), i, F.index(float(r["factor"])))][0] for i, t in enumerate(ages) if t >= float(r["from_t_rel"])]
        ex += [min(v), max(v), max(v) <= e.fpr_budget_ucb]
        gt += [float(r["fpr_min"]), float(r["fpr_max"]), r["within_budget"] == "True"]
    same("D range.csv", ex, gt, 1e-9)
    i, res = ages.index(1e4), []
    for f in (0.5, 2.0, 0.1, 10.0):
        d = [u - v for u, v in zip(keep[(2, 0, i, F.index(f))], keep[(2, 0, i, F.index(1.0))])]
        res.append([d[0], *base.bca(d[1], d[0], d[2])])
    ps = np.array([r[3] for r in res])
    adj, top = np.zeros(4), 0.0
    for q, k in enumerate(np.argsort(ps, kind="stable")):
        top = max(top, min(1.0, (4 - q) * ps[k]))
        adj[k] = top
    pr = rows(run / "primary.csv")
    same("D primary.csv", [r + [h] for r, h in zip(res, adj)], [[float(r[c_]) for c_ in ("estimate", "lo", "hi", "p", "p_holm")] for r in pr], 1e-9)
    log = (REPO / "logs" / "E3.3" / f"E3.3_{cfg['runstamp']}.log").read_text(encoding="utf-8")
    report("D run log: R2 reports equality, primary claims equal primary.csv", 1 + len(pr), int("counts equal: True" not in log) + sum(
        f"{r['id']} {r['claim']}: {float(r['estimate']):+.5f} ({float(r['lo']):+.5f} to {float(r['hi']):+.5f}), p {float(r['p']):.4f}, Holm {float(r['p_holm']):.4f}" not in log for r in pr))
    base.LINES.append(f"R3 independent check: {'PASS' if not base.FAIL else 'FAIL'}")
    print(base.LINES[-1], f"({time.time() - t0:.0f} s)")
    (run / "independent_check.txt").write_text(f"Independent check of E3.3 run {cfg['runstamp']}\n" + "\n".join(base.LINES) + "\n", encoding="utf-8")
    return 0 if not base.FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
