#!/usr/bin/env python3
"""E3.3: what an error of the clock does to the false-alarm rate.

The band needs the age of the array. A reset or drifting clock, or a programming time that was not
recorded, gives the wrong age. The rules of E9.3 run on new arrays of the measured model with the law
rho evaluated at 0.1 to 10 times the true age; everything else, the probe included, is read at the
true age.

Run from the project root:

    python experiments/E3.3/E3_3_clock_error.py            (full run)
    python experiments/E3.3/E3_3_clock_error.py --smoke    (pipeline check)

Outputs per run: results/E3.3/<runstamp>/{config.json, law.csv, fpr.csv, range.csv, primary.csv,
records/counts.npz}, logs/E3.3/E3.3_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]
import pcm_drift  # noqa: E402
from pcm_drift import io_utils  # noqa: E402
from pcm_drift.devices import MODELS  # noqa: E402
from E3_1_backtest_scale import LIB_MODULES, bca_interval  # noqa: E402
from E9_config import E9Config  # noqa: E402
from E9_measured_statistics import MeasuredLaw, t_grid_of  # noqa: E402
from E9_3_operating_point import array_reads, cusum, statistics  # noqa: E402
from E11_config import VARIANTS as E11_VARIANTS  # noqa: E402
from E11_false_alarm_control import bca_p  # noqa: E402
from E14_workload import file_hashes, holm, ratio_ci, write_csv  # noqa: E402
from E3_3_config import FACTORS, READOUTS, RULES, E33Config  # noqa: E402

EXP = "E3.3"


def limits(e, e9, dev, g_min):
    """Limits of every rule at t0 from the calibration arrays together, and s0 of both statistics."""
    z = {"r": [], "u": []}
    for a in range(e.n_cal):
        X, st = array_reads(e, e9, dev, g_min, a, e9.branch_cal, [1.0])
        v = statistics(X, st[0], 0, False)
        for k_ in z:
            z[k_].append(v[k_])
    out, s0 = {}, {}
    for k_ in z:
        z[k_] = np.concatenate(z[k_], axis=1)
        s0[k_] = float(np.sqrt((z[k_] ** 2).mean()))
    for name, sn, kind in RULES:
        x = z[sn] / s0[sn]
        if kind == "band":
            out[name] = (float(np.quantile(np.abs(x), 1.0 - e.rate)), np.inf)
            continue
        c = float(np.quantile(np.abs(x), 1.0 - e.rate / 2.0))
        M = x.shape[1]
        g = np.geomspace(*e.h_grid)
        for _ in range(2):                                      # the coarse grid, then one inside its bracket
            lo, hi = 0, len(g) - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if cusum(x, e.cusum_k, np.full(M, g[mid]), np.full(M, c)).mean() <= e.rate else (mid, hi)
            h = float(g[hi])
            g = np.linspace(g[lo], g[hi], e.h_fine)
        out[name] = (h, c)
    return out, s0


def worker(arg):
    e, e9, g_min, t_grid, branch, arrays, lim, s0, rho = arg
    dev = MODELS[[v for v in E11_VARIANTS if v[0] == e.variant][0][1]]
    K = e9.C // e.m
    out = np.zeros((len(RULES), len(READOUTS), len(t_grid), len(FACTORS), len(arrays)), np.int64)
    for ai, a in enumerate(arrays):
        X, st = array_reads(e, e9, dev, g_min, a, branch, t_grid)
        cols, at = [], []
        for ri in range(len(READOUTS)):
            for ti, S in enumerate(st):
                v = statistics(X, S, ri, False)
                for ui, (name, sn, kind) in enumerate(RULES):
                    for fi in range(len(FACTORS)):
                        x = v[sn] / (s0[sn] * rho[ri, ti, fi])
                        if kind == "band":
                            out[ui, ri, ti, fi, ai] = int((np.abs(x) > lim[name][0]).sum())
                        else:
                            cols.append(x)
                            at.append((ui, ri, ti, fi))
        M = K * len(cols)
        al = cusum(np.concatenate(cols, axis=1), e.cusum_k, np.full(M, lim["comb_u"][0]), np.full(M, lim["comb_u"][1]))
        for i, k_ in enumerate(at):
            out[k_ + (ai,)] = int(al[:, i * K:(i + 1) * K].sum())
    return arrays[0], out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E3.3")
    args = ap.parse_args()
    e, e9 = E33Config(), E9Config()
    variant = [v for v in E11_VARIANTS if v[0] == e.variant][0]
    dev, g_min = MODELS[variant[1]], variant[2]
    t_grid = list(t_grid_of(dev, e9))
    if args.smoke:
        e = dataclasses.replace(e, n_cal=40, n_eval=30, n_boot=200, branch_eval=e.branch_smoke)
        e9 = dataclasses.replace(e9, law_rows=40_000)
    inputs = [ROOT / "experiments" / n for n in (
        "E3.3/E3_3_clock_error.py", "E3.3/E3_3_config.py", "E3.3/E3_3_protocol.md", "E3.3/independent/e33_check.py",
        "E9.3/E9_3_operating_point.py", "E9.3/E9_3_config.py", "E11/E11_false_alarm_control.py", "E11/E11_config.py",
        "E9/E9_measured_statistics.py", "E9/E9_config.py", "E14/E14_workload.py")] + \
        [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES + ("devices", "measured_model")]
    h0 = file_hashes(inputs)
    if None in h0.values() and not args.smoke:
        print("E3.3: inputs missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    paths = io_utils.resolve_paths(args.out, exp=EXP, suffix="_smoke" if args.smoke else "")
    run, stamp = paths.run_dir, paths.runstamp
    log = io_utils.get_logger(EXP, paths.logs / f"{EXP}_{stamp}.log")
    log.info("%s run %s starting (smoke=%s, %d rules, %d factors, %d arrays)", EXP, stamp, args.smoke, len(RULES), len(FACTORS), e.n_eval)
    plan = json.loads(json.dumps({"e3_3": dataclasses.asdict(e), "t_grid": t_grid, "factors": FACTORS, "rules": RULES,
                                  "readouts": READOUTS, "smoke": args.smoke}))
    snap = io_utils.config_snapshot(e, vars(args), {"runstamp": stamp, "plan": plan, "pcm_drift_version": pcm_drift.__version__,
                                                    "input_sha256": h0})
    for k_ in ("python", "numpy", "platform"):
        snap.pop(k_, None)
    io_utils.save_json(snap, run / "config.json")
    t0 = time.perf_counter()
    law = MeasuredLaw(dev, g_min, e9.w_sigma, e9.R, e9.g_ref, e9.law_rows, e9.law_seed, read_noise=True)
    ages = sorted({max(1.0, t * f) for t in t_grid for f in FACTORS})
    sig = [np.asarray(law.sigma_r(e.m, e.c, ages, ro == "ratio"), float) for ro in READOUTS]
    rho = np.array([[[s[ages.index(max(1.0, t * f))] / s[0] for f in FACTORS] for t in t_grid] for s in sig])
    lim, s0 = limits(e, e9, dev, g_min)
    log.info("limits: %s (%.0f s)", ", ".join(f"{k_} {v[0]:.4f}" for k_, v in lim.items()), time.perf_counter() - t0)
    jobs = [(e, e9, g_min, t_grid, e.branch_eval, list(range(i, min(i + e.chunk, e.n_eval))), lim, s0, rho) for i in range(0, e.n_eval, e.chunk)]
    cnt = np.zeros((len(RULES), len(READOUTS), len(t_grid), len(FACTORS), e.n_eval), np.int64)
    with mp.get_context("fork").Pool(e.workers) as pool:
        for i0, c in pool.imap_unordered(worker, jobs):
            cnt[..., i0:i0 + c.shape[-1]] = c
    log.info("arrays done (%.0f s)", time.perf_counter() - t0)
    log.info("R2: the first %d arrays again, counts equal: %s", len(jobs[0][5]), np.array_equal(worker(jobs[0])[1], cnt[..., :len(jobs[0][5])]))
    (run / "records").mkdir(exist_ok=True)
    np.savez_compressed(run / "records" / "counts.npz", cnt=cnt, rho=rho, limits=np.array([lim[r[0]] for r in RULES]), s0=np.array([s0["r"], s0["u"]]))
    n = e.n_eval
    idx = np.random.default_rng(np.random.SeedSequence([e.seed_base, 91])).integers(0, n, (e.n_boot, n))
    den = np.full(n, float(e9.n_mvm * (e9.C // e.m)))
    rows, keep, rows_r = [], {}, []
    for ui, ri, ti, fi in np.ndindex(*cnt.shape[:4]):
        est, lo, hi, _, _, bt, jk = ratio_ci(cnt[ui, ri, ti, fi].astype(float), den, idx, e)
        keep[(ui, ri, ti, fi)] = (est, bt, jk)
        rows.append({"rule": RULES[ui][0], "readout": READOUTS[ri], "t_rel": t_grid[ti], "factor": FACTORS[fi], "rho_used": rho[ri, ti, fi],
                     "rho_true_age": rho[ri, ti, FACTORS.index(1.0)], "fpr": est, "fpr_lo": lo, "fpr_hi": hi})
    for ui, ri in np.ndindex(len(RULES), len(READOUTS)):
        for lo_t in (1.0, 1e2):
            q = [r for r in rows if r["rule"] == RULES[ui][0] and r["readout"] == READOUTS[ri] and r["t_rel"] >= lo_t]
            for f in FACTORS:
                v = [r["fpr"] for r in q if r["factor"] == f]
                rows_r.append({"rule": RULES[ui][0], "readout": READOUTS[ri], "from_t_rel": lo_t, "factor": f, "fpr_min": min(v), "fpr_max": max(v),
                               "within_budget": max(v) <= e.fpr_budget_ucb})
    ti, one = t_grid.index(1e4), FACTORS.index(1.0)
    prim = []
    for pid, f in (("P1", 0.5), ("P2", 2.0), ("P3", 0.1), ("P4", 10.0)):
        a, b = keep[(2, 0, ti, FACTORS.index(f))], keep[(2, 0, ti, one)]
        est, bt, jk = a[0] - b[0], a[1] - b[1], a[2] - b[2]
        lo, hi = bca_interval(bt, est, [jk], e.level)
        prim.append({"id": pid, "claim": f"false-alarm rate of comb_u, direct, t/t0 = 1e+04: assumed age {f:g} times the true one - true age",
                     "estimate": est, "lo": lo, "hi": hi, "p": bca_p(bt, est, [jk])})
    for p, h in zip(prim, holm(np.array([p["p"] for p in prim]))):
        p["p_holm"] = float(h)
    rows_l = [{"readout": ro, "age": t, "sigma_law": sig[ri][i], "rho": sig[ri][i] / sig[ri][0]} for ri, ro in enumerate(READOUTS) for i, t in enumerate(ages)]
    for fn, r in (("law.csv", rows_l), ("fpr.csv", rows), ("range.csv", rows_r), ("primary.csv", prim)):
        write_csv(run / fn, r)
    for r in rows_r:
        if r["from_t_rel"] == 1.0:
            log.info("%s %s, assumed age x %g: false-alarm rate %.4f to %.4f over the ages", r["rule"], r["readout"], r["factor"], r["fpr_min"], r["fpr_max"])
    for p in prim:
        log.info("%s %s: %+.5f (%+.5f to %+.5f), p %.4f, Holm %.4f", p["id"], p["claim"], p["estimate"], p["lo"], p["hi"], p["p"], p["p_holm"])
    log.info("%s run %s finished (%.0f s)", EXP, stamp, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
