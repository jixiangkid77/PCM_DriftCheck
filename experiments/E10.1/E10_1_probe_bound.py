"""E10.1: the detection bound of E10 for an observer who also holds one probe read from before the fault.

Protocol: experiments/E10.1/E10_1_protocol.md. Device models, arrays and row statistics are those of E10.
Output: results/E10.1/<run>/bound.csv, config.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import ndtri  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

from pcm_drift import io_utils  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402
from E10_config import MODEL_CASES, E10Config  # noqa: E402
from E10_detection_bound import (Tables, file_hashes, group_values, p_two_sided, solve_dmin,  # noqa: E402
                                 stats_of, t_grid_of, t_s_of, var_parts, weights, write_csv)
from E10_1_config import E10_1Config  # noqa: E402


def dmin_of(var, lam, za, target):
    q = lam / np.sqrt(var.ravel())
    d, flag = solve_dmin(lambda delta: float(p_two_sided(delta * q, za).mean()), target)
    return d, flag, float(p_two_sided(q, za).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E10.1")
    args = ap.parse_args()
    cfg = dataclasses.replace(E10_1Config(), n_arrays=4) if args.smoke else E10_1Config()
    e10 = E10Config()
    p = physics_params(E1Config())
    inputs = [ROOT / "experiments" / n for n in (
        "E10.1/E10_1_probe_bound.py", "E10.1/E10_1_config.py", "E10.1/E10_1_protocol.md",
        "E10.1/independent/e101_check.py", "E10/E10_detection_bound.py", "E10/E10_config.py")] + \
        sorted((ROOT / "src" / "pcm_drift").glob("*.py"))
    h0 = file_hashes(inputs)
    paths = io_utils.resolve_paths(args.out, exp="E10.1", suffix="_smoke" if args.smoke else "")
    log = io_utils.get_logger("E10.1", paths.logs / f"E10.1_{paths.runstamp}.log")
    log.info("E10.1 run %s starting (smoke=%s)", paths.runstamp, args.smoke)
    t_start = time.perf_counter()
    snap = io_utils.config_snapshot(cfg, vars(args), {"runstamp": paths.runstamp, "input_sha256": h0})
    for k in ("python", "numpy", "platform"):
        snap.pop(k, None)
    io_utils.save_json(snap, paths.run_dir / "config.json")

    lam = e10.c / e10.m
    za = float(ndtri(1.0 - cfg.alpha / 2.0))
    wU = [group_values(weights(e10, a), e10.m, e10.c) for a in range(cfg.n_arrays)]
    probe = np.stack([np.random.default_rng(np.random.SeedSequence([cfg.seed_base, a])).random(e10.R)
                      for a in range(cfg.n_arrays)])[:, :, None]                     # (arrays, rows, 1)
    rows = []
    for case in [c for c in MODEL_CASES if c[1] == "measured"]:
        st = stats_of(case, e10, p)
        tab = Tables(st, e10)
        v = tab.v
        for t in t_grid_of(case, e10):
            if t == 1.0:
                continue
            var_t = np.stack([var_parts(tab.at(t)[1], v, w, U, lam, 1, False) for w, U in wU])
            d_n, _, p_n = dmin_of(var_t, lam, za, cfg.target)
            for ratio in cfg.age_ratio:
                t1 = max(ratio * t, 1.0)
                var_1 = np.stack([var_parts(tab.at(t1)[1], v, w, U, lam, 1, False) for w, U in wU])
                for rk in cfg.rho:
                    rho = {"0": 0.0, "F": st.F(t1) / st.F(t), "1": 1.0}[rk]
                    cov = np.stack([var_parts(tab.cov(t, t1, rho), v, w, U, lam, 1, False) for w, U in wU])
                    # what the other rows, known after the fault, leave unknown of the old probe
                    innov = np.maximum(var_1 - cov ** 2 / var_t, 0.0)
                    noise = (probe ** 2 * innov).sum(axis=1, keepdims=True) - probe ** 2 * innov
                    removed = (probe * cov) ** 2 / (probe ** 2 * var_1 + noise) / var_t
                    d_p, f_p, p_p = dmin_of(var_t * (1.0 - removed), lam, za, cfg.target)
                    full = np.maximum(var_t - cov ** 2 / var_1, 1e-30 * var_t)
                    d_f, f_f, p_f = dmin_of(full, lam, za, cfg.target)
                    rows.append({"case": case[0], "t_rel": t, "t_s": t_s_of(case, t), "t1_over_t": ratio,
                                 "rho_kind": rk, "rho": rho, "dmin_none": d_n, "dmin_probe": d_p,
                                 "dmin_probe_flag": f_p, "dmin_every_row": d_f, "dmin_every_row_flag": f_f,
                                 "p_none_at1": p_n, "p_probe_at1": p_p, "p_every_row_at1": p_f,
                                 "removed_p50": float(np.median(removed)), "removed_max": float(removed.max())})
        log.info("%s: %d rows", case[0], sum(r["case"] == case[0] for r in rows))
    write_csv(paths.run_dir / "bound.csv", rows)
    for r in rows:
        if r["case"] == MODEL_CASES[0][0]:
            log.info("%s t/t0 %g, probe at %g t, reads %s: d_min %.2f without, %.2f with the probe, %.2f with every row",
                     r["case"], r["t_rel"], r["t1_over_t"], r["rho_kind"], r["dmin_none"], r["dmin_probe"],
                     r["dmin_every_row"])
    log.info("smallest d_min with the probe over the measured models: %.2f",
             min(r["dmin_probe"] for r in rows))
    ok = file_hashes(inputs) == h0
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok else "FAIL")
    log.info("E10.1 run %s complete in %.1f s", paths.runstamp, time.perf_counter() - t_start)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
