#!/usr/bin/env python3
"""E2.1: the residual variance law against the 500-array record of E1.1.

E2 compared the closed-form residual moments with E1's residuals on 20 arrays
per configuration, with fixed tolerances. Here the same model columns are
compared with the E1.1 record (500 arrays, 1000 inferences each), whose
intervals over arrays say how close the model has to be: for every encoding
covered by the model (a, b), sigma_nu, m, readout and t, I report the model
mean, spread and false-alarm rate, the data and their 95 % intervals over
arrays, and whether the model lies inside. For the ratio readout the spread is
also given conditional on the 500 realised reference scales, which separates
the sampling of the reference devices from model error.

Run from the project root:

    python experiments/E2.1/E2_1_model_scale.py --run results/E1.1/<runstamp> [--e2 results/E2/<runstamp>]
    (--trial: a run in a scratch folder before the check script exists)

Outputs per run: results/E2.1/<runstamp>/{config.json, model_vs_data.csv},
logs/E2.1/E2.1_<runstamp>.log.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

import pcm_drift  # noqa: E402
from pcm_drift import io_utils, model  # noqa: E402
from E2_1_config import E21Config  # noqa: E402
from E3_1_backtest_scale import LIB_MODULES, bca_interval  # noqa: E402

ENC_ID = {"a": 0, "b": 1, "c": 2}
FIELDS = [
    "encoding", "sigma_nu", "m", "ratio_norm", "t_rel", "theta", "n_arrays", "n_per_array",
    "mu_data", "mu_lo", "mu_hi", "mu_model", "mu_in",
    "sigma_data", "sigma_lo", "sigma_hi", "sigma_model", "sigma_rel_err", "sigma_rel_err_lo",
    "sigma_rel_err_hi", "sigma_in", "sigma_model_cond", "sigma_cond_rel_err", "sigma_cond_in",
    "fpr_data", "fpr_lo", "fpr_hi", "fpr_model", "fpr_abs_err", "fpr_in", "fpr_model_cond", "fpr_cond_in",
    "flag",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(p):
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="E1.1 run directory")
    ap.add_argument("--e2", default=None, help="E2 run directory for check R0")
    ap.add_argument("--out", default="results/E2.1")
    ap.add_argument("--trial", action="store_true", help="trial run: input files may be missing")
    args = ap.parse_args()

    e21 = E21Config()
    src = Path(args.run)
    src_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    p = model.ModelParams.from_run_config(src_cfg)
    sig_grid = [float(s) for s in src_cfg["config"]["sigma_nu_grid"]]
    m_grid = list(src_cfg["config"]["m_grid"])
    t_grid = [float(t) for t in src_cfg["config"]["t_rel_grid"]]

    code = [ROOT / "experiments" / n for n in ("E2.1/E2_1_model_scale.py", "E2.1/E2_1_config.py",
    "E2.1/E2_1_protocol.md",
                                                "E2.1/independent/e21_check.py", "E3.1/E3_1_backtest_scale.py")]
    code += [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES]
    data = [src / "config.json", src / "summary.csv", src / "thresholds.csv"] + \
        [src / f"per_array_{e}.npz" for e in e21.encodings]
    hashes = {rel(f): sha(f) if f.exists() else None for f in code + data}
    missing = [k for k, v in hashes.items() if v is None]
    if missing and not args.trial:
        print("E2.1: input files missing: " + ", ".join(missing), file=sys.stderr)
        return 1

    paths = io_utils.resolve_paths(args.out, exp="E2.1", suffix="_trial" if args.trial else "")
    log = io_utils.get_logger("E2.1", paths.logs / f"E2.1_{paths.runstamp}.log")
    t_start = time.perf_counter()
    log.info("E2.1 run %s starting; source E1.1 run %s", paths.runstamp, src_cfg.get("runstamp", src.name))
    snap = io_utils.config_snapshot(e21, vars(args), {
        "runstamp": paths.runstamp, "source_runstamp": src_cfg.get("runstamp", src.name),
        "model_params": dataclasses.asdict(p), "pcm_drift_version": pcm_drift.__version__,
        "input_sha256": hashes})
    for k in ("python", "numpy", "platform"):
        snap.pop(k, None)
    io_utils.save_json(snap, paths.run_dir / "config.json")

    theta = {}
    with open(src / "thresholds.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            theta[(r["encoding"], float(r["sigma_nu"]), int(r["m"]), int(r["ratio_norm"]))] = float(r["theta"])
    summ = {}
    with open(src / "summary.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["phase"] == "A":
                summ[(r["encoding"], float(r["sigma_nu"]), int(r["m"]), int(r["ratio_norm"]),
                      float(r["t_rel"]))] = r

    rows, ok_rec = [], True
    for enc in e21.encodings:
        z = np.load(src / f"per_array_{enc}.npz")
        for si, sig in enumerate(sig_grid):
            for mi, m in enumerate(m_grid):
                tag = f"_s{si}_m{m}"
                s_ratio = z["s_ratio" + tag]                                   # (T, A)
                for nm in (0, 1):
                    th = theta[(enc, sig, m, nm)]
                    exc = z[f"exceed_norm{nm}{tag}"].astype(np.float64)           # (T, A)
                    s1 = z[f"s1_norm{nm}{tag}"]
                    s2 = z[f"s2_norm{nm}{tag}"]
                    n_a = int(z[f"n_per_array_norm{nm}{tag}"])
                    A = exc.shape[1]
                    rng = np.random.default_rng(np.random.SeedSequence(
                        [e21.seed_base, e21.branch_bootstrap, ENC_ID[enc], si, mi, nm]))
                    W = np.stack([np.bincount(rng.integers(0, A, A), minlength=A)
                                  for _ in range(e21.n_boot)]).astype(np.float64)
                    rate_b = (W @ exc.T) / (W.sum(1)[:, None] * n_a)                # (B, T)
                    jk = (exc.sum(1)[None, :] - exc.T) / ((A - 1) * n_a)          # (A, T)
                    for ti, t in enumerate(t_grid):
                        r = summ[(enc, sig, m, nm, t)]
                        n_tot = A * n_a
                        fpr_d = exc[ti].sum() / n_tot
                        mu_d = s1[ti].sum() / n_tot
                        sd_d = float(np.sqrt(max(s2[ti].sum() / n_tot - mu_d ** 2, 0.0)))
                        ok_rec &= bool(int(exc[ti].sum()) == int(r["n_exceed"])
                                       and abs(mu_d - float(r["mean_r"])) <= 1e-12 * max(1.0, abs(mu_d))
                                       and abs(sd_d - float(r["sigma_r"])) <= 1e-12 * sd_d)
                        L = float(np.log(t))
                        mu_m, sd_m = model.r_moments(enc, m, L, sig, p, bool(nm))
                        fpr_m = model.predict_fpr(mu_m, sd_m, th)
                        if nm == 1:
                            mu0, sd0 = model.r_moments(enc, m, L, sig, p, False)
                            s = s_ratio[ti]
                            es1, es2 = float(s.mean()), float((s * s).mean())
                            mu_c = es1 * mu0
                            sd_c = float(np.sqrt(max(es2 * (sd0 ** 2 + mu0 ** 2) - mu_c ** 2, 0.0)))
                            fpr_c = model.predict_fpr(mu_c, sd_c, th)
                        sl, sh = float(r["sigma_boot_lo"]), float(r["sigma_boot_hi"])
                        ml, mh = float(r["mean_boot_lo"]), float(r["mean_boot_hi"])
                        fl, fh_ = bca_interval(rate_b[:, ti], fpr_d, [jk[:, ti]], e21.ci_level)
                        s_err = sd_m / sd_d - 1.0
                        flags = []
                        if abs(s_err) > e21.tol_sigma_rel:
                            flags.append("SIGMA")
                        if abs(fpr_m - fpr_d) > e21.tol_fpr_abs:
                            flags.append("FPR")
                        if enc == "a" and abs(mu_d) > e21.mu_floor and abs(mu_m / mu_d - 1.0) > e21.tol_mu_rel:
                            flags.append("MU")
                        rows.append({
                            "encoding": enc, "sigma_nu": sig, "m": m, "ratio_norm": nm, "t_rel": t,
                            "theta": th, "n_arrays": A, "n_per_array": n_a,
                            "mu_data": mu_d, "mu_lo": ml, "mu_hi": mh, "mu_model": mu_m,
                            "mu_in": int(ml <= mu_m <= mh),
                            "sigma_data": sd_d, "sigma_lo": sl, "sigma_hi": sh, "sigma_model": sd_m,
                            "sigma_rel_err": s_err, "sigma_rel_err_lo": sd_m / sh - 1.0,
                            "sigma_rel_err_hi": sd_m / sl - 1.0, "sigma_in": int(sl <= sd_m <= sh),
                            "sigma_model_cond": sd_c if nm == 1 else "",
                            "sigma_cond_rel_err": sd_c / sd_d - 1.0 if nm == 1 else "",
                            "sigma_cond_in": int(sl <= sd_c <= sh) if nm == 1 else "",
                            "fpr_data": fpr_d, "fpr_lo": fl, "fpr_hi": fh_, "fpr_model": fpr_m,
                            "fpr_abs_err": fpr_m - fpr_d, "fpr_in": int(fl <= fpr_m <= fh_),
                            "fpr_model_cond": fpr_c if nm == 1 else "",
                            "fpr_cond_in": int(fl <= fpr_c <= fh_) if nm == 1 else "",
                            "flag": "+".join(flags),
                        })
        log.info("encoding %s done", enc)

    with open(paths.run_dir / "model_vs_data.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    log.info("written: model_vs_data.csv (%d rows)", len(rows))

    for enc in e21.encodings:
        for nm in (0, 1):
            rs = [r for r in rows if r["encoding"] == enc and r["ratio_norm"] == nm]
            late = [r for r in rs if r["t_rel"] > 1.0]
            errs = np.array([abs(r["sigma_rel_err"]) for r in rs])
            msg = (f"encoding {enc}, {'ratio' if nm else 'direct'} readout: sigma_model inside the interval in "
                   f"{sum(r['sigma_in'] for r in rs)} of {len(rs)} rows (|rel err| median {np.median(errs):.4f}, "
                   f"max {errs.max():.4f}); FPR model inside the fixed-theta interval in "
                   f"{sum(r['fpr_in'] for r in late)} of {len(late)} rows with t > t0")
            if nm == 1:
                ce = np.array([abs(r["sigma_cond_rel_err"]) for r in rs])
                msg += (f"; conditional on the realised reference scales: sigma inside in "
                        f"{sum(r['sigma_cond_in'] for r in rs)} of {len(rs)} (|rel err| median {np.median(ce):.4f}, "
                        f"max {ce.max():.4f}), FPR inside in {sum(r['fpr_cond_in'] for r in late)} of {len(late)}")
            if enc == "a":
                msg += f"; mean inside in {sum(r['mu_in'] for r in rs)} of {len(rs)}"
            log.info(msg)
    log.info("E2 tolerance flags: %d of %d rows", sum(1 for r in rows if r["flag"]), len(rows))
    log.info("R2 per-array record reproduces every E1.1 row (exceedances exactly, mean and spread to 1e-12): %s",
             "PASS" if ok_rec else "FAIL")

    ok_r0 = True
    if args.e2:
        ref = {}
        with open(Path(args.e2) / "model_vs_data.csv", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                ref[(r["encoding"], float(r["sigma_nu"]), int(r["m"]), int(r["ratio_norm"]),
                     float(r["t_rel"]))] = (float(r["mu_model"]), float(r["sigma_model"]))
        n_cmp = n_diff = 0
        for r in rows:
            k = (r["encoding"], r["sigma_nu"], r["m"], r["ratio_norm"], r["t_rel"])
            if k in ref:
                n_cmp += 1
                n_diff += int(ref[k] != (r["mu_model"], r["sigma_model"]))
        ok_r0 = n_cmp == len(rows) and n_diff == 0
        log.info("R0 model columns against E2 %s: %d rows compared, %d differ: %s", Path(args.e2).name,
                 n_cmp, n_diff, "PASS" if ok_r0 else "FAIL")
    h1 = {rel(f): sha(f) if f.exists() else None for f in code + data}
    ok_in = h1 == hashes
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok_in else "FAIL")
    log.info("E2.1 run %s complete in %.1f s; every number above traces to %s",
             paths.runstamp, time.perf_counter() - t_start, paths.run_dir)
    return 0 if (ok_rec and ok_r0 and ok_in) else 1


if __name__ == "__main__":
    sys.exit(main())
