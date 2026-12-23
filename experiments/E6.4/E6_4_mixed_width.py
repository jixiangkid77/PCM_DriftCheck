#!/usr/bin/env python3
"""E6.4: the digitized checker with 10-bit checksum columns and 8-bit data columns, and with
every column at 10 bits, through the PWL band evaluator, on the arrays of E3.1.

E6.2 found that the 8-bit checker designed by E6's procedure exceeds the float band by 1.1 to
1.4 percentage points at every t >= 10 t0: the rounding variance (1 + c^2/m) q^2 / 12 is 2.2
times the variance of the float residual at t0, so the t0 statistic is dominated by rounding,
whose tail is lighter than that of the drifted residual. The checksum column carries 1 of the
1 + c^2/m: with the checksum columns at 10 bits (step q/4) and the data columns at 8 bits the
rounding variance falls to (1/16 + c^2/m) q^2 / 12. Here both variants run through E6's design
procedure (theta0_code from the calibration ensemble, the digitized law, the 32-segment PWL
evaluator with its coefficients formed for the variant) and E6.2's backtest.

Run from the project root:

    python experiments/E6.4/E6_4_mixed_width.py              (full run)
    python experiments/E6.4/E6_4_mixed_width.py --smoke      (pipeline check)

Outputs per run: results/E6.4/<runstamp>/{config.json, fpr_bittrue.csv, band_error.csv,
design.json, records/counts.npz}, logs/E6.4/E6.4_<runstamp>.log.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

import pcm_drift  # noqa: E402
from pcm_drift import checksum, encodings, io_utils, model  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_1_config import E31Config  # noqa: E402
from E3_1_backtest_scale import build_array  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402
from E6_config import E6Config  # noqa: E402
from E6_checker_flow import LMAX, alarm_of, pwl_eval_int, seg_u_of_L  # noqa: E402
from E6_2_config import E62Config  # noqa: E402
from E6_4_config import VARIANTS, E64Config  # noqa: E402


def file_hashes(paths):
    return {Path(q).relative_to(ROOT).as_posix():
            hashlib.sha256(Path(q).read_bytes()).hexdigest() if Path(q).exists() else None for q in paths}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        keys = list(dict.fromkeys(k_ for r in rows for k_ in r))
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def codes(sY, q, b):
    lo, hi = -(2 ** (b - 1)), 2 ** (b - 1) - 1
    cd = np.clip(np.round(sY / q), lo, hi).astype(np.int64)
    return cd, (cd == lo) | (cd == hi)


def stats_of(state, layout, X, t, q, logm, csc, cfg):
    """Float statistic |s r| (E3.1's float32 rounding) and the RTL residual of every variant: |(code_ck << logm)
    - csc (sum of the data codes << (b_ck - b_d))|, in units of the checksum step; clipped codes per variant."""
    M, _ = encodings.effective_matrix(state, layout, float(t), False, cfg)
    Y = X @ M
    s = encodings._ratio_scale(state, float(t), True)
    r = checksum.residuals(Y, layout).astype(np.float32).astype(np.float64)
    C, K, m = layout.C, layout.K, layout.m
    N = Y.shape[0]
    cd, cl = {}, {}
    for b in sorted({v[1] for v in VARIANTS} | {v[2] for v in VARIANTS}):
        cd[b], cl[b] = codes(s * Y, q[b], b)
    z, clip = {}, {}
    for name, bck, bd, _ in VARIANTS:
        ck = cd[bck][:, C:]
        dsum = cd[bd][:, :C].reshape(N, K, m).sum(axis=2)
        z[name] = np.abs((ck << logm) - csc * (dsum << (bck - bd)))
        clip[name] = int(cl[bck][:, C:].sum() + cl[bd][:, :C].sum())
    return np.abs(s * r), z, clip


def sigma_dig(sd, q_ck, q_d, m, c):
    """Fault-free residual scale with independent uniform rounding of the checksum output (step q_ck) and of the
    m data outputs (step q_d) weighted by lambda = c / m: sqrt(sd^2 + (q_ck^2 + c^2 q_d^2 / m) / 12)."""
    return math.sqrt(sd * sd + (q_ck * q_ck + c * c * q_d * q_d / m) / 12.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E6.4")
    args = ap.parse_args()
    cfg, e3, e31, e6, e62, e64 = E1Config(), E3Config(), E31Config(), E6Config(), E62Config(), E64Config()
    p = physics_params(cfg)
    t_grid = list(e3.t_rel_grid)
    N = e31.n_mvm
    n_cal, n_eval, n_boot = e62.n_cal, e62.n_eval, e62.n_boot
    if args.smoke:
        n_cal, n_eval, n_boot, N = 20, 12, 200, 300
    inputs = [ROOT / "experiments" / n for n in (
        "E6.4/E6_4_mixed_width.py", "E6.4/E6_4_config.py", "E6.4/E6_4_protocol.md", "E6.4/independent/e64_check.py",
        "E6.2/E6_2_config.py", "E6/E6_checker_flow.py", "E6/E6_config.py", "E3.1/E3_1_backtest_scale.py",
        "E3.1/E3_1_config.py",
        "E3/E3_config.py", "E3/E3_validity_domain_scan.py",
        "E1/E1_config.py")] + sorted((ROOT / "src" / "pcm_drift").glob("*.py"))
    h0 = file_hashes(inputs)
    if any(v is None for v in h0.values()) and not args.smoke:
        print("E6.4: input files missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    paths = io_utils.resolve_paths(args.out, exp="E6.4", suffix="_smoke" if args.smoke else "")
    log = io_utils.get_logger("E6.4", paths.logs / f"E6.4_{paths.runstamp}.log")
    t_start = time.perf_counter()
    log.info("E6.4 run %s starting (smoke=%s, %d calibration and %d evaluation arrays, %d inferences, %d variants)",
             paths.runstamp, args.smoke, n_cal, n_eval, N, len(VARIANTS))
    snap = io_utils.config_snapshot(e64, vars(args), {"runstamp": paths.runstamp, "n_cal": n_cal, "n_eval": n_eval,
                                                      "n_mvm": N, "n_boot": n_boot, "e6": dataclasses.asdict(e6),
                                                      "e62": dataclasses.asdict(e62),
                                                      "variants": [list(v) for v in VARIANTS],
                                                      "pcm_drift_version": pcm_drift.__version__, "input_sha256": h0})
    for k_ in ("python", "numpy", "platform"):
        snap.pop(k_, None)
    io_utils.save_json(snap, paths.run_dir / "config.json")
    (paths.run_dir / "records").mkdir(exist_ok=True)

    sig, m, c = e6.sigma_nu, e6.m, e6.c
    logm = int(np.log2(m))
    csc = c
    _, sd0 = model.r_moments("b", m, 0.0, sig, p, True, lam_scale=c)
    rho = np.array([model.r_moments("b", m, float(np.log(t)), sig, p, True, lam_scale=c)[1] / sd0 for t in t_grid])
    Lgrid = np.linspace(0.0, LMAX, 49)
    sd_grid = np.array([model.r_moments("b", m, float(L), sig, p, True, lam_scale=c)[1] for L in Lgrid])

    def sd_an(L):
        return float(np.interp(L, Lgrid, sd_grid))

    # calibration (E6.2's): float theta0, full scale from |s y| at t0, theta0_code per variant
    ymax, u0 = 0.0, []
    for a in range(n_cal):
        st, ly, X = build_array("b", sig, m, c, a, e31.branch_cal_device, e31.branch_cal_inputs, cfg, e3, N)
        M, _ = encodings.effective_matrix(st, ly, 1.0, False, cfg)
        Y = X @ M
        s0 = encodings._ratio_scale(st, 1.0, True)
        ymax = max(ymax, float(np.abs(s0 * Y).max()))
        u0.append(np.abs(s0 * checksum.residuals(Y, ly).astype(np.float32).astype(np.float64)).ravel())
    theta0 = float(np.quantile(np.concatenate(u0), 1.0 - e3.fpr0))
    del u0
    FS = 2.0 * ymax
    q = {b: FS / 2 ** b for b in (8, 10)}
    zc = {v[0]: [] for v in VARIANTS}
    for a in range(n_cal):
        st, ly, X = build_array("b", sig, m, c, a, e31.branch_cal_device, e31.branch_cal_inputs, cfg, e3, N)
        _, z, _ = stats_of(st, ly, X, 1.0, q, logm, csc, cfg)
        for k_ in zc:
            zc[k_].append(z[k_].ravel())
    theta0_code = {k_: float(np.quantile(np.concatenate(v_), 1.0 - e3.fpr0)) for k_, v_ in zc.items()}
    del zc
    ok_sd = abs(sigma_dig(sd_an(0.3), q[8], q[8], m, c) / model.sigma_digitized(sd_an(0.3), q[8], m) - 1.0) < 1e-12

    nsl, ub, fb = e6.n_seg_log, e6.u_bits, e6.f_frac_bits
    nseg = 1 << nsl
    nodes = np.linspace(0.0, LMAX, nseg + 1)
    Ld = np.linspace(0.0, LMAX, 481)
    segd, ud = seg_u_of_L(Ld, nsl, ub)
    design, thr_int, band_rows, ok_range = {}, {}, [], True
    for name, bck, bd, mode in VARIANTS:
        def rho_d(L, bck=bck, bd=bd):
            return sigma_dig(sd_an(L), q[bck], q[bd], m, c) / sigma_dig(sd_an(0.0), q[bck], q[bd], m, c)

        def f_exact(L, name=name, rho_d=rho_d):
            return theta0_code[name] * rho_d(L) * (1 << fb)

        WR = bck + logm + 2 + fb
        d_ = {"bits_checksum": bck, "bits_data": bd, "mode": mode, "theta0_code": theta0_code[name], "WR": WR,
              "data_shift": bck - bd, "residual_bits": bck + logm + 1,
              "threshold_t0_over_float": theta0_code[name] * q[bck] / m / theta0}
        if mode == "pwl":
            base = np.round([f_exact(L) for L in nodes[:-1]]).astype(np.int64)
            ends = np.round([f_exact(L) for L in nodes[1:]]).astype(np.int64)
            dlt = ends - base
            rng_ok = bool(base.max() < 2 ** WR and dlt.max() < 2 ** (WR - 1) and dlt.min() >= 0)
            ok_range &= rng_ok
            f_hw = pwl_eval_int(base, dlt, segd, ud, ub).astype(float)
            f_ex = np.array([f_exact(L) for L in Ld])
            eps = np.abs(f_hw - f_ex) / f_ex
            d_.update({"base": base.tolist(), "dlt": dlt.tolist(), "coefficients_in_range": rng_ok,
                       "eps_max": float(eps.max())})
            band_rows += [{"variant": name, "L": float(Ld[i]), "t_rel": float(np.exp(Ld[i])), "f_exact": float(f_ex[i]),
                           "f_hw": float(f_hw[i]), "eps_f": float(eps[i])} for i in range(len(Ld))]
        for ti, t in enumerate(t_grid):
            L = float(np.log(t))
            if mode == "pwl":
                sg, u = seg_u_of_L(np.array([L]), nsl, ub)
                thr_int[(name, ti)] = int(pwl_eval_int(np.asarray(d_["base"]), np.asarray(d_["dlt"]), sg, u, ub)[0])
            else:
                thr_int[(name, ti)] = int(round(f_exact(L)))
        design[name] = d_
    write_csv(paths.run_dir / "band_error.csv", band_rows)
    io_utils.save_json({"theta0": theta0, "FS": FS, "q": q, "n_seg": nseg, "u_bits": ub, "f_frac_bits": fb,
                        "variants": design}, paths.run_dir / "design.json")
    log.info("calibration: theta0 %.10g, full scale %.4f, q %s; theta0_code %s; threshold at t0 over the float band %s; "
             "PWL band error max %s; coefficients in range %s", theta0, FS, {b: round(v, 6) for b, v in q.items()},
             {k_: round(v_, 4) for k_, v_ in theta0_code.items()},
             {k_: round(v_["threshold_t0_over_float"], 4) for k_, v_ in design.items()},
             {k_: round(v_["eps_max"], 4) for k_, v_ in design.items() if "eps_max" in v_}, ok_range)
    band = theta0 * rho

    # evaluation
    T, K = len(t_grid), cfg.C // m
    names = [v[0] for v in VARIANTS]
    cnt_f = np.zeros((n_eval, T), np.int64)
    cnt_fk = np.zeros((n_eval, T, K), np.int64)
    cnt_b = {k_: np.zeros((n_eval, T), np.int64) for k_ in names}
    clip = {k_: np.zeros((n_eval, T), np.int64) for k_ in names}
    for a in range(n_eval):
        st, ly, X = build_array("b", sig, m, c, a, e31.branch_eval_device, e31.branch_eval_inputs, cfg, e3, N)
        for ti, t in enumerate(t_grid):
            uf, z, cl = stats_of(st, ly, X, t, q, logm, csc, cfg)
            ex = uf > band[ti]
            cnt_fk[a, ti] = ex.sum(axis=0)
            cnt_f[a, ti] = int(ex.sum())
            for k_ in names:
                cnt_b[k_][a, ti] = int(alarm_of(z[k_], thr_int[(k_, ti)], fb).sum())
                clip[k_][a, ti] = cl[k_]
        if (a + 1) % 100 == 0 or a + 1 == n_eval:
            log.info("%d of %d evaluation arrays (%.1f s)", a + 1, n_eval, time.perf_counter() - t_start)

    den = float(N * K)
    rng = np.random.default_rng(np.random.SeedSequence([e3.seed_base, e62.branch_bootstrap]))
    w = np.stack([np.bincount(rng.integers(0, n_eval, n_eval), minlength=n_eval) for _ in range(n_boot)]).astype(float)
    a_ = (1.0 - e62.ci_level) / 2.0

    def rate_iv(x):
        bs = (w @ x) / (w.sum(axis=1) * den)
        return float(x.sum() / (n_eval * den)), float(np.quantile(bs, a_)), float(np.quantile(bs, 1 - a_))
    rows, gate = [], {k_: 0.0 for k_ in names}
    for ti, t in enumerate(t_grid):
        f_, f_lo, f_hi = rate_iv(cnt_f[:, ti])
        for name, bck, bd, mode in VARIANTS:
            r_, r_lo, r_hi = rate_iv(cnt_b[name][:, ti])
            d_, d_lo, d_hi = rate_iv(cnt_b[name][:, ti] - cnt_f[:, ti])
            gate[name] = max(gate[name], abs(d_))
            rows.append({"variant": name, "bits_checksum": bck, "bits_data": bd, "mode": mode, "t_rel": t,
                         "f_int": thr_int[(name, ti)],
                         "threshold_over_float": thr_int[(name, ti)] / (1 << fb) * q[bck] / m / band[ti],
                         "fpr_bittrue": r_, "fpr_bittrue_lo": r_lo, "fpr_bittrue_hi": r_hi, "fpr_float_ref": f_,
                         "fpr_float_lo": f_lo, "fpr_float_hi": f_hi, "diff": d_, "diff_lo": d_lo, "diff_hi": d_hi,
                         "clipped_code_share": float(clip[name][:, ti].sum() / (n_eval * N * (cfg.C + K)))})
    write_csv(paths.run_dir / "fpr_bittrue.csv", rows)
    np.savez_compressed(paths.run_dir / "records" / "counts.npz", t_rel=np.asarray(t_grid), cnt_float=cnt_f,
                        cnt_float_groups=cnt_fk, weights=w.astype(np.int16),
                        **{f"cnt_bittrue_{k_}": v_ for k_, v_ in cnt_b.items()},
                        **{f"clipped_{k_}": v_ for k_, v_ in clip.items()})
    for r in rows:
        log.info("%s, t/t0 %g: bit-true %.5f [%.5f, %.5f], float %.5f, difference %+.5f [%+.5f, %+.5f], threshold over "
                 "the float band %.4f", r["variant"], r["t_rel"], r["fpr_bittrue"], r["fpr_bittrue_lo"],
                 r["fpr_bittrue_hi"], r["fpr_float_ref"], r["diff"], r["diff_lo"], r["diff_hi"], r["threshold_over_float"])
    for name in names:
        log.info("gate of E6 (|bit-true - float| <= %.3f at every t), %s: largest %.5f: %s", e6.tol_fpr_abs, name,
                 gate[name], "PASS" if gate[name] <= e6.tol_fpr_abs else "FAIL")
    log.info("R1 the mixed-width rounding variance reduces to E6's for equal steps: %s", "PASS" if ok_sd else "FAIL")
    ok_r0 = True
    if args.smoke:
        log.info("R0 reproduction of E6.2: not applicable to a smoke run")
    else:
        rd = ROOT / "results" / "E6.2" / e64.r0_e62_run
        fz, fd = rd / "records" / "counts.npz", rd / "design.json"
        if fz.exists() and fd.exists():
            z = np.load(fz)
            dj = json.loads(fd.read_text(encoding="utf-8"))
            same = (np.array_equal(z["cnt_float"], cnt_f) and np.array_equal(z["cnt_float_groups"], cnt_fk)
                    and np.array_equal(z["cnt_bittrue_8"], cnt_b["b8_pwl"])
                    and np.array_equal(z["cnt_bittrue_10"], cnt_b["b10_register"])
                    and dj["theta0"] == theta0 and dj["FS"] == FS and dj["base"] == design["b8_pwl"]["base"]
                    and dj["dlt"] == design["b8_pwl"]["dlt"] and dj["theta0_code"]["8"] == theta0_code["b8_pwl"]
                    and dj["theta0_code"]["10"] == theta0_code["b10_register"])
            ok_r0 = bool(same)
            log.info("R0 against E6.2 run %s (float counts, 8-bit PWL and 10-bit register counts, theta0, full scale, "
                     "theta0_code, PWL coefficients): %s", e64.r0_e62_run, "PASS" if ok_r0 else "FAIL")
        else:
            ok_r0 = False
            log.info("R0 against E6.2: FAIL (records not found)")
    ok_in = file_hashes(inputs) == h0
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok_in else "FAIL")
    log.info("E6.4 run %s complete in %.1f s; every number above traces to %s", paths.runstamp,
             time.perf_counter() - t_start, paths.run_dir)
    return 0 if (ok_r0 and ok_in and ok_range and ok_sd) else 1


if __name__ == "__main__":
    sys.exit(main())
