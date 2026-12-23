#!/usr/bin/env python3
"""E6.2: E6's bit-true false-alarm backtest on the 500-array ensembles of E3.1.

E6 calibrated the digitized checker (full scale, theta0_code per output bit
width, the 32-segment PWL band at 8 bits) on the 20 arrays of E3 and compared
its bit-true false-alarm rate with the float band on the same arrays. Here the
same design procedure runs on the 500 calibration arrays of E3.1 and the rates
come from the first 500 evaluation arrays of E3.1 (encoding b, sigma_nu = 0.02,
m = 16, c = 1, ratio readout), with array bootstrap intervals and paired
differences: the bit-true rate at 6, 8 and 10 bits (8 bits through the PWL
evaluator, 6 and 10 through a register value per t), the float reference (the
band of E3.1), and the control that keeps the analog growth law after the ADC.

Run from the project root:

    python experiments/E6.2/E6_2_bittrue_scale.py              (full run)
    python experiments/E6.2/E6_2_bittrue_scale.py --smoke      (pipeline check)

Outputs per run: results/E6.2/<runstamp>/{config.json, fpr_bittrue.csv,
band_error.csv, design.json, records/counts.npz}, logs/E6.2/E6.2_<runstamp>.log.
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
import re  # noqa: E402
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
from E3_1_backtest_scale import build_array, tag_of  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402
from E6_config import E6Config  # noqa: E402
from E6_checker_flow import LMAX, alarm_of, pwl_eval_int, seg_u_of_L  # noqa: E402
from E6_2_config import E62Config  # noqa: E402

E31_RUN = "results/E3.1/20261220_0404"


def stats_of(state, layout, X, t, bits, q, logm, csc, cfg):
    """Float residual (E3.1's float32 rounding, ratio scale) and the RTL residual |m code_ck - c sum code| per bit
    width at relative time t; also the clipped codes."""
    M, _ = encodings.effective_matrix(state, layout, float(t), False, cfg)
    Y = X @ M
    s = encodings._ratio_scale(state, float(t), True)
    r = checksum.residuals(Y, layout).astype(np.float32).astype(np.float64)
    out, clip = {}, {}
    C, K, m = layout.C, layout.K, layout.m
    N = Y.shape[0]
    for b in bits:
        lo, hi = -(2 ** (b - 1)), 2 ** (b - 1) - 1
        cd = np.clip(np.round(s * Y / q[b]), lo, hi).astype(np.int64)
        out[b] = np.abs((cd[:, C:] << logm) - csc * cd[:, :C].reshape(N, K, m).sum(axis=2))
        clip[b] = int(((cd == lo) | (cd == hi)).sum())
    return np.abs(s * r), out, clip, Y, s


def file_hashes(paths):
    return {Path(q).relative_to(ROOT).as_posix():
            hashlib.sha256(Path(q).read_bytes()).hexdigest() if Path(q).exists() else None for q in paths}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        keys = list(dict.fromkeys(k_ for r in rows for k_ in r))
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def rtl_coefficients():
    """base and dlt of rtl/E6/pwl_case.vh (the coefficients synthesized by E6), for comparison."""
    f = ROOT / "rtl" / "E6" / "pwl_case.vh"
    if not f.exists():
        return None
    rows = re.findall(r"(\d+)'d(\d+): begin base = \d+'d(\d+); dlt = \d+'d(\d+);", f.read_text())
    return np.array([int(r[2]) for r in rows]), np.array([int(r[3]) for r in rows])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E6.2")
    args = ap.parse_args()
    cfg, e3, e31, e6, e62 = E1Config(), E3Config(), E31Config(), E6Config(), E62Config()
    p = physics_params(cfg)
    t_grid = list(e3.t_rel_grid)
    bits = list(e6.by_grid)
    N = e31.n_mvm
    n_cal, n_eval, n_boot = e62.n_cal, e62.n_eval, e62.n_boot
    if args.smoke:
        n_cal, n_eval, n_boot, N = 20, 12, 200, 300
    inputs = [ROOT / "experiments" / n for n in (
        "E6.2/E6_2_bittrue_scale.py", "E6.2/E6_2_config.py", "E6.2/E6_2_protocol.md", "E6.2/independent/e62_check.py",
        "E6/E6_checker_flow.py", "E6/E6_config.py", "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py",
        "E3/E3_config.py",
        "E3/E3_validity_domain_scan.py", "E1/E1_config.py")] + sorted((ROOT / "src" / "pcm_drift").glob("*.py")) + \
        [ROOT / "rtl" / "E6" / "pwl_case.vh"]
    h0 = file_hashes(inputs)
    if any(v is None for v in h0.values()) and not args.smoke:
        print("E6.2: input files missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    paths = io_utils.resolve_paths(args.out, exp="E6.2", suffix="_smoke" if args.smoke else "")
    log = io_utils.get_logger("E6.2", paths.logs / f"E6.2_{paths.runstamp}.log")
    t_start = time.perf_counter()
    log.info("E6.2 run %s starting (smoke=%s, %d calibration and %d evaluation arrays, %d inferences)",
             paths.runstamp, args.smoke, n_cal, n_eval, N)
    snap = io_utils.config_snapshot(e62, vars(args), {"runstamp": paths.runstamp, "n_cal": n_cal, "n_eval": n_eval,
                                                      "n_mvm": N, "e6": dataclasses.asdict(e6),
                                                      "pcm_drift_version": pcm_drift.__version__,
                                                      "input_sha256": h0})
    for k_ in ("python", "numpy", "platform"):
        snap.pop(k_, None)
    io_utils.save_json(snap, paths.run_dir / "config.json")
    (paths.run_dir / "records").mkdir(exist_ok=True)

    sig, m, c = e6.sigma_nu, e6.m, e6.c
    logm = int(np.log2(m))
    csc = c
    # law of the float band (E3.1's) and the 49-point interpolant of E6
    _, sd0 = model.r_moments("b", m, 0.0, sig, p, True, lam_scale=c)
    rho = np.array([model.r_moments("b", m, float(np.log(t)), sig, p, True, lam_scale=c)[1] / sd0 for t in t_grid])
    Lgrid = np.linspace(0.0, LMAX, 49)
    sd_grid = np.array([model.r_moments("b", m, float(L), sig, p, True, lam_scale=c)[1] for L in Lgrid])

    def sd_an(L):
        return float(np.interp(L, Lgrid, sd_grid))

    # calibration: float theta0 (E3.1), full scale from |s y| at t0, theta0_code per bit width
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
    q = {b: FS / 2 ** b for b in bits}
    zc = {b: [] for b in bits}
    for a in range(n_cal):
        st, ly, X = build_array("b", sig, m, c, a, e31.branch_cal_device, e31.branch_cal_inputs, cfg, e3, N)
        _, z, _, _, _ = stats_of(st, ly, X, 1.0, bits, q, logm, csc, cfg)
        for b in bits:
            zc[b].append(z[b].ravel())
    theta0_code = {b: float(np.quantile(np.concatenate(zc[b]), 1.0 - e3.fpr0)) for b in bits}
    del zc

    def rho_dig(b, L):
        return model.sigma_digitized(sd_an(L), q[b], m) / model.sigma_digitized(sd_an(0.0), q[b], m)

    nsl, ub, fb = e6.n_seg_log, e6.u_bits, e6.f_frac_bits
    nseg = 1 << nsl
    bmain = e6.by_main
    f_exact = lambda L: theta0_code[bmain] * rho_dig(bmain, L) * (1 << fb)  # noqa: E731
    nodes = np.linspace(0.0, LMAX, nseg + 1)
    base = np.round([f_exact(L) for L in nodes[:-1]]).astype(np.int64)
    ends = np.round([f_exact(L) for L in nodes[1:]]).astype(np.int64)
    dlt = ends - base
    WR = bmain + logm + 2 + fb
    ok_range = bool(base.max() < 2 ** WR and dlt.max() < 2 ** (WR - 1) and dlt.min() >= 0)
    rtl = rtl_coefficients()
    n_rtl_diff = None if rtl is None else int((rtl[0][:nseg] != base).sum() + (rtl[1][:nseg] != dlt).sum())
    Ld = np.linspace(0.0, LMAX, 481)
    segd, ud = seg_u_of_L(Ld, nsl, ub)
    f_hw = pwl_eval_int(base, dlt, segd, ud, ub).astype(float)
    f_ex = np.array([f_exact(L) for L in Ld])
    eps = np.abs(f_hw - f_ex) / f_ex
    write_csv(paths.run_dir / "band_error.csv",
              [{"L": float(Ld[i]), "t_rel": float(np.exp(Ld[i])), "f_exact": float(f_ex[i]), "f_hw": float(f_hw[i]),
                "eps_f": float(eps[i])} for i in range(len(Ld))])
    io_utils.save_json({"theta0": theta0, "FS": FS, "q": q, "theta0_code": theta0_code, "n_seg": nseg,
                        "u_bits": ub, "f_frac_bits": fb, "WR": WR, "base": base.tolist(), "dlt": dlt.tolist(),
                        "eps_max": float(eps.max()), "coefficients_in_range": ok_range,
                        "coefficients_differing_from_rtl": n_rtl_diff}, paths.run_dir / "design.json")
    log.info("calibration: theta0 %.10g, full scale %.4f, q %s, theta0_code %s; PWL band error max %.4f (target %.3f); "
             "coefficients in range %s; %s coefficient values differ from rtl/E6/pwl_case.vh (synthesized from the "
             "20-array calibration of E6)", theta0, FS, {b: round(v, 5) for b, v in q.items()},
             {b: round(v, 3) for b, v in theta0_code.items()}, float(eps.max()), e6.eps_f_target, ok_range, n_rtl_diff)

    # thresholds per t
    thr_int, thr_wrong, mode = {}, [], {}
    for ti, t in enumerate(t_grid):
        L = float(np.log(t))
        for b in bits:
            if b == bmain:
                sg, u = seg_u_of_L(np.array([L]), nsl, ub)
                thr_int[(b, ti)] = int(pwl_eval_int(base, dlt, sg, u, ub)[0])
                mode[b] = "pwl"
            else:
                thr_int[(b, ti)] = int(round(theta0_code[b] * rho_dig(b, L) * (1 << fb)))
                mode[b] = "register"
        thr_wrong.append(int(round(theta0_code[bmain] * (sd_an(L) / sd_an(0.0)) * (1 << fb))))
    band = theta0 * rho

    # evaluation
    T, K = len(t_grid), cfg.C // m
    cnt_f = np.zeros((n_eval, T), np.int64)
    cnt_b = {b: np.zeros((n_eval, T), np.int64) for b in bits}
    cnt_w = np.zeros((n_eval, T), np.int64)
    cnt_fk = np.zeros((n_eval, T, K), np.int64)
    clip = {b: np.zeros((n_eval, T), np.int64) for b in bits}
    for a in range(n_eval):
        st, ly, X = build_array("b", sig, m, c, a, e31.branch_eval_device, e31.branch_eval_inputs, cfg, e3, N)
        for ti, t in enumerate(t_grid):
            uf, z, cl, _, _ = stats_of(st, ly, X, t, bits, q, logm, csc, cfg)
            ex = uf > band[ti]
            cnt_fk[a, ti] = ex.sum(axis=0)
            cnt_f[a, ti] = int(ex.sum())
            for b in bits:
                cnt_b[b][a, ti] = int(alarm_of(z[b], thr_int[(b, ti)], fb).sum())
                clip[b][a, ti] = cl[b]
            cnt_w[a, ti] = int(alarm_of(z[bmain], thr_wrong[ti], fb).sum())
        if (a + 1) % 100 == 0 or a + 1 == n_eval:
            log.info("%d of %d evaluation arrays (%.1f s)", a + 1, n_eval, time.perf_counter() - t_start)

    # rates and intervals
    den = float(N * K)
    rng = np.random.default_rng(np.random.SeedSequence([e3.seed_base, e62.branch_bootstrap]))
    w = np.stack([np.bincount(rng.integers(0, n_eval, n_eval), minlength=n_eval) for _ in range(n_boot)]).astype(float)
    a_ = (1.0 - e62.ci_level) / 2.0

    def rate_iv(x):
        bs = (w @ x) / (w.sum(axis=1) * den)
        return float(x.sum() / (n_eval * den)), float(np.quantile(bs, a_)), float(np.quantile(bs, 1 - a_))
    rows = []
    gate = []
    for ti, t in enumerate(t_grid):
        f_, f_lo, f_hi = rate_iv(cnt_f[:, ti])
        for b in bits:
            r_, r_lo, r_hi = rate_iv(cnt_b[b][:, ti])
            d_, d_lo, d_hi = rate_iv(cnt_b[b][:, ti] - cnt_f[:, ti])
            row = {"by": b, "t_rel": t, "mode": mode[b], "f_int": thr_int[(b, ti)], "fpr_bittrue": r_,
                   "fpr_bittrue_lo": r_lo, "fpr_bittrue_hi": r_hi, "fpr_float_ref": f_, "fpr_float_lo": f_lo,
                   "fpr_float_hi": f_hi, "diff": d_, "diff_lo": d_lo, "diff_hi": d_hi,
                   "clipped_code_share": float(clip[b][:, ti].sum() / (n_eval * N * (cfg.C + K)))}
            if b == bmain:
                wr, wr_lo, wr_hi = rate_iv(cnt_w[:, ti])
                row.update({"f_int_wrong_rho": thr_wrong[ti], "fpr_wrong_rho": wr, "fpr_wrong_rho_lo": wr_lo,
                            "fpr_wrong_rho_hi": wr_hi})
            if b in e6.gate_by:
                gate.append(abs(d_))
            rows.append(row)
    write_csv(paths.run_dir / "fpr_bittrue.csv", rows)
    np.savez_compressed(paths.run_dir / "records" / "counts.npz", t_rel=np.asarray(t_grid), cnt_float=cnt_f,
                        cnt_float_groups=cnt_fk, cnt_wrong_rho=cnt_w, weights=w.astype(np.int16),
                        **{f"cnt_bittrue_{b}": cnt_b[b] for b in bits}, **{f"clipped_{b}": clip[b] for b in bits})
    for r in rows:
        log.info("b_y %d, t/t0 %g (%s): bit-true %.5f [%.5f, %.5f], float %.5f, difference %+.5f [%+.5f, %+.5f]%s",
                 r["by"], r["t_rel"], r["mode"], r["fpr_bittrue"], r["fpr_bittrue_lo"], r["fpr_bittrue_hi"],
                 r["fpr_float_ref"], r["diff"], r["diff_lo"], r["diff_hi"],
                 (", analog law after the ADC %.5f" % r["fpr_wrong_rho"]) if "fpr_wrong_rho" in r else "")
    ok_gate = max(gate) <= e6.tol_fpr_abs
    log.info("gate of E6 (|bit-true - float| <= %.3f at b_y in %s): largest %.5f: %s", e6.tol_fpr_abs, e6.gate_by,
             max(gate), "PASS" if ok_gate else "FAIL")
    ok_r0 = True
    if args.smoke:
        log.info("R0 reproduction of E3.1: not applicable to a smoke run")
    else:
        f = ROOT / E31_RUN / "counts" / f"{tag_of('b', sig, m, c, True)}.npz"
        if f.exists():
            z = np.load(f)
            nd = int((z["cnt"][:n_eval] != cnt_fk).sum())
            dth = abs(float(z["theta0"]) - theta0) / theta0
            ok_r0 = nd == 0 and dth <= 1e-12
            log.info("R0 float band against E3.1 (theta0 rel. diff %.1e, band counts differing %d): %s", dth, nd,
                     "PASS" if ok_r0 else "FAIL")
        else:
            ok_r0 = False
            log.info("R0 float band against E3.1: FAIL (E3.1 counts not found)")
    ok_in = file_hashes(inputs) == h0
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok_in else "FAIL")
    log.info("E6.2 run %s complete in %.1f s; every number above traces to %s", paths.runstamp,
             time.perf_counter() - t_start, paths.run_dir)
    return 0 if (ok_r0 and ok_in and ok_range) else 1


if __name__ == "__main__":
    sys.exit(main())
