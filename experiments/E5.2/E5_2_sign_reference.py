#!/usr/bin/env python3
"""E5.2: a time-aware sign reference for the sign-cell encoding.

E5 resolves the sign cells of encoding c against one drifting PCM reference
cell (pcm_ref) and finds the confusability edge t_c, where lawful sign flips
contaminate kappa FPR0 of the group readouts. Here the same flip ensembles
are resolved also against a threshold that follows the drift model: the
geometric mean of the two nominal sign levels, each drifted with the model's
mean drift exponent at that level (no reference cell, so no shared random
trajectory), and against the constant threshold with and without the ratio
normalization. For each rule I report the lawful flip rate, the group
contamination and t_c, with the closed-form model for pcm_ref (E5's) and for
the deterministic thresholds.

Run from the project root:

    python experiments/E5.2/E5_2_sign_reference.py              (full run)
    python experiments/E5.2/E5_2_sign_reference.py --smoke      (pipeline check)

Outputs per run: results/E5.2/<runstamp>/{config.json, flip_rate.csv, t_c.csv},
logs/E5.2/E5.2_<runstamp>.log.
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
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from statistics import NormalDist  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

import pcm_drift  # noqa: E402
from pcm_drift import encodings, io_utils, model  # noqa: E402
from pcm_drift.drift_model import conductance_at, mu_nu  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402
from E5_config import E5Config  # noqa: E402
from E5_2_config import E52Config  # noqa: E402

E5_LOG = "logs/E5/E5_20260830_0349.log"


def time_aware_threshold(t, cfg):
    """sqrt(g_hi t^-mu(g_hi) g_lo t^-mu(g_lo)) with the model's mean drift exponents."""
    kw = dict(g_min=cfg.g_min, g_max=cfg.g_max, nu_hi=cfg.nu_hi, nu_lo=cfg.nu_lo)
    mh = float(mu_nu(cfg.sign_g_hi, **kw))
    ml = float(mu_nu(cfg.sign_g_lo, **kw))
    return math.sqrt(cfg.sign_g_hi * cfg.sign_g_lo) * float(t) ** (-(mh + ml) / 2.0)


def flip_matrices(state, t, cfg):
    out = encodings.sign_flip_matrices(state, None, float(t), cfg)
    gs_t = conductance_at(state.sign_g0, state.sign_nu, float(t))
    out["time_aware"] = np.where(gs_t > time_aware_threshold(t, cfg), 1.0, -1.0) != state.sign_true
    return out


def q_tail(z):
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def model_fixed(th, L, sigma_nu, p, m, e52):
    """Flip rate and group contamination for a deterministic threshold th (cells independent)."""
    sp = p.sigma_p if p.prog_spread else 0.0
    if sp > 0:
        eps = np.linspace(-e52.eps_sd_span * sp, e52.eps_sd_span * sp, e52.n_eps)
        w = np.exp(-0.5 * (eps / sp) ** 2)
        w = w / w.sum()
    else:
        eps, w = np.zeros(1), np.ones(1)
    lo_c, hi_c = p.nu_clip

    def fam(target, hi):
        out = 0.0
        for e_, w_ in zip(eps, w):
            g0 = max(target * (1.0 + e_), p.g0_floor)
            mu = float(mu_nu(g0, g_min=p.g_min, g_max=p.g_max, nu_hi=p.nu_hi, nu_lo=p.nu_lo))
            if L <= 1e-12:
                pf = float(g0 < th) if hi else float(g0 > th)
            else:
                thr = math.log(g0 / th) / L      # the cell is below th iff nu > thr
                if thr >= hi_c:
                    above = 0.0
                elif thr < lo_c:
                    above = 1.0
                else:
                    above = q_tail((thr - mu) / sigma_nu) if sigma_nu > 0 else float(mu > thr)
                pf = above if hi else 1.0 - above
            out += w_ * pf
        return out

    p_hi = fam(p.sign_g_hi, True)
    p_lo = fam(p.sign_g_lo, False)
    n_half = 0.5 * p.R * (m + 1)
    return 0.5 * (p_hi + p_lo), 1.0 - (1.0 - p_hi) ** n_half * (1.0 - p_lo) ** n_half


def model_rule(rule, t, sigma_nu, p, cfg, m, e52):
    L = float(np.log(t))
    if rule == "pcm_ref":
        d = model.p_flip_model(L, sigma_nu, p, m=m)
        return d["p_flip"], d["contamination"]
    if rule == "fixed_th_raw":
        return model_fixed(cfg.fixed_sign_th, L, sigma_nu, p, m, e52)
    if rule == "time_aware":
        return model_fixed(time_aware_threshold(t, cfg), L, sigma_nu, p, m, e52)
    return None, None


def t_cross(thr, values, t, running_max=True):
    """t at which values reach thr, interpolated in log t (inf when never); E5 takes the running maximum of the
    simulated contamination and the model values as they are."""
    v = np.asarray(values, dtype=float)
    if running_max:
        v = np.maximum.accumulate(v)
    return float(np.exp(np.interp(thr, v, np.log(t)))) if v[-1] > thr else float("inf")


def e5_reference():
    """t_c (model, empirical) of pcm_ref per sigma_nu as E5's log records them."""
    out = {}
    f = ROOT / E5_LOG
    if not f.exists():
        return out
    for line in f.read_text(encoding="utf-8").splitlines():
        mt = re.search(r"flip sigma=([0-9.]+): t_c model (\S+), empirical (\S+) \(", line)
        if mt:
            out[float(mt.group(1))] = (float(mt.group(2)), float(mt.group(3)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E5.2")
    args = ap.parse_args()
    cfg, e3, e5, e52 = E1Config(), E3Config(), E5Config(), E52Config()
    p = physics_params(cfg)
    t_dense = list(cfg.t_rel_grid_dense)
    n_flip, sigmas = e5.n_arrays_flip, list(e5.flip_sigma_grid)
    if args.smoke:
        n_flip, sigmas = 60, [0.02]
    inputs = [ROOT / "experiments" / n for n in ("E5.2/E5_2_sign_reference.py", "E5.2/E5_2_config.py",
    "E5.2/E5_2_protocol.md",
                                                 "E5.2/independent/e52_check.py", "E5/E5_config.py", "E3/E3_config.py",
                                                 "E1/E1_config.py", "E3/E3_validity_domain_scan.py")] + \
        sorted((ROOT / "src" / "pcm_drift").glob("*.py")) + [ROOT / E5_LOG]

    def hashes():
        return {q.relative_to(ROOT).as_posix(): hashlib.sha256(q.read_bytes()).hexdigest() if q.exists() else None
                for q in inputs}
    h0 = hashes()
    if any(v is None for v in h0.values()) and not args.smoke:
        print("E5.2: input files missing: " + ", ".join(k for k, v in h0.items() if v is None), file=sys.stderr)
        return 1
    paths = io_utils.resolve_paths(args.out, exp="E5.2", suffix="_smoke" if args.smoke else "")
    log = io_utils.get_logger("E5.2", paths.logs / f"E5.2_{paths.runstamp}.log")
    t_start = time.perf_counter()
    log.info("E5.2 run %s starting (smoke=%s, %d flip arrays per sigma_nu, rules %s)", paths.runstamp, args.smoke,
             n_flip, ", ".join(e52.rules))
    snap = io_utils.config_snapshot(e52, vars(args), {"runstamp": paths.runstamp, "n_flip": n_flip,
                                                      "sigmas": sigmas, "t_dense": t_dense,
                                                      "pcm_drift_version": pcm_drift.__version__,
                                                      "input_sha256": h0})
    for k_ in ("python", "numpy", "platform"):
        snap.pop(k_, None)
    io_utils.save_json(snap, paths.run_dir / "config.json")

    thr_c = e5.kappa * e5.fpr0
    rows, tc_rows = [], []
    zmax, n_cnt = 0.0, 0
    for si, s_nu in enumerate(e5.flip_sigma_grid):
        if s_nu not in sigmas:
            continue
        tc = time.perf_counter()
        pf = {r: np.zeros(len(t_dense)) for r in e52.rules}
        ct = {r: np.zeros(len(t_dense)) for r in e52.rules}
        n_cells = n_groups = 0
        for a in range(n_flip):
            dev = np.random.default_rng(np.random.SeedSequence([e3.seed_base, e5.flip_seed_branch, a, si]))
            W = np.clip(dev.normal(0.0, cfg.w_sigma, (cfg.R, cfg.C)), -1.0, 1.0)
            state, layout = encodings.build("c", W, e5.m, s_nu, dev, cfg)
            K = layout.K
            if a == 0:
                n_cells = n_flip * cfg.R * (layout.C + K)
                n_groups = n_flip * K
            for ti, t in enumerate(t_dense):
                fl = flip_matrices(state, t, cfg)
                for r in e52.rules:
                    f_ = fl[r]
                    pf[r][ti] += f_.mean()
                    data_any = f_[:, : layout.C].reshape(cfg.R, K, e5.m).any(axis=(0, 2))
                    ck_any = f_[:, layout.C:].any(axis=0)
                    ct[r][ti] += int((data_any | ck_any).sum())
        for r in e52.rules:
            pf[r] /= n_flip
            ct[r] /= n_groups
            mod = [model_rule(r, t, s_nu, p, cfg, e5.m, e52) for t in t_dense]
            for ti, t in enumerate(t_dense):
                pm, cm = mod[ti]
                row = {"sigma_nu": s_nu, "t_rel": t, "rule": r, "pflip_sim": float(pf[r][ti]),
                       "contam_sim": float(ct[r][ti]), "pflip_model": "" if pm is None else pm,
                       "contam_model": "" if cm is None else cm, "n_cells": n_cells, "n_groups": n_groups}
                if r in ("fixed_th_raw", "time_aware") and pm is not None and pf[r][ti] * n_cells >= e5.min_events:
                    se = math.sqrt(max(pm * (1.0 - pm), 1e-300) / n_cells)
                    row["z_pflip"] = (pf[r][ti] - pm) / se
                    zmax = max(zmax, abs(row["z_pflip"]))
                    n_cnt += 1
                rows.append(row)
            tfine = np.logspace(0, 8, e52.n_tc_grid)
            tcm = ""
            if r != "fixed_th_norm":
                cmf = [model_rule(r, t, s_nu, p, cfg, e5.m, e52)[1] for t in tfine]
                tcm = t_cross(thr_c, cmf, tfine, running_max=False)
            tce = t_cross(thr_c, ct[r], t_dense)
            tc_rows.append({"sigma_nu": s_nu, "rule": r, "t_c_model": tcm, "t_c_empirical": tce,
                            "contam_sim_last": float(ct[r][-1]), "pflip_sim_last": float(pf[r][-1])})
            log.info("sigma_nu %.3g, %s: t_c model %s, empirical %.4g; at 10^8 t0 flip rate %.3g, contamination %.3g",
                     s_nu, r, ("%.4g" % tcm) if tcm != "" else "-", tce, pf[r][-1], ct[r][-1])
        log.info("sigma_nu %.3g done (%.1f s)", s_nu, time.perf_counter() - tc)

    for name, rr in (("flip_rate.csv", rows), ("t_c.csv", tc_rows)):
        with open(paths.run_dir / name, "w", newline="", encoding="utf-8") as fh:
            keys = list(dict.fromkeys(k_ for r in rr for k_ in r))
            w = csv.DictWriter(fh, fieldnames=keys, restval="")
            w.writeheader()
            w.writerows(rr)
    log.info("written: flip_rate.csv (%d rows), t_c.csv (%d rows)", len(rows), len(tc_rows))
    z_gate = float(NormalDist().inv_cdf(1.0 - e52.family_alpha / (2.0 * max(n_cnt, 1))))
    ok_r2 = zmax <= z_gate
    log.info("R2 model against simulation, deterministic thresholds (points with at least %d observed flips, binomial "
             "z): %d points, max |z| %.2f (Bonferroni gate %.2f, family-wise %.2f): %s", e5.min_events, n_cnt, zmax,
             z_gate, e52.family_alpha, "PASS" if ok_r2 else "FAIL")
    ok_r0 = True
    ref = e5_reference()
    if args.smoke:
        log.info("R0 reproduction of E5's t_c: not applicable to a smoke run")
    elif not ref:
        log.info("R0 reproduction of E5's t_c: NOT RUN (E5 log not found)")
    else:
        for r in tc_rows:
            if r["rule"] != "pcm_ref":
                continue
            mo, em = ref[r["sigma_nu"]]

            def same(x, y):
                return (math.isinf(x) and math.isinf(y)) or (abs(x - y) <= 5e-4 * abs(y) + 1e-12)
            ok_ = same(float(r["t_c_model"]), mo) and same(float(r["t_c_empirical"]), em)
            ok_r0 &= ok_
            log.info("R0 sigma_nu %.3g: t_c model %.6g against E5 %.4g, empirical %.6g against E5 %.4g: %s",
                     r["sigma_nu"], r["t_c_model"], mo, r["t_c_empirical"], em, "PASS" if ok_ else "FAIL")
        log.info("R0 reproduction of E5's t_c: %s", "PASS" if ok_r0 else "FAIL")
    ok_in = hashes() == h0
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok_in else "FAIL")
    log.info("E5.2 run %s complete in %.1f s; every number above traces to %s", paths.runstamp,
             time.perf_counter() - t_start, paths.run_dir)
    return 0 if (ok_r0 and ok_in and ok_r2) else 1


if __name__ == "__main__":
    sys.exit(main())
