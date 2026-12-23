#!/usr/bin/env python3
"""E3.2: reference cells, the scale-mixture threshold, the check before the ratio scaling and
the all-ones probe on the provisional grid of E3.1.

E3.1 finds the band within budget with the ratio readout in 10 of the 36
ratio configurations of encoding b, and in none at sigma_nu = 0.04 (2.61 % at
m = 16, c = 1, 10^8 t0). Here the same calibration and evaluation arrays are
checked with rules that target the ratio scale and the group mean:

  - the check before the ratio scaling (the band on the direct residual);
  - K reference cells for the ratio scale, K = 1, 2, 4, ..., 32, with the
    variance law of the K-cell scale;
  - a threshold from the scale mixture of s and the t0 law of the direct
    statistic;
  - a band on the residual minus mean(x) times the residual of an all-ones
    probe input, and its ratio and mixture versions.

Every rule is calibrated at t0 on the calibration ensemble. For each rule and
configuration I report the false-alarm rate and the array alarm rate with
two-stage BCa intervals, the spread over groups and arrays, the paired
differences against the ratio and the direct band, the laws against
simulation, and the primary claims with a Holm adjustment.

Run from the project root:

    python experiments/E3.2/E3_2_ratio_robustness.py              (full run)
    python experiments/E3.2/E3_2_ratio_robustness.py --smoke      (pipeline check)
    python experiments/E3.2/E3_2_ratio_robustness.py --resume results/E3.2/<runstamp>

Outputs per run: results/E3.2/<runstamp>/{config.json, fpr.csv, contrasts.csv,
laws.csv, calibration.csv, primary.csv, records/<configuration>.npz,
partial/<configuration>.json}, logs/E3.2/E3.2_<runstamp>.log.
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
from pcm_drift.drift_model import drift_factor, mu_nu  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_1_config import E31Config  # noqa: E402
from E3_1_backtest_scale import (ENC_ID, LIB_MODULES, bca_interval, binom_tail, build_array,  # noqa: E402
                                 edges_of, percentile_interval, quantile_from_hist, spreads)
from E3_validity_domain_scan import physics_params  # noqa: E402
from E9_measured_statistics import counts_at, window_top  # noqa: E402
from E11_false_alarm_control import bca_p  # noqa: E402
from E3_2_config import RULES, E32Config  # noqa: E402

KS = (1, 2, 4, 8, 16, 32)
CLASS = {"band": "plain", "mixq": "plain", "probe": "probe", "mixq_probe": "probe"}
CLASS_RULE = {"plain": "band_direct", "probe": "probe_direct"}
MIX_CLASS = {"mixq": "plain", "mixq_probe": "probe"}
METRICS = ("fpr", "alarm")


def configurations(e3, smoke):
    confs = [(sig, m, c) for sig in e3.sigma_nu_grid for m in e3.m_grid for c in e3.c_grid]
    if smoke:
        confs = [(0.02, 16, 1), (0.04, 8, 3)]
    return confs


def tag_of(sig, m, c):
    return f"b_s{sig:g}_m{m}_c{c}_ratio"


# ---------------------------------------------------------------------------
# laws
# ---------------------------------------------------------------------------

def reference_mc(sig, si, e32, p, t_grid):
    """E[s_K], E[s_K^2] (with standard errors) for nested sets of K reference cells programmed at
    ref_g0 with the provisional spread and drift model, and the samples of s_1, by Monte Carlo."""
    rng = np.random.default_rng(np.random.SeedSequence([e32.seed_base, e32.branch_ref_mc, si]))
    n, kk = e32.n_ref_mc, e32.k_max
    eps = rng.normal(0.0, p.sigma_p, (n, kk)) if p.prog_spread else np.zeros((n, kk))
    g0 = np.maximum(p.ref_g0 * (1.0 + eps), p.g0_floor)
    nu = np.clip(mu_nu(g0, g_min=p.g_min, g_max=p.g_max, nu_hi=p.nu_hi, nu_lo=p.nu_lo)
                 + rng.normal(0.0, sig, (n, kk)), p.nu_clip[0], p.nu_clip[1])
    c0 = np.cumsum(g0, axis=1)
    es = {K: [] for K in KS if K <= kk}
    es2 = {K: [] for K in KS if K <= kk}
    se2 = {K: [] for K in KS if K <= kk}
    s1 = []
    for t in t_grid:
        ct = np.cumsum(g0 * np.power(float(t), -nu), axis=1)
        for K in es:
            s = c0[:, K - 1] / ct[:, K - 1]
            es[K].append(float(s.mean()))
            es2[K].append(float((s * s).mean()))
            se2[K].append(float((s * s).std(ddof=1) / math.sqrt(n)))
        s1.append(c0[:, 0] / ct[:, 0])
    return es, es2, se2, s1


def mixture_factors(z0_sorted, rho_dir, s1, e32):
    """c(t): mean_s G0(c / (s rho_dir(t))) = G0(1), G0 the survival function of the class's direct
    statistic |u| / theta at t0 over the calibration ensemble."""
    n = len(z0_sorted)

    def surv(y):
        return 1.0 - np.searchsorted(z0_sorted, y, side="right") / n

    target = float(surv(np.array([1.0]))[0])
    out = [1.0]
    for ti in range(1, len(rho_dir)):
        lo, hi = math.log(e32.mix_c_lo), math.log(e32.mix_c_hi)
        for _ in range(e32.mix_steps):
            mid = 0.5 * (lo + hi)
            if float(np.mean(surv(math.exp(mid) / (s1[ti] * rho_dir[ti])))) > target:
                lo = mid
            else:
                hi = mid
        out.append(math.exp(hi))
    return np.asarray(out), target


def build_laws(conf, e3, e32, p, t_grid):
    sig, m, c = conf
    si = e3.sigma_nu_grid.index(sig)
    R = p.R
    sd = {}
    mu = {}
    for ro, on in (("direct", False), ("ratio", True)):
        _, sd0 = model.r_moments("b", m, 0.0, sig, p, on, lam_scale=c)
        vals = [model.r_moments("b", m, float(np.log(t)), sig, p, on, lam_scale=c) for t in t_grid]
        sd[ro] = np.array([v[1] for v in vals])
        mu[ro] = np.array([v[0] for v in vals])
        sd[ro + "_t0"] = sd0
    es, es2, se2, s1 = reference_mc(sig, si, e32, p, t_grid)
    es2_q = np.array([model.ref_scale_moments(float(np.log(t)), sig, p)[1] for t in t_grid])
    mu_d, sd_d = mu["direct"], sd["direct"]
    v_delta = (sd_d ** 2 - (R / 12.0) * (2.0 * mu_d / R) ** 2) * 3.0 / R      # Var[Delta] per t
    sig_probe = np.sqrt((R - 1) / 12.0 * v_delta)
    base, sig_abs = {}, {}
    for name, ro, nk, kind in RULES:
        if kind in MIX_CLASS:
            base[name] = np.ones(len(t_grid))
            continue
        if kind == "band":
            if ro == "direct":
                s_abs, s0 = sd_d, sd["direct_t0"]
            elif nk == 1:
                s_abs, s0 = sd["ratio"], sd["ratio_t0"]                       # E3.1's law
            else:
                s_abs = np.sqrt(np.asarray(es2[nk]) * (sd_d ** 2 + mu_d ** 2) - (np.asarray(es[nk]) * mu_d) ** 2)
                s0 = s_abs[0]
        else:
            s_abs = sig_probe * (np.sqrt(es2_q) if ro == "ratio" else 1.0)
            s0 = s_abs[0]
        base[name] = s_abs / s0
        sig_abs[name] = s_abs
    return {"base": base, "sig_abs": sig_abs, "es": es, "es2": es2, "se2": se2, "s1": s1, "es2_q": es2_q,
            "rho_dir": {"plain": sd_d / sd["direct_t0"], "probe": sig_probe / sig_probe[0]}}


# ---------------------------------------------------------------------------
# one array
# ---------------------------------------------------------------------------

def array_stats(conf, a, cal, cfg, e3, e31, e32, t_grid, lw):
    """Per t: the statistic u (N x K) and its factor b of every rule, and the ratio scales."""
    sig, m, c = conf
    si, mi, ci = e3.sigma_nu_grid.index(sig), e3.m_grid.index(m), e3.c_grid.index(c)
    if cal:
        state, layout, X = build_array("b", sig, m, c, a, e31.branch_cal_device, e31.branch_cal_inputs, cfg, e3,
                                       e31.n_mvm)
        branch = e32.branch_ref_cal
    else:
        state, layout, X = build_array("b", sig, m, c, a, e31.branch_eval_device, e31.branch_eval_inputs, cfg, e3,
                                       e31.n_mvm)
        branch = e32.branch_ref_eval
    rng = np.random.default_rng(np.random.SeedSequence([e3.seed_base, branch, a, ENC_ID["b"], si, mi, ci]))
    refs = [encodings._make_ref(rng, sig, cfg) for _ in range(e32.k_max - 1)]
    g0x = np.array([r_.g0 for r_ in refs])
    nux = np.array([r_.nu for r_ in refs])
    g01, nu1 = state.ref_ratio.g0, state.ref_ratio.nu
    xbar = X.mean(axis=1, keepdims=True)
    ones = np.ones((1, X.shape[1]))
    for ti, t in enumerate(t_grid):
        M, _ = encodings.effective_matrix(state, layout, float(t), False, cfg)
        r = checksum.residuals(X @ M, layout).astype(np.float32).astype(np.float64)
        P = checksum.residuals(ones @ M, layout).astype(np.float32).astype(np.float64)
        s1 = encodings._ratio_scale(state, float(t), True)
        scale = {0: 1.0, 1: s1}
        for K in KS[1:]:
            if K <= e32.k_max:
                scale[K] = (g01 + g0x[: K - 1].sum()) / (g01 * float(drift_factor(nu1, t))
                                                         + float((g0x[: K - 1] * drift_factor(nux[: K - 1], t)).sum()))
        rp = r - xbar * P
        out = {}
        for name, ro, nk, kind in RULES:
            sc = scale[nk] if ro == "ratio" else 1.0
            out[name] = (sc * (rp if kind in ("probe", "mixq_probe") else r), lw["base"][name][ti])
        yield ti, out, scale


# ---------------------------------------------------------------------------
# one configuration
# ---------------------------------------------------------------------------

def run_configuration(ci_, conf, cfg, e3, e31, e32, p, t_grid, log):
    tc = time.perf_counter()
    sig, m, c = conf
    T, N = len(t_grid), e31.n_mvm
    K = cfg.C // m
    n_cal, n_eval = e32.n_cal, e32.n_eval
    edges = edges_of(e31)
    log_e = np.log(edges)
    mid = e31.hist_bins // 2
    nb = len(edges) + 1
    lw = build_laws(conf, e3, e32, p, t_grid)

    # calibration at t0, one statistic per class
    cal = {cl: [] for cl in CLASS_RULE}
    for a in range(n_cal):
        for ti, out, scale in array_stats(conf, a, True, cfg, e3, e31, e32, t_grid[:1], lw):
            for cl, rn in CLASS_RULE.items():
                cal[cl].append(np.abs(out[rn][0]))
    theta, hcal, z0 = {}, {}, {}
    for cl in CLASS_RULE:
        theta[cl] = float(np.quantile(np.concatenate([x.ravel() for x in cal[cl]]), 1.0 - e3.fpr0))
        hcal[cl] = np.stack([np.bincount(np.searchsorted(theta[cl] * edges, x.ravel(), side="left"),
                                         minlength=nb) for x in cal[cl]]).astype(np.int32)
        z0[cl] = np.sort(np.concatenate([x.ravel() for x in cal[cl]]) / theta[cl])
    del cal
    mix_target = {}
    for name, ro, nk, kind in RULES:
        if kind in MIX_CLASS:
            cl = MIX_CLASS[kind]
            lw["base"][name], mix_target[name] = mixture_factors(z0[cl], lw["rho_dir"][cl], lw["s1"], e32)
    del z0

    brng = np.random.default_rng(np.random.SeedSequence([e32.seed_base, e32.branch_bootstrap, ci_]))
    wc_all = np.stack([np.bincount(brng.integers(0, n_cal, n_cal), minlength=n_cal) for _ in range(e31.n_boot)])
    we_all = np.stack([np.bincount(brng.integers(0, n_eval, n_eval), minlength=n_eval)
                       for _ in range(e31.n_boot)]).astype(np.float64)
    q_star, q_jk, win, used = {}, {}, {}, {}
    for cl, h in hcal.items():
        q_star[cl] = np.array([quantile_from_hist(w @ h, log_e, 1.0 - e3.fpr0) for w in wc_all])
        tot = h.sum(axis=0)
        q_jk[cl] = np.array([quantile_from_hist(tot - h[j], log_e, 1.0 - e3.fpr0) for j in range(n_cal)])
        qa = np.concatenate([q_star[cl], q_jk[cl], [1.0]])
        used[cl] = (float(qa.min()), float(qa.max()))
        lo = min(e31.window_lo, used[cl][0])
        hi = max(e31.window_hi, used[cl][1])
        j_lo = max(int(np.searchsorted(log_e, np.log(lo), side="left")) - 1, 1)
        j_hi = min(int(np.searchsorted(log_e, np.log(hi), side="left")), len(log_e) - 2)
        win[cl] = (j_lo, j_hi)

    rec = {}
    for name, ro, nk, kind in RULES:
        j_lo, j_hi = win[CLASS[kind]]
        nw = j_hi - j_lo + 2
        rec[name] = {"s1": np.zeros((n_eval, T, K)), "s2": np.zeros((n_eval, T, K)),
                     "cnt": np.zeros((n_eval, T, K), np.int32), "any": np.zeros((n_eval, T), np.int32),
                     "hb": np.zeros((n_eval, T, nw), np.int32), "hb_above": np.zeros((n_eval, T), np.int32),
                     "mb": np.zeros((n_eval, T, nw), np.int32), "mb_above": np.zeros((n_eval, T), np.int32)}
    scales = np.zeros((n_eval, T, len(KS)))
    for a in range(n_eval):
        for ti, out, scale in array_stats(conf, a, False, cfg, e3, e31, e32, t_grid, lw):
            scales[a, ti] = [scale[k_] for k_ in KS]
            for name, ro, nk, kind in RULES:
                cl = CLASS[kind]
                u, b = out[name]
                fb = theta[cl] * b
                st = np.abs(u)
                ex = st > fb
                R_ = rec[name]
                R_["cnt"][a, ti] = ex.sum(axis=0)
                R_["any"][a, ti] = ex.any(axis=1).sum()
                zs = u / b
                R_["s1"][a, ti] = zs.sum(axis=0)
                R_["s2"][a, ti] = (zs * zs).sum(axis=0)
                thr = fb * edges
                j_lo, j_hi = win[cl]
                full = np.bincount(np.searchsorted(thr, st.ravel(), side="left"), minlength=nb)
                R_["hb"][a, ti], R_["hb_above"][a, ti] = full[j_lo:j_hi + 2], full[j_hi + 2:].sum()
                fm = np.bincount(np.searchsorted(thr, st.max(axis=1), side="left"), minlength=nb)
                R_["mb"][a, ti], R_["mb_above"][a, ti] = fm[j_lo:j_hi + 2], fm[j_hi + 2:].sum()

    rows_f, rows_c, rows_l, cal_rows = [], [], [], []
    ok_exact, ok_win = True, True
    den = {"fpr": float(N * K), "alarm": float(N)}
    est, boot, jkc, jke = {}, {}, {}, {}
    records = {"t_rel": np.asarray(t_grid), "scales": scales, "w_cal": wc_all.astype(np.int16),
               "w_eval": we_all.astype(np.int16), "log_edges": log_e}
    ones_t = np.ones(T)
    for name, ro, nk, kind in RULES:
        cl = CLASS[kind]
        R_ = rec[name]
        j_lo, j_hi = win[cl]
        k1 = mid + 1 - j_lo
        ok_exact &= bool(np.array_equal(R_["hb_above"] + R_["hb"][..., k1:].sum(axis=-1), R_["cnt"].sum(axis=-1)))
        ok_exact &= bool(np.array_equal(R_["mb_above"] + R_["mb"][..., k1:].sum(axis=-1), R_["any"]))
        ok_win &= bool(edges[j_lo - 1] < used[cl][0] and used[cl][1] <= edges[j_hi + 1])
        for met, h, exact in (("fpr", "hb", R_["cnt"].sum(axis=-1)), ("alarm", "mb", R_["any"])):
            ctw = window_top(R_[h].astype(np.int64), R_[h + "_above"].astype(np.int64))
            fixed = exact.astype(np.float64)
            k = (name, met)
            est[k] = fixed.sum(0) / (n_eval * den[met])
            cbs = counts_at(ctw, R_[h], log_e, j_lo, q_star[cl], ones_t)
            boot[k] = np.einsum("bn,bnt->bt", we_all, cbs) / (we_all.sum(1)[:, None] * den[met])
            cj = counts_at(ctw, R_[h], log_e, j_lo, q_jk[cl], ones_t)
            jkc[k] = cj.sum(axis=1) / (n_eval * den[met])
            jke[k] = (fixed.sum(0) - fixed) / ((n_eval - 1) * den[met])
            records[f"{name}__{met}_boot"] = boot[k]
            records[f"{name}__{met}_jk_cal"] = jkc[k]
            records[f"{name}__{met}_jk_eval"] = jke[k]
        for k_, v_ in R_.items():
            records[f"{name}__{k_}"] = v_
        records[f"{name}__theta"] = np.float64(theta[cl])
        records[f"{name}__base_factor"] = np.asarray(lw["base"][name], float)
        for ti, t in enumerate(t_grid):
            row = {"encoding": "b", "sigma_nu": sig, "m": m, "c": c, "rule": name, "readout": ro, "ref_cells": nk,
                   "kind": kind, "t_rel": t, "n_cal": n_cal, "n_eval": n_eval, "theta": theta[cl],
                   "base_factor": float(lw["base"][name][ti])}
            for met in METRICS:
                k = (name, met)
                lo, hi = bca_interval(boot[k][:, ti], est[k][ti], [jkc[k][:, ti], jke[k][:, ti]], e31.ci_level)
                row[met], row[met + "_lo"], row[met + "_hi"] = float(est[k][ti]), lo, hi
                row[met + "_pct_lo"], row[met + "_pct_hi"] = percentile_interval(boot[k][:, ti], e31.ci_level)
            row.update(spreads(R_["cnt"][:, ti, :], R_["s1"][:, ti, :], R_["s2"][:, ti, :], R_["any"][:, ti], N))
            rows_f.append(row)
    for base_rule in ("band_ratio", "band_direct"):
        for name, ro, nk, kind in RULES:
            if name == base_rule:
                continue
            for met in METRICS:
                A, B = (name, met), (base_rule, met)
                for ti, t in enumerate(t_grid):
                    d = float(est[A][ti] - est[B][ti])
                    bd = boot[A][:, ti] - boot[B][:, ti]
                    lo, hi = bca_interval(bd, d, [jkc[A][:, ti] - jkc[B][:, ti], jke[A][:, ti] - jke[B][:, ti]],
                                          e31.ci_level)
                    p_ = bca_p(bd, d, [jkc[A][:, ti] - jkc[B][:, ti], jke[A][:, ti] - jke[B][:, ti]])
                    rows_c.append({"sigma_nu": sig, "m": m, "c": c, "rule": name, "base": base_rule, "metric": met,
                                   "t_rel": t, "a": float(est[A][ti]), "b": float(est[B][ti]), "diff": d,
                                   "diff_lo": lo, "diff_hi": hi, "p_bca": p_})
    n_all = n_eval * N * K
    for name, ro, nk, kind in RULES:
        if kind not in ("band", "probe"):
            continue
        R_ = rec[name]
        A1 = R_["s1"].sum(axis=2)
        A2 = R_["s2"].sum(axis=2)
        base = lw["base"][name]
        for ti, t in enumerate(t_grid):
            mu = A1[:, ti].sum() / n_all
            sd = math.sqrt(max(A2[:, ti].sum() / n_all - mu ** 2, 0.0))
            mu_j = (A1[:, ti].sum() - A1[:, ti]) / (n_all - N * K)
            sd_j = np.sqrt(np.maximum((A2[:, ti].sum() - A2[:, ti]) / (n_all - N * K) - mu_j ** 2, 0.0))
            se = math.sqrt((n_eval - 1) / n_eval * float(((sd_j - sd_j.mean()) ** 2).sum()))
            sd_sim = sd * base[ti]
            rel = float(lw["sig_abs"][name][ti] / sd_sim - 1.0)
            rows_l.append({"sigma_nu": sig, "m": m, "c": c, "rule": name, "t_rel": t,
                           "sigma_law": float(lw["sig_abs"][name][ti]), "sigma_sim": float(sd_sim),
                           "sigma_sim_se": float(se * base[ti]), "mean_sim": float(mu * base[ti]), "rel_err": rel,
                           "flag": "LAW" if abs(rel) > 0.05 else ""})
    for ti, t in enumerate(t_grid):
        row = {"sigma_nu": sig, "m": m, "c": c, "rule": "reference_cells", "t_rel": t,
               "es2_quadrature": float(lw["es2_q"][ti])}
        for k_ in lw["es2"]:
            row[f"es2_mc_K{k_}"] = lw["es2"][k_][ti]
            row[f"es2_mc_se_K{k_}"] = lw["se2"][k_][ti]
        for name, tgt in mix_target.items():
            row[f"mix_factor_{name}"] = float(lw["base"][name][ti])
            row[f"mix_target_{name}"] = tgt
            row[f"mix_at_bound_{name}"] = int(float(lw["base"][name][ti]) >= 0.999 * e32.mix_c_hi)
        rows_l.append(row)
    for cl in CLASS_RULE:
        lo_p, hi_p = percentile_interval(q_star[cl], e31.ci_level)
        j_lo, j_hi = win[cl]
        cal_rows.append({"sigma_nu": sig, "m": m, "c": c, "class": cl, "n_cal": n_cal, "theta": theta[cl],
                         "theta_ci_lo": theta[cl] * lo_p, "theta_ci_hi": theta[cl] * hi_p,
                         "factor_used_lo": used[cl][0], "factor_used_hi": used[cl][1],
                         "window_q_lo": float(edges[j_lo - 1]), "window_q_hi": float(edges[j_hi + 1])})
        records[f"class_{cl}__hcal"] = hcal[cl]
        records[f"class_{cl}__q_star"] = q_star[cl]
        records[f"class_{cl}__q_jk"] = q_jk[cl]
        records[f"class_{cl}__window"] = np.array(win[cl])
    worst = {}
    for r in rows_f:
        worst[r["rule"]] = max(worst.get(r["rule"], 0.0), r["fpr_hi"])
    log.info("config %s: largest upper bound of the false-alarm rate: %s; cells exact %s, factors inside the "
             "stored cells %s; %.1f s", tag_of(*conf), ", ".join(f"{k_} {v_:.4f}" for k_, v_ in worst.items()),
             ok_exact, ok_win, time.perf_counter() - tc)
    return rows_f, rows_c, rows_l, cal_rows, records, {"exact": ok_exact, "window": ok_win}


# ---------------------------------------------------------------------------
# reproduction of E3.1, primary claims, files
# ---------------------------------------------------------------------------

def reproduce_e31(run_dir, confs, e32, log):
    """R0: band_ratio equals the E3.1 counts (run 20261220_0404) on the first n_eval arrays."""
    d31 = ROOT / "results" / "E3.1" / "20261220_0404" / "counts"
    n_chk, ok, missing = 0, True, []
    for conf in confs:
        f31 = d31 / f"{tag_of(*conf)}.npz"
        f32 = run_dir / "records" / f"{tag_of(*conf)}.npz"
        if not f31.exists() or not f32.exists():
            missing.append(tag_of(*conf))
            continue
        a, b = np.load(f31), np.load(f32)
        n = e32.n_eval
        same = np.array_equal(a["cnt"][:n], b["band_ratio__cnt"]) and np.array_equal(a["anyc"][:n], b["band_ratio__any"]) \
            and float(a["theta0"]) == float(b["band_ratio__theta"]) and \
            np.array_equal(a["f_band"], float(b["band_ratio__theta"]) * b["band_ratio__base_factor"])
        ok &= bool(same)
        n_chk += 1
        if not same:
            log.info("R0 %s: band_ratio differs from E3.1", tag_of(*conf))
    return n_chk, ok, missing


def holm(pvals):
    order = np.argsort(pvals)
    m_ = len(pvals)
    adj = np.empty(m_)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m_ - i) * pvals[j]))
        adj[j] = run
    return adj


def primary_rows(rows_c, rows_f, e31, e32):
    sig, m, c = e32.primary_conf
    sel = [r for r in rows_c if (r["sigma_nu"], r["m"], r["c"]) == (sig, m, c) and r["base"] == "band_ratio"
           and r["metric"] == "fpr" and r["rule"] in e32.primary_rules]
    if not sel:
        return []
    t_last = max(r["t_rel"] for r in sel)
    sel = sorted([r for r in sel if r["t_rel"] == t_last], key=lambda r: e32.primary_rules.index(r["rule"]))
    adj = holm(np.array([r["p_bca"] for r in sel]))
    out = []
    for r, pa in zip(sel, adj):
        fr = [x for x in rows_f if (x["sigma_nu"], x["m"], x["c"]) == (sig, m, c) and x["rule"] == r["rule"]]
        ub = max(x["fpr_hi"] for x in fr)
        ub2 = max(max(x["fpr_hi"], x["fpr_pct_hi"]) for x in fr)
        lb = min(x["fpr_lo"] for x in fr)
        out.append({"sigma_nu": sig, "m": m, "c": c, "rule": r["rule"], "base": "band_ratio", "t_rel": t_last,
                    "diff": r["diff"], "diff_lo": r["diff_lo"], "diff_hi": r["diff_hi"], "p_bca": r["p_bca"],
                    "p_holm": float(pa), "lower_than_base_at_5pct": int(pa < 0.05 and r["diff"] < 0),
                    "largest_upper_bound_over_t": ub, "largest_upper_bound_bca_or_percentile": ub2,
                    "smallest_lower_bound_over_t": lb, "within_budget": int(ub <= e31.fpr_budget_ucb),
                    "within_budget_and_not_below": int(ub <= e31.fpr_budget_ucb and lb >= e32.fpr_lo)})
    return out


def file_hashes(paths):
    return {Path(q).relative_to(ROOT).as_posix():
            hashlib.sha256(Path(q).read_bytes()).hexdigest() if Path(q).exists() else None for q in paths}


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        keys = list(dict.fromkeys(k_ for r in rows for k_ in r))
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E3.2")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()

    cfg, e3, e31, e32 = E1Config(), E3Config(), E31Config(), E32Config()
    p = physics_params(cfg)
    t_grid = list(e3.t_rel_grid)
    if args.smoke:
        t_grid = [1.0, 1e2, 1e4, 1e8]
        e31 = dataclasses.replace(e31, n_mvm=300, n_boot=200)
        e32 = dataclasses.replace(e32, n_cal=20, n_eval=20, n_ref_mc=20_000)
    confs = configurations(e3, args.smoke)
    inputs = [ROOT / "experiments" / n for n in (
        "E3.2/E3_2_ratio_robustness.py", "E3.2/E3_2_config.py", "E3.2/E3_2_protocol.md",
        "E3.2/independent/e32_check.py",
        "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py", "E3/E3_config.py", "E3/E3_validity_domain_scan.py",
        "E1/E1_config.py",
        "E9/E9_measured_statistics.py", "E9/E9_config.py",
        "E11/E11_false_alarm_control.py")] + [ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES]
    h0 = file_hashes(inputs)
    missing = [k_ for k_, v_ in h0.items() if v_ is None]
    if missing and not args.smoke:
        print("E3.2: input files missing: " + ", ".join(missing), file=sys.stderr)
        return 1
    plan = {"e31": json.loads(json.dumps(dataclasses.asdict(e31))), "e32": json.loads(json.dumps(dataclasses.asdict(e32))),
            "t_grid": t_grid, "configurations": json.loads(json.dumps(confs)), "rules": json.loads(json.dumps(RULES)),
            "smoke": args.smoke}

    prev = None
    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        root = run_dir.parent.parent.parent if run_dir.parent.parent.name.lower() == "results" \
            else run_dir.parent.parent
        log = io_utils.get_logger("E3.2", root / "logs" / "E3.2" / f"E3.2_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if prev["plan"] != plan or prev["input_sha256"] != h0:
            diff = [k_ for k_ in h0 if prev["input_sha256"].get(k_) != h0[k_]]
            log.info("E3.2 run %s: resume refused; differs from config.json: %s", runstamp,
                     ", ".join((["plan"] if prev["plan"] != plan else []) + diff))
            return 1
        log.info("E3.2 run %s resumed", runstamp)
    else:
        paths = io_utils.resolve_paths(args.out, exp="E3.2", suffix="_smoke" if args.smoke else "")
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger("E3.2", paths.logs / f"E3.2_{runstamp}.log")
        log.info("E3.2 run %s starting (smoke=%s, %d configurations, %d rules)", runstamp, args.smoke, len(confs),
                 len(RULES))
        snap = io_utils.config_snapshot(e32, vars(args), {"runstamp": runstamp, "plan": plan,
                                                          "pcm_drift_version": pcm_drift.__version__,
                                                          "input_sha256": h0})
        for k_ in ("python", "numpy", "platform"):
            snap.pop(k_, None)
        io_utils.save_json(snap, run_dir / "config.json")
    t_start = time.perf_counter()
    (run_dir / "partial").mkdir(exist_ok=True)
    (run_dir / "records").mkdir(exist_ok=True)

    for ci_, conf in enumerate(confs):
        tag = tag_of(*conf)
        part = run_dir / "partial" / f"{tag}.json"
        if part.exists():
            log.info("config %s: kept from an earlier segment", tag)
            continue
        rows_f, rows_c, rows_l, cal_rows, records, ok = run_configuration(ci_, conf, cfg, e3, e31, e32, p, t_grid, log)
        tmp_npz = run_dir / "records" / f"{tag}.tmp.npz"
        np.savez_compressed(tmp_npz, **records)
        tmp_npz.replace(run_dir / "records" / f"{tag}.npz")
        tmp = part.with_suffix(".tmp")
        tmp.write_text(json.dumps({"fpr": rows_f, "contrasts": rows_c, "laws": rows_l, "cal": cal_rows, "ok": ok}),
                       encoding="utf-8")
        tmp.replace(part)

    agg = {k_: [] for k_ in ("fpr", "contrasts", "laws", "cal")}
    oks = []
    for conf in confs:
        d = json.loads((run_dir / "partial" / f"{tag_of(*conf)}.json").read_text(encoding="utf-8"))
        for k_ in agg:
            agg[k_] += d[k_]
        oks.append(d["ok"])
    prim = primary_rows(agg["contrasts"], agg["fpr"], e31, e32)
    for name in ("fpr", "contrasts", "laws"):
        write_csv(run_dir / f"{name}.csv", agg[name])
    write_csv(run_dir / "calibration.csv", agg["cal"])
    write_csv(run_dir / "primary.csv", prim)
    log.info("written: fpr.csv (%d rows), contrasts.csv (%d), laws.csv (%d), calibration.csv (%d), primary.csv (%d)",
             len(agg["fpr"]), len(agg["contrasts"]), len(agg["laws"]), len(agg["cal"]), len(prim))
    by = {}
    for r in agg["fpr"]:
        by.setdefault((r["rule"], r["sigma_nu"], r["m"], r["c"]), []).append(r)
    for name, ro, nk, kind in RULES:
        ok_c = [k_[1:] for k_, rs in by.items() if k_[0] == name and max(x["fpr_hi"] for x in rs) <= e31.fpr_budget_ucb]
        ok_2 = [k_ for k_, rs in by.items() if k_[0] == name
                and max(max(x["fpr_hi"], x["fpr_pct_hi"]) for x in rs) <= e31.fpr_budget_ucb]
        low = [k_ for k_, rs in by.items() if k_[0] == name and k_[1:] in ok_c and min(x["fpr_lo"] for x in rs) < e32.fpr_lo]
        n_c = sum(1 for k_ in by if k_[0] == name)
        per_sig = {s_: sum(1 for k_ in ok_c if k_[0] == s_) for s_ in e3.sigma_nu_grid}
        log.info("budget criterion, %s (largest two-stage upper bound over t <= %.3f): %d of %d configurations; "
                 "by sigma_nu %s; %d with the larger of the BCa and percentile bounds; %d of them with a lower bound "
                 "below %.3f", name, e31.fpr_budget_ucb, len(ok_c), n_c,
                 ", ".join(f"{s_:g}: {v_}" for s_, v_ in per_sig.items()), len(ok_2), len(low), e32.fpr_lo)
    for r in prim:
        log.info("primary claim, sigma_nu %g m %d c %d, t/t0 %g: %s - band_ratio %+.5f [%+.5f, %+.5f], p %.4f, Holm "
                 "%.4f; bounds over t [%.4f, %.4f], within budget %s, and not below %.3f %s", r["sigma_nu"], r["m"],
                 r["c"], r["t_rel"], r["rule"], r["diff"], r["diff_lo"], r["diff_hi"], r["p_bca"], r["p_holm"],
                 r["smallest_lower_bound_over_t"], r["largest_upper_bound_over_t"],
                 "yes" if r["within_budget"] else "no", e32.fpr_lo, "yes" if r["within_budget_and_not_below"] else "no")
    lrows = [r for r in agg["laws"] if "rel_err" in r]
    errs = [abs(r["rel_err"]) for r in lrows]
    log.info("law check: |sigma_law / sigma_sim - 1| median %.4f, max %.4f; %d of %d rows above 0.05",
             float(np.median(errs)), float(np.max(errs)), sum(1 for r in lrows if r["flag"]), len(lrows))
    t0 = [r for r in agg["fpr"] if r["t_rel"] == 1.0 and r["rule"] in CLASS_RULE.values()]
    n_ab = sum(1 for r in t0 if r["fpr_lo"] > e3.fpr0)
    n_be = sum(1 for r in t0 if r["fpr_hi"] < e3.fpr0)
    a_ = (1 - e31.ci_level) / 2
    log.info("coverage at t0 (every class and configuration; target exactly %.3f): %d of %d intervals above it "
             "(P(X >= %d) = %.3f), %d below it (P = %.3f)", e3.fpr0, n_ab, len(t0), n_ab,
             binom_tail(n_ab, len(t0), a_), n_be, binom_tail(n_be, len(t0), a_))
    ok_exact = all(o["exact"] for o in oks)
    ok_win = all(o["window"] for o in oks)
    log.info("R2 stored cells exact at every rule's threshold, every threshold factor inside the stored cells: %s",
             "PASS" if (ok_exact and ok_win) else "FAIL")
    ok_r0 = True
    if args.smoke:
        log.info("R0 reproduction of E3.1: not applicable to a smoke run")
    else:
        n_r0, ok_r0, miss = reproduce_e31(run_dir, confs, e32, log)
        if miss:
            log.info("R0 reproduction of E3.1: NOT RUN for %s (E3.1 counts not found)", ", ".join(miss))
        log.info("R0 reproduction of E3.1 (%d configurations): %s", n_r0,
                 ("PASS" if ok_r0 else "FAIL") if n_r0 else "NOT RUN")
    h1 = file_hashes(inputs)
    ok_in = h1 == (h0 if prev is None else prev["input_sha256"])
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok_in else "FAIL")
    log.info("E3.2 run %s complete in %.1f s; every number above traces to %s", runstamp,
             time.perf_counter() - t_start, run_dir)
    return 0 if (ok_exact and ok_win and ok_in and ok_r0) else 1


if __name__ == "__main__":
    sys.exit(main())
