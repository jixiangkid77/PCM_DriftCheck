#!/usr/bin/env python3
"""E3.1: the healthy false-alarm backtest of E3 at ensemble scale.

E3 calibrated theta0 and backtested the band on the same 20 arrays per
configuration. Here theta0 comes from an independent calibration ensemble of
500 arrays, and every rate comes from an evaluation ensemble of 500 arrays
(2000 at the main configuration), on the 41 configurations of E3. For each
configuration and time point I report the pooled false-alarm rate with a
two-stage bootstrap interval, its spread over groups and arrays, the rate at
which any group of an array alarms, and the share of the residual variance
that is frozen per group. Arrays, residuals and the statistic are built
exactly as in E3; only the seed branches and the ensemble sizes differ.

Run from the project root:

    python experiments/E3.1/E3_1_backtest_scale.py                  (full run)
    python experiments/E3.1/E3_1_backtest_scale.py --smoke          (pipeline check)
    python experiments/E3.1/E3_1_backtest_scale.py --replicate-e3 results/E3/20260830_0124
        (regression: E3 seeds, 20 arrays, in-sample theta0; must reproduce
         the fpr_backtest.csv of that E3 record value for value)
    python experiments/E3.1/E3_1_backtest_scale.py --resume results/E3.1/<runstamp>
        (continue an interrupted run; finished configurations are kept)

Outputs per run: results/E3.1/<runstamp>/{config.json, fpr_scale.csv,
calibration.csv, counts/<configuration>.npz, partial/<configuration>.json},
logs/E3.1/E3.1_<runstamp>.log.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path[:0] = [str(d) for d in sorted((ROOT / "experiments").glob("E*"))]

import pcm_drift  # noqa: E402
from pcm_drift import checksum, encodings, io_utils, model  # noqa: E402
from E1_config import E1Config  # noqa: E402
from E3_config import E3Config  # noqa: E402
from E3_1_config import E31Config  # noqa: E402
from E3_validity_domain_scan import physics_params  # noqa: E402

ENC_ID = {"a": 0, "b": 1, "c": 2}
# the library modules these runs import (hashed for R4 and the resume guard)
LIB_MODULES = ("__init__", "checksum", "crossbar", "drift_model", "encodings", "faults", "io_utils",
               "metrics", "model")

SPREAD_FIELDS = ["group_never", "group_p50", "group_p90", "group_p99", "group_max",
                 "group_above_10", "group_above_50", "array_p50", "array_p90", "array_max",
                 "array_any_p50", "array_any_p90", "array_any_max", "array_any_above_50",
                 "array_alarm_indep", "array_alarm_union", "frozen_share", "frozen_array_part"]
FPR_FIELDS = [
    "encoding", "sigma_nu", "m", "c", "ratio_norm", "t_rel", "n_cal", "n_eval",
    "theta0", "rho", "f_band", "fpr", "fpr_ci_lo", "fpr_ci_hi", "fpr_pct_lo", "fpr_pct_hi",
    "fpr_eval_lo", "fpr_eval_hi", "array_alarm", "array_alarm_ci_lo", "array_alarm_ci_hi",
    "fpr_insample", "within_e3_gate",
] + SPREAD_FIELDS
CAL_FIELDS = [
    "encoding", "sigma_nu", "m", "c", "ratio_norm", "n_cal", "n_eval", "theta0",
    "theta0_ci_lo", "theta0_ci_hi", "theta0_eval_insample", "q_star_min", "q_star_max",
]
FIRST_FIELDS = ["t_rel", "n_eval", "fpr", "array_alarm"] + SPREAD_FIELDS
E3_FIELDS = ["encoding", "sigma_nu", "m", "c", "ratio_norm", "t_rel", "theta0", "rho",
             "f_band", "fpr"]


def tag_of(enc, sig, m, c, norm_on):
    return f"{enc}_s{sig:g}_m{m}_c{c}_{'ratio' if norm_on else 'direct'}"


def configurations(e3, smoke):
    """The 41 configurations of E3 in E3's order (encoding b grid, direct slice, encoding a)."""
    confs = []
    for sig in e3.sigma_nu_grid:
        for m in e3.m_grid:
            for c in e3.c_grid:
                confs.append(("b", sig, m, c, True))
    osl = e3.off_slice
    confs.append(("b", osl[0], osl[1], osl[2], False))
    for sig in e3.sigma_nu_grid:
        confs.append(("a", sig, 16, 1, True))
    if smoke:
        confs = [("b", 0.02, 16, 1, True), ("b", 0.04, 8, 3, True), ("a", 0.02, 16, 1, True)]
    return confs


def build_array(enc, sig, m, c, a, dev_branch, in_branch, cfg, e3, n_mvm):
    """One array as in E3.build_ensemble, with the given seed branches."""
    si, mi, ci = e3.sigma_nu_grid.index(sig), e3.m_grid.index(m), e3.c_grid.index(c)
    dev = np.random.default_rng(np.random.SeedSequence(
        [e3.seed_base, dev_branch, a, ENC_ID[enc], si, mi, ci]))
    W = np.clip(dev.normal(0.0, cfg.w_sigma, (cfg.R, cfg.C)), -1.0, 1.0)
    state, layout = encodings.build(enc, W, m, sig, dev, cfg, lam_scale=c)
    xin = np.random.default_rng(np.random.SeedSequence([e3.seed_base, in_branch, a]))
    X = xin.random((n_mvm, cfg.R))
    return state, layout, X


def array_stats(state, layout, X, t_grid, cfg, norm_on, mu_hat):
    """Per time point (u, v, |v|), each N x K, as in E3.

    u is s r (ratio readout) or r (direct readout), v = u - mu_hat. Residuals
    are rounded to float32 before scaling, exactly as E3 stores them. The
    calibration statistic at t0 is |u|, without mu_hat, as in E3.
    """
    out = []
    for ti, t in enumerate(t_grid):
        M, _ = encodings.effective_matrix(state, layout, float(t), False, cfg)
        r = checksum.residuals(X @ M, layout).astype(np.float32).astype(np.float64)
        s = encodings._ratio_scale(state, float(t), True)
        u = s * r if norm_on else r
        v = u - mu_hat[ti]
        out.append((u, v, np.abs(v)))
    return out


def edges_of(e31):
    lo, hi = np.log(e31.hist_lo), np.log(e31.hist_hi)
    e = np.exp(np.linspace(lo, hi, e31.hist_bins + 1))
    e[e31.hist_bins // 2] = 1.0  # z = 1 is an exact edge
    return e


def hist_counts(stat, thresholds):
    """Counts per cell i: i = number of thresholds strictly below the value.

    Cell 0 holds values <= T[0], cell n+1 values > T[n]. Exceedances of
    T[j] are exactly the counts of cells j+1 ... n+1.
    """
    idx = np.searchsorted(thresholds, stat.ravel(), side="left")
    return np.bincount(idx, minlength=len(thresholds) + 1).astype(np.int32)


def above_from_hist(ctop, hist, log_e, q):
    """Exceedances of q * T (q a scalar) from cumulative-from-top counts.

    ctop[..., i] = sum of cells >= i. For q between edges e[j] < q <= e[j+1]
    the cells >= j+2 lie above, and cell j+1 is split log-linearly.
    """
    lq = np.log(q)
    j = int(np.searchsorted(log_e, lq, side="left")) - 1  # e[j] < q <= e[j+1]
    if j < 0:
        return ctop[..., 0].astype(np.float64)
    if j >= len(log_e) - 1:
        return ctop[..., -1].astype(np.float64)
    frac = (log_e[j + 1] - lq) / (log_e[j + 1] - log_e[j])
    return ctop[..., j + 2] + frac * hist[..., j + 1]


def quantile_from_hist(h, log_e, level):
    """Linear-position quantile (numpy default) of a pooled histogram, log-linear in the cell."""
    n = int(h.sum())
    pos = level * (n - 1)  # 0-based rank
    cum = np.cumsum(h)
    i = int(np.searchsorted(cum, pos + 1, side="left"))  # first cell whose cum count > pos
    if i <= 0:
        return float(np.exp(log_e[0]))
    if i >= len(log_e):
        return float(np.exp(log_e[-1]))
    below = cum[i - 1]
    frac = (pos + 1 - below) / h[i]
    return float(np.exp(log_e[i - 1] + frac * (log_e[i] - log_e[i - 1])))


def spreads(cnt_t, s1_t, s2_t, any_t, N):
    """Group and array spread and the frozen share at one time point.

    cnt_t, s1_t, s2_t: (arrays, groups); any_t: (arrays,) alarmed inferences.
    The variance of the group means is split into an array component and a
    component between the groups of an array (one-way random effects; the
    variance of the array means contains 1/K of the latter, which is removed).
    """
    A, K = cnt_t.shape
    g = cnt_t.astype(np.float64) / N
    pa = cnt_t.sum(axis=1) / (N * K)
    pany = any_t.astype(np.float64) / N
    p = float(cnt_t.sum()) / (A * N * K)
    mean = s1_t / N
    within = s2_t / N - mean ** 2
    vb = float(np.var(mean))
    v_grp = float(np.mean(np.var(mean, axis=1, ddof=1)))
    v_arr = float(np.var(mean.mean(axis=1), ddof=1)) - v_grp / K
    return {"group_never": float((cnt_t == 0).mean()),
            "group_p50": float(np.percentile(g, 50)), "group_p90": float(np.percentile(g, 90)),
            "group_p99": float(np.percentile(g, 99)), "group_max": float(g.max()),
            "group_above_10": float((g > 0.1).mean()), "group_above_50": float((g > 0.5).mean()),
            "array_p50": float(np.percentile(pa, 50)), "array_p90": float(np.percentile(pa, 90)),
            "array_max": float(pa.max()),
            "array_any_p50": float(np.percentile(pany, 50)),
            "array_any_p90": float(np.percentile(pany, 90)), "array_any_max": float(pany.max()),
            "array_any_above_50": float((pany > 0.5).mean()),
            "array_alarm_indep": 1.0 - (1.0 - p) ** K, "array_alarm_union": K * p,
            "frozen_share": vb / (vb + float(np.mean(within))),
            "frozen_array_part": v_arr / (v_arr + v_grp) if v_arr + v_grp > 0 else float("nan")}


def binom_tail(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p)."""
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def t0_coverage(rows, target, level, lo="fpr_ci_lo", hi="fpr_ci_hi"):
    """At t0 the band equals the population quantile, so the rate the two-stage interval
    estimates is exactly the target there; count the intervals that miss it."""
    r0 = [r for r in rows if float(r["t_rel"]) == 1.0]
    above = sum(1 for r in r0 if r[lo] > target)
    below = sum(1 for r in r0 if r[hi] < target)
    a = (1 - level) / 2
    return len(r0), above, below, binom_tail(above, len(r0), a), binom_tail(below, len(r0), a)


def percentile_interval(boot, level):
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    return float(np.percentile(boot, lo)), float(np.percentile(boot, hi))


def bca_interval(boot, est, jackknives, level):
    """BCa interval from bootstrap replicates and the jackknife of each sample.

    The acceleration for independent samples follows Efron and Tibshirani:
    a = sum_k sum_i U_ki^3 / n_k^3 / (6 (sum_k sum_i U_ki^2 / n_k^2)^(3/2)),
    U_ki = (n_k - 1)(mean_i J_ki - J_ki).
    """
    nd = NormalDist()
    B = len(boot)
    frac = (np.sum(boot < est) + 0.5 * np.sum(boot == est)) / B
    frac = min(max(frac, 0.5 / B), 1.0 - 0.5 / B)
    z0 = nd.inv_cdf(frac)
    num, den = 0.0, 0.0
    for jk in jackknives:
        n = len(jk)
        u = (n - 1) * (jk.mean() - jk)
        num += float((u ** 3).sum()) / n ** 3
        den += float((u ** 2).sum()) / n ** 2
    a = num / (6.0 * den ** 1.5) if den > 0 else 0.0
    out = []
    for z_a in (nd.inv_cdf((1 - level) / 2), nd.inv_cdf((1 + level) / 2)):
        adj = nd.cdf(z0 + (z0 + z_a) / (1.0 - a * (z0 + z_a)))
        out.append(float(np.percentile(boot, 100 * adj)))
    return tuple(out)


def file_hashes(paths):
    out = {}
    for p in paths:
        out[str(Path(p).relative_to(ROOT).as_posix())] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    return out


def run_configuration(conf, cfg, e3, e31, p, t_grid, log, replicate=False, seed_cfg_index=0):
    enc, sig, m, c, norm_on = conf
    lam_c = c
    tc = time.perf_counter()
    mu_hat, rho = [], []
    _, sd_t0 = model.r_moments(enc, m, 0.0, sig, p, norm_on, lam_scale=lam_c)
    for t in t_grid:
        L = float(np.log(t))
        mu_t, sd_t = model.r_moments(enc, m, L, sig, p, norm_on, lam_scale=lam_c)
        mu_hat.append(mu_t if enc == "a" else 0.0)
        rho.append(sd_t / sd_t0)
    rho = np.asarray(rho)
    is_main = conf == tuple(e31.main)

    if replicate:
        # E3 seeds, E3 ensemble, in-sample calibration, pooled rate only
        st = [array_stats(*build_array(enc, sig, m, c, a, 5, 6, cfg, e3, e3.n_mvm),
                          t_grid, cfg, norm_on, mu_hat) for a in range(e3.n_arrays)]
        base0 = np.concatenate([np.abs(x[0][0]).ravel() for x in st])
        theta0 = float(np.quantile(base0, 1.0 - e3.fpr0))
        rows = []
        for ti, t in enumerate(t_grid):
            f_band = theta0 * float(rho[ti])
            exc = sum(int((x[ti][2] > f_band).sum()) for x in st)
            tot = sum(x[ti][2].size for x in st)
            rows.append({"encoding": enc, "sigma_nu": sig, "m": m, "c": c,
                         "ratio_norm": int(norm_on), "t_rel": t, "theta0": theta0,
                         "rho": float(rho[ti]), "f_band": f_band, "fpr": exc / tot})
        log.info("replicate %s: theta0 %.6g, %.1f s", tag_of(*conf), theta0, time.perf_counter() - tc)
        return rows

    n_cal = e31.n_cal
    n_eval = e31.n_eval_main if is_main else e31.n_eval
    N = e31.n_mvm
    edges = edges_of(e31)
    log_e = np.log(edges)
    nb = len(edges)

    # calibration ensemble: pooled t0 statistic
    cal0 = []
    for a in range(n_cal):
        state, layout, X = build_array(enc, sig, m, c, a, e31.branch_cal_device,
                                       e31.branch_cal_inputs, cfg, e3, N)
        u0 = array_stats(state, layout, X, t_grid[:1], cfg, norm_on, mu_hat[:1])[0][0]
        cal0.append(np.abs(u0))  # |s r| without mu_hat, as E3
    K = cal0[0].shape[1]
    theta0 = float(np.quantile(np.concatenate([x.ravel() for x in cal0]), 1.0 - e3.fpr0))
    hcal = np.stack([hist_counts(x, theta0 * edges) for x in cal0])  # (n_cal, nb+1)
    del cal0

    # evaluation ensemble
    T = len(t_grid)
    f_band = theta0 * rho
    cnt = np.zeros((n_eval, T, K), np.int32)
    anyc = np.zeros((n_eval, T), np.int32)
    hist = np.zeros((n_eval, T, nb + 1), np.int32)
    hmax = np.zeros((n_eval, T, nb + 1), np.int32)
    s1 = np.zeros((n_eval, T, K))
    s2 = np.zeros((n_eval, T, K))
    eval_t0 = np.empty((n_eval, N * K))
    for a in range(n_eval):
        state, layout, X = build_array(enc, sig, m, c, a, e31.branch_eval_device,
                                       e31.branch_eval_inputs, cfg, e3, N)
        st = array_stats(state, layout, X, t_grid, cfg, norm_on, mu_hat)
        eval_t0[a] = np.abs(st[0][0]).ravel()
        for ti in range(T):
            _, v, s = st[ti]
            exc = s > f_band[ti]
            cnt[a, ti] = exc.sum(axis=0)
            anyc[a, ti] = exc.any(axis=1).sum()
            thr = f_band[ti] * edges
            hist[a, ti] = hist_counts(s, thr)
            hmax[a, ti] = hist_counts(s.max(axis=1), thr)
            s1[a, ti] = v.sum(axis=0)
            s2[a, ti] = (v * v).sum(axis=0)

    # exactness of the histogram at the band (q = 1 is edge nb//2)
    mid = e31.hist_bins // 2
    hist_ok = bool(np.array_equal(hist[..., mid + 1:].sum(axis=-1), cnt.sum(axis=-1))
                   and np.array_equal(hmax[..., mid + 1:].sum(axis=-1), anyc))
    theta0_in = float(np.quantile(eval_t0.ravel(), 1.0 - e3.fpr0))
    del eval_t0

    ctop = np.cumsum(hist[..., ::-1], axis=-1)[..., ::-1]
    ctop_m = np.cumsum(hmax[..., ::-1], axis=-1)[..., ::-1]
    tot_a = float(N * K)
    exc_fixed = cnt.sum(axis=-1).astype(np.float64)        # (n_eval, T) exceedances at theta0
    alm_fixed = anyc.astype(np.float64)                     # (n_eval, T) alarmed inferences
    fpr_hat = exc_fixed.sum(axis=0) / (n_eval * tot_a)
    alarm_hat = alm_fixed.sum(axis=0) / (n_eval * N)
    # the evaluation rate at the in-sample theta0 of the evaluation ensemble (link to E3)
    fpr_in = above_from_hist(ctop, hist, log_e, theta0_in / theta0).sum(axis=0) / (n_eval * tot_a)

    # bootstrap: stage 1 calibration arrays -> theta0*, stage 2 evaluation arrays
    brng = np.random.default_rng(np.random.SeedSequence(
        [e3.seed_base, e31.branch_bootstrap, seed_cfg_index]))
    q_star = np.empty(e31.n_boot)
    fpr_b = np.empty((e31.n_boot, T))
    alarm_b = np.empty((e31.n_boot, T))
    fpr_e = np.empty((e31.n_boot, T))
    for b in range(e31.n_boot):
        wc = np.bincount(brng.integers(0, n_cal, n_cal), minlength=n_cal)
        q = quantile_from_hist(wc @ hcal, log_e, 1.0 - e3.fpr0)
        q_star[b] = q
        we = np.bincount(brng.integers(0, n_eval, n_eval), minlength=n_eval).astype(np.float64)
        ex = above_from_hist(ctop, hist, log_e, q)          # (n_eval, T)
        exm = above_from_hist(ctop_m, hmax, log_e, q)
        fpr_b[b] = we @ ex / (we.sum() * tot_a)
        alarm_b[b] = we @ exm / (we.sum() * N)
        fpr_e[b] = we @ exc_fixed / (we.sum() * tot_a)

    # jackknife (leave one array out) for the BCa acceleration of both stages
    hcal_tot = hcal.sum(axis=0)
    jk_cal_fpr = np.empty((n_cal, T))
    jk_cal_alarm = np.empty((n_cal, T))
    q_jk = np.empty(n_cal)
    for j in range(n_cal):
        q = quantile_from_hist(hcal_tot - hcal[j], log_e, 1.0 - e3.fpr0)
        q_jk[j] = q
        jk_cal_fpr[j] = above_from_hist(ctop, hist, log_e, q).sum(axis=0) / (n_eval * tot_a)
        jk_cal_alarm[j] = above_from_hist(ctop_m, hmax, log_e, q).sum(axis=0) / (n_eval * N)
    jk_eval_fpr = (exc_fixed.sum(axis=0) - exc_fixed) / ((n_eval - 1) * tot_a)
    jk_eval_alarm = (alm_fixed.sum(axis=0) - alm_fixed) / ((n_eval - 1) * N)

    rows = []
    for ti, t in enumerate(t_grid):
        two = bca_interval(fpr_b[:, ti], fpr_hat[ti], [jk_cal_fpr[:, ti], jk_eval_fpr[:, ti]],
                           e31.ci_level)
        pct = percentile_interval(fpr_b[:, ti], e31.ci_level)
        ev = bca_interval(fpr_e[:, ti], fpr_hat[ti], [jk_eval_fpr[:, ti]], e31.ci_level)
        al = bca_interval(alarm_b[:, ti], alarm_hat[ti], [jk_cal_alarm[:, ti], jk_eval_alarm[:, ti]],
                          e31.ci_level)
        gate = e3.fpr_gate_hi_sigma_on if (sig == 0.04 and norm_on) else e3.fpr_gate
        row_ = {
            "encoding": enc, "sigma_nu": sig, "m": m, "c": c, "ratio_norm": int(norm_on),
            "t_rel": t, "n_cal": n_cal, "n_eval": n_eval, "theta0": theta0,
            "rho": float(rho[ti]), "f_band": float(f_band[ti]), "fpr": float(fpr_hat[ti]),
            "fpr_ci_lo": two[0], "fpr_ci_hi": two[1], "fpr_pct_lo": pct[0], "fpr_pct_hi": pct[1],
            "fpr_eval_lo": ev[0], "fpr_eval_hi": ev[1],
            "array_alarm": float(alarm_hat[ti]), "array_alarm_ci_lo": al[0], "array_alarm_ci_hi": al[1],
            "fpr_insample": float(fpr_in[ti]),
            "within_e3_gate": int(gate[0] <= fpr_hat[ti] <= gate[1]),
        }
        row_.update(spreads(cnt[:, ti, :], s1[:, ti, :], s2[:, ti, :], anyc[:, ti], N))
        rows.append(row_)
    first = []
    if is_main and n_eval > e31.n_eval:
        for ti, t in enumerate(t_grid):
            n0 = e31.n_eval
            r0 = {"t_rel": t, "n_eval": n0,
                  "fpr": float(cnt[:n0, ti, :].sum() / (n0 * tot_a)),
                  "array_alarm": float(anyc[:n0, ti].sum() / (n0 * N))}
            r0.update(spreads(cnt[:n0, ti, :], s1[:n0, ti, :], s2[:n0, ti, :], anyc[:n0, ti], N))
            first.append(r0)
    cal_row = {"encoding": enc, "sigma_nu": sig, "m": m, "c": c, "ratio_norm": int(norm_on),
               "n_cal": n_cal, "n_eval": n_eval, "theta0": theta0,
               "theta0_ci_lo": theta0 * percentile_interval(q_star, e31.ci_level)[0],
               "theta0_ci_hi": theta0 * percentile_interval(q_star, e31.ci_level)[1],
               "theta0_eval_insample": theta0_in,
               "q_star_min": float(q_star.min()), "q_star_max": float(q_star.max())}
    # histogram cells around the band: at least [window_lo, window_hi], widened to every
    # threshold used (replicates, jackknife, in-sample theta0), so each is recomputable
    q_all = np.concatenate([q_star, q_jk, [theta0_in / theta0]])
    q_lo = min(e31.window_lo, float(q_all.min()))
    q_hi = max(e31.window_hi, float(q_all.max()))
    j_lo = max(int(np.searchsorted(log_e, np.log(q_lo), side="left")) - 1, 0)
    j_hi = min(int(np.searchsorted(log_e, np.log(q_hi), side="left")), len(log_e) - 2)
    window_ok = bool(np.exp(log_e[j_lo]) < q_all.min() and q_all.max() <= np.exp(log_e[j_hi]))
    counts = {"cnt": cnt, "anyc": anyc, "theta0": np.float64(theta0), "f_band": f_band,
              "t_rel": np.asarray(t_grid), "n_mvm": np.int64(N), "s1": s1, "s2": s2,
              "hcal": hcal, "log_edges": log_e, "window_cells": np.arange(j_lo, j_hi + 2),
              "hist_window": hist[..., j_lo:j_hi + 2], "hist_above_window": ctop[..., j_hi + 2],
              "hmax_window": hmax[..., j_lo:j_hi + 2], "hmax_above_window": ctop_m[..., j_hi + 2],
              "q_star": q_star, "fpr_boot": fpr_b, "alarm_boot": alarm_b, "fpr_boot_eval": fpr_e,
              "jk_cal_fpr": jk_cal_fpr, "jk_eval_fpr": jk_eval_fpr,
              "jk_cal_alarm": jk_cal_alarm, "jk_eval_alarm": jk_eval_alarm}
    ucb = max(r["fpr_ci_hi"] for r in rows)
    log.info("config %s: n_cal %d, n_eval %d, theta0 %.6g (in-sample %.6g); pooled FPR %.4f..%.4f, "
             "largest upper bound %.4f; array alarm %.4f..%.4f; histogram exact %s; "
             "replicates inside the stored window %s; %.1f s",
             tag_of(*conf), n_cal, n_eval, theta0, theta0_in, fpr_hat.min(), fpr_hat.max(), ucb,
             alarm_hat.min(), alarm_hat.max(), hist_ok, window_ok, time.perf_counter() - tc)
    return rows, cal_row, counts, hist_ok and window_ok, first


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/E3.1")
    ap.add_argument("--replicate-e3", default=None, metavar="E3_RECORD")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR")
    args = ap.parse_args()

    cfg, e3, e31 = E1Config(), E3Config(), E31Config()
    p = physics_params(cfg)
    t_grid = list(e3.t_rel_grid)
    if args.smoke:
        t_grid = [1.0, 1e2, 1e4, 1e8]
        e31 = dataclasses.replace(e31, n_cal=20, n_eval=20, n_eval_main=40, n_mvm=300, n_boot=200)
    confs = configurations(e3, args.smoke)

    if args.resume:
        run_dir = Path(args.resume).resolve()
        runstamp = run_dir.name
        root = run_dir.parent.parent.parent if run_dir.parent.parent.name.lower() == "results" \
            else run_dir.parent.parent
        log = io_utils.get_logger("E3.1", root / "logs" / "E3.1" / f"E3.1_{runstamp}.log")
        prev = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        same = (prev["config"] == json.loads(json.dumps(dataclasses.asdict(e31)))
                and prev["cli_args"]["smoke"] == args.smoke
                and prev["configurations"] == json.loads(json.dumps(confs)))
        if not same:
            log.info("E3.1 run %s: resume refused, the plan differs from config.json", runstamp)
            return 1
        log.info("E3.1 run %s resumed", runstamp)
    else:
        suffix = "_smoke" if args.smoke else ("_replicate" if args.replicate_e3 else "")
        paths = io_utils.resolve_paths(args.out, exp="E3.1", suffix=suffix)
        run_dir, runstamp = paths.run_dir, paths.runstamp
        log = io_utils.get_logger("E3.1", paths.logs / f"E3.1_{runstamp}.log")
        log.info("E3.1 run %s starting (smoke=%s, replicate=%s)", runstamp, args.smoke,
                 bool(args.replicate_e3))
    t_start = time.perf_counter()
    inputs = [ROOT / "experiments" / n for n in (
        "E3.1/E3_1_backtest_scale.py", "E3.1/E3_1_config.py", "E3.1/E3_1_protocol.md", "E3/E3_config.py",
        "E1/E1_config.py", "E3/E3_validity_domain_scan.py", "E3.1/independent/e31_check.py")] + [
        ROOT / "src" / "pcm_drift" / f"{n}.py" for n in LIB_MODULES]
    h0 = file_hashes(inputs)
    if not args.resume:
        snap = io_utils.config_snapshot(e31, vars(args), {
            "runstamp": runstamp, "e3": dataclasses.asdict(e3), "physics": dataclasses.asdict(cfg),
            "pcm_drift_version": pcm_drift.__version__, "configurations": confs,
            "input_sha256": h0})
        for k in ("python", "numpy", "platform"):
            snap.pop(k, None)
        io_utils.save_json(snap, run_dir / "config.json")

    st1 = model.mc_selftest(p, np.random.default_rng(e3.mc_seed), 400_000)
    st2 = model.mc_selftest_fault(p, np.random.default_rng(e3.mc_seed + 1), 400_000)
    ok_st = max(st1["worst_rel_err"], st2["worst_rel_err"]) <= e3.mc_tol_rel
    log.info("R1 model selftests: cell %.2e, fault %.2e (tol %.2e): %s", st1["worst_rel_err"],
             st2["worst_rel_err"], e3.mc_tol_rel, "PASS" if ok_st else "FAIL")
    if not ok_st:
        return 1

    if args.replicate_e3:
        rows = []
        for conf in confs:
            rows += run_configuration(conf, cfg, e3, e31, p, t_grid, log, replicate=True)
        write_csv(run_dir / "fpr_backtest_replicated.csv", rows, E3_FIELDS)
        with open(Path(args.replicate_e3) / "fpr_backtest.csv", encoding="utf-8") as fh:
            ref = list(csv.DictReader(fh))
        mism = 0
        for r, q in zip(rows, ref):
            for k in E3_FIELDS:
                a, b = r[k], q[k]
                same = (a == b) if k == "encoding" else (float(a) == float(b))
                mism += not same
        ok = len(rows) == len(ref) and mism == 0
        log.info("R0 replicate E3 fpr_backtest.csv: %d rows vs %d, %d mismatching values: %s",
                 len(rows), len(ref), mism, "PASS" if ok else "FAIL")
        log.info("E3.1 run %s complete in %.1f s; every number above traces to %s",
                 runstamp, time.perf_counter() - t_start, run_dir)
        return 0 if ok else 1

    (run_dir / "partial").mkdir(exist_ok=True)
    (run_dir / "counts").mkdir(exist_ok=True)
    all_ok = True
    for ci_, conf in enumerate(confs):
        tag = tag_of(*conf)
        part = run_dir / "partial" / f"{tag}.json"
        if part.exists():
            log.info("config %s: kept from an earlier segment", tag)
            continue
        rows, cal_row, counts, hist_ok, first = run_configuration(
            conf, cfg, e3, e31, p, t_grid, log, seed_cfg_index=ci_)
        all_ok &= hist_ok
        np.savez_compressed(run_dir / "counts" / f"{tag}.npz", **counts)
        tmp = part.with_suffix(".tmp")
        tmp.write_text(json.dumps({"rows": rows, "cal": cal_row, "hist_exact": hist_ok,
                                   "first": first}), encoding="utf-8")
        tmp.replace(part)

    rows, cals, hist_flags, first = [], [], [], []
    for conf in confs:
        d = json.loads((run_dir / "partial" / f"{tag_of(*conf)}.json").read_text(encoding="utf-8"))
        rows += d["rows"]
        cals.append(d["cal"])
        hist_flags.append(d["hist_exact"])
        first += d["first"]
    write_csv(run_dir / "fpr_scale.csv", rows, FPR_FIELDS)
    write_csv(run_dir / "calibration.csv", cals, CAL_FIELDS)
    if first:
        write_csv(run_dir / "main_first_arrays.csv", first, FIRST_FIELDS)
    log.info("written: fpr_scale.csv (%d rows), calibration.csv (%d rows), counts/ (%d files)",
             len(rows), len(cals), len(confs))

    ok_hist = all(hist_flags)
    log.info("R2 histogram exact at the band, and every replicate inside the stored cells, "
             "in every configuration and time: %s",
             "PASS" if ok_hist else "FAIL")
    h1 = file_hashes(inputs)
    ok_in = h1 == h0 if not args.resume else h1 == json.loads(
        (run_dir / "config.json").read_text(encoding="utf-8"))["input_sha256"]
    log.info("R4 input files unchanged during the run: %s", "PASS" if ok_in else "FAIL")

    by_conf = {}
    for r in rows:
        by_conf.setdefault(tag_of(r["encoding"], r["sigma_nu"], r["m"], r["c"], bool(r["ratio_norm"])),
                           []).append(r)
    within = [k for k, rs in by_conf.items() if max(x["fpr_ci_hi"] for x in rs) <= e31.fpr_budget_ucb]
    log.info("budget criterion (largest two-stage upper bound over t <= %.3f): %d of %d configurations",
             e31.fpr_budget_ucb, len(within), len(by_conf))
    n0, n_ab, n_be, p_ab, p_be = t0_coverage(rows, e3.fpr0, e31.ci_level)
    log.info("coverage at t0 (target exactly %.3f): %d of %d intervals above it (P(X >= %d) = %.3f), "
             "%d below it (P = %.3f), %.1f expected on each side", e3.fpr0, n_ab, n0, n_ab, p_ab,
             n_be, p_be, n0 * (1 - e31.ci_level) / 2)
    n_gate = sum(r["within_e3_gate"] for r in rows)
    log.info("E3 gate on the pooled rate: %d of %d cells inside", n_gate, len(rows))
    fprs = np.array([r["fpr"] for r in rows])
    log.info("pooled FPR over all cells: min %.4f / median %.4f / max %.4f",
             fprs.min(), np.median(fprs), fprs.max())
    log.info("E3.1 run %s complete in %.1f s; every number above traces to %s",
             runstamp, time.perf_counter() - t_start, run_dir)
    return 0 if (ok_hist and ok_in) else 1


if __name__ == "__main__":
    sys.exit(main())
